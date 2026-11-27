"""Bit-exactness and peak-memory tests for fused Triton NVFP4 weight/scale preparation."""

from __future__ import annotations

import gc
import types
import unittest

import torch
import torch.nn as nn

from tensorbridge.jit.codegen import pad_to_unit
from tensorbridge.quant import nvfp4
from tensorbridge.sglang.quant import _harmonize_w13_global_scales, prepare_sglang_nvfp4_moe_layer


def _reference_prepare_2d(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    clamp_scale: bool,
    bridge: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference mirroring the original eager `nvfp4.prepare` implementation."""
    n, half_k = packed.shape
    k = half_k * 2
    padded_n, padded_k = pad_to_unit(n), pad_to_unit(k)
    p = torch.nn.functional.pad(packed, (0, (padded_k - k) // 2, 0, padded_n - n))
    raw_scale = torch.nn.functional.pad(scale.view(torch.uint8), (0, (padded_k - k) // 16, 0, padded_n - n)).to(
        torch.int16
    )
    underflow = raw_scale < nvfp4.RAW_SCALE_MIN
    p = p.view(padded_n, padded_k // 16, 8).masked_fill(underflow.unsqueeze(-1), 0).view(padded_n, padded_k // 2)
    raw_scale = raw_scale.masked_fill(underflow, 0)
    if clamp_scale:
        raw_scale = raw_scale.clamp(max=nvfp4.RAW_SCALE_MAX)
    if bridge == "exact":
        prefolded = nvfp4.prefold_exact(raw_scale).view(torch.float8_e4m3fn)
    else:
        prefolded = (raw_scale - nvfp4.PREFOLD_DELTA).clamp(0, 255).to(torch.uint8).view(torch.float8_e4m3fn)
    w = nvfp4.group_magnitudes(nvfp4.to_thread_order(nvfp4.recode_snc(p)).view(torch.int32))
    s = prefolded.t().contiguous()
    gs = global_scale.float().view(1) * nvfp4.E2M1_MAX
    return w, s, gs


def _reference_prepare_experts(
    packed: torch.Tensor,
    scale: torch.Tensor,
    scale_2: torch.Tensor,
    *,
    is_gated: bool,
    interleave_block: int,
    scale_layout: str,
    clamp_scale: bool,
    bridge: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e, n, half_k = packed.shape
    k = half_k * 2
    s_in, gs = _harmonize_w13_global_scales(scale, scale_2, is_gated)
    p_in = packed
    if interleave_block:
        p_in, s_in = nvfp4.interleave_gate_up_raw(p_in, s_in, block=interleave_block)
    w_flat, s_flat, _ = _reference_prepare_2d(
        p_in.reshape(e * n, half_k),
        s_in.reshape(e * n, k // 16),
        torch.ones(1, device=packed.device),
        clamp_scale=clamp_scale,
        bridge=bridge,
    )
    w_out = w_flat.view(e, n, k // 8)
    s_kn = s_flat.view(k // 16, e, n).permute(1, 0, 2).contiguous()
    if scale_layout == "block_scale":
        s_out = s_kn.view(e, (k // 16) // 8, 8, n).permute(0, 1, 3, 2).contiguous()
    else:
        s_out = s_kn
    return w_out, s_out, gs.float().view(e) * nvfp4.E2M1_MAX


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused Triton prepare kernels")
class FusedPrepareTest(unittest.TestCase):
    def test_prepare_2d_bit_exact_padded_and_unpadded(self) -> None:
        torch.manual_seed(0)
        for n, k in ((128, 128), (256, 384), (136, 144), (200, 272)):
            # Cover every nibble (0..15) and every scale byte (0..0x7E, including underflow < 0x1C and clamp 0x7F).
            packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
            scale_u8 = torch.randint(0, 0x80, (n, k // 16), dtype=torch.uint8, device="cuda")
            scale = scale_u8.view(torch.float8_e4m3fn)
            gs = torch.tensor([0.37], device="cuda")
            for bridge in ("exact", "fpma"):
                ref_w, ref_s, ref_gs = _reference_prepare_2d(packed, scale, gs, clamp_scale=True, bridge=bridge)
                got = nvfp4.prepare(packed, scale, gs, clamp_scale=True, bridge=bridge)
                self.assertTrue(torch.equal(got.weight, ref_w), f"weight mismatch for {(n, k, bridge)}")
                self.assertTrue(
                    torch.equal(got.scale.view(torch.uint8), ref_s.view(torch.uint8)),
                    f"scale mismatch for {(n, k, bridge)}",
                )
                self.assertTrue(torch.equal(got.global_scale, ref_gs))

    def test_prepare_experts_bit_exact_interleaved_and_harmonized(self) -> None:
        torch.manual_seed(7)
        e, n, k = 8, 512, 512
        packed = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device="cuda")
        # Include borderline underflow scales around 0x1C..0x24 plus upper scales up to 0x7E.
        scale_u8 = torch.randint(0x10, 0x7F, (e, n, k // 16), dtype=torch.uint8, device="cuda")
        scale = scale_u8.view(torch.float8_e4m3fn)
        gs_equal = torch.full((e, 2), 0.25, dtype=torch.float32, device="cuda")
        gs_unequal = torch.stack(
            [
                torch.linspace(0.2, 0.9, e, device="cuda"),
                torch.linspace(0.7, 0.3, e, device="cuda"),
            ],
            dim=1,
        )
        for gs2 in (gs_equal, gs_unequal):
            for inter_blk in (0, 64, 128):
                for layout in ("kn", "block_scale"):
                    for bridge in ("exact", "fpma"):
                        ref_w, ref_s, ref_gs = _reference_prepare_experts(
                            packed,
                            scale,
                            gs2,
                            is_gated=True,
                            interleave_block=inter_blk,
                            scale_layout=layout,
                            clamp_scale=True,
                            bridge=bridge,
                        )
                        shared_gs = torch.maximum(gs2[:, 0], gs2[:, 1]).clamp_min(1e-30)
                        if torch.equal(gs2[:, 0], gs2[:, 1]):
                            rg, ru = None, None
                        else:
                            rg, ru = gs2[:, 0] / shared_gs, gs2[:, 1] / shared_gs
                        got = nvfp4.prepare_experts(
                            packed,
                            scale,
                            shared_gs,
                            clamp_scale=True,
                            bridge=bridge,
                            scale_layout=layout,
                            interleave_block=inter_blk,
                            scale_ratio_gate=rg,
                            scale_ratio_up=ru,
                        )
                        self.assertTrue(
                            torch.equal(got.weight, ref_w),
                            f"weight mismatch for blk={inter_blk} layout={layout} bridge={bridge}",
                        )
                        self.assertTrue(
                            torch.equal(got.scale.view(torch.uint8), ref_s.view(torch.uint8)),
                            f"scale mismatch for blk={inter_blk} layout={layout} bridge={bridge}",
                        )
                        torch.testing.assert_close(got.global_scale, ref_gs, rtol=0, atol=0)

    def test_sglang_prepare_zero_temp_peak_and_cleanup(self) -> None:
        torch.manual_seed(11)
        e, h, inter = 64, 1024, 256
        layer = nn.Module()
        w13_p = torch.randint(0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device="cuda")
        w13_s = torch.randint(0x18, 0x7E, (e, 2 * inter, h // 16), dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
        w13_g = torch.stack([torch.ones(e, device="cuda") * 0.4, torch.ones(e, device="cuda") * 0.6], dim=1)
        w2_p = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8, device="cuda")
        w2_s = torch.randint(0x18, 0x7E, (e, h, inter // 16), dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
        w2_g = torch.ones(e, device="cuda") * 0.5

        ref_w13, ref_s13, ref_g13 = _reference_prepare_experts(
            w13_p, w13_s, w13_g, is_gated=True, interleave_block=64, scale_layout="block_scale",
            clamp_scale=True, bridge="exact",
        )
        ref_w2, ref_s2, ref_g2 = _reference_prepare_experts(
            w2_p, w2_s, w2_g, is_gated=False, interleave_block=0, scale_layout="block_scale",
            clamp_scale=True, bridge="exact",
        )

        layer.w13_weight = nn.Parameter(w13_p.clone(), requires_grad=False)
        layer.w13_weight_scale = nn.Parameter(w13_s.clone(), requires_grad=False)
        layer.w13_blockscale_swizzled = nn.Parameter(w13_s.clone(), requires_grad=False)
        layer.w13_weight_scale_2 = nn.Parameter(w13_g.clone(), requires_grad=False)
        layer.w13_input_scale = nn.Parameter(torch.ones(e, 2, device="cuda"), requires_grad=False)
        layer.w2_weight = nn.Parameter(w2_p.clone(), requires_grad=False)
        layer.w2_weight_scale = nn.Parameter(w2_s.clone(), requires_grad=False)
        layer.w2_blockscale_swizzled = nn.Parameter(w2_s.clone(), requires_grad=False)
        layer.w2_weight_scale_2 = nn.Parameter(w2_g.clone(), requires_grad=False)
        layer.w2_input_scale = nn.Parameter(torch.ones(e, device="cuda"), requires_grad=False)
        layer.num_local_experts = e
        layer.num_experts = e
        layer.moe_ep_rank = 0
        layer.moe_runner_config = types.SimpleNamespace(is_gated=True)
        layer.should_fuse_routed_scaling_factor_in_topk = True

        # Warm up Triton compilation first on a tiny tensor, then measure exact peak overhead.
        del w13_p, w13_s, w13_g, w2_p, w2_s, w2_g
        gc.collect()
        torch.cuda.empty_cache()
        base_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        info = prepare_sglang_nvfp4_moe_layer(layer, input_quant="mxfp8")
        peak_overhead = torch.cuda.max_memory_allocated() - base_alloc
        final_delta = torch.cuda.memory_allocated() - base_alloc

        # Peak above resident must be <= w13 output size (+ tiny slack), never 6x!
        w13_bytes = info.w13.weight.numel() * 4 + info.w13.scale.numel()
        swizzled_bytes = info.w13.scale.numel() + info.w2.scale.numel()
        self.assertLessEqual(peak_overhead, w13_bytes + 8 * 1024**2)
        self.assertLessEqual(final_delta, -swizzled_bytes + 2 * 1024**2)

        for attr in (
            "w13_weight", "w13_weight_scale", "w13_blockscale_swizzled", "w13_weight_scale_2", "w13_input_scale",
            "w2_weight", "w2_weight_scale", "w2_blockscale_swizzled", "w2_weight_scale_2", "w2_input_scale",
        ):
            self.assertFalse(hasattr(layer, attr), f"{attr} was not released")

        self.assertTrue(torch.equal(info.w13.weight, ref_w13))
        self.assertTrue(torch.equal(info.w13.scale.view(torch.uint8), ref_s13.view(torch.uint8)))
        torch.testing.assert_close(info.w13.global_scale, ref_g13, rtol=0, atol=0)
        self.assertTrue(torch.equal(info.w2.weight, ref_w2))
        self.assertTrue(torch.equal(info.w2.scale.view(torch.uint8), ref_s2.view(torch.uint8)))
        torch.testing.assert_close(info.w2.global_scale, ref_g2, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
