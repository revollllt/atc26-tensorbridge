"""SM120 (`sm_120a`) TensorBridge W4A8 verification suite: MXFP8 primary path + g128 FP8 compatibility."""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn.functional as F

import tensorbridge
from tensorbridge import experimental, serving
from tensorbridge.jit.codegen import GemmConfig
from tensorbridge.quant import fp8, mxfp8, nvfp4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM120 GPU (e.g. NVIDIA RTX 6000D)",
)


def _dequant_nvfp4_exact_ref(packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Reference NVFP4 dequantization matching TensorBridge's exact bridge (RNE E4M3 weight * scale / 6 * (gs*6))."""
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device, dtype=torch.float32)
    lo = packed & 0xF
    hi = packed >> 4
    codes = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.size(-1) * 2)
    vals = lut[codes.long() & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
    sc = scale.float().unsqueeze(-1)
    w_scaled = (vals.view(*scale.shape, 16) * (sc / 6.0)).to(torch.float8_e4m3fn).float()
    gs = global_scale.float().view(*([1] * (w_scaled.dim() - 1)), 1) if global_scale.numel() == 1 else (
        global_scale.float().view(-1, 1, 1, 1)
    )
    return (w_scaled * (gs * 6.0)).reshape(*packed.shape[:-1], packed.size(-1) * 2)


def _dequant_mxfp8(a: torch.Tensor, a_scale: torch.Tensor) -> torch.Tensor:
    sc = torch.exp2(a_scale.float() - 127.0)
    return (a.float().view(*a_scale.shape, 32) * sc.unsqueeze(-1)).reshape_as(a).float()


def _dequant_g128(a: torch.Tensor, a_scale: torch.Tensor) -> torch.Tensor:
    return (a.float().view(*a_scale.shape, 128) * a_scale.float().unsqueeze(-1)).reshape_as(a).float()


def _prepare_experts_block_scales(
    packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor, bridge: str = "exact",
) -> nvfp4.NVFP4Experts:
    experts = nvfp4.prepare_experts(packed, scale, global_scale, bridge=bridge)
    e, groups, n = experts.scale.shape
    return dataclasses.replace(
        experts,
        scale=experts.scale.view(e, groups // 8, 8, n).permute(0, 1, 3, 2).contiguous(),
    )


def test_mxfp8_quantize_bit_exact_modelopt():
    torch.manual_seed(0)
    x = torch.randn(37, 6144, dtype=torch.bfloat16, device="cuda") * 3.5
    # Inject edge rows: zeros, tiny subnormals, huge values, exact powers of 2
    x[0] = 0.0
    x[1, :32] = 1e-37
    x[2, :32] = 1e-6
    x[3, :32] = 448.0
    x[4, :32] = -2048.0
    x[5, :32] = 2.0 ** 10 * 448.0

    q_ref, s_ref = mxfp8.quantize_reference(x)
    q_tri, s_tri = mxfp8.quantize(x)
    assert torch.equal(s_tri, s_ref), f"UE8M0 mismatch: max diff {(s_tri.int() - s_ref.int()).abs().max()}"
    assert torch.equal(q_tri.view(torch.uint8), q_ref.view(torch.uint8)), "FP8 quantized bytes mismatch"


def test_mxfp8_scatter_and_quantize_moe():
    torch.manual_seed(1)
    tokens, hidden, top_k = 19, 2048, 4
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    q, s = mxfp8.quantize(x)
    scatter_idx = torch.arange(tokens * top_k, dtype=torch.int32, device="cuda").view(tokens, top_k)
    out_q = torch.empty((tokens * top_k, hidden), dtype=torch.float8_e4m3fn, device="cuda")
    out_s = torch.empty((tokens * top_k, hidden // 32), dtype=torch.uint8, device="cuda")
    mxfp8.scatter_mxfp8(q, s, scatter_idx, out=(out_q, out_s))
    for t in range(tokens):
        for r in range(top_k):
            dst = int(scatter_idx[t, r])
            assert torch.equal(out_q[dst].view(torch.uint8), q[t].view(torch.uint8))
            assert torch.equal(out_s[dst], s[t])


@pytest.mark.parametrize("m", [1, 7, 8, 16, 24, 32, 48, 64, 96, 128, 257])
@pytest.mark.parametrize("use_stream_k", [False, True])
def test_sm120_dense_mxfp8_gemm(m: int, use_stream_k: bool):
    torch.manual_seed(10 + m)
    n, k = 512, 1024
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.5
    packed, w_scale, gs = nvfp4.quantize(w_bf16)
    weight = experimental.prepare(packed, w_scale, gs, bridge="exact")

    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    a, a_scale = mxfp8.quantize(x)

    # Test auto-stage config (num_stages=0) explicitly on one case, and rule config on all.
    cfg = None
    if m in (16, 64, 128):
        cfg = GemmConfig(
            block_m=m, num_stages=0, use_stream_k=use_stream_k, block_k=128, block_n=128,
            ctas_per_sm=2 if m <= 32 else 1, math_warpgroups=1 if m <= 32 else 2,
        )
    elif use_stream_k:
        base = tensorbridge.select_config(m, n, k, group_scales=True)
        cfg = dataclasses.replace(base, use_stream_k=True)

    out = tensorbridge.mxfp8_nvfp4_gemm(a, a_scale, weight, config=cfg)

    w_ref = _dequant_nvfp4_exact_ref(packed, w_scale, gs)
    a_ref = _dequant_mxfp8(a, a_scale)
    ref = (a_ref @ w_ref.T).to(torch.bfloat16)

    rel_err = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    max_abs = (out.float() - ref.float()).abs().max().item()
    assert rel_err < 5e-3, f"m={m} sk={use_stream_k}: rel_err={rel_err:.5f}, max_abs={max_abs:.5f}"


@pytest.mark.parametrize("m", [1, 16, 64, 128])
def test_sm120_dense_g128_gemm(m: int):
    torch.manual_seed(20 + m)
    n, k = 512, 1024
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.5
    packed, w_scale, gs = nvfp4.quantize(w_bf16)
    weight = experimental.prepare(packed, w_scale, gs, bridge="exact")

    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    a, a_scale = fp8.quantize_group_128(x)
    out = experimental.fp8_nvfp4_group_quant_gemm(a, a_scale, weight)

    w_ref = _dequant_nvfp4_exact_ref(packed, w_scale, gs)
    a_ref = _dequant_g128(a, a_scale)
    ref = (a_ref @ w_ref.T).to(torch.bfloat16)

    rel_err = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel_err < 5e-3, f"g128 m={m}: rel_err={rel_err:.5f}"


@pytest.mark.parametrize("layout", ["contiguous", "masked"])
@pytest.mark.parametrize("mode", ["mxfp8", "g128"])
def test_sm120_grouped_moe_gemm(layout: str, mode: str):
    torch.manual_seed(30)
    num_experts, n, k = 8, 512, 1024
    packed_list, scale_list, gs_list = [], [], []
    w_refs = []
    for _ in range(num_experts):
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.5
        p, s, g = nvfp4.quantize(w)
        packed_list.append(p)
        scale_list.append(s)
        gs_list.append(g)
        w_refs.append(_dequant_nvfp4_exact_ref(p, s, g))
    packed = torch.stack(packed_list)
    w_scale = torch.stack(scale_list)
    gs = torch.cat(gs_list)
    experts = _prepare_experts_block_scales(packed, w_scale, gs)

    counts = torch.tensor([0, 3, 17, 8, 33, 1, 16, 25], dtype=torch.int32, device="cuda")
    if layout == "contiguous":
        offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device="cuda")
        offsets[1:] = counts.cumsum(0)
        total_rows = int(offsets[-1])
        x = torch.randn(total_rows, k, dtype=torch.bfloat16, device="cuda")
        routing = tensorbridge.ContiguousRouting(offsets)
    else:
        cap = 40
        total_rows = num_experts * cap
        x = torch.randn(total_rows, k, dtype=torch.bfloat16, device="cuda")
        routing = tensorbridge.MaskedRouting(counts)

    if mode == "mxfp8":
        a, a_scale = mxfp8.quantize(x)
        out = tensorbridge.mxfp8_nvfp4_grouped_gemm(a, a_scale, experts, routing, int(counts.sum()))
        a_ref = _dequant_mxfp8(a, a_scale)
    else:
        a, a_scale = fp8.quantize_group_128(x)
        a_scale = a_scale.contiguous()
        out = tensorbridge.fp8_nvfp4_grouped_gemm(
            a, a_scale, experts, routing, int(counts.sum()), group_scales=True,
        )
        a_ref = _dequant_g128(a, a_scale)

    for e in range(num_experts):
        cnt = int(counts[e])
        if cnt == 0:
            continue
        start = int(offsets[e]) if layout == "contiguous" else e * 40
        ref_e = (a_ref[start : start + cnt] @ w_refs[e].T).to(torch.bfloat16)
        out_e = out[start : start + cnt]
        rel = (out_e.float() - ref_e.float()).norm() / ref_e.float().norm().clamp_min(1e-6)
        assert rel < 5e-3, f"layout={layout} mode={mode} e={e}: rel={rel:.5f}"


@pytest.mark.parametrize("bn", [128, 256])
@pytest.mark.parametrize("layout", ["contiguous", "masked"])
def test_sm120_fused_swiglu_mxfp8_and_down_chain(bn: int, layout: str):
    """Verify fused GateUp + SwiGLU + ModelOpt MXFP8 (both BN=128 64-interleaved & BN=256 128-interleaved)
    chained directly into Down MXFP8xNVFP4 GEMM on GLM-5.3-like proportions."""
    torch.manual_seed(40 + bn)
    num_experts, hidden, inter = 4, 512, 256
    inter_block = 64 if bn == 128 else 128

    p13_l, s13_l, g13_l, w13_refs = [], [], [], []
    p2_l, s2_l, g2_l, w2_refs = [], [], [], []
    for _ in range(num_experts):
        w13 = torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.4
        p13, s13, g13 = nvfp4.quantize(w13)
        p13_l.append(p13)
        s13_l.append(s13)
        g13_l.append(g13)
        w13_refs.append(_dequant_nvfp4_exact_ref(p13, s13, g13))

        w2 = torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.4
        p2, s2, g2 = nvfp4.quantize(w2)
        p2_l.append(p2)
        s2_l.append(s2)
        g2_l.append(g2)
        w2_refs.append(_dequant_nvfp4_exact_ref(p2, s2, g2))

    p13_raw, s13_raw = nvfp4.interleave_gate_up_raw(torch.stack(p13_l), torch.stack(s13_l), block=inter_block)
    experts_13 = _prepare_experts_block_scales(p13_raw, s13_raw, torch.cat(g13_l))
    experts_2 = _prepare_experts_block_scales(torch.stack(p2_l), torch.stack(s2_l), torch.cat(g2_l))

    counts = torch.tensor([5, 0, 19, 32], dtype=torch.int32, device="cuda")
    if layout == "contiguous":
        offsets = torch.zeros(num_experts + 1, dtype=torch.int64, device="cuda")
        offsets[1:] = counts.cumsum(0)
        total_rows = int(offsets[-1])
        routing = tensorbridge.ContiguousRouting(offsets)
    else:
        cap = 40
        total_rows = num_experts * cap
        routing = tensorbridge.MaskedRouting(counts)

    x = torch.randn(total_rows, hidden, dtype=torch.bfloat16, device="cuda")
    a, a_scale = mxfp8.quantize(x)

    cfg = GemmConfig(
        block_m=16, num_stages=0, block_k=128, block_n=bn,
        ctas_per_sm=2 if bn == 128 else 1, math_warpgroups=1 if bn == 128 else 2,
    )
    inter_fp8, inter_scale = tensorbridge.mxfp8_nvfp4_grouped_gemm_swiglu(
        a, a_scale, experts_13, routing, int(counts.sum()), config=cfg,
    )
    out = tensorbridge.mxfp8_nvfp4_grouped_gemm(inter_fp8, inter_scale, experts_2, routing, int(counts.sum()))

    a_ref = _dequant_mxfp8(a, a_scale)
    inter_deq = _dequant_mxfp8(inter_fp8, inter_scale)
    for e in range(num_experts):
        cnt = int(counts[e])
        if cnt == 0:
            continue
        start = int(offsets[e]) if layout == "contiguous" else e * 40
        gu_ref = a_ref[start : start + cnt] @ w13_refs[e].T
        g_ref, u_ref = gu_ref[:, :inter], gu_ref[:, inter:]
        swiglu_ref = F.silu(g_ref) * u_ref
        # Check intermediate MXFP8 accuracy against ModelOpt reference quantization of SwiGLU
        iq_ref, is_ref = mxfp8.quantize_reference(swiglu_ref)
        inter_ref_deq = _dequant_mxfp8(iq_ref, is_ref)
        rel_inter = (inter_deq[start : start + cnt] - inter_ref_deq).norm() / inter_ref_deq.norm().clamp_min(1e-6)
        assert rel_inter < 1.5e-2, f"bn={bn} layout={layout} e={e}: rel_inter={rel_inter:.5f}"

        down_ref = (inter_ref_deq @ w2_refs[e].T).to(torch.bfloat16)
        rel_down = (out[start : start + cnt].float() - down_ref.float()).norm() / down_ref.float().norm().clamp_min(1e-6)
        assert rel_down < 2e-2, f"bn={bn} layout={layout} e={e}: rel_down={rel_down:.5f}"


def test_sm120_indexed_mxfp8_and_interleaved64_unfused_swiglu():
    """Verify IndexedRouting gather path and unfused 64-interleaved GateUp + quantize_moe(interleaved_block=64)."""
    torch.manual_seed(55)
    num_experts, hidden, inter, tokens, top_k = 4, 512, 256, 17, 2
    p13_l, s13_l, g13_l, w13_refs = [], [], [], []
    for _ in range(num_experts):
        w13 = torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.4
        p, s, g = nvfp4.quantize(w13)
        p13_l.append(p); s13_l.append(s); g13_l.append(g)
        w13_refs.append(_dequant_nvfp4_exact_ref(p, s, g))

    p13_64, s13_64 = nvfp4.interleave_gate_up_raw(torch.stack(p13_l), torch.stack(s13_l), block=64)
    experts_13 = _prepare_experts_block_scales(p13_64, s13_64, torch.cat(g13_l))

    # Build IndexedRouting padded to block_m=16
    block_m = 16
    topk_ids = torch.randint(0, num_experts, (tokens, top_k), dtype=torch.int32, device="cuda")
    sorted_list, exp_list = [], []
    for e in range(num_experts):
        routes = (topk_ids.flatten() == e).nonzero(as_tuple=False).flatten().to(torch.int32)
        if routes.numel() == 0:
            continue
        pad = (-routes.numel()) % block_m
        if pad:
            routes = torch.cat([routes, torch.full((pad,), tokens * top_k, dtype=torch.int32, device="cuda")])
        sorted_list.append(routes)
        exp_list.extend([e] * (routes.numel() // block_m))
    sorted_ids = torch.cat(sorted_list)
    expert_ids = torch.tensor(exp_list, dtype=torch.int32, device="cuda")
    num_padded = torch.tensor([sorted_ids.numel()], dtype=torch.int32, device="cuda")
    routing = tensorbridge.IndexedRouting(sorted_ids, expert_ids, num_padded, block_m, top_k)

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    a, a_scale = mxfp8.quantize(x)
    cfg = GemmConfig(block_m=block_m, num_stages=0, block_k=128, block_n=128, ctas_per_sm=2, math_warpgroups=1)
    gu_out = tensorbridge.mxfp8_nvfp4_grouped_gemm(a, a_scale, experts_13, routing, tokens * top_k, config=cfg)

    inter_q = torch.empty((tokens * top_k, inter), dtype=torch.float8_e4m3fn, device="cuda")
    inter_s = torch.empty((tokens * top_k, inter // 32), dtype=torch.uint8, device="cuda")
    mxfp8.quantize_moe(gu_out, activation=True, out=(inter_q, inter_s), interleaved_block=64)

    a_ref = _dequant_mxfp8(a, a_scale)
    for r in range(tokens * top_k):
        t = r // top_k
        e = int(topk_ids[t, r % top_k])
        gu_ref = a_ref[t : t + 1] @ w13_refs[e].T
        # De-interleave 64-channel (gate_64, up_64) output to check GEMM accuracy directly
        gu_r = gu_out[r : r + 1].view(1, inter // 64, 2, 64)
        g_out = gu_r[:, :, 0, :].reshape(1, inter)
        u_out = gu_r[:, :, 1, :].reshape(1, inter)
        g_ref, u_ref = gu_ref[:, :inter], gu_ref[:, inter:]
        rel_g = (g_out.float() - g_ref).norm() / g_ref.norm().clamp_min(1e-6)
        rel_u = (u_out.float() - u_ref).norm() / u_ref.norm().clamp_min(1e-6)
        assert rel_g < 5e-3 and rel_u < 5e-3, f"indexed GEMM route={r} e={e}: rel_g={rel_g:.5f} rel_u={rel_u:.5f}"

        # Check quantize_moe(interleaved_block=64) matches exact ModelOpt reference on the BF16 SwiGLU values
        sw_bf16 = (F.silu(g_out.float()).to(torch.bfloat16).float() * u_out.float()).to(torch.bfloat16)
        iq_ref, is_ref = mxfp8.quantize_reference(sw_bf16)
        assert torch.equal(inter_s[r : r + 1], is_ref), f"interleaved64 UE8M0 mismatch on route={r}"
        assert torch.equal(inter_q[r : r + 1].view(torch.uint8), iq_ref.view(torch.uint8)), f"interleaved64 FP8 mismatch on route={r}"

