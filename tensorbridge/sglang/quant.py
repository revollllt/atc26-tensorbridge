"""SGLang MoE weight preparation for TensorBridge SM120 (`modelopt_mixed`, `modelopt_fp4`, Block-128 FP8)."""

from __future__ import annotations

import dataclasses
import os
from typing import Literal

import torch

from tensorbridge.quant import nvfp4
from tensorbridge.quant.nvfp4 import NVFP4Experts

SglangInputQuant = Literal["mxfp8", "g128"]


def get_sglang_input_quant() -> SglangInputQuant:
    val = os.environ.get("TENSORBRIDGE_SGLANG_QUANT", "mxfp8").strip().lower()
    if val in ("g128", "group_128", "group128"):
        return "g128"
    return "mxfp8"


@dataclasses.dataclass
class TensorBridgeMoeQuantInfo:
    """Quantization payload passed from `ModelOptNvFp4FusedMoEMethod` / `Fp8MoEMethod` to `TensorBridgeDispatchRunnerCore`."""

    w13: NVFP4Experts
    w2: NVFP4Experts
    num_local_experts: int
    local_expert_offset: int
    global_num_experts: int
    hidden_size: int
    intermediate_size: int
    input_quant: SglangInputQuant = "mxfp8"
    interleaved_block: int = 64  # 64 for MXFP8 BN=128 fused SwiGLU; 128 for g128 BN=256 fused SwiGLU
    apply_routed_scaling_factor: bool = True
    expert_map: torch.Tensor | None = None  # optional [global_E] -> local_e or -1


def _to_block_scale_experts(
    packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor, *, clamp_scale: bool = True,
) -> NVFP4Experts:
    ex = nvfp4.prepare_experts(packed, scale, global_scale, clamp_scale=clamp_scale, bridge="exact")
    e, groups, n = ex.scale.shape
    return dataclasses.replace(
        ex,
        scale=ex.scale.view(e, groups // 8, 8, n).permute(0, 1, 3, 2).contiguous(),
    )


def _harmonize_w13_global_scales(
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    is_gated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Harmonize separate gate/up global scales `[E, 2]` into one `[E]` global scale without overflowing E4M3."""
    num_experts = w13_scale.size(0)
    if not is_gated or w13_scale_2.dim() == 1 or w13_scale_2.size(1) == 1:
        return w13_scale, w13_scale_2.reshape(num_experts).float()

    gs_gate = w13_scale_2[:, 0].float()
    gs_up = w13_scale_2[:, 1].float()
    if torch.equal(gs_gate, gs_up):
        return w13_scale, gs_gate

    shared_gs = torch.maximum(gs_gate, gs_up).clamp_min(1e-30)
    inter = w13_scale.size(1) // 2
    ratio_gate = (gs_gate / shared_gs).view(num_experts, 1, 1)
    ratio_up = (gs_up / shared_gs).view(num_experts, 1, 1)
    scale_f = w13_scale.float()
    scale_out = torch.empty_like(w13_scale)
    scale_out[:, :inter, :] = (scale_f[:, :inter, :] * ratio_gate).to(torch.float8_e4m3fn)
    scale_out[:, inter:, :] = (scale_f[:, inter:, :] * ratio_up).to(torch.float8_e4m3fn)
    return scale_out, shared_gs


def _extract_ep_metadata(layer: torch.nn.Module) -> tuple[int, int, int, torch.Tensor | None]:
    num_local = int(getattr(layer, "num_local_experts", layer.w2_weight.size(0)))
    global_e = int(getattr(layer, "num_experts", num_local))
    ep_rank = int(getattr(layer, "moe_ep_rank", 0))
    local_offset = ep_rank * num_local
    expert_map = None
    if hasattr(layer, "dispatcher") and hasattr(layer.dispatcher, "local_expert_mapping"):
        expert_map = layer.dispatcher.local_expert_mapping
    return num_local, local_offset, global_e, expert_map


def prepare_sglang_nvfp4_moe_layer(
    layer: torch.nn.Module,
    *,
    input_quant: SglangInputQuant | None = None,
    free_original: bool = True,
) -> TensorBridgeMoeQuantInfo:
    """Convert SGLang `ModelOptNvFp4FusedMoEMethod` weights (covering both `modelopt_mixed`
    such as `/data/models/GLM-5.3-NVFP4-MXFP8-attn-se` and `modelopt_fp4`) into TensorBridge layout."""
    qmode = input_quant or get_sglang_input_quant()
    inter_block = 64 if qmode == "mxfp8" else 128
    is_gated = bool(getattr(getattr(layer, "moe_runner_config", None), "is_gated", True))
    apply_rsf = not bool(getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False))
    num_local, local_offset, global_e, expert_map = _extract_ep_metadata(layer)
    device = layer.w13_weight.device
    empty = torch.empty(0, dtype=torch.uint8, device=device)

    w13_packed = layer.w13_weight.data.view(torch.uint8).contiguous()
    w13_scale = layer.w13_weight_scale.data.view(torch.float8_e4m3fn).contiguous()
    w13_scale, w13_gs = _harmonize_w13_global_scales(w13_scale, layer.w13_weight_scale_2.data, is_gated)
    if is_gated:
        w13_packed, w13_scale = nvfp4.interleave_gate_up_raw(w13_packed, w13_scale, block=inter_block)
    if free_original:
        # Release raw w13 storage before allocating packed w2 to minimize peak HBM & fragmentation.
        for attr in ("w13_weight", "w13_weight_scale"):
            p = getattr(layer, attr, None)
            if p is not None:
                p.data = empty
    w13_ex = _to_block_scale_experts(w13_packed, w13_scale, w13_gs, clamp_scale=True)
    del w13_packed, w13_scale, w13_gs

    w2_packed = layer.w2_weight.data.view(torch.uint8).contiguous()
    w2_scale = layer.w2_weight_scale.data.view(torch.float8_e4m3fn).contiguous()
    w2_gs = layer.w2_weight_scale_2.data.reshape(w2_packed.size(0)).float().contiguous()
    w2_ex = _to_block_scale_experts(w2_packed, w2_scale, w2_gs, clamp_scale=True)
    del w2_packed, w2_scale, w2_gs
    if free_original:
        for attr in ("w2_weight", "w2_weight_scale"):
            p = getattr(layer, attr, None)
            if p is not None:
                p.data = empty

    hidden = w2_ex.shape[1]
    inter = w2_ex.shape[2]

    info = TensorBridgeMoeQuantInfo(
        w13=w13_ex,
        w2=w2_ex,
        num_local_experts=num_local,
        local_expert_offset=local_offset,
        global_num_experts=global_e,
        hidden_size=hidden,
        intermediate_size=inter,
        input_quant=qmode,
        interleaved_block=inter_block,
        apply_routed_scaling_factor=apply_rsf,
        expert_map=expert_map,
    )
    layer._tb_quant_info = info
    if free_original:
        torch.cuda.empty_cache()
    return info


def prepare_sglang_fp8_block_moe_layer(
    layer: torch.nn.Module,
    *,
    input_quant: SglangInputQuant | None = None,
    nvfp4_mode: str = "mse_7ulp",
    free_original: bool = True,
) -> TensorBridgeMoeQuantInfo:
    """On-the-fly GPU conversion of GLM-5.3 Block-128 FP8 routed experts (`Fp8MoEMethod`)
    to TensorBridge NVFP4 (`mse_7ulp`) layout."""
    qmode = input_quant or get_sglang_input_quant()
    inter_block = 64 if qmode == "mxfp8" else 128
    is_gated = bool(getattr(getattr(layer, "moe_runner_config", None), "is_gated", True))

    w13_fp8 = layer.w13_weight.data
    w13_s = layer.w13_weight_scale_inv.data
    w2_fp8 = layer.w2_weight.data
    w2_s = layer.w2_weight_scale_inv.data

    num_local = w13_fp8.size(0)
    p13_l, s13_l, g13_l = [], [], []
    p2_l, s2_l, g2_l = [], [], []
    for e in range(num_local):
        p, s, g = nvfp4.quantize_fp8_block_to_nvfp4_modelopt(w13_fp8[e], w13_s[e], mode=nvfp4_mode)
        p13_l.append(p); s13_l.append(s); g13_l.append(g)
        p, s, g = nvfp4.quantize_fp8_block_to_nvfp4_modelopt(w2_fp8[e], w2_s[e], mode=nvfp4_mode)
        p2_l.append(p); s2_l.append(s); g2_l.append(g)

    w13_packed = torch.stack(p13_l)
    w13_scale = torch.stack(s13_l)
    w13_gs = torch.cat(g13_l)
    if is_gated:
        w13_packed, w13_scale = nvfp4.interleave_gate_up_raw(w13_packed, w13_scale, block=inter_block)
    w13_ex = _to_block_scale_experts(w13_packed, w13_scale, w13_gs, clamp_scale=True)
    w2_ex = _to_block_scale_experts(torch.stack(p2_l), torch.stack(s2_l), torch.cat(g2_l), clamp_scale=True)

    num_local, local_offset, global_e, expert_map = _extract_ep_metadata(layer)
    apply_rsf = not bool(getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False))
    info = TensorBridgeMoeQuantInfo(
        w13=w13_ex,
        w2=w2_ex,
        num_local_experts=num_local,
        local_expert_offset=local_offset,
        global_num_experts=global_e,
        hidden_size=w2_ex.shape[1],
        intermediate_size=w2_ex.shape[2],
        input_quant=qmode,
        interleaved_block=inter_block,
        apply_routed_scaling_factor=apply_rsf,
        expert_map=expert_map,
    )
    layer._tb_quant_info = info

    if free_original:
        empty = torch.empty(0, dtype=torch.uint8, device=w13_ex.weight.device)
        for attr in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
            p = getattr(layer, attr, None)
            if p is not None:
                p.data = empty
    return info
