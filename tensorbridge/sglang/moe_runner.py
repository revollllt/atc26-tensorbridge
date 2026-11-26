"""SGLang `DispatchMoeRunnerCore` implementation backed by TensorBridge SM120 W4A8 kernels."""

from __future__ import annotations

from typing import Any

import torch

from tensorbridge.gemm import (
    ContiguousRouting,
    fp8_nvfp4_grouped_gemm,
    mxfp8_nvfp4_grouped_gemm,
    mxfp8_nvfp4_grouped_gemm_swiglu,
)
from tensorbridge.jit.codegen import GemmConfig
from tensorbridge.quant import fp8, moe_routing, mxfp8
from tensorbridge.sglang.quant import TensorBridgeMoeQuantInfo


def _make_runner_core_class():
    from sglang.srt.layers.moe.moe_runner.base import DispatchMoeRunnerCore, MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.utils import resolve_moe_runner_backend

    class TensorBridgeDispatchRunnerCore(DispatchMoeRunnerCore):
        """Zero-host-sync, CUDA-Graph-safe SM120 W4A8 MoE runner for SGLang `StandardDispatcher`."""

        def __init__(self, config: MoeRunnerConfig):
            super().__init__(config)
            self._backend = resolve_moe_runner_backend("tensorbridge")

        @property
        def runner_backend(self):
            return self._backend

        def run_from_dispatch(
            self,
            dispatch_output: Any,
            quant_info: TensorBridgeMoeQuantInfo,
            runner_config: MoeRunnerConfig,
            hooks: Any = None,
        ) -> StandardCombineInput:
            hidden_states: torch.Tensor = dispatch_output.hidden_states
            hidden_states_scale: torch.Tensor | None = getattr(
                dispatch_output, "hidden_states_scale", None
            )
            topk_output = dispatch_output.topk_output
            topk_ids: torch.Tensor = topk_output.topk_ids
            topk_weights: torch.Tensor = topk_output.topk_weights

            tokens, hidden = hidden_states.shape
            if tokens == 0:
                return StandardCombineInput(
                    hidden_states=torch.empty((0, hidden), dtype=torch.bfloat16, device=hidden_states.device)
                )

            top_k = topk_ids.size(1)
            local_e = quant_info.num_local_experts
            inter = quant_info.intermediate_size
            device = hidden_states.device

            # SGLang's StandardDispatcher always applies `local_expert_mapping` when
            # `skip_local_expert_mapping` is False (true for TensorBridge), so local expert IDs
            # are already in [0, local_e) and non-local routes are -1 (including under EPLB).
            offsets, scatter_idx, valid_rows = moe_routing.build_contiguous_routing(
                topk_ids, local_e, local_offset=0,
            )
            r_cap = tokens * top_k
            # Expected routed rows per rank for config selection (exact device count stays on GPU -> Graph safe).
            ep_div = max(1, quant_info.global_num_experts // max(1, local_e))
            expected_local = max(1, (r_cap + ep_div - 1) // ep_div)
            avg_m = expected_local / max(1, local_e)
            routing = ContiguousRouting(offsets)

            if quant_info.input_quant == "mxfp8":
                if hidden_states.dtype == torch.float8_e4m3fn and hidden_states_scale is not None:
                    # Pre-quantized by StandardDispatcher MXFP8 AllGather (SP-MoE / DP-AG).
                    x_q, x_sf = hidden_states, hidden_states_scale
                else:
                    x_q, x_sf = mxfp8.quantize(hidden_states)
                perm_fp8 = torch.empty((r_cap, hidden), dtype=torch.float8_e4m3fn, device=device)
                perm_sf = torch.empty((r_cap, hidden // 32), dtype=torch.uint8, device=device)
                mxfp8.scatter_mxfp8(x_q, x_sf, scatter_idx, out=(perm_fp8, perm_sf), num_valid_rows=valid_rows)

                inter_fp8 = torch.empty((r_cap, inter), dtype=torch.float8_e4m3fn, device=device)
                inter_sf = torch.empty((r_cap, inter // 32), dtype=torch.uint8, device=device)

                if avg_m <= 64.0 and quant_info.interleaved_block == 64:
                    bm = 8 if avg_m <= 8 else (16 if avg_m <= 16 else (32 if avg_m <= 32 else 64))
                    cfg_gu = GemmConfig(
                        block_m=bm, num_stages=0, block_k=128, block_n=128,
                        ctas_per_sm=2 if bm <= 32 else 1, math_warpgroups=1,
                    )
                    mxfp8_nvfp4_grouped_gemm_swiglu(
                        perm_fp8, perm_sf, quant_info.w13, routing, expected_local,
                        out_fp8=inter_fp8, out_scale=inter_sf, config=cfg_gu, enable_pdl=True,
                    )
                else:
                    gu_bf16 = torch.empty((r_cap, 2 * inter), dtype=torch.bfloat16, device=device)
                    cfg_gu = GemmConfig(
                        block_m=128, num_stages=0, block_k=128, block_n=128, ctas_per_sm=1, math_warpgroups=2,
                    )
                    mxfp8_nvfp4_grouped_gemm(
                        perm_fp8, perm_sf, quant_info.w13, routing, expected_local,
                        out=gu_bf16, config=cfg_gu, enable_pdl=True,
                    )
                    mxfp8.quantize_moe(
                        gu_bf16, activation=True, num_valid_rows=valid_rows,
                        out=(inter_fp8, inter_sf), interleaved_block=quant_info.interleaved_block,
                    )
                    del gu_bf16
                del perm_fp8, perm_sf

                down_out = torch.empty((r_cap, hidden), dtype=torch.bfloat16, device=device)
                mxfp8_nvfp4_grouped_gemm(
                    inter_fp8, inter_sf, quant_info.w2, routing, expected_local, out=down_out, enable_pdl=True,
                )
            else:
                x_q, x_sf = fp8.quantize_group_128(hidden_states)
                x_sf = x_sf.contiguous()
                perm_fp8 = torch.empty((r_cap, hidden), dtype=torch.float8_e4m3fn, device=device)
                perm_sf = torch.empty((r_cap, hidden // 128), dtype=torch.float32, device=device)
                fp8.scatter_fp8(x_q, x_sf, scatter_idx, out=(perm_fp8, perm_sf), num_valid_rows=valid_rows)

                gu_bf16 = fp8_nvfp4_grouped_gemm(
                    perm_fp8, perm_sf, quant_info.w13, routing, expected_local,
                    group_scales=True, enable_pdl=True,
                )
                inter_fp8 = torch.empty((r_cap, inter), dtype=torch.float8_e4m3fn, device=device)
                inter_sf = torch.empty((r_cap, inter // 128), dtype=torch.float32, device=device)
                fp8.quantize_moe(
                    gu_bf16, "group_128", activation=True, num_valid_rows=valid_rows,
                    out=(inter_fp8, inter_sf), interleaved_gate_up=(quant_info.interleaved_block == 128),
                )
                del gu_bf16, perm_fp8, perm_sf
                down_out = fp8_nvfp4_grouped_gemm(
                    inter_fp8, inter_sf, quant_info.w2, routing, expected_local,
                    group_scales=True, enable_pdl=True,
                )

            rsf = runner_config.routed_scaling_factor if quant_info.apply_routed_scaling_factor else None
            out = moe_routing.unpermute_weighted_reduce(
                down_out, topk_weights, scatter_idx,
                routed_scaling_factor=1.0 if rsf is None else float(rsf),
            )
            return StandardCombineInput(hidden_states=out)

    return TensorBridgeDispatchRunnerCore
