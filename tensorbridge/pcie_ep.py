"""Single-node PCIe Expert Parallelism (`PCIeSymmetricEP`) for SM120 (e.g. 8x NVIDIA RTX 6000D on P6KD).

Designed specifically for pure-PCIe Gen5 topologies without NVLink or P2P atomics:
  - Uses NCCL collectives (`NCCL_P2P_LEVEL=SYS`, `ag_rs_mxfp8`, `ag_rs_g128`, or `a2a_mxfp8`).
  - Quantizes activations BEFORE AllGather / All-to-All (`MXFP8` cuts dispatch payload by ~1.9x vs BF16).
  - Executes SM120 W4A8 Contiguous MoE with adaptive fused `GateUp + SwiGLU + MXFP8` (`BN=128`, `Avg/E <= 64`)
    or unfused `BM=128 WG=2 GateUp` + interleaved `quantize_moe` (`Avg/E > 64`) on ONE 64-interleaved weight copy.
  - Zero device->host sync on the AG/RS path (100% CUDA Graph safe).
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import torch
import torch.distributed as dist

from tensorbridge.gemm import (
    ContiguousRouting,
    fp8_nvfp4_grouped_gemm,
    mxfp8_nvfp4_grouped_gemm,
    mxfp8_nvfp4_grouped_gemm_swiglu,
)
from tensorbridge.jit.codegen import GemmConfig
from tensorbridge.quant import fp8, moe_routing, mxfp8
from tensorbridge.quant.nvfp4 import NVFP4Experts

EPTransport = Literal["ag_rs_mxfp8", "ag_rs_g128", "a2a_mxfp8"]


class PCIeEPExecutor:
    """Single-node (or multi-node) NCCL PCIe EP executor for SM120 TensorBridge W4A8 MoE."""

    def __init__(
        self,
        ep_group: dist.ProcessGroup,
        local_e: int,
        hidden: int,
        intermediate: int,
        top_k: int,
        *,
        transport: EPTransport = "ag_rs_mxfp8",
        max_tokens_per_rank: int = 256,
        device: int | torch.device | None = None,
    ) -> None:
        if hidden % 128 != 0 or intermediate % 128 != 0:
            raise ValueError(f"hidden ({hidden}) and intermediate ({intermediate}) must be multiples of 128")
        self.ep_group = ep_group
        self.ep_rank = dist.get_rank(ep_group)
        self.ep_size = dist.get_world_size(ep_group)
        self.local_e = int(local_e)
        self.local_offset = self.ep_rank * self.local_e
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.top_k = int(top_k)
        self.transport: EPTransport = transport
        self.max_tokens_per_rank = int(max_tokens_per_rank)

        if device is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        elif isinstance(device, int):
            self.device = torch.device("cuda", device)
        else:
            self.device = device

        # Pre-allocate persistent static scratch for CUDA Graph safety up to `max_tokens_per_rank`.
        max_global = self.ep_size * self.max_tokens_per_rank
        max_routed = max_global * self.top_k
        self._counts = torch.zeros((self.local_e,), dtype=torch.int32, device=self.device)
        self._offsets = torch.zeros((self.local_e + 1,), dtype=torch.int64, device=self.device)
        self._cursors = torch.zeros((self.local_e,), dtype=torch.int32, device=self.device)
        self._scatter_idx = torch.empty((max_global, self.top_k), dtype=torch.int32, device=self.device)

        is_mxfp8 = transport in ("ag_rs_mxfp8", "a2a_mxfp8")
        sf_cols_h = self.hidden // (32 if is_mxfp8 else 128)
        sf_cols_i = self.intermediate // (32 if is_mxfp8 else 128)
        sf_dtype = torch.uint8 if is_mxfp8 else torch.float32

        self._ag_fp8 = torch.empty((max_global, self.hidden), dtype=torch.float8_e4m3fn, device=self.device)
        self._ag_sf = torch.empty((max_global, sf_cols_h), dtype=sf_dtype, device=self.device)
        self._ag_ids = torch.empty((max_global, self.top_k), dtype=torch.int32, device=self.device)
        self._ag_wts = torch.empty((max_global, self.top_k), dtype=torch.float32, device=self.device)

        self._perm_fp8 = torch.empty((max_routed, self.hidden), dtype=torch.float8_e4m3fn, device=self.device)
        self._perm_sf = torch.empty((max_routed, sf_cols_h), dtype=sf_dtype, device=self.device)
        self._inter_fp8 = torch.empty((max_routed, self.intermediate), dtype=torch.float8_e4m3fn, device=self.device)
        self._inter_sf = torch.empty((max_routed, sf_cols_i), dtype=sf_dtype, device=self.device)
        self._down_out = torch.empty((max_routed, self.hidden), dtype=torch.bfloat16, device=self.device)
        self._local_combined = torch.empty((max_global, self.hidden), dtype=torch.bfloat16, device=self.device)

    def _run_local_moe_mxfp8(
        self,
        perm_fp8: torch.Tensor,
        perm_sf: torch.Tensor,
        w13: NVFP4Experts,
        w2: NVFP4Experts,
        routing: ContiguousRouting,
        expected_routed: int,
        inter_fp8: torch.Tensor,
        inter_sf: torch.Tensor,
        down_out: torch.Tensor,
    ) -> torch.Tensor:
        avg_m = expected_routed / max(1, self.local_e)
        if avg_m <= 64.0:
            bm = 8 if avg_m <= 8 else (16 if avg_m <= 16 else (32 if avg_m <= 32 else 64))
            cfg_gu = GemmConfig(
                block_m=bm, num_stages=0, block_k=128, block_n=128,
                ctas_per_sm=2 if bm <= 32 else 1, math_warpgroups=1,
            )
            mxfp8_nvfp4_grouped_gemm_swiglu(
                perm_fp8, perm_sf, w13, routing, expected_routed,
                out_fp8=inter_fp8, out_scale=inter_sf, config=cfg_gu, enable_pdl=True,
            )
        else:
            gu_bf16 = torch.empty((perm_fp8.size(0), 2 * self.intermediate), dtype=torch.bfloat16, device=self.device)
            cfg_gu = GemmConfig(
                block_m=128, num_stages=0, block_k=128, block_n=128, ctas_per_sm=1, math_warpgroups=2,
            )
            mxfp8_nvfp4_grouped_gemm(
                perm_fp8, perm_sf, w13, routing, expected_routed, out=gu_bf16, config=cfg_gu, enable_pdl=True,
            )
            mxfp8.quantize_moe(
                gu_bf16, activation=True, out=(inter_fp8, inter_sf),
                num_valid_rows=routing.expert_offsets[self.local_e : self.local_e + 1],
                interleaved_block=64,
            )
        mxfp8_nvfp4_grouped_gemm(
            inter_fp8, inter_sf, w2, routing, expected_routed, out=down_out, enable_pdl=True,
        )
        return down_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: NVFP4Experts,
        w2: NVFP4Experts,
        *,
        out: torch.Tensor | None = None,
        routed_scaling_factor: float | None = None,
    ) -> torch.Tensor:
        """Execute one full EP MoE layer across `ep_group` (uniform local token count `T_local`).

        - `w13`: 64-interleaved `(gate_64, up_64)` for MXFP8 transports, or 128-interleaved for `ag_rs_g128`.
        - `w2`: standard group-block NVFP4 experts.
        """
        t_local = hidden_states.size(0)
        t_global = t_local * self.ep_size
        r_cap = t_global * self.top_k
        if out is None:
            out = torch.empty((t_local, self.hidden), dtype=torch.bfloat16, device=self.device)
        if t_local == 0:
            return out

        ids_i32 = topk_ids.to(torch.int32).contiguous()
        wts_f32 = topk_weights.to(torch.float32).contiguous()

        if self.transport == "ag_rs_mxfp8":
            x_q, x_sf = mxfp8.quantize(hidden_states)
            use_static = t_local <= self.max_tokens_per_rank
            ag_fp8 = self._ag_fp8[:t_global] if use_static else torch.empty((t_global, self.hidden), dtype=torch.float8_e4m3fn, device=self.device)
            ag_sf = self._ag_sf[:t_global] if use_static else torch.empty((t_global, self.hidden // 32), dtype=torch.uint8, device=self.device)
            ag_ids = self._ag_ids[:t_global] if use_static else torch.empty((t_global, self.top_k), dtype=torch.int32, device=self.device)
            ag_wts = self._ag_wts[:t_global] if use_static else torch.empty((t_global, self.top_k), dtype=torch.float32, device=self.device)

            if self.ep_size > 1:
                dist.all_gather_into_tensor(ag_fp8.view(torch.uint8), x_q.view(torch.uint8), group=self.ep_group)
                dist.all_gather_into_tensor(ag_sf, x_sf, group=self.ep_group)
                dist.all_gather_into_tensor(ag_ids, ids_i32, group=self.ep_group)
                dist.all_gather_into_tensor(ag_wts, wts_f32, group=self.ep_group)
            else:
                ag_fp8, ag_sf, ag_ids, ag_wts = x_q, x_sf, ids_i32, wts_f32

            scatter_buf = self._scatter_idx[:t_global] if use_static else None
            offsets, scatter_idx, valid_rows = moe_routing.build_contiguous_routing(
                ag_ids, self.local_e, self.local_offset,
                counts=self._counts, offsets=self._offsets, cursors=self._cursors, scatter_idx=scatter_buf,
            )
            perm_fp8 = self._perm_fp8[:r_cap] if use_static else torch.empty((r_cap, self.hidden), dtype=torch.float8_e4m3fn, device=self.device)
            perm_sf = self._perm_sf[:r_cap] if use_static else torch.empty((r_cap, self.hidden // 32), dtype=torch.uint8, device=self.device)
            inter_fp8 = self._inter_fp8[:r_cap] if use_static else torch.empty((r_cap, self.intermediate), dtype=torch.float8_e4m3fn, device=self.device)
            inter_sf = self._inter_sf[:r_cap] if use_static else torch.empty((r_cap, self.intermediate // 32), dtype=torch.uint8, device=self.device)
            down_out = self._down_out[:r_cap] if use_static else torch.empty((r_cap, self.hidden), dtype=torch.bfloat16, device=self.device)
            combined = self._local_combined[:t_global] if use_static else torch.empty((t_global, self.hidden), dtype=torch.bfloat16, device=self.device)

            mxfp8.scatter_mxfp8(ag_fp8, ag_sf, scatter_idx, out=(perm_fp8, perm_sf), num_valid_rows=valid_rows)
            expected_local = max(1, (t_global * self.top_k + self.ep_size - 1) // self.ep_size)
            self._run_local_moe_mxfp8(
                perm_fp8, perm_sf, w13, w2, ContiguousRouting(offsets), expected_local,
                inter_fp8, inter_sf, down_out,
            )
            moe_routing.unpermute_weighted_reduce(
                down_out, ag_wts, scatter_idx, out=combined, routed_scaling_factor=routed_scaling_factor,
            )
            if self.ep_size > 1:
                dist.reduce_scatter_tensor(out, combined, group=self.ep_group)
            else:
                out.copy_(combined)
            return out

        if self.transport == "ag_rs_g128":
            x_q, x_sf = fp8.quantize_group_128(hidden_states)
            x_sf = x_sf.contiguous()
            ag_fp8 = torch.empty((t_global, self.hidden), dtype=torch.float8_e4m3fn, device=self.device)
            ag_sf = torch.empty((t_global, self.hidden // 128), dtype=torch.float32, device=self.device)
            ag_ids = torch.empty((t_global, self.top_k), dtype=torch.int32, device=self.device)
            ag_wts = torch.empty((t_global, self.top_k), dtype=torch.float32, device=self.device)
            if self.ep_size > 1:
                dist.all_gather_into_tensor(ag_fp8.view(torch.uint8), x_q.view(torch.uint8), group=self.ep_group)
                dist.all_gather_into_tensor(ag_sf, x_sf, group=self.ep_group)
                dist.all_gather_into_tensor(ag_ids, ids_i32, group=self.ep_group)
                dist.all_gather_into_tensor(ag_wts, wts_f32, group=self.ep_group)
            else:
                ag_fp8, ag_sf, ag_ids, ag_wts = x_q, x_sf, ids_i32, wts_f32

            offsets, scatter_idx, valid_rows = moe_routing.build_contiguous_routing(
                ag_ids, self.local_e, self.local_offset,
            )
            perm_fp8 = torch.empty((r_cap, self.hidden), dtype=torch.float8_e4m3fn, device=self.device)
            perm_sf = torch.empty((r_cap, self.hidden // 128), dtype=torch.float32, device=self.device)
            fp8.scatter_fp8(ag_fp8, ag_sf, scatter_idx, out=(perm_fp8, perm_sf), num_valid_rows=valid_rows)
            expected_local = max(1, (t_global * self.top_k + self.ep_size - 1) // self.ep_size)
            gu_bf16 = fp8_nvfp4_grouped_gemm(
                perm_fp8, perm_sf, w13, ContiguousRouting(offsets), expected_local, group_scales=True,
            )
            inter_fp8 = torch.empty((r_cap, self.intermediate), dtype=torch.float8_e4m3fn, device=self.device)
            inter_sf = torch.empty((r_cap, self.intermediate // 128), dtype=torch.float32, device=self.device)
            fp8.quantize_moe(
                gu_bf16, "group_128", activation=True, num_valid_rows=valid_rows,
                out=(inter_fp8, inter_sf), interleaved_gate_up=True,
            )
            down_out = fp8_nvfp4_grouped_gemm(
                inter_fp8, inter_sf, w2, ContiguousRouting(offsets), expected_local, group_scales=True,
            )
            combined = moe_routing.unpermute_weighted_reduce(
                down_out, ag_wts, scatter_idx, routed_scaling_factor=routed_scaling_factor,
            )
            if self.ep_size > 1:
                dist.reduce_scatter_tensor(out, combined, group=self.ep_group)
            else:
                out.copy_(combined)
            return out

        if self.transport == "a2a_mxfp8":
            # Variable-length NCCL All-to-All with MXFP8 payload (1 host sync for split counts; best for Prefill).
            x_q, x_sf = mxfp8.quantize(hidden_states)
            # Pack [H + H/32] uint8 bytes per route so one all_to_all_single carries both FP8 data & UE8M0 scales.
            row_bytes = self.hidden + self.hidden // 32
            packed_x = torch.cat([x_q.view(torch.uint8), x_sf], dim=-1).contiguous()
            flat_ids = ids_i32.reshape(-1)
            dst_ranks = torch.div(flat_ids, self.local_e, rounding_mode="floor")
            order = torch.argsort(dst_ranks, stable=True)
            sorted_tokens = torch.div(order, self.top_k, rounding_mode="floor")
            sorted_eids = flat_ids[order]
            send_payload = packed_x[sorted_tokens]

            send_counts = torch.bincount(dst_ranks, minlength=self.ep_size).to(torch.int64)
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts, group=self.ep_group)
            send_splits = send_counts.tolist()
            recv_splits = recv_counts.tolist()
            total_recv = sum(recv_splits)

            recv_payload = torch.empty((total_recv, row_bytes), dtype=torch.uint8, device=self.device)
            recv_eids = torch.empty((total_recv,), dtype=torch.int32, device=self.device)
            dist.all_to_all_single(recv_payload, send_payload, recv_splits, send_splits, group=self.ep_group)
            dist.all_to_all_single(recv_eids, sorted_eids, recv_splits, send_splits, group=self.ep_group)

            if total_recv > 0:
                local_eids = recv_eids - self.local_offset
                e_order = torch.argsort(local_eids, stable=True)
                sorted_recv = recv_payload[e_order]
                perm_fp8 = sorted_recv[:, : self.hidden].contiguous().view(torch.float8_e4m3fn)
                perm_sf = sorted_recv[:, self.hidden :].contiguous()
                e_counts = torch.bincount(local_eids, minlength=self.local_e).to(torch.int64)
                offsets = torch.zeros((self.local_e + 1,), dtype=torch.int64, device=self.device)
                offsets[1:] = e_counts.cumsum(0)

                inter_fp8 = torch.empty((total_recv, self.intermediate), dtype=torch.float8_e4m3fn, device=self.device)
                inter_sf = torch.empty((total_recv, self.intermediate // 32), dtype=torch.uint8, device=self.device)
                down_sorted = torch.empty((total_recv, self.hidden), dtype=torch.bfloat16, device=self.device)
                self._run_local_moe_mxfp8(
                    perm_fp8, perm_sf, w13, w2, ContiguousRouting(offsets), total_recv,
                    inter_fp8, inter_sf, down_sorted,
                )
                send_back = torch.empty_like(down_sorted)
                send_back[e_order] = down_sorted
            else:
                send_back = torch.empty((0, self.hidden), dtype=torch.bfloat16, device=self.device)

            recv_back = torch.empty((t_local * self.top_k, self.hidden), dtype=torch.bfloat16, device=self.device)
            dist.all_to_all_single(recv_back, send_back, send_splits, recv_splits, group=self.ep_group)
            unperm = torch.empty_like(recv_back)
            unperm[order] = recv_back
            combined = (unperm.view(t_local, self.top_k, self.hidden).float() * wts_f32.unsqueeze(-1)).sum(dim=1)
            if routed_scaling_factor is not None and routed_scaling_factor != 1.0:
                combined *= routed_scaling_factor
            out.copy_(combined.to(torch.bfloat16))
            return out

        raise ValueError(f"Unknown transport: {self.transport}")
