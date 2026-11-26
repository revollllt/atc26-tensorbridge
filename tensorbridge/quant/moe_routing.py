"""CUDA-Graph-safe, zero-host-sync MoE contiguous routing and weighted unpermute-combine helpers.

Used by both `tensorbridge.pcie_ep` (standalone 8-GPU PCIe EP) and `tensorbridge.sglang` (SGLang MoeRunner).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _count_local_experts_kernel(
    topk_ids_ptr, counts_ptr, num_routes, local_offset: tl.constexpr, local_e: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_routes
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    local_id = eid - local_offset
    valid = mask & (local_id >= 0) & (local_id < local_e)
    tl.atomic_add(counts_ptr + tl.where(valid, local_id, 0), tl.where(valid, 1, 0), mask=valid)


@triton.jit
def _prefix_sum_and_copy_kernel(counts_ptr, offsets_ptr, cursors_ptr, local_e: tl.constexpr, BLOCK_E: tl.constexpr):
    offs = tl.arange(0, BLOCK_E)
    mask = offs < local_e
    c = tl.load(counts_ptr + offs, mask=mask, other=0).to(tl.int64)
    # Exclusive prefix sum via inclusive cumsum minus self
    incl = tl.cumsum(c, axis=0)
    excl = incl - c
    tl.store(offsets_ptr + offs, excl, mask=mask)
    tl.store(cursors_ptr + offs, excl.to(tl.int32), mask=mask)
    # Store total valid rows at offsets[local_e]
    total = tl.sum(c, axis=0)
    tl.store(offsets_ptr + local_e, total)


@triton.jit
def _assign_scatter_idx_kernel(
    topk_ids_ptr, cursors_ptr, scatter_idx_ptr, num_routes, local_offset: tl.constexpr, local_e: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_routes
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    local_id = eid - local_offset
    valid = mask & (local_id >= 0) & (local_id < local_e)
    slot = tl.atomic_add(cursors_ptr + tl.where(valid, local_id, 0), tl.where(valid, 1, 0), mask=valid)
    tl.store(scatter_idx_ptr + offs, tl.where(valid, slot, -1), mask=mask)


def build_contiguous_routing(
    topk_ids: torch.Tensor,
    local_e: int,
    local_offset: int = 0,
    *,
    counts: torch.Tensor | None = None,
    offsets: torch.Tensor | None = None,
    cursors: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build device-only contiguous routing metadata from `topk_ids [T, top_k]` (int32/int64) with zero host sync.

    Returns `(expert_offsets [local_e + 1] int64, scatter_idx [T, top_k] int32, num_valid_rows [1] int64)`.
    Non-local expert routes receive `scatter_idx = -1`.
    """
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_ids = topk_ids.contiguous()
    device = topk_ids.device
    tokens, top_k = topk_ids.shape
    num_routes = tokens * top_k

    if counts is None:
        counts = torch.zeros((local_e,), dtype=torch.int32, device=device)
    else:
        counts.zero_()
    if offsets is None:
        offsets = torch.empty((local_e + 1,), dtype=torch.int64, device=device)
    if cursors is None:
        cursors = torch.empty((local_e,), dtype=torch.int32, device=device)
    if scatter_idx is None:
        scatter_idx = torch.empty((tokens, top_k), dtype=torch.int32, device=device)

    if num_routes == 0:
        offsets.zero_()
        return offsets, scatter_idx, offsets[local_e : local_e + 1]

    block = 256
    grid = (triton.cdiv(num_routes, block),)
    _count_local_experts_kernel[grid](topk_ids, counts, num_routes, local_offset, local_e, block, num_warps=4)
    block_e = triton.next_power_of_2(max(1, local_e))
    _prefix_sum_and_copy_kernel[(1,)](counts, offsets, cursors, local_e, block_e, num_warps=4)
    _assign_scatter_idx_kernel[grid](topk_ids, cursors, scatter_idx, num_routes, local_offset, local_e, block, num_warps=4)
    return offsets, scatter_idx, offsets[local_e : local_e + 1]


@triton.jit(do_not_specialize=["tokens"])
def _unpermute_weighted_reduce_kernel(
    down_ptr, weights_ptr, scatter_ptr, out_ptr,
    tokens, hidden: tl.constexpr, top_k: tl.constexpr,
    routed_scaling_factor: tl.constexpr, has_scaling: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1)
    if tok >= tokens:
        return
    cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    c_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for r in tl.static_range(top_k):
        slot = tl.load(scatter_ptr + tok * top_k + r).to(tl.int64)
        if slot >= 0:
            w = tl.load(weights_ptr + tok * top_k + r).to(tl.float32)
            v = tl.load(down_ptr + slot * hidden + cols, mask=c_mask, other=0.0).to(tl.float32)
            acc += v * w
    if has_scaling:
        acc *= routed_scaling_factor
    tl.store(out_ptr + tok * hidden + cols, acc.to(tl.bfloat16), mask=c_mask)


def unpermute_weighted_reduce(
    down_out: torch.Tensor,
    topk_weights: torch.Tensor,
    scatter_idx: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
) -> torch.Tensor:
    """Gather local expert outputs `down_out [R, H]` using `scatter_idx [T, top_k]`, weight-sum in FP32,
    and write BF16 `out [T, H]`. Tokens with no local experts output zeros. 100% CUDA Graph safe."""
    tokens, top_k = scatter_idx.shape
    hidden = down_out.size(1)
    if out is None:
        out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=down_out.device)
    if tokens == 0:
        return out
    block_h = 256 if hidden >= 256 else triton.next_power_of_2(hidden)
    grid = (tokens, triton.cdiv(hidden, block_h))
    has_scaling = routed_scaling_factor is not None and routed_scaling_factor != 1.0
    scale_val = float(routed_scaling_factor) if has_scaling else 1.0
    _unpermute_weighted_reduce_kernel[grid](
        down_out, topk_weights.contiguous(), scatter_idx, out,
        tokens, hidden, top_k, scale_val, has_scaling, block_h,
        num_warps=4, num_stages=1,
    )
    return out
