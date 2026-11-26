"""Dynamic ModelOpt-exact MXFP8 quantization (`[1, 32]` UE8M0 scales + FP8 E4M3 data),
optionally fused with MoE SiLU-mul or expert scatter.

Matches `modelopt.torch.quantization.qtensor.MXFP8QTensor.quantize` bit-for-bit:
  - Per 32-element block along K: `descale = amax / 448.0`
  - `e8m0_exp = clamp(ceil(log2(descale)), -127, 127)` (using -127 when `descale == 0`)
  - `ue8m0 = uint8(e8m0_exp + 127)` in `[0, 254]` (never emits 0xFF NaN)
  - `inv_scale = 2^(127 - ue8m0)`
  - `q = float8_e4m3fn(clamp(x * inv_scale, -448.0, 448.0))`
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MXFP8_BLOCK_SIZE = 32
E4M3_MAX = 448.0


def quantize_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch bit-exact reference matching ModelOpt `MXFP8QTensor.quantize`."""
    if not (x.dim() == 2 and x.size(1) % MXFP8_BLOCK_SIZE == 0):
        raise ValueError(f"Expected 2D tensor with K % {MXFP8_BLOCK_SIZE} == 0, got {tuple(x.shape)}")
    m, k = x.shape
    num_blocks = k // MXFP8_BLOCK_SIZE
    xf = x.float().view(m, num_blocks, MXFP8_BLOCK_SIZE)
    amax = xf.abs().amax(dim=-1)
    descale = amax / E4M3_MAX
    log2_descale = torch.where(descale > 0, torch.log2(descale), torch.full_like(descale, -127.0))
    e8m0_exp = torch.ceil(log2_descale).clamp(min=-127.0, max=127.0)
    ue8m0 = (e8m0_exp + 127.0).to(torch.uint8)
    inv_scale = torch.exp2(127.0 - ue8m0.float())
    q = (xf * inv_scale.unsqueeze(-1)).clamp(min=-E4M3_MAX, max=E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(m, k).contiguous(), ue8m0.contiguous()


@triton.jit
def _amax_to_ue8m0_and_inv(amax):
    """Bit-exact ModelOpt UE8M0 scale and inverse scale (2^(127 - ue8m0)) without log2/exp2."""
    descale = amax * (1.0 / 448.0)
    bits = descale.to(tl.uint32, bitcast=True)
    # 2^-127 = 5.877471754111438e-39 (0x00400000 in FP32 subnormal).
    # For descale <= 2^-127, ceil(log2(descale)) clamped to -127 -> ue8m0 = 0.
    # For descale > 2^-127, (bits + 0x007FFFFF) >> 23 equals ceil(log2(descale)) + 127 exactly.
    raw = (bits + 0x007FFFFF) >> 23
    ue8m0_u32 = tl.where(descale <= 5.877471754111438e-39, 0, tl.minimum(raw, 254))
    inv_bits = tl.where(ue8m0_u32 == 254, 0x00400000, (254 - ue8m0_u32) << 23)
    inv_scale = inv_bits.to(tl.float32, bitcast=True)
    return ue8m0_u32.to(tl.uint8), inv_scale


@triton.jit(do_not_specialize=["rows", "output_rows"])
def _quantize_mxfp8_rows(
    input_ptr, output_ptr, scale_ptr, counts_ptr, scatter_ptr,
    input_stride: tl.constexpr, rows, width: tl.constexpr, capacity: tl.constexpr, output_rows,
    num_groups: tl.constexpr, top_k: tl.constexpr,
    activation: tl.constexpr, masked: tl.constexpr, bounded: tl.constexpr, scatter: tl.constexpr,
    rows_per_tile: tl.constexpr, groups_per_tile: tl.constexpr, interleaved_block: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    row_start = (tl.program_id(0) * rows_per_tile).to(tl.int64)
    n_valid = tl.load(counts_ptr).to(tl.int64) if bounded else row_start + rows_per_tile
    if scatter or (not bounded) or (row_start < n_valid):
        group_tile = tl.program_id(1)
        g_idx = group_tile * groups_per_tile + tl.arange(0, groups_per_tile)  # [G]
        g_mask = g_idx < num_groups
        # Column indices: [G, 32]
        sub_k = tl.arange(0, 32)
        cols = g_idx[:, None] * 32 + sub_k[None, :]  # [G, 32]
        col_mask = cols < width

        if activation and interleaved_block > 0:
            # Interleaved (gate_B, up_B) blocks of size `interleaved_block` (64 or 128)
            blk = cols // interleaved_block
            rem = cols % interleaved_block
            gate_cols = blk * (2 * interleaved_block) + rem
            up_cols = gate_cols + interleaved_block
        else:
            gate_cols = cols
            up_cols = width + cols

        row = row_start + tl.arange(0, rows_per_tile).to(tl.int64)  # [R]
        if masked:
            valid = (row < rows) & (
                row % capacity < tl.load(counts_ptr + row // capacity, row < rows, other=0)
            )
        elif bounded and not scatter:
            valid = (row < rows) & (row < n_valid)
        else:
            valid = row < rows

        # Flatten [R, G, 32] -> [R*G, 32] for 2D Triton load/reduce
        rg_row = row[:, None, None]
        rg_valid = valid[:, None, None] & col_mask[None, :, :]
        x_in = tl.load(
            input_ptr + rg_row * input_stride + gate_cols[None, :, :],
            rg_valid,
            other=0.0,
        ).to(tl.float32)

        if activation:
            up_in = tl.load(
                input_ptr + rg_row * input_stride + up_cols[None, :, :],
                rg_valid,
                other=0.0,
            ).to(tl.float32)
            silu = tl.extra.cuda.libdevice.div_rn(
                x_in, 1.0 + tl.extra.cuda.libdevice.exp(-x_in)
            ).to(tl.bfloat16)
            vals = (silu.to(tl.float32) * up_in).to(tl.bfloat16).to(tl.float32)
        else:
            vals = x_in

        amax = tl.max(tl.abs(vals), axis=2)  # [R, G]
        ue8m0, inv_scale = _amax_to_ue8m0_and_inv(amax)  # [R, G]
        q = tl.clamp(vals * inv_scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv)  # [R, G, 32]

        if scatter:
            destination_rows = n_valid if bounded else output_rows.to(tl.int64)
            for route in tl.static_range(top_k):
                target = tl.load(scatter_ptr + row * top_k + route, row < rows, other=output_rows).to(tl.int64)
                local = valid & (target >= 0) & (target < destination_rows)
                tl.store(
                    output_ptr + target[:, None, None] * width + cols[None, :, :],
                    q,
                    local[:, None, None] & col_mask[None, :, :],
                )
                tl.store(
                    scale_ptr + target[:, None] * num_groups + g_idx[None, :],
                    ue8m0,
                    local[:, None] & g_mask[None, :],
                )
        else:
            tl.store(
                output_ptr + rg_row * width + cols[None, :, :],
                q,
                rg_valid,
            )
            tl.store(
                scale_ptr + row[:, None] * num_groups + g_idx[None, :],
                ue8m0,
                valid[:, None] & g_mask[None, :],
            )


@triton.jit(do_not_specialize=["rows", "output_rows"])
def _scatter_mxfp8_rows(
    input_ptr, scale_ptr, output_ptr, output_scale_ptr, scatter_ptr, valid_rows_ptr,
    input_stride: tl.constexpr, scale_stride_m: tl.constexpr,
    rows, width: tl.constexpr, output_rows, groups: tl.constexpr, top_k: tl.constexpr,
    block_k: tl.constexpr, block_g: tl.constexpr, bounded: tl.constexpr,
):
    tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    destination_rows = tl.load(valid_rows_ptr).to(tl.int64) if bounded else output_rows.to(tl.int64)
    has_local = 0
    for route in tl.static_range(top_k):
        target = tl.load(scatter_ptr + row * top_k + route).to(tl.int64)
        has_local += tl.where((target >= 0) & (target < destination_rows), 1, 0)
    if has_local > 0:
        for g_start in tl.static_range(0, groups, block_g):
            g_offs = g_start + tl.arange(0, block_g)
            g_mask = g_offs < groups
            scales = tl.load(scale_ptr + row * scale_stride_m + g_offs, g_mask, other=0)
            for route in tl.static_range(top_k):
                target = tl.load(scatter_ptr + row * top_k + route).to(tl.int64)
                if (target >= 0) & (target < destination_rows):
                    tl.store(output_scale_ptr + target * groups + g_offs, scales, g_mask)
        for k_start in tl.static_range(0, width, block_k):
            cols = k_start + tl.arange(0, block_k)
            c_mask = cols < width
            vals = tl.load(input_ptr + row * input_stride + cols, c_mask, other=0.0)
            for route in tl.static_range(top_k):
                target = tl.load(scatter_ptr + row * top_k + route).to(tl.int64)
                if (target >= 0) & (target < destination_rows):
                    tl.store(output_ptr + target * width + cols, vals, c_mask)


def quantize(
    x: torch.Tensor,
    *,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ModelOpt-exact dynamic MXFP8 quantization of `[M, K]` (any `K % 32 == 0`).

    Returns `(x_fp8, x_scale)` with `x_fp8: float8_e4m3fn [M, K]` and
    `x_scale: uint8 [M, K // 32]` (UE8M0 biased exponents, row-major).
    Releases PDL dependents early.
    """
    if not (x.is_cuda and x.dim() == 2 and x.stride(1) == 1):
        raise ValueError("x must be a CUDA 2D tensor with unit stride along K")
    rows, width = x.shape
    if width % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"K must be a multiple of {MXFP8_BLOCK_SIZE}, got {width}")
    num_groups = width // MXFP8_BLOCK_SIZE
    if out is None:
        q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty((rows, num_groups), dtype=torch.uint8, device=x.device)
    else:
        q, scales = out
    if rows == 0:
        return q, scales
    rows_per_tile = 4 if rows >= 4 else 1
    groups_per_tile = 4 if num_groups >= 4 else triton.next_power_of_2(num_groups)
    grid = (triton.cdiv(rows, rows_per_tile), triton.cdiv(num_groups, groups_per_tile))
    _quantize_mxfp8_rows[grid](
        x, q, scales, scales, scales,
        x.stride(0), rows, width, 1, rows, num_groups, 1,
        False, False, False, False,
        rows_per_tile, groups_per_tile, 0,
        num_warps=4, num_stages=1,
    )
    return q, scales


def quantize_moe(
    inputs: torch.Tensor,
    *,
    activation: bool = False,
    expert_counts: torch.Tensor | None = None,
    num_valid_rows: torch.Tensor | None = None,
    scatter_idx: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor],
    interleaved_block: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ModelOpt-exact MXFP8 quantization for MoE rows, optionally fusing SiLU-mul or expert scatter.

    `interleaved_block` = 0 (split `[gate, up]`), 64 (`[gate_64, up_64, ...]`), or 128 (`[gate_128, up_128, ...]`).
    """
    rows = inputs.size(0)
    width = inputs.size(1) // (2 if activation else 1)
    if width % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"MoE MXFP8 width must be a multiple of {MXFP8_BLOCK_SIZE}, got {width}")
    output, scales = out
    if rows == 0:
        return output, scales
    num_groups = width // MXFP8_BLOCK_SIZE
    capacity = rows // expert_counts.numel() if expert_counts is not None else 1
    rows_per_tile = 4 if rows >= 4 else 1
    groups_per_tile = 4 if num_groups >= 4 else triton.next_power_of_2(num_groups)
    grid = (triton.cdiv(rows, rows_per_tile), triton.cdiv(num_groups, groups_per_tile))
    _quantize_mxfp8_rows[grid](
        inputs, output, scales,
        expert_counts if expert_counts is not None else (num_valid_rows if num_valid_rows is not None else scales),
        scatter_idx if scatter_idx is not None else scales,
        inputs.stride(0), rows, width, capacity, output.size(0), num_groups,
        1 if scatter_idx is None else scatter_idx.size(1),
        activation, expert_counts is not None, num_valid_rows is not None, scatter_idx is not None,
        rows_per_tile, groups_per_tile, interleaved_block,
        num_warps=4, num_stages=1,
    )
    return output, scales


def scatter_mxfp8(
    inputs: torch.Tensor,
    input_scale: torch.Tensor,
    scatter_idx: torch.Tensor,
    *,
    out: tuple[torch.Tensor, torch.Tensor],
    num_valid_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coalesced row-wise scatter of pre-quantized MXFP8 `[T, K]` + uint8 `[T, K//32]` scales."""
    if not (inputs.is_cuda and inputs.dtype == torch.float8_e4m3fn and inputs.dim() == 2 and inputs.stride(1) == 1):
        raise ValueError("inputs must be an FP8 E4M3 CUDA 2D tensor with unit stride along K")
    if not (input_scale.is_cuda and input_scale.dtype == torch.uint8 and input_scale.dim() == 2
            and input_scale.stride(1) == 1):
        raise ValueError("input_scale must be a uint8 UE8M0 CUDA 2D tensor with unit stride along K")
    if not (scatter_idx.dtype == torch.int32 and scatter_idx.is_contiguous()):
        raise ValueError("scatter_idx must be a contiguous int32 tensor")
    rows, width = inputs.shape
    groups = input_scale.size(1)
    output, output_scale = out
    block_k = min(2048, triton.next_power_of_2(max(128, width)))
    block_g = min(256, triton.next_power_of_2(max(32, groups)))
    warps = 8 if block_k >= 2048 else 4
    if rows > 0:
        _scatter_mxfp8_rows[(rows,)](
            inputs, input_scale, output, output_scale, scatter_idx,
            num_valid_rows if num_valid_rows is not None else scatter_idx,
            inputs.stride(0), input_scale.stride(0),
            rows, width, output.size(0), groups, scatter_idx.size(1),
            block_k, block_g, num_valid_rows is not None,
            num_warps=warps, num_stages=1,
        )
    return output, output_scale
