"""NVFP4 weights: quantization, and the offline preparation for the kernel.

Checkpoint format (what `quantize` returns and `prepare` accepts):

    packed        uint8  [N, K / 2]   E2M1 codes; byte b = code[2b] | code[2b + 1] << 4
    scale         fp8    [N, K / 16]  one E4M3 scale per 16 weights
    global_scale  fp32   [1]          weight = decode(code) * scale * global_scale

Everything the kernel would otherwise pay for per launch is moved into
`prepare`, which runs once per layer:

    0. padding           zero codes and zero scales up to N and K multiples of 128 (`codegen.pad_to_unit`),
                         which the bridge turns into weights of exactly 0
    1. scale prefold       raw E4M3 byte - 0x1C (`bridge="exact"`: q = raw - 0x1C - d for the
                           correction d, stored as 2q + d, `prefold_exact`), and global_scale * 6
    2. SNC recoding        0.5 -> magnitude 0, zero -> magnitude 1
    3. thread-order repack one 16-byte vector per consumer thread
    4. magnitude grouping  per word, the K-low magnitudes in the low half, K-high in the high half

Steps 1, 2 and 4 serve the FPMA bridge's table lookup (`include/tensorbridge/dequant/fpma.cuh`),
step 3 the register loads (`fpma::load_weights_pair` in the same header).
"""

import dataclasses
from typing import Literal

import torch
import triton
import triton.language as tl

from tensorbridge.jit.codegen import Bridge, pad_to_unit

_SHARED_LOCKS: dict[torch.device, torch.Tensor] = {}


def _shared_locks(device: torch.device) -> torch.Tensor:
    locks = _SHARED_LOCKS.get(device)
    if locks is None:
        locks = torch.zeros(1024, dtype=torch.int32, device=device)
        _SHARED_LOCKS[device] = locks
    return locks
from tensorbridge.quant.modelopt import (
    E2M1_MAX,
    E2M1_MIDPOINTS,
    E4M3_MAX,
    GROUP_SIZE,
    RAW_SCALE_MAX,
    RAW_SCALE_MIN,
)
from tensorbridge.quant.modelopt import (
    QuantMode as QuantMode,
)
from tensorbridge.quant.modelopt import (
    quantize_fp8_block_to_nvfp4_modelopt as quantize_fp8_block_to_nvfp4_modelopt,
)
from tensorbridge.quant.modelopt import (
    quantize_modelopt as quantize_modelopt,
)

PREFOLD_DELTA = 0x1C


@dataclasses.dataclass
class NVFP4Weight:
    """Device layout consumed by `tensorbridge.fp8_nvfp4_gemm`: the weight zero-padded to `N_pad` and `K_pad`, N and
    K rounded up to multiples of 128 (`codegen.pad_to_unit`)."""

    weight: torch.Tensor  # int32 [N_pad, K_pad / 8], SNC-recoded, in thread order
    scale: torch.Tensor  # fp8 [K_pad / 16, N_pad], prefolded (2q + d for `bridge="exact"`)
    global_scale: torch.Tensor  # fp32 [1], times 6
    # Lock words ordering the Stream-K slices of an output tile; all zero between launches.
    locks: torch.Tensor  # int32 [1024]
    # `(N, K)` of the checkpoint: the activations are [M, K] and the output [M, N].
    shape: tuple[int, int]
    # The bridge the scales are prepared for, which selects the kernel (`fp8_nvfp4_gemm`).
    bridge: Bridge = "exact"


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Round-to-nearest NVFP4 quantization of `[N, K]` weights (ties toward zero)."""
    n, k = weight.shape
    if k % GROUP_SIZE:
        raise ValueError(f"K must be a multiple of {GROUP_SIZE}, got {k}")
    groups = weight.float().view(n, k // GROUP_SIZE, GROUP_SIZE)
    group_scale = groups.abs().amax(dim=-1).clamp_min(1e-30) / E2M1_MAX

    scaled = groups * (1 / group_scale).unsqueeze(-1)
    midpoints = torch.tensor(E2M1_MIDPOINTS, device=weight.device)
    codes = torch.bucketize(scaled.abs(), midpoints) | (torch.signbit(scaled) << 3)
    codes = codes.to(torch.uint8).view(n, k)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)

    # The group scales are themselves stored in E4M3, relative to a global
    # scale that maps the largest of them onto the E4M3 maximum. This keeps the
    # spread within the range the bridge supports.
    global_scale = (group_scale.max() / E4M3_MAX).view(1)
    scale = (group_scale / global_scale).to(torch.float8_e4m3fn)
    return packed.contiguous(), scale, global_scale


def prepare(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    clamp_scale: bool = False,
    bridge: Bridge = "exact",
) -> NVFP4Weight:
    """Checkpoint format -> kernel layout, zero-padded to `N` and `K` multiples of 128; `global_scale` defaults to
    1. `N` must be a multiple of 8 and `K` of 16 (`K` is one already, the scale group): the activations' and the
    output's rows are TMA strides, multiples of 16 bytes.

    `bridge="exact"` (the default) feeds the tensor cores the RNE E4M3 rounding of every weight
    times its scale (raw scales 0x23 to 0x7E), for standard NVFP4 checkpoints, at a few percent more
    time; `bridge="fpma"` is for FPMA-aware checkpoints, whose quantization accounts for the FPMA
    approximation.

    Groups whose scale byte is below the bridge's range are zeroed, as their
    weights are negligible. Larger scale bytes raise, unless `clamp_scale` is
    set, which changes the affected groups' values and is meant for benchmarking
    checkpoints that were not quantized for this kernel.
    """
    n, half_k = packed.shape
    k = half_k * 2
    if packed.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn:
        raise ValueError(f"packed must be uint8 and scale float8_e4m3fn, got {packed.dtype} and {scale.dtype}")
    if scale.shape != (n, k // GROUP_SIZE):
        raise ValueError(f"scale must have shape {(n, k // GROUP_SIZE)}, got {tuple(scale.shape)}")
    if n <= 0 or k <= 0 or n % 8 or k % GROUP_SIZE:
        raise ValueError(f"N must be a positive multiple of 8 and K of {GROUP_SIZE}, got N = {n}, K = {k}")

    padded_n, padded_k = pad_to_unit(n), pad_to_unit(k)
    if packed.is_cuda:
        ex = _prepare_experts_cuda(
            packed.unsqueeze(0),
            scale.unsqueeze(0),
            global_scale=None if global_scale is None else global_scale.reshape(1),
            clamp_scale=clamp_scale,
            bridge=bridge,
            scale_layout="kn",
            pad_to_128=True,
        )
        return NVFP4Weight(
            weight=ex.weight[0],
            scale=ex.scale[0],
            global_scale=ex.global_scale.view(1),
            locks=ex.locks,
            shape=(n, k),
            bridge=bridge,
        )

    # CPU fallback (reference path).
    packed = torch.nn.functional.pad(packed, (0, (padded_k - k) // 2, 0, padded_n - n))
    raw_scale = torch.nn.functional.pad(scale.view(torch.uint8), (0, (padded_k - k) // GROUP_SIZE, 0, padded_n - n))
    raw_scale = raw_scale.to(torch.int16)
    # These groups must yield zeros, but the bridge would still emit `0 + value`.
    underflow = raw_scale < RAW_SCALE_MIN
    groups = packed.view(padded_n, padded_k // GROUP_SIZE, GROUP_SIZE // 2)
    packed = groups.masked_fill(underflow.unsqueeze(-1), 0).view(padded_n, padded_k // 2)
    raw_scale = raw_scale.masked_fill(underflow, 0)

    if clamp_scale:
        raw_scale = raw_scale.clamp(max=RAW_SCALE_MAX)
    if (raw_scale > RAW_SCALE_MAX).any():
        raise ValueError(
            f"E4M3 weight scales must not exceed {RAW_SCALE_MAX:#x}; see `clamp_scale`"
        )

    if bridge == "exact":
        prefolded = prefold_exact(raw_scale).view(torch.float8_e4m3fn)
    else:
        prefolded = (raw_scale - PREFOLD_DELTA).clamp(0, 255).to(torch.uint8).view(torch.float8_e4m3fn)
    if global_scale is None:
        global_scale = torch.ones(1, device=packed.device)
    return NVFP4Weight(
        weight=group_magnitudes(to_thread_order(recode_snc(packed)).view(torch.int32)),
        scale=prefolded.t().contiguous(),
        global_scale=global_scale.float().view(1) * E2M1_MAX,
        locks=_shared_locks(packed.device),
        shape=(n, k),
        bridge=bridge,
    )


@dataclasses.dataclass
class NVFP4Experts:
    """Device layout of `E` stacked experts, consumed by `tensorbridge.fp8_nvfp4_grouped_gemm`:
    expert `e` is laid out exactly as `prepare` lays out its weights alone."""

    weight: torch.Tensor  # int32 [E, N, K / 8], SNC-recoded, in thread order
    scale: torch.Tensor  # fp8 prefolded: [E, K/16, N], or [E, K/128, N, 8] with group-128 input
    global_scale: torch.Tensor  # fp32 [E], times 6
    locks: torch.Tensor  # int32 [1024]
    bridge: Bridge = "exact"

    @property
    def shape(self) -> tuple[int, int, int]:
        """`(E, N, K)`."""
        return self.weight.size(0), self.weight.size(1), self.weight.size(2) * 8

    def expert(self, e: int) -> NVFP4Weight:
        """Views, not copies, of expert `e`'s tensors: what `prepare` returns for it alone."""
        return NVFP4Weight(self.weight[e], self.scale[e], self.global_scale[e:e + 1], self.locks, self.shape[1:],
                           self.bridge)


def prepare_experts(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor | None = None,
    clamp_scale: bool = False,
    bridge: Bridge = "exact",
    *,
    scale_layout: Literal["kn", "block_scale"] = "kn",
    interleave_block: int = 0,
    scale_ratio_gate: torch.Tensor | None = None,
    scale_ratio_up: torch.Tensor | None = None,
) -> NVFP4Experts:
    """Checkpoint format of `E` experts -> the grouped kernel's layout: `packed` uint8
    `[E, N, K / 2]`, `scale` E4M3 `[E, N, K / 16]` and `global_scale` `[E]` (default: ones), as `prepare`
    takes them per expert, with the same scale rules (`clamp_scale`, zeroed groups) and `bridge`. `N` and `K` must be
    multiples of 128: the grouped kernels write their output rows without the padding's column bound
    (`impls/sm90_w4a8_ptoken.cuh`).

    On CUDA, executes in two zero-temporary-memory fused Triton passes (weights + scales), optionally fusing
    gate/up interleaving (`interleave_block`), unequal gate/up scale harmonization (`scale_ratio_gate`,
    `scale_ratio_up`), and SM120 block-scale `[E, K/128, N, 8]` layout (`scale_layout="block_scale"`).
    """
    num_experts, n, half_k = packed.shape
    k = half_k * 2
    if n % 128 or k % 128:
        raise ValueError(f"N and K must be multiples of 128, got N = {n}, K = {k}")
    if interleave_block and n % (2 * interleave_block) != 0:
        raise ValueError(
            f"interleave_block={interleave_block} requires N to be a multiple of {2 * interleave_block}, got {n}"
        )
    if (scale_ratio_gate is None) != (scale_ratio_up is None):
        raise ValueError("scale_ratio_gate and scale_ratio_up must both be set or both None")
    if not clamp_scale:
        raw_scale = scale.view(torch.uint8)
        too_large = raw_scale > RAW_SCALE_MAX
        if too_large.any():
            expert = int(too_large.flatten(1).any(1).nonzero()[0])
            byte = int(raw_scale[expert][too_large[expert]].max())
            raise ValueError(
                f"expert {expert}: E4M3 weight scale byte {byte:#x} exceeds {RAW_SCALE_MAX:#x}; see `clamp_scale`"
            )

    if packed.is_cuda:
        return _prepare_experts_cuda(
            packed,
            scale,
            global_scale=global_scale,
            clamp_scale=clamp_scale,
            bridge=bridge,
            scale_layout=scale_layout,
            interleave_block=interleave_block,
            scale_ratio_gate=scale_ratio_gate,
            scale_ratio_up=scale_ratio_up,
            pad_to_128=False,
        )

    # CPU fallback (reference path).
    if scale_ratio_gate is not None and scale_ratio_up is not None:
        inter = n // 2
        sf = scale.float()
        scale = torch.empty_like(scale)
        scale[:, :inter, :] = (sf[:, :inter, :] * scale_ratio_gate.view(num_experts, 1, 1)).to(torch.float8_e4m3fn)
        scale[:, inter:, :] = (sf[:, inter:, :] * scale_ratio_up.view(num_experts, 1, 1)).to(torch.float8_e4m3fn)
    if interleave_block:
        packed, scale = interleave_gate_up_raw(packed, scale, block=interleave_block)
    stacked = prepare(
        packed.reshape(num_experts * n, half_k), scale.reshape(num_experts * n, k // GROUP_SIZE),
        clamp_scale=clamp_scale, bridge=bridge,
    )
    out_scale = stacked.scale.view(k // GROUP_SIZE, num_experts, n).permute(1, 0, 2).contiguous()
    if scale_layout == "block_scale":
        groups = k // GROUP_SIZE
        out_scale = out_scale.view(num_experts, groups // 8, 8, n).permute(0, 1, 3, 2).contiguous()
    return NVFP4Experts(
        weight=stacked.weight.view(num_experts, n, k // 8),
        scale=out_scale,
        global_scale=(torch.ones(num_experts, device=packed.device) if global_scale is None
                      else global_scale.float().view(num_experts)) * E2M1_MAX,
        locks=stacked.locks,
        bridge=bridge,
    )


def interleave_gate_up_raw(
    packed: torch.Tensor, scale: torch.Tensor, block: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave raw checkpoint `[E, 2*I, K/2]` gate-then-up NVFP4 weights and `[E, 2*I, K/16]` scales
    into `(gate_block, up_block)` pairs BEFORE `prepare_experts`.

    With `block=64`, each 128-channel tile holds `(gate_64, up_64)` so SM120's `BLOCK_N=128` 4-math-warp
    kernel keeps both gate and up halves in each warp's registers for zero-exchange fused `SwiGLU + MXFP8`.
    """
    num_experts, two_i, half_k = packed.shape
    if two_i % (2 * block) != 0:
        raise ValueError(f"interleave_gate_up_raw requires N = 2*I to be a multiple of {2 * block}, got {two_i}")
    num_groups = two_i // (2 * block)
    packed_out = (
        packed.reshape(num_experts, 2, num_groups, block, half_k)
        .permute(0, 2, 1, 3, 4)
        .reshape(num_experts, two_i, half_k)
        .contiguous()
    )
    scale_out = (
        scale.reshape(num_experts, 2, num_groups, block, scale.size(2))
        .permute(0, 2, 1, 3, 4)
        .reshape(num_experts, two_i, scale.size(2))
        .contiguous()
    )
    return packed_out, scale_out


def interleave_gate_up_experts(experts: NVFP4Experts) -> NVFP4Experts:
    """Offline pack `[E, 2*I, K]` gate-then-up `NVFP4Experts` into 128-channel interleaved `(gate_128, up_128)` pairs.

    Because `prepare_experts` operates strictly within each 128-channel tile, interleaving 128-channel blocks on
    already-prepared weights and scales is exact and zero-loss, enabling `BLOCK_N=256` fused
    `SwiGLU + group-128 FP8` epilogue with zero cross-CTA reduction.
    """
    num_experts, two_i, k = experts.shape
    if two_i % 256 != 0:
        raise ValueError(f"interleave_gate_up_experts requires N = 2*I to be a multiple of 256, got {two_i}")
    num_groups = two_i // 256
    weight = (
        experts.weight.reshape(num_experts, 2, num_groups, 128, k // 8)
        .permute(0, 2, 1, 3, 4)
        .reshape(num_experts, two_i, k // 8)
        .contiguous()
    )
    if experts.scale.dim() == 4:
        # group-128 layout: [E, K/128, 2*I, 8]
        k_blocks = experts.scale.size(1)
        scale = (
            experts.scale.reshape(num_experts, k_blocks, 2, num_groups, 128, 8)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(num_experts, k_blocks, two_i, 8)
            .contiguous()
        )
    elif experts.scale.dim() == 3:
        # per-token layout: [E, K/16, 2*I]
        k_groups = experts.scale.size(1)
        scale = (
            experts.scale.reshape(num_experts, k_groups, 2, num_groups, 128)
            .permute(0, 1, 3, 2, 4)
            .reshape(num_experts, k_groups, two_i)
            .contiguous()
        )
    else:
        raise ValueError(f"Expected 3D or 4D expert scale tensor, got dim={experts.scale.dim()}")
    return NVFP4Experts(
        weight=weight,
        scale=scale,
        global_scale=experts.global_scale,
        locks=experts.locks,
        bridge=experts.bridge,
    )


def prefold_exact(raw_scale: torch.Tensor) -> torch.Tensor:
    """Raw E4M3 scale bytes (int16, in range, or 0 for zeroed groups) -> the prefolded bytes of the
    exact table (`dequant/fpma.cuh`): `Q = 2q + d` with `q = raw - 0x1C - d`, where `d = 1` when the
    raw mantissa is 0, 1, 2, 6 or 7, the scales on which the encoding-domain add rounds the even
    magnitudes one E4M3 step high. Zeroed groups keep `d = 0` and prefold to 0, as in `fpma`."""
    mantissa = raw_scale & 0x7
    flag = (((mantissa <= 2) | (mantissa >= 6)) & (raw_scale >= RAW_SCALE_MIN)).to(raw_scale.dtype)
    prefolded = (raw_scale - PREFOLD_DELTA - flag).clamp(0, 0x7F)
    return (2 * prefolded + flag).to(torch.uint8)


def recode_snc(packed: torch.Tensor) -> torch.Tensor:
    """Stored-nonzero convention: 0.5 (magnitude 1) -> 0, and zero -> the freed code 1.

    The sign of a zero is dropped, so both zeros become nibble 0x1.
    """

    def recode(nibble: torch.Tensor) -> torch.Tensor:
        magnitude = nibble & 0x7
        swapped = torch.where(magnitude == 1, nibble & 0x8, nibble)
        return torch.where(magnitude == 0, torch.ones_like(nibble), swapped)

    return recode(packed & 0xF) | (recode(packed >> 4) << 4)


def to_thread_order(packed: torch.Tensor) -> torch.Tensor:
    """Permute each 128-channel x 128-deep tile into the order the threads read it.

    Within a tile, consumer thread `t = warp * 32 + lane` owns channel rows
    `r = lane / 4 + (warp % 4) * 16 + (warp / 4) * 64` and `r + 8`, and in every
    k32 call the K columns `c .. c + 3` and `c + 16 .. c + 19`, `c = (lane % 4) * 4`.
    Its 16-byte vector for the call pair `(i, i + 1)` is four words

        [call i, row r] [call i, row r + 8] [call i + 1, row r] [call i + 1, row r + 8]

    where each word interleaves its K-low and K-high nibbles (low nibble of a
    byte = K-low); `group_magnitudes` then regroups each word for the bridge. The vectors are
    stored at `pair * 4096 + t * 16`, as seen *through* the 64-byte swizzle that
    TMA applies to the weight tile, so the permutation includes its inverse.
    """
    n, half_k = packed.shape
    device = packed.device
    warp, lane = torch.meshgrid(
        torch.arange(8, device=device), torch.arange(32, device=device), indexing="ij"
    )
    row = (lane // 4 + (warp % 4) * 16 + (warp // 4) * 64).flatten()  # [256]
    col = ((lane % 4) * 4).flatten()

    # Source (row, column) of each of the 32 nibbles of a thread's vector.
    call = torch.arange(4, device=device).view(2, 2, 1, 1)  # [pair, call in pair, 1, 1]
    row_offset = torch.tensor([0, 8], device=device).view(1, 1, 2, 1)
    nibble = torch.arange(8, device=device).view(1, 1, 1, 8)
    k_offset = call * 32 + nibble // 2 + (nibble % 2) * 16  # even nibbles K-low, odd K-high
    src_row = (row.view(1, -1, 1, 1, 1) + row_offset.unsqueeze(1)).expand(2, 256, 2, 2, 8)
    src_col = (col.view(1, -1, 1, 1, 1) + k_offset.unsqueeze(1)).expand(2, 256, 2, 2, 8)

    # [N tiles, K tiles, 128 channels, 64 bytes]
    tiles = packed.view(n // 128, 128, half_k // 64, 64).permute(0, 2, 1, 3)
    codes = torch.stack([tiles & 0xF, tiles >> 4], dim=-1).flatten(-2)  # [.., 128, 128] nibbles
    gathered = codes[:, :, src_row, src_col]  # [.., pair, thread, call, row, nibble]
    vectors = gathered[..., 0::2] | (gathered[..., 1::2] << 4)  # [.., 2, 256, 2, 2, 4] bytes
    physical = vectors.reshape(*tiles.shape[:2], 128 * 64)

    # 64B swizzle: the index of a 16-byte group within its 64-byte row is XORed
    # with bits 7-8 of the address. It is its own inverse.
    address = torch.arange(128 * 64, device=device)
    logical = address ^ (((address >> 7) & 0x3) << 4)
    out = torch.empty_like(physical)
    out[..., logical] = physical
    return out.view(*tiles.shape[:2], 128, 64).permute(0, 2, 1, 3).reshape(n, half_k).contiguous()


@triton.jit
def compact_magnitudes(magnitudes):
    """Bits 8i .. 8i + 2 -> 4i .. 4i + 2 of a uint32, for i = 0 .. 3."""
    return (magnitudes & 0x7) | ((magnitudes >> 4) & 0x70) | ((magnitudes >> 8) & 0x700) | ((magnitudes >> 12) & 0x7000)


@triton.jit
def group_magnitudes_kernel(words_ptr, grouped_ptr, num_words, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offsets < num_words
    word = tl.load(words_ptr + offsets, mask=in_range).to(tl.uint32, bitcast=True)
    low = compact_magnitudes(word & 0x07070707)
    high = compact_magnitudes((word >> 4) & 0x07070707)
    grouped = (word & 0x88888888) | low | (high << 16)
    tl.store(grouped_ptr + offsets, grouped.to(tl.int32, bitcast=True), mask=in_range)


def group_magnitudes(words: torch.Tensor) -> torch.Tensor:
    """Regroup each int32 word of `to_thread_order` for the table lookup of `fpma::dequant`.

    In, byte `i` of a word is `lo_i | hi_i << 4`: the SNC codes of the `i`-th K-low and K-high
    value. Out, bits `4i .. 4i + 2` hold the magnitude of `lo_i` and bits `16 + 4i .. 16 + 4i + 2`
    that of `hi_i`, so each half is four PRMT selectors; the sign bits `8i + 3` (`lo_i`) and
    `8i + 7` (`hi_i`) stay where they are. One fused pass on the GPU: as separate tensor
    operations it would cost most of `prepare`.
    """
    assert words.dtype == torch.int32
    words = words.contiguous()
    if not words.is_cuda:
        u = words.to(torch.int64) & 0xFFFFFFFF
        def _compact(m: torch.Tensor) -> torch.Tensor:
            return (m & 0x7) | ((m >> 4) & 0x70) | ((m >> 8) & 0x700) | ((m >> 12) & 0x7000)
        low = _compact(u & 0x07070707)
        high = _compact((u >> 4) & 0x07070707)
        grouped_u = (u & 0x88888888) | low | (high << 16)
        return grouped_u.to(torch.uint32).view(torch.int32)
    grouped = torch.empty_like(words)
    block = 1024
    group_magnitudes_kernel[(triton.cdiv(words.numel(), block),)](words, grouped, words.numel(), block)
    return grouped


@triton.jit
def _recode_snc_nibble(nib):
    mag = nib & 0x7
    swapped = tl.where(mag == 1, nib & 0x8, nib)
    return tl.where(mag == 0, 1, swapped)


@triton.jit
def _prepare_nvfp4_weights_kernel(
    packed_ptr,
    scale_u8_ptr,
    scale_fp8_ptr,
    ratio_gate_ptr,
    ratio_up_ptr,
    out_ptr,
    packed_stride_e,
    packed_stride_n,
    packed_stride_k,
    scale_stride_e,
    scale_stride_n,
    scale_stride_g,
    out_stride_e,
    out_stride_n,
    n_in,
    k_in,
    n_tiles,
    k_tiles,
    INTERLEAVE_BLOCK: tl.constexpr,
    APPLY_HARMONIZE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    tile_id = tl.program_id(0)
    kt = tile_id % k_tiles
    rem = tile_id // k_tiles
    nt = rem % n_tiles
    e = rem // n_tiles

    if APPLY_HARMONIZE:
        rg = tl.load(ratio_gate_ptr + e)
        ru = tl.load(ratio_up_ptr + e)
    else:
        rg = 1.0
        ru = 1.0

    half_n = n_in // 2
    e64 = e.to(tl.int64)
    packed_e_off = e64 * packed_stride_e
    scale_e_off = e64 * scale_stride_e
    out_e_off = e64 * out_stride_e

    for w_base in tl.static_range(0, 2048, BLOCK_W):
        w_phys = w_base + tl.arange(0, BLOCK_W)
        pair = w_phys >> 10
        t = (w_phys >> 2) & 255
        call_in_pair = (w_phys >> 1) & 1
        r_idx = w_phys & 1
        warp = t >> 5
        lane = t & 31

        row_in_tile = (lane >> 2) + (warp & 3) * 16 + (warp >> 2) * 64 + r_idx * 8
        n_out = nt * 128 + row_in_tile
        row_valid = n_out < n_in

        if INTERLEAVE_BLOCK > 0:
            group = n_out // (2 * INTERLEAVE_BLOCK)
            half_idx = (n_out // INTERLEAVE_BLOCK) & 1
            in_blk = n_out % INTERLEAVE_BLOCK
            n_src = half_idx * half_n + group * INTERLEAVE_BLOCK + in_blk
        else:
            half_idx = (n_out >= half_n).to(tl.int32)
            n_src = n_out

        call = pair * 2 + call_in_pair
        col_in_tile = (lane & 3) * 4 + call * 32
        k_lo = kt * 128 + col_in_tile
        k_hi = k_lo + 16
        g_lo = k_lo >> 4
        g_hi = g_lo + 1

        lo_valid = row_valid & (k_lo < k_in)
        hi_valid = row_valid & (k_hi < k_in)

        n_src64 = n_src.to(tl.int64)
        s_row_off = scale_e_off + n_src64 * scale_stride_n
        if APPLY_HARMONIZE:
            ratio = tl.where(half_idx == 0, rg, ru)
            sf_lo = tl.load(scale_fp8_ptr + s_row_off + g_lo.to(tl.int64) * scale_stride_g, mask=lo_valid)
            sf_hi = tl.load(scale_fp8_ptr + s_row_off + g_hi.to(tl.int64) * scale_stride_g, mask=hi_valid)
            s_lo = (
                tl.where(lo_valid, sf_lo.to(tl.float32) * ratio, 0.0)
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True)
                .to(tl.int32)
            )
            s_hi = (
                tl.where(hi_valid, sf_hi.to(tl.float32) * ratio, 0.0)
                .to(tl.float8e4nv)
                .to(tl.uint8, bitcast=True)
                .to(tl.int32)
            )
        else:
            s_lo = tl.load(scale_u8_ptr + s_row_off + g_lo.to(tl.int64) * scale_stride_g, mask=lo_valid, other=0).to(
                tl.int32
            )
            s_hi = tl.load(scale_u8_ptr + s_row_off + g_hi.to(tl.int64) * scale_stride_g, mask=hi_valid, other=0).to(
                tl.int32
            )

        keep_lo = lo_valid & (s_lo >= 28)
        keep_hi = hi_valid & (s_hi >= 28)

        p_row_off = packed_e_off + n_src64 * packed_stride_n
        byte_lo = (k_lo >> 1).to(tl.int64)
        byte_hi = (k_hi >> 1).to(tl.int64)
        b_lo0 = tl.load(packed_ptr + p_row_off + byte_lo * packed_stride_k, mask=keep_lo, other=0).to(tl.uint32)
        b_lo1 = tl.load(packed_ptr + p_row_off + (byte_lo + 1) * packed_stride_k, mask=keep_lo, other=0).to(tl.uint32)
        b_hi0 = tl.load(packed_ptr + p_row_off + byte_hi * packed_stride_k, mask=keep_hi, other=0).to(tl.uint32)
        b_hi1 = tl.load(packed_ptr + p_row_off + (byte_hi + 1) * packed_stride_k, mask=keep_hi, other=0).to(tl.uint32)

        r_lo0 = _recode_snc_nibble(b_lo0 & 0xF)
        r_lo1 = _recode_snc_nibble((b_lo0 >> 4) & 0xF)
        r_lo2 = _recode_snc_nibble(b_lo1 & 0xF)
        r_lo3 = _recode_snc_nibble((b_lo1 >> 4) & 0xF)

        r_hi0 = _recode_snc_nibble(b_hi0 & 0xF)
        r_hi1 = _recode_snc_nibble((b_hi0 >> 4) & 0xF)
        r_hi2 = _recode_snc_nibble(b_hi1 & 0xF)
        r_hi3 = _recode_snc_nibble((b_hi1 >> 4) & 0xF)

        byte0 = r_lo0 | (r_hi0 << 4)
        byte1 = r_lo1 | (r_hi1 << 4)
        byte2 = r_lo2 | (r_hi2 << 4)
        byte3 = r_lo3 | (r_hi3 << 4)
        word = byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24)

        low = compact_magnitudes(word & 0x07070707)
        high = compact_magnitudes((word >> 4) & 0x07070707)
        grouped = (word & 0x88888888) | low | (high << 16)

        w_log = w_phys ^ (((w_phys >> 5) & 0x3) << 2)
        out_row = (nt * 128 + (w_log >> 4)).to(tl.int64)
        out_col = (kt * 16 + (w_log & 15)).to(tl.int64)
        tl.store(out_ptr + out_e_off + out_row * out_stride_n + out_col, grouped.to(tl.int32, bitcast=True))


@triton.jit
def _prepare_nvfp4_scales_kernel(
    scale_u8_ptr,
    scale_fp8_ptr,
    ratio_gate_ptr,
    ratio_up_ptr,
    out_u8_ptr,
    scale_stride_e,
    scale_stride_n,
    scale_stride_g,
    n_in,
    g_in,
    n_pad,
    g_pad,
    k_blocks,
    INTERLEAVE_BLOCK: tl.constexpr,
    APPLY_HARMONIZE: tl.constexpr,
    CLAMP_SCALE: tl.constexpr,
    EXACT_BRIDGE: tl.constexpr,
    LAYOUT_BLOCK_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    e = tl.program_id(0)
    nb = tl.program_id(1)
    kb = tl.program_id(2)

    n_out = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    g_in_kb = tl.arange(0, 8)
    g_global = kb * 8 + g_in_kb
    n_mask = n_out < n_pad

    half_n = n_in // 2
    if INTERLEAVE_BLOCK > 0:
        group = n_out // (2 * INTERLEAVE_BLOCK)
        half_idx = (n_out // INTERLEAVE_BLOCK) & 1
        in_blk = n_out % INTERLEAVE_BLOCK
        n_src = half_idx * half_n + group * INTERLEAVE_BLOCK + in_blk
    else:
        half_idx = (n_out >= half_n).to(tl.int32)
        n_src = n_out

    valid = (n_out[:, None] < n_in) & (g_global[None, :] < g_in)
    e64 = e.to(tl.int64)
    src_off = (
        e64 * scale_stride_e
        + n_src[:, None].to(tl.int64) * scale_stride_n
        + g_global[None, :].to(tl.int64) * scale_stride_g
    )

    if APPLY_HARMONIZE:
        rg = tl.load(ratio_gate_ptr + e)
        ru = tl.load(ratio_up_ptr + e)
        ratio = tl.where(half_idx == 0, rg, ru)[:, None]
        sf = tl.load(scale_fp8_ptr + src_off, mask=valid)
        raw = (
            tl.where(valid, sf.to(tl.float32) * ratio, 0.0)
            .to(tl.float8e4nv)
            .to(tl.uint8, bitcast=True)
            .to(tl.int32)
        )
    else:
        raw = tl.load(scale_u8_ptr + src_off, mask=valid, other=0).to(tl.int32)

    raw = tl.where(raw < 28, 0, raw)
    if CLAMP_SCALE:
        raw = tl.minimum(raw, 126)

    if EXACT_BRIDGE:
        mantissa = raw & 7
        flag = tl.where(((mantissa <= 2) | (mantissa >= 6)) & (raw >= 28), 1, 0)
        pf = tl.minimum(tl.maximum(raw - 28 - flag, 0), 127)
        out_u8 = (2 * pf + flag).to(tl.uint8)
    else:
        out_u8 = tl.minimum(tl.maximum(raw - 28, 0), 255).to(tl.uint8)

    if LAYOUT_BLOCK_SCALE:
        dst_off = (
            e64 * (k_blocks * n_pad * 8)
            + kb.to(tl.int64) * (n_pad * 8)
            + n_out[:, None].to(tl.int64) * 8
            + g_in_kb[None, :].to(tl.int64)
        )
    else:
        dst_off = (
            e64 * (g_pad * n_pad)
            + g_global[None, :].to(tl.int64) * n_pad
            + n_out[:, None].to(tl.int64)
        )
    tl.store(out_u8_ptr + dst_off, out_u8, mask=n_mask[:, None])


def _prepare_experts_cuda(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    global_scale: torch.Tensor | None = None,
    clamp_scale: bool = False,
    bridge: Bridge = "exact",
    scale_layout: Literal["kn", "block_scale"] = "kn",
    interleave_block: int = 0,
    scale_ratio_gate: torch.Tensor | None = None,
    scale_ratio_up: torch.Tensor | None = None,
    pad_to_128: bool = False,
) -> NVFP4Experts:
    """Zero-temporary-memory CUDA implementation of NVFP4 weight + scale preparation."""
    num_experts, n_in, half_k_in = packed.shape
    k_in = half_k_in * 2
    g_in = k_in // GROUP_SIZE
    n_pad = pad_to_unit(n_in) if pad_to_128 else n_in
    k_pad = pad_to_unit(k_in) if pad_to_128 else k_in
    g_pad = k_pad // GROUP_SIZE
    k_blocks = k_pad // 128
    n_tiles = n_pad // 128
    device = packed.device

    scale_u8 = scale.view(torch.uint8)
    if not clamp_scale and (scale_u8 > RAW_SCALE_MAX).any():
        raise ValueError(
            f"E4M3 weight scales must not exceed {RAW_SCALE_MAX:#x}; see `clamp_scale`"
        )

    apply_harmonize = scale_ratio_gate is not None
    if apply_harmonize:
        assert scale_ratio_up is not None
        rg = scale_ratio_gate.to(device=device, dtype=torch.float32).contiguous()
        ru = scale_ratio_up.to(device=device, dtype=torch.float32).contiguous()
    else:
        rg = scale_u8  # unused placeholder pointer
        ru = scale_u8

    scale_fp8 = scale.view(torch.float8_e4m3fn)
    weight_out = torch.empty((num_experts, n_pad, k_pad // 8), dtype=torch.int32, device=device)
    _prepare_nvfp4_weights_kernel[(num_experts * n_tiles * k_blocks,)](
        packed,
        scale_u8,
        scale_fp8,
        rg,
        ru,
        weight_out,
        packed.stride(0),
        packed.stride(1),
        packed.stride(2),
        scale_u8.stride(0),
        scale_u8.stride(1),
        scale_u8.stride(2),
        weight_out.stride(0),
        weight_out.stride(1),
        n_in,
        k_in,
        n_tiles,
        k_blocks,
        INTERLEAVE_BLOCK=interleave_block,
        APPLY_HARMONIZE=apply_harmonize,
        BLOCK_W=512,
        num_warps=4,
    )

    if scale_layout == "block_scale":
        scale_out_u8 = torch.empty((num_experts, k_blocks, n_pad, 8), dtype=torch.uint8, device=device)
    else:
        scale_out_u8 = torch.empty((num_experts, g_pad, n_pad), dtype=torch.uint8, device=device)

    block_n = 64
    _prepare_nvfp4_scales_kernel[(num_experts, triton.cdiv(n_pad, block_n), k_blocks)](
        scale_u8,
        scale_fp8,
        rg,
        ru,
        scale_out_u8,
        scale_u8.stride(0),
        scale_u8.stride(1),
        scale_u8.stride(2),
        n_in,
        g_in,
        n_pad,
        g_pad,
        k_blocks,
        INTERLEAVE_BLOCK=interleave_block,
        APPLY_HARMONIZE=apply_harmonize,
        CLAMP_SCALE=clamp_scale,
        EXACT_BRIDGE=(bridge == "exact"),
        LAYOUT_BLOCK_SCALE=(scale_layout == "block_scale"),
        BLOCK_N=block_n,
        num_warps=4,
    )

    gs_out = (
        torch.ones(num_experts, dtype=torch.float32, device=device)
        if global_scale is None
        else global_scale.float().reshape(num_experts).contiguous()
    ) * E2M1_MAX

    return NVFP4Experts(
        weight=weight_out,
        scale=scale_out_u8.view(torch.float8_e4m3fn),
        global_scale=gs_out,
        locks=_shared_locks(device),
        bridge=bridge,
    )
