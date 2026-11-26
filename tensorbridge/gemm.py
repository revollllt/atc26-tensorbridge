"""`D = A @ B.T` with FP8 activations and NVFP4 weights, dense and grouped by expert."""

import dataclasses

import torch

from tensorbridge.jit import runtime
from tensorbridge.jit.codegen import GemmConfig, GroupedLayout
from tensorbridge.quant.nvfp4 import NVFP4Experts, NVFP4Weight


def fp8_nvfp4_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weight: NVFP4Weight,
    out: torch.Tensor | None = None,
    config: GemmConfig | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """BF16 `[M, N]` output of `(a * a_scale) @ dequant(weight).T`.

    `a` is FP8 E4M3 `[M, K]` with per-token FP32 scales `a_scale` `[M, 1]`
    (`tensorbridge.quant.fp8.quantize`), `weight` comes from
    `tensorbridge.quant.nvfp4.prepare`; `(N, K)` is `weight.shape`, whose tensors are padded to
    multiples of 128, while `a` and the output keep K and N columns. The kernel is selected from the shape
    alone and JIT-compiled on first use; pass `config` to pin it instead. The
    weight's bridge picks the kernel's table, not its config.

    `enable_pdl` launches the kernel with programmatic dependent launch: it may
    start before the previous kernel on the stream has finished and waits for it
    before reading any input, weights included, so the result is the same either
    way. It is faster only when that previous kernel lets its dependents launch
    early, as `tensorbridge.quant.fp8.quantize` does; after any other kernel it
    costs about half a microsecond.
    """
    n, k = weight.shape
    if config is None:
        config = runtime.select_config(a.size(0), n, k, device=a.get_device(), bridge=weight.bridge)
    kernel_id = runtime.get_kernel(n, k, config, bridge=weight.bridge, device=a.get_device())
    return torch.ops.tensorbridge.launch_kernel(
        kernel_id, a, a_scale, weight.weight, weight.scale, weight.global_scale, weight.locks, out,
        enable_pdl,
    )


@dataclasses.dataclass(frozen=True)
class IndexedRouting:
    """Expert-sorted route IDs, padded per expert to `block_m`; input row is `id // top_k`."""

    sorted_ids: torch.Tensor  # int32 [padded route capacity]
    expert_ids: torch.Tensor  # int32 [route capacity / block_m]
    num_tokens_padded: torch.Tensor  # int32 [1], actual padded routes on the device
    block_m: int
    top_k: int


@dataclasses.dataclass(frozen=True)
class ContiguousRouting:
    """The rows of `a` grouped by expert, unpadded: expert `e` owns rows
    `expert_offsets[e] .. expert_offsets[e + 1]`."""

    expert_offsets: torch.Tensor  # int64 [E + 1], first 0, last the row count R


@dataclasses.dataclass(frozen=True)
class MaskedRouting:
    """`E` blocks of `capacity = a.size(0) // E` rows: expert `e` owns the first
    `expert_counts[e]` rows of block `e`."""

    expert_counts: torch.Tensor  # int32 [E]


Routing = IndexedRouting | ContiguousRouting | MaskedRouting


def fp8_nvfp4_grouped_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    experts: NVFP4Experts,
    routing: Routing,
    m: int,
    out: torch.Tensor | None = None,
    config: GemmConfig | None = None,
    enable_pdl: bool = False,
    *, group_scales: bool = False,
    mxfp8: bool = False,
) -> torch.Tensor:
    """BF16 output of each expert's `(a_e * a_scale_e) @ dequant(experts.expert(e)).T` in one launch.
    `a` is FP8 E4M3. Scales are FP32 `[rows, 1]` (per-token), FP32 `[rows, K/128]` (`group_scales=True`),
    or uint8 UE8M0 `[rows, K/32]` (`mxfp8=True`, SM120). With block-scaled inputs, weight scales use
    `[E, K/128, N, 8]`, as `serving.prepare_moe` prepares them. Masked scales can remain 3D `[E, capacity, G]`.
    `m` only hints the routed row count to config selection; capacity follows the actual tensors."""
    sorted_ids = expert_ids = num_tokens_padded = expert_layout = None
    top_k = 1
    layout: GroupedLayout
    if isinstance(routing, IndexedRouting):
        layout = "indexed"
        sorted_ids, expert_ids = routing.sorted_ids, routing.expert_ids
        num_tokens_padded, top_k = routing.num_tokens_padded, routing.top_k
    elif isinstance(routing, ContiguousRouting):
        layout, expert_layout = "contiguous", routing.expert_offsets
    else:
        layout, expert_layout = "masked", routing.expert_counts
    num_experts, n, k = experts.shape
    if config is None:
        config = runtime.select_config(m, n, k, num_experts, layout, device=a.get_device(),
                                       bridge=experts.bridge, top_k=top_k, group_scales=group_scales or mxfp8)
    if isinstance(routing, IndexedRouting) and routing.block_m != config.block_m:
        raise ValueError("indexed routing must be aligned to the selected block_m")
    kernel_id = runtime.get_grouped_kernel(n, k, num_experts, layout, config, bridge=experts.bridge,
                                           device=a.get_device(), group_scales=group_scales, mxfp8=mxfp8)
    return torch.ops.tensorbridge.launch_grouped_kernel(
        kernel_id, a, a_scale, experts.weight, experts.scale, experts.global_scale, experts.locks,
        sorted_ids, expert_ids, num_tokens_padded, expert_layout, top_k, out, enable_pdl,
    )


def mxfp8_nvfp4_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weight: NVFP4Weight,
    out: torch.Tensor | None = None,
    config: GemmConfig | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """SM120 BF16 `[M, N]` output of `(a * 2^(a_scale - 127)) @ dequant(weight).T` using MXFP8 activations.

    `a` is FP8 E4M3 `[M, K]`, `a_scale` is uint8 UE8M0 `[M, K // 32]` (`tensorbridge.quant.mxfp8.quantize`),
    and `weight` has block-layout scales `[K / 128, N, 8]` (as `experimental.prepare` / `serving.prepare_linear` builds).
    """
    n, k = weight.shape
    if config is None:
        config = runtime.select_config(a.size(0), n, k, device=a.get_device(), bridge=weight.bridge, group_scales=True)
    kernel_id = runtime.get_sm120_kernel(
        n, k, config, bridge=weight.bridge, device=a.get_device(), mxfp8=True,
    )
    return torch.ops.tensorbridge.launch_kernel(
        kernel_id, a, a_scale, weight.weight, weight.scale, weight.global_scale, weight.locks, out, enable_pdl,
    )


def mxfp8_nvfp4_grouped_gemm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    experts: NVFP4Experts,
    routing: Routing,
    m: int,
    out: torch.Tensor | None = None,
    config: GemmConfig | None = None,
    enable_pdl: bool = False,
) -> torch.Tensor:
    """SM120 BF16 grouped MoE GEMM with MXFP8 activations (`a` E4M3, `a_scale` uint8 UE8M0 `[rows, K/32]`)."""
    return fp8_nvfp4_grouped_gemm(
        a, a_scale, experts, routing, m, out=out, config=config, enable_pdl=enable_pdl, mxfp8=True,
    )


def mxfp8_nvfp4_grouped_gemm_swiglu(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    experts: NVFP4Experts,
    routing: ContiguousRouting | MaskedRouting,
    m: int,
    *,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    config: GemmConfig | None = None,
    enable_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM120 fused `GateUp + SwiGLU + ModelOpt MXFP8` grouped GEMM.

    Supports both `BLOCK_N=128` (4 math warps, 64-channel interleaved `(gate_64, up_64)` weights)
    and `BLOCK_N=256` (4/8 math warps, 128-channel interleaved `(gate_128, up_128)` weights).
    Returns `(out_fp8 [M, I], out_scale uint8 [M, I // 32])`.
    """
    if isinstance(routing, ContiguousRouting):
        layout: GroupedLayout = "contiguous"
        expert_layout = routing.expert_offsets
    else:
        layout = "masked"
        expert_layout = routing.expert_counts
    num_experts, n, k = experts.shape
    inter = n // 2
    rows = a.size(0)
    if out_fp8 is None:
        out_fp8 = torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device=a.device)
    if out_scale is None:
        out_scale = torch.empty((rows, inter // 32), dtype=torch.uint8, device=a.device)
    if config is None:
        # Default to BN=128 with 4 math warps (math_warpgroups=1) for 64-interleaved weights;
        # auto-compute stages from SMEM budget inside kernel (`num_stages=0`).
        base = runtime.select_config(m, n, k, num_experts, layout, device=a.get_device(),
                                     bridge=experts.bridge, group_scales=True)
        config = dataclasses.replace(base, block_n=128, math_warpgroups=1, num_stages=0)
    kernel_id = runtime.get_sm120_kernel(
        n, k, config, num_experts, layout, bridge=experts.bridge, device=a.get_device(),
        mxfp8=True, fuse_swiglu=True, auto_stages=(config.num_stages == 0),
    )
    torch.ops.tensorbridge.launch_fused_swiglu_grouped_kernel(
        kernel_id, a, a_scale, experts.weight, experts.scale, experts.global_scale, experts.locks,
        out_fp8, out_scale, expert_layout, enable_pdl,
    )
    return out_fp8, out_scale
