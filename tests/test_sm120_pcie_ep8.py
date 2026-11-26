"""8-GPU PCIe EP8 correctness, CUDA Graph, and latency verification for SM120 TensorBridge on P6KD.

Run with:
    NCCL_P2P_LEVEL=SYS python -m torch.distributed.run --nproc_per_node=8 tests/test_sm120_pcie_ep8.py
    NCCL_P2P_LEVEL=SYS python -m torch.distributed.run --nproc_per_node=8 tests/test_sm120_pcie_ep8.py --bench
"""

from __future__ import annotations

import argparse
import dataclasses
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tensorbridge.pcie_ep import PCIeEPExecutor
from tensorbridge.quant import mxfp8, nvfp4


def _dequant_nvfp4_exact_ref(packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device, dtype=torch.float32)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(*packed.shape[:-1], packed.size(-1) * 2)
    vals = lut[codes.long() & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
    w_scaled = (vals.view(*scale.shape, 16) * (scale.float().unsqueeze(-1) / 6.0)).to(torch.float8_e4m3fn).float()
    gs = global_scale.float().view(-1, 1, 1, 1)
    return (w_scaled * (gs * 6.0)).reshape(*packed.shape[:-1], packed.size(-1) * 2)


def _prepare_block_experts(packed: torch.Tensor, scale: torch.Tensor, gs: torch.Tensor) -> nvfp4.NVFP4Experts:
    ex = nvfp4.prepare_experts(packed, scale, gs, bridge="exact")
    e, g, n = ex.scale.shape
    return dataclasses.replace(ex, scale=ex.scale.view(e, g // 8, 8, n).permute(0, 1, 3, 2).contiguous())


def _measure_ep8_us(fn, *, use_graph: bool = True, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()

    if use_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        dist.barrier()
        st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            g.replay()
        ed.record()
        torch.cuda.synchronize()
        return st.elapsed_time(ed) * 1e3 / iters
    else:
        st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        ed.record()
        torch.cuda.synchronize()
        return st.elapsed_time(ed) * 1e3 / iters


def test_correctness(rank: int, world_size: int):
    device = torch.device("cuda", rank)
    local_e, hidden, inter, top_k = 4, 512, 256, 4
    global_e = local_e * world_size
    t_local = 13

    # Build deterministic local experts on each rank
    torch.manual_seed(1000 + rank)
    p13_l, s13_l, g13_l, w13_refs = [], [], [], []
    p2_l, s2_l, g2_l, w2_refs = [], [], [], []
    for _ in range(local_e):
        w13 = torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device=device) * 0.35
        p, s, g = nvfp4.quantize(w13)
        p13_l.append(p); s13_l.append(s); g13_l.append(g)
        w13_refs.append(_dequant_nvfp4_exact_ref(p, s, g))
        w2 = torch.randn(hidden, inter, dtype=torch.bfloat16, device=device) * 0.35
        p, s, g = nvfp4.quantize(w2)
        p2_l.append(p); s2_l.append(s); g2_l.append(g)
        w2_refs.append(_dequant_nvfp4_exact_ref(p, s, g))

    p13_64, s13_64 = nvfp4.interleave_gate_up_raw(torch.stack(p13_l), torch.stack(s13_l), block=64)
    w13_mx = _prepare_block_experts(p13_64, s13_64, torch.cat(g13_l))
    p13_128, s13_128 = nvfp4.interleave_gate_up_raw(torch.stack(p13_l), torch.stack(s13_l), block=128)
    w13_g128 = _prepare_block_experts(p13_128, s13_128, torch.cat(g13_l))
    w2_ex = _prepare_block_experts(torch.stack(p2_l), torch.stack(s2_l), torch.cat(g2_l))

    torch.manual_seed(2000 + rank)
    x = torch.randn(t_local, hidden, dtype=torch.bfloat16, device=device)
    topk_ids = torch.randint(0, global_e, (t_local, top_k), dtype=torch.int32, device=device)
    # Ensure distinct top-k experts per token
    for t in range(t_local):
        perm = torch.randperm(global_e, device=device)[:top_k].to(torch.int32)
        topk_ids[t] = perm
    topk_weights = torch.softmax(torch.randn(t_local, top_k, dtype=torch.float32, device=device), dim=-1)

    # Compute exact reference via AllGather + local reference per expert + ReduceScatter
    ag_x = torch.empty((t_local * world_size, hidden), dtype=torch.bfloat16, device=device)
    ag_ids = torch.empty((t_local * world_size, top_k), dtype=torch.int32, device=device)
    ag_wts = torch.empty((t_local * world_size, top_k), dtype=torch.float32, device=device)
    dist.all_gather_into_tensor(ag_x, x)
    dist.all_gather_into_tensor(ag_ids, topk_ids)
    dist.all_gather_into_tensor(ag_wts, topk_weights)

    local_comb_fp32 = torch.zeros((t_local * world_size, hidden), dtype=torch.float32, device=device)
    local_comb_mxfp8 = torch.zeros((t_local * world_size, hidden), dtype=torch.float32, device=device)
    ag_xq_ref, ag_xs_ref = mxfp8.quantize_reference(ag_x)
    ag_x_mxfp8 = (ag_xq_ref.float().view(t_local * world_size, hidden // 32, 32) *
                  torch.exp2(ag_xs_ref.float() - 127.0).unsqueeze(-1)).view(t_local * world_size, hidden)
    offset = rank * local_e
    for t in range(t_local * world_size):
        xt_fp32 = ag_x[t : t + 1].float()
        xt_mx = ag_x_mxfp8[t : t + 1]
        for r in range(top_k):
            e = int(ag_ids[t, r]) - offset
            if 0 <= e < local_e:
                gu = xt_fp32 @ w13_refs[e].T
                sw = F.silu(gu[:, :inter]) * gu[:, inter:]
                dn = sw @ w2_refs[e].T
                local_comb_fp32[t] += dn.squeeze(0) * ag_wts[t, r]

                gu_m = xt_mx @ w13_refs[e].T
                sw_m = F.silu(gu_m[:, :inter]) * gu_m[:, inter:]
                iq, is_ = mxfp8.quantize_reference(sw_m)
                sw_m_deq = (iq.float().view(1, inter // 32, 32) * torch.exp2(is_.float() - 127.0).unsqueeze(-1)).view(1, inter)
                dn_m = sw_m_deq @ w2_refs[e].T
                local_comb_mxfp8[t] += dn_m.squeeze(0) * ag_wts[t, r]
    ref_fp32 = torch.empty((t_local, hidden), dtype=torch.bfloat16, device=device)
    ref_mxfp8 = torch.empty((t_local, hidden), dtype=torch.bfloat16, device=device)
    dist.reduce_scatter_tensor(ref_fp32, local_comb_fp32.to(torch.bfloat16))
    dist.reduce_scatter_tensor(ref_mxfp8, local_comb_mxfp8.to(torch.bfloat16))

    for transport, w13_use in [
        ("ag_rs_mxfp8", w13_mx),
        ("a2a_mxfp8", w13_mx),
        ("ag_rs_g128", w13_g128),
    ]:
        exec_ep = PCIeEPExecutor(
            dist.group.WORLD, local_e, hidden, inter, top_k,
            transport=transport, max_tokens_per_rank=64, device=device,
        )
        out = exec_ep.forward(x, topk_ids, topk_weights, w13_use, w2_ex)
        rel_fp32 = (out.float() - ref_fp32.float()).norm() / ref_fp32.float().norm().clamp_min(1e-6)
        assert rel_fp32 < 0.06, f"rank={rank} transport={transport}: rel_fp32={rel_fp32:.5f}"
        rel_q_str = ""
        if transport in ("ag_rs_mxfp8", "a2a_mxfp8"):
            rel_q = (out.float() - ref_mxfp8.float()).norm() / ref_mxfp8.float().norm().clamp_min(1e-6)
            assert rel_q < 0.015, f"rank={rank} transport={transport}: rel_mxfp8_exact={rel_q:.5f}"
            rel_q_str = f", rel_vs_exact_mxfp8={rel_q:.5f}"

        # Also test CUDA Graph capture/replay on ag_rs_mxfp8!
        if transport == "ag_rs_mxfp8":
            out_g = torch.empty_like(out)
            # Warmup before capture
            exec_ep.forward(x, topk_ids, topk_weights, w13_use, w2_ex, out=out_g)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                exec_ep.forward(x, topk_ids, topk_weights, w13_use, w2_ex, out=out_g)
            torch.cuda.synchronize()
            out_g.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.allclose(out_g, out, atol=1e-2, rtol=1e-2), f"rank={rank}: CUDA graph replay mismatch"

        if rank == 0:
            print(f"[PASS] EP{world_size} {transport:<12}: rel_vs_fp32={rel_fp32:.5f}{rel_q_str}" +
                  (" (+ CUDA Graph OK)" if transport == "ag_rs_mxfp8" else ""))
    dist.barrier()


def bench_glm53_ep8(rank: int, world_size: int):
    """Benchmark real GLM-5.3 EP8 MoE layer (E=256, local_e=32, H=6144, I=2048, top_k=8) on 8x RTX 6000D."""
    device = torch.device("cuda", rank)
    local_e, hidden, inter, top_k = 32, 6144, 2048, 8
    global_e = local_e * world_size

    torch.manual_seed(3000 + rank)
    p13_l, s13_l, g13_l = [], [], []
    p2_l, s2_l, g2_l = [], [], []
    for _ in range(local_e):
        w13 = torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device=device) * 0.4
        p, s, g = nvfp4.quantize(w13)
        p13_l.append(p); s13_l.append(s); g13_l.append(g)
        w2 = torch.randn(hidden, inter, dtype=torch.bfloat16, device=device) * 0.4
        p, s, g = nvfp4.quantize(w2)
        p2_l.append(p); s2_l.append(s); g2_l.append(g)

    p13_64, s13_64 = nvfp4.interleave_gate_up_raw(torch.stack(p13_l), torch.stack(s13_l), block=64)
    w13_mx = _prepare_block_experts(p13_64, s13_64, torch.cat(g13_l))
    w2_ex = _prepare_block_experts(torch.stack(p2_l), torch.stack(s2_l), torch.cat(g2_l))

    exec_ag = PCIeEPExecutor(
        dist.group.WORLD, local_e, hidden, inter, top_k,
        transport="ag_rs_mxfp8", max_tokens_per_rank=256, device=device,
    )
    exec_a2a = PCIeEPExecutor(
        dist.group.WORLD, local_e, hidden, inter, top_k,
        transport="a2a_mxfp8", max_tokens_per_rank=256, device=device,
    )

    if rank == 0:
        print(f"\n=== 8-GPU GLM-5.3 EP{world_size} MoE Layer (local_e={local_e}, H={hidden}, I={inter}, top_k={top_k}) ===")
        print(f"{'T/rank':>6} | {'T_glob':>6} | {'ag_rs_mxfp8 (Graph) us':>22} | {'a2a_mxfp8 (Eager) us':>20}")
        print("-" * 64)

    for t_local in (1, 4, 8, 16, 32, 64, 128, 256, 512):
        torch.manual_seed(4000 + rank * 100 + t_local)
        x = torch.randn(t_local, hidden, dtype=torch.bfloat16, device=device)
        # Uniform balanced routing across all 256 experts
        ids = ((torch.arange(t_local * top_k, device=device) + rank * 37) % global_e).view(t_local, top_k).to(torch.int32)
        wts = torch.full((t_local, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        out = torch.empty_like(x)

        use_g = t_local <= 256
        us_ag = _measure_ep8_us(
            lambda: exec_ag.forward(x, ids, wts, w13_mx, w2_ex, out=out),
            use_graph=use_g, warmup=5, iters=25,
        )
        us_a2a = _measure_ep8_us(
            lambda: exec_a2a.forward(x, ids, wts, w13_mx, w2_ex, out=out),
            use_graph=False, warmup=5, iters=25,
        )
        if rank == 0:
            tag = "Graph" if use_g else "Eager"
            print(f"{t_local:>6} | {t_local * world_size:>6} | {us_ag:>16.1f} ({tag}) | {us_a2a:>20.1f}")
    dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    try:
        test_correctness(rank, world_size)
        if args.bench:
            bench_glm53_ep8(rank, world_size)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
