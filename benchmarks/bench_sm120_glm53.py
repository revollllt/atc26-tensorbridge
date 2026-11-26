"""SM120 (RTX 6000D) GLM-5.3 Dense & EP8 MoE microbenchmark (true L2-rotated CUDA Graph, zero subtraction noise)."""

from __future__ import annotations

import argparse
import dataclasses

import torch

import tensorbridge
from tensorbridge import experimental
from tensorbridge.jit import runtime
from tensorbridge.jit.codegen import GemmConfig
from tensorbridge.quant import fp8, mxfp8, nvfp4


def _prepare_experts_block(packed: torch.Tensor, scale: torch.Tensor, gs: torch.Tensor) -> nvfp4.NVFP4Experts:
    ex = nvfp4.prepare_experts(packed, scale, gs, bridge="exact")
    e, g, n = ex.scale.shape
    return dataclasses.replace(ex, scale=ex.scale.view(e, g // 8, 8, n).permute(0, 1, 3, 2).contiguous())


def _measure_l2_rotated_us(fns: list, *, warmup: int = 4, iters: int = 30) -> float:
    """Capture all `len(fns)` rotated buffer invocations in one CUDA Graph and return per-call median µs."""
    n_rot = len(fns)
    for fn in fns:
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for fn in fns:
            fn()
    torch.cuda.synchronize()

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        g.replay()
        ed.record()
        torch.cuda.synchronize()
        times.append(st.elapsed_time(ed) * 1e3 / n_rot)
    times.sort()
    return times[len(times) // 2]


def measure_dram_bw():
    nbytes = 512 * 1024 * 1024
    src = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    us = _measure_l2_rotated_us([lambda: dst.copy_(src)], warmup=5, iters=20)
    bw = (2.0 * nbytes) / (us * 1e-6) / 1e9
    print(f"Roofline DRAM copy (512 MB R+W): {us:.1f} us -> {bw:.1f} GB/s")


def bench_dense(n: int = 4096, k: int = 6144, ms: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 512, 2048, 4096)):
    print(f"\n=== SM120 Dense GEMM (N={n}, K={k}) [L2-rotated CUDA Graph, >256 MB] ===")
    weight_bytes = int(n * k * 0.5 + n * (k // 16))
    n_rot = max(2, (280 * 1024 * 1024 + weight_bytes - 1) // weight_bytes)
    w_bf16 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.5
    packed, w_scale, gs = nvfp4.quantize(w_bf16)
    base_w = experimental.prepare(packed, w_scale, gs, bridge="exact")
    weights = [
        dataclasses.replace(
            base_w,
            weight=base_w.weight.clone(),
            scale=base_w.scale.clone(),
            global_scale=base_w.global_scale.clone(),
            locks=torch.zeros_like(base_w.locks),
        )
        for _ in range(n_rot)
    ]

    print(f"(n_rot={n_rot}, {n_rot * weight_bytes / 1e6:.0f} MB weights rotated)")
    print(f"{'M':>6} | {'Mode':<8} | {'Config':<36} | {'us':>8} | {'TFLOPS':>7} | {'BW GB/s':>8}")
    print("-" * 88)
    for m in ms:
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        a_mx, s_mx = mxfp8.quantize(x)
        outs = [torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(n_rot)]

        cands = [tensorbridge.select_config(m, n, k, group_scales=True)]
        if m >= 128:
            cands.extend([
                GemmConfig(block_m=64, num_stages=0, use_stream_k=False, block_k=128, block_n=128, ctas_per_sm=1, math_warpgroups=2),
                GemmConfig(block_m=128, num_stages=0, use_stream_k=False, block_k=128, block_n=128, ctas_per_sm=1, math_warpgroups=2),
                GemmConfig(block_m=64, num_stages=0, use_stream_k=False, block_k=128, block_n=256, ctas_per_sm=1, math_warpgroups=2),
                GemmConfig(block_m=64, num_stages=0, use_stream_k=True, block_k=128, block_n=128, ctas_per_sm=1, math_warpgroups=2),
            ])
        elif m <= 64:
            bm = max(8, ((m + 7) // 8) * 8)
            cands.extend([
                GemmConfig(block_m=bm, num_stages=0, use_stream_k=True, block_k=128, block_n=128, ctas_per_sm=2 if bm <= 32 else 1, math_warpgroups=1),
                GemmConfig(block_m=bm, num_stages=0, use_stream_k=True, block_k=128, block_n=128, ctas_per_sm=2 if bm <= 32 else 1, math_warpgroups=2),
            ])

        best_us = 1e18
        best_cfg = None
        seen = set()
        for cfg in cands:
            if cfg in seen:
                continue
            seen.add(cfg)
            try:
                fns = [
                    (lambda w=weights[i], o=outs[i], c=cfg: tensorbridge.mxfp8_nvfp4_gemm(a_mx, s_mx, w, out=o, config=c))
                    for i in range(n_rot)
                ]
                us = _measure_l2_rotated_us(fns)
                if us < best_us:
                    best_us, best_cfg = us, cfg
            except Exception:
                pass
        flops = 2.0 * m * n * k
        total_bytes = weight_bytes + m * k + m * (k // 32) + m * n * 2
        tflops = flops / (best_us * 1e-6) / 1e12
        bw = total_bytes / (best_us * 1e-6) / 1e9
        cstr = f"BM={best_cfg.block_m},BN={best_cfg.block_n},WG={best_cfg.math_warpgroups},C={best_cfg.ctas_per_sm},SK={int(best_cfg.use_stream_k)}"
        print(f"{m:>6} | {'MXFP8':<8} | {cstr:<36} | {best_us:>8.2f} | {tflops:>7.1f} | {bw:>8.1f}")

        a_g, s_g = fp8.quantize_group_128(x)
        cfg_g = tensorbridge.select_config(m, n, k, group_scales=True)
        if cfg_g.block_m > 64:
            cfg_g = dataclasses.replace(cfg_g, block_m=64, num_stages=0)
        fns_g = [
            (lambda w=weights[i], o=outs[i], c=cfg_g: experimental.fp8_nvfp4_group_quant_gemm(a_g, s_g, w, out=o, config=c))
            for i in range(n_rot)
        ]
        us_g = _measure_l2_rotated_us(fns_g)
        tflops_g = flops / (us_g * 1e-6) / 1e12
        bw_g = total_bytes / (us_g * 1e-6) / 1e9
        cstr_g = f"BM={cfg_g.block_m},BN={cfg_g.block_n},WG={cfg_g.math_warpgroups},C={cfg_g.ctas_per_sm},SK={int(cfg_g.use_stream_k)}"
        print(f"{m:>6} | {'g128':<8} | {cstr_g:<36} | {us_g:>8.2f} | {tflops_g:>7.1f} | {bw_g:>8.1f}")


def bench_glm53_moe_ep8():
    """GLM-5.3 EP8 local_e=32, H=6144, I=2048, top_k=8 (uniform routing, L2-rotated 2x = 1.36 GB)."""
    local_e, hidden, inter = 32, 6144, 2048
    print(f"\n=== SM120 GLM-5.3 EP8 MoE (local_e={local_e}, H={hidden}, I={inter}) [L2-rotated CUDA Graph] ===")

    p13_l, s13_l, g13_l = [], [], []
    p2_l, s2_l, g2_l = [], [], []
    for _ in range(local_e):
        w13 = torch.randn(2 * inter, hidden, dtype=torch.bfloat16, device="cuda") * 0.4
        p, s, g = nvfp4.quantize(w13)
        p13_l.append(p); s13_l.append(s); g13_l.append(g)
        w2 = torch.randn(hidden, inter, dtype=torch.bfloat16, device="cuda") * 0.4
        p, s, g = nvfp4.quantize(w2)
        p2_l.append(p); s2_l.append(s); g2_l.append(g)

    p13_64, s13_64 = nvfp4.interleave_gate_up_raw(torch.stack(p13_l), torch.stack(s13_l), block=64)
    w13_base = _prepare_experts_block(p13_64, s13_64, torch.cat(g13_l))
    w2_base = _prepare_experts_block(torch.stack(p2_l), torch.stack(s2_l), torch.cat(g2_l))

    # 2 copies = 906 MB (w13) + 453 MB (w2) >> 112 MB L2
    w13s = [dataclasses.replace(w13_base, weight=w13_base.weight.clone(), scale=w13_base.scale.clone()) for _ in range(2)]
    w2s = [dataclasses.replace(w2_base, weight=w2_base.weight.clone(), scale=w2_base.scale.clone()) for _ in range(2)]
    w13_bytes = local_e * (2 * inter) * hidden * 0.5625
    w2_bytes = local_e * hidden * inter * 0.5625

    print(f"{'Rows':>6} | {'Avg/E':>6} | {'GU+Swi us':>10} | {'GU TF':>6} | {'GU GB/s':>7} | {'DN us':>8} | {'DN TF':>6} | {'DN GB/s':>7} | {'Tot us':>8}")
    print("-" * 88)
    for rows in (8, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        base = rows // local_e
        rem = rows % local_e
        counts = torch.tensor([base + (1 if e < rem else 0) for e in range(local_e)], dtype=torch.int64, device="cuda")
        offsets = torch.zeros(local_e + 1, dtype=torch.int64, device="cuda")
        offsets[1:] = counts.cumsum(0)
        routing = tensorbridge.ContiguousRouting(offsets)

        x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
        a, a_scale = mxfp8.quantize(x)
        inter_fp8 = torch.empty((rows, inter), dtype=torch.float8_e4m3fn, device="cuda")
        inter_scale = torch.empty((rows, inter // 32), dtype=torch.uint8, device="cuda")
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")

        avg_m = rows / local_e
        if avg_m <= 64:
            # Decode / medium batch: fused BN=128 4-warp GateUp + SwiGLU + MXFP8 (zero BF16 HBM round-trip)
            bm_gu = 8 if avg_m <= 8 else (16 if avg_m <= 16 else (32 if avg_m <= 32 else 64))
            cfg_gu = GemmConfig(
                block_m=bm_gu, num_stages=0, block_k=128, block_n=128,
                ctas_per_sm=2 if bm_gu <= 32 else 1, math_warpgroups=1,
            )
            us_gu = _measure_l2_rotated_us([
                (lambda w=w13s[i]: tensorbridge.mxfp8_nvfp4_grouped_gemm_swiglu(
                    a, a_scale, w, routing, rows, out_fp8=inter_fp8, out_scale=inter_scale, config=cfg_gu,
                ))
                for i in range(2)
            ])
        else:
            # Large Prefill (Avg/E > 64): adaptive unfused BM=128 BN=128 WG=2 GateUp on the SAME 64-interleaved
            # weight copy (1 weight read + 8 math warps) + fused interleaved SwiGLU + ModelOpt MXFP8 quant!
            gu_bf16 = torch.empty((rows, 2 * inter), dtype=torch.bfloat16, device="cuda")
            cfg_gu = GemmConfig(
                block_m=128, num_stages=0, block_k=128, block_n=128, ctas_per_sm=1, math_warpgroups=2,
            )
            def _run_prefill_gu(w):
                tensorbridge.mxfp8_nvfp4_grouped_gemm(a, a_scale, w, routing, rows, out=gu_bf16, config=cfg_gu)
                mxfp8.quantize_moe(gu_bf16, activation=True, out=(inter_fp8, inter_scale), interleaved_block=64)
            us_gu = _measure_l2_rotated_us([(lambda w=w13s[i]: _run_prefill_gu(w)) for i in range(2)])
        us_dn = _measure_l2_rotated_us([
            (lambda w=w2s[i]: tensorbridge.mxfp8_nvfp4_grouped_gemm(
                inter_fp8, inter_scale, w, routing, rows, out=out,
            ))
            for i in range(2)
        ])
        active_e = min(local_e, rows)
        gu_tf = (2.0 * rows * (2 * inter) * hidden) / (us_gu * 1e-6) / 1e12
        dn_tf = (2.0 * rows * hidden * inter) / (us_dn * 1e-6) / 1e12
        gu_bw = (w13_bytes * active_e / local_e) / (us_gu * 1e-6) / 1e9
        dn_bw = (w2_bytes * active_e / local_e) / (us_dn * 1e-6) / 1e9
        print(f"{rows:>6} | {avg_m:>6.1f} | {us_gu:>10.2f} | {gu_tf:>6.1f} | {gu_bw:>7.0f} | {us_dn:>8.2f} | {dn_tf:>6.1f} | {dn_bw:>7.0f} | {us_gu + us_dn:>8.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["all", "dense", "moe"], default="all")
    args = p.parse_args()
    print("GPU:", torch.cuda.get_device_name(0), "SMs:", runtime.get_num_sms(0))
    measure_dram_bw()
    if args.only in ("all", "dense"):
        bench_dense()
    if args.only in ("all", "moe"):
        bench_glm53_moe_ep8()
