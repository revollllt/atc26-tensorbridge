<h1 align="center">TensorBridge</h1>

<p align="center"><strong>TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving</strong></p>

<p align="center">
  <a href="https://doi.org/10.1145/3828523.3857032">ATC&nbsp;’26&nbsp;paper</a> ·
  <a href="https://github.com/revollllt/atc26-tensorbridge/tree/atc26-ae">Artifact</a> ·
  <a href="docs/index.html"><strong>Interactive&nbsp;blog</strong></a> ·
  <a href="#quick-start">Quick&nbsp;start</a> ·
  <a href="#vllm">vLLM</a> ·
  <a href="#performance">Performance</a>
</p>

TensorBridge runs dense and grouped GEMMs on Hopper with **NVFP4 weights** and **FP8 activations**.
Each group of 16 FP4 weights shares an FP8 scale. The bridge targets `round_FP8(weight × scale / 6)`
using integer addition in registers. The global multiplier restores the factor of six.
In this example the group scale is 18, so the normalized factor is exactly 3.

<p align="center">
  <a href="docs/index.html"><img src="docs/images/register-bridge.svg" alt="With an FP8 group scale of 18, the normalized product is 3 × (18 / 6) = 9. SNC separates zero and 0.5. A one-bit carry corrects 8 to 9."></a>
</p>

<p align="center">
  <a href="docs/index.html"><strong>How TensorBridge Turns NVFP4 into FP8 in Registers →</strong></a><br>
  Subnormal conversion (SNC) separates zero from 0.5. A bit packed into each scale corrects FP8 rounding.
</p>

## Quick start

Use a **Hopper GPU** (`sm_90a`), Python 3.12, PyTorch with Triton, CUDA 12.8 or newer, and GCC 11 or newer.
The project was tested with PyTorch 2.13.0. Choose the CUDA extra that matches PyTorch’s CUDA major version.

```bash
git clone https://github.com/revollllt/atc26-tensorbridge.git
cd atc26-tensorbridge
pip install --no-build-isolation ".[cu13]"  # Use .[cu12] for CUDA 12
```

Start with a bias-free linear layer. `from_float` quantizes and prepares the weights once.
The layer quantizes each input row to FP8 and returns BF16 output.

```python
import torch
import tensorbridge as tb

weights = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)  # [N, K]
inputs = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)     # [M, K]

layer = tb.NVFP4Linear.from_float(weights)
output = layer(inputs)  # [16, 8192], BF16
```

The first call builds the C++ launcher and compiles kernels with NVRTC. Subsequent calls reuse the disk cache.
For routed experts, see [grouped GEMM](#grouped-gemm). To serve a checkpoint, see the [vLLM plugin](#vllm).

## Kernels

### Dense GEMM

The lower-level API separates weight preparation from activation quantization. This example reuses
the tensors above and computes one FP32 scale per row of FP8 activations.

```python
from tensorbridge.quant import fp8, nvfp4

prepared = nvfp4.prepare(*nvfp4.quantize(weights))  # Once per layer
activations, scales = fp8.quantize(inputs)           # E4M3 [M, K], FP32 [M, 1]
output = tb.fp8_nvfp4_gemm(activations, scales, prepared, enable_pdl=True)
```

`enable_pdl=True` lets the GEMM launch early when the preceding operation is `fp8.quantize`.
For group-128 activation scales, use [`serving.prepare_linear` and `serving.linear`](tensorbridge/serving.py)
with `input_quant="group_128"`, their default.

<details>
<summary><strong>Checkpoint layout, rounding and scale limits</strong></summary>

For an existing checkpoint, call `nvfp4.prepare(packed, scale, global_scale)` directly.

| Argument | Checkpoint layout |
| --- | --- |
| `packed` | `uint8 [N, K/2]` with two E2M1 codes per byte |
| `scale` | E4M3 `[N, K/16]` with one scale per 16 weights |
| `global_scale` | FP32 `[1]` multiplier for the whole tensor |

ModelOpt stores the multiplier directly. For compressed-tensors, invert the stored global scale before calling `prepare`.

For standard NVFP4 checkpoints, the default `bridge="exact"` targets one E4M3 rounding of
`v × σ / 6`, where `v` is the signed E2M1 value and `σ` is its group scale.
Preparation folds the factor of six into the global multiplier.
Use `bridge="fpma"` for checkpoints quantized with the FPMA approximation in mind.

- Raw scale bytes `0x23–0x7E` give the target round-to-nearest-even result for all eight magnitudes.
- For `0x1C–0x22`, only magnitude 0.5 differs from the reference. [Inspect the CPU check](docs/index.html#matrix).
- Below `0x1C`, preparation zeroes the group. Above `0x7E`, it raises unless `clamp_scale=True` changes the input.

See [weight preparation](tensorbridge/quant/nvfp4.py) and the [register lookup](tensorbridge/include/tensorbridge/dequant/fpma.cuh).

</details>

### Grouped GEMM

Reuse the tensors above to run two experts in one launch. The first expert gets six rows and the
second gets ten. Each expert has its own NVFP4 weights and global multiplier.

```python
expert_weights = weights.view(2, 4096, 4096)  # [E, N, K]
packed, scale, global_scale = nvfp4.quantize_modelopt(expert_weights, bridge="exact")
experts = nvfp4.prepare_experts(packed, scale, global_scale)

offsets = torch.tensor([0, 6, 16], device="cuda", dtype=torch.int64)
routing = tb.ContiguousRouting(offsets)
output = tb.fp8_nvfp4_grouped_gemm(activations, scales, experts, routing, m=16)  # [16, 4096]
```

Choose a [routing object](tensorbridge/gemm.py) to match the input layout.

- `tb.ContiguousRouting(expert_offsets)` uses `int64 [E+1]` offsets into rows grouped by expert.
- `tb.MaskedRouting(expert_counts)` uses `int32 [E]` counts to select the valid prefix of each expert’s fixed-capacity block.
- `tb.IndexedRouting(sorted_ids, expert_ids, num_tokens_padded, block_m, top_k)` takes routes sorted
  and padded per expert, as produced by vLLM’s `moe_align_block_size`.

`m` is a row-count hint for kernel selection. Routing metadata stays on the GPU for CUDA graph replay.
For indexed routing, use the `block_m` returned by `tb.select_config(m, n, k, E, "indexed", top_k=top_k)`.

[MegaMoE](docs/MEGAMOE.md) uses PyTorch symmetric memory and NVLink for single-node expert parallelism
with up to eight ranks. It supports fused GateUp, SwiGLU and FP8 quantization without requiring DeepEP or NVSHMEM.

## vLLM

The vLLM 0.32.0 plugin registers through `vllm.general_plugins`. Install it from the repository root.
Replace `NVFP4_MODEL` or `FP8_MODEL` with a checkpoint path or model ID.

```bash
pip install --no-build-isolation ".[cu13,vllm]"

# Dense linear layers in an existing NVFP4 checkpoint
vllm serve NVFP4_MODEL --dtype bfloat16 \
  --additional-config '{"tensorbridge":{"linear":true}}'

# Routed experts in a block-128 FP8 MoE checkpoint on one NVLink node
vllm serve FP8_MODEL --dtype bfloat16 --data-parallel-size 8 \
  --enable-expert-parallel --all2all-backend allgather_reducescatter \
  --additional-config '{"tensorbridge":{"preset":"tb_nvfp4_megamoe","strict_moe":true}}'
```

Existing NVFP4 checkpoints use their own quantization metadata, including compressed-tensors,
ModelOpt and ModelOptMixed. For block-128 FP8 checkpoints the presets convert only routed experts to
NVFP4 at load time. Attention, dense layers and shared experts stay in FP8. In the second example,
`strict_moe` turns the default fallback warning into an error for unsupported MoE layers.

| Preset | FP8 inputs and routing |
| --- | --- |
| `tb_nvfp4_fp8` | Per token. BF16 all-gather and reduce-scatter with Humming’s grouped pipeline and W4A8 GEMMs. |
| `tb_nvfp4_fp8_g128` | Group of 128. FP8 all-gather and reduce-scatter with fused or interleaved SwiGLU. |
| `tb_nvfp4_megamoe` | Group of 128. NVLink MegaMoE up to 256 tokens per rank by default, then contiguous prefill. |

The default on-load quantizer is `mse_7ulp`. The alternatives are `four_over_six`, `bridge_aware` and `rtn`.
The per-token Humming preset also needs `humming-kernels==0.1.17`.
See the [integration guide](docs/VLLM_MOE.md) for existing NVFP4 experts, dispatch options and checkpoint formats.

## Performance

The [reported GLM-5.3 measurements](docs/MEGAMOE.md) use the 78-layer model on one **8× H20** NVLink node
with CUDA 13.1, PyTorch 2.13.0 and vLLM 0.32.0.
The [benchmark guide](benchmarks/README.md) gives the commands for each experiment.

### Long-context serving

These runs use DP2, TP4, EP8 and an FP8 KV cache. Decode also uses DCP4.

| Workload | Result |
| --- | --- |
| 80K input, 600 output, 6 concurrency levels | MegaMoE had the lowest mean time per output token at all six levels, from **21.72 ms** at concurrency 1 to **36.60 ms** at 40. Aggregate throughput reached **1,010 tokens/s** at 40. |
| 50K–320K input, 0% or 90% prefix cache hit | A TensorBridge group-128 preset had the lowest mean time to first token in **5 of 8** cases. In the other three, the best TensorBridge time was within **0.25%** of Humming MXFP4 group-128. |

For each prefill workload, take the lower mean TTFT of the two TensorBridge group-128 presets.
Compared with Humming NVFP4 (W4A16), this gives **6.7–12.8% lower TTFT** across the eight workloads,
using `1 − min(TTFT_g128, TTFT_megamoe) / TTFT_humming_nvfp4`.
MegaMoE also left **3.25–4.18 GiB** more space for the KV cache than the all-gather and reduce-scatter paths.

![GLM-5.3 prefill time to first token and decode time per output token on eight H20 GPUs](docs/images/h20_glm53_pd_serving.png)

### MoE layer and model quality

For a single EP8 layer with uniform routing and 1–128 tokens per rank, MegaMoE delivered
**1.13–1.81×** speedup over the SGLang MXFP4 MegaMoE implementation and **1.10–1.38×** over its FP8
implementation, using median CUDA graph latency. Humming MXFP4 group-128 was faster at 8, 16 and 32 tokens per rank.

The full-model evaluation used **BF16 KV**. It measures five-shot GSM8K accuracy on 1,319 questions
and WikiText-2 perplexity (PPL) on 141 windows of 2,048 tokens. The four-bit runs used DP8, TP1 and EP8 with `mse_7ulp`.
Native FP8 ran in eager mode at DP1, TP8 and EP8.

| Setup | PPL ↓ | GSM8K ↑ |
| --- | ---: | ---: |
| Native FP8 | 2.8027 | 91.43% |
| Tensor<wbr>Bridge MegaMoE | 2.8610 | 92.04% |
| Tensor<wbr>Bridge group-128 | 2.8596 | 91.13% |
| Humming NVFP4 | 2.8612 | 91.89% |
| Humming MXFP4 group-128 | 2.8973 | 90.30% |

On WikiText-2, the two TensorBridge presets reduced the PPL increase over native FP8 by **38–40%**
relative to Humming MXFP4 group-128. On GSM8K, MegaMoE processed **1,089.5 tokens/s** versus
781.9 for Humming MXFP4 group-128, with a 1.74 percentage point difference in accuracy.

<details>
<summary><strong>EP8 layer, perplexity and single-GPU kernel charts</strong></summary>

![Median EP8 layer latency and WikiText-2 perplexity](docs/images/h20_ep8_megamoe_and_ppl.png)

The single-GPU charts use CUDA graph replay with rotating weight copies to stream from HBM.
The H20 grouped GEMMs use GLM-5.3 expert shapes and the exact bridge.

![H20 GLM-5.3 grouped GEMM throughput](docs/images/h20_ep_glm53_grouped_gemm.png)

| H100 SXM dense FFN | H20 dense FFN |
| --- | --- |
| ![H100 dense GEMM](docs/images/h100_dense8_ffn_6144x7168.png) | ![H20 dense GEMM](docs/images/h20_dense8_ffn_2560x640.png) |

</details>

## Configuration and limits

- **Hardware.** The selection rules cover H100 SXM and H20. Other SM90 devices use the closest profile by SM count with a warning.
- **Shapes.** Dense weights require N divisible by 8 and K divisible by 16. Preparation pads them to multiples of 128. Grouped weights require both N and K divisible by 128.
- **Numerics.** Output is BF16. Dense Stream-K tiles with three or more slices accumulate in arrival order and can vary by a few BF16 ULPs. Data-parallel and grouped GEMMs are deterministic.

<details>
<summary><strong>JIT cache, environment variables and optional autotuning</strong></summary>

The CUDA extras install NVRTC, CUDA headers and `cuda-python`. Without an extra, TensorBridge uses the system toolkit.

- `TENSORBRIDGE_CACHE_DIR` sets the kernel, launcher and tuning cache location. It defaults to `~/.tensorbridge/cache`.
- `TENSORBRIDGE_AUTOTUNE=1` tunes batch sizes captured by the vLLM plugin.
- `TENSORBRIDGE_NUM_SMS` limits the SM count within the current context.

For standalone tuning, pass the batch sizes and the weight dimensions. Candidate compilation uses a spawn process pool.

```python
import tensorbridge as tb

if __name__ == "__main__":
    tb.autotune([1, 2, 4, 8, 16, 32, 64, 128], 8192, 4096)
```

For each batch size, the tuner compares the rule-selected configuration with up to 15 legal neighbors
using streamed weights. A candidate must win every round. Results are cached by device and source version.
Use `tb.autotune_grouped(ms, n, k, num_experts, top_k, layout)` for grouped calls.

</details>

## Repository

- **Hopper kernels** · [Per-token GEMM](tensorbridge/include/tensorbridge/impls/sm90_w4a8_ptoken.cuh) · [Group-128 GEMM](tensorbridge/include/tensorbridge/impls/sm90_w4a8_pgroup.cuh) · [MegaMoE](tensorbridge/include/tensorbridge/impls/sm90_w4a8_megamoe.cuh)
- **Runtime** · [Kernel selection and JIT](tensorbridge/jit/runtime.py) · [Autotuning](tensorbridge/jit/autotune.py) · [NVLink EP](tensorbridge/nvlink_ep.py)
- **Serving** · [vLLM plugin](tensorbridge/vllm/plugin.py) · [MoE presets](tensorbridge/vllm/presets.py) · [Benchmarks and evaluation](benchmarks/README.md)

## Citation

The [ATC ’26 artifact](https://github.com/revollllt/atc26-tensorbridge/tree/atc26-ae)
contains the evaluation scripts and vLLM fork used for the [paper](https://doi.org/10.1145/3828523.3857032).
The [artifact evaluation results](https://sysartifacts.github.io/atc2026/results) cover that release.

```bibtex
@inproceedings{zou2026tensorbridge,
  title     = {{TensorBridge}: Bridging Microscaled {FP4} Weights to {FP8} Tensor Cores for {LLM} Serving},
  author    = {Zou, Jiaxiang and Chen, Yonghao and Meng, Rui and Wu, Ruilong and Chen, Xinyu},
  booktitle = {Proceedings of the 2026 ACM SIGOPS Annual Technical Conference},
  pages     = {1784--1798},
  year      = {2026},
  doi       = {10.1145/3828523.3857032}
}
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and [benchmarks/README.md](benchmarks/README.md#tests)
for tests. TensorBridge is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and the
[vendored dependencies](tensorbridge/third_party/README.md) for the BSD-3-Clause CuTe and CUTLASS 4.8.1 headers.
