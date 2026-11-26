"""Lightweight SGLang (`sm120-dev`) integration for TensorBridge SM120 W4A8 MoE.

Supports:
  1. `modelopt_mixed` (e.g. `/data/models/GLM-5.3-NVFP4-MXFP8-attn-se` — only intercepts NVFP4 routed experts,
     leaving MXFP8 attention and shared experts completely untouched).
  2. `modelopt_fp4` (pre-quantized NVFP4 checkpoints).
  3. Block-128 FP8 checkpoints (on-the-fly GPU conversion to NVFP4 via `mse_7ulp`).

Activation quantization defaults to ModelOpt MXFP8 on SM120 (`TENSORBRIDGE_SGLANG_QUANT=mxfp8`),
or g128 FP8 (`TENSORBRIDGE_SGLANG_QUANT=g128`).
"""

from tensorbridge.sglang.register import register

__all__ = ["register"]
