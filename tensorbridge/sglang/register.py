"""One-call idempotent registration of TensorBridge into SGLang's MoE runner registry."""

from __future__ import annotations

_REGISTERED = False


def register() -> None:
    """Register the `tensorbridge` `DispatchMoeRunnerCore` with SGLang (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from sglang.srt.layers.moe.moe_runner.runner import register_moe_runner_core
    from tensorbridge.sglang.moe_runner import _make_runner_core_class

    runner_cls = _make_runner_core_class()
    try:
        register_moe_runner_core("tensorbridge", runner_cls)
    except ValueError:
        pass  # Already registered in this process
    _REGISTERED = True
