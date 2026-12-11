"""Shared MFU result construction for analytical and module-profile paths."""
from __future__ import annotations

import math
from typing import Any, Optional


_REQUIRED_KEYS = ("mfu", "flops_per_step_T")


def _metric_value(value) -> float:
    return float(value.get("mean", 0.0) if isinstance(value, dict) else value or 0.0)


def build_mfu_info(
    *,
    training_flops: float,
    forward_flops: float,
    step_time_seconds: float,
    peak_flops: float,
    flops_scope: str,
) -> Optional[dict[str, Any]]:
    """Return the trainer's MFU mapping, or ``None`` when data is unusable."""
    training_flops = float(training_flops)
    forward_flops = float(forward_flops)
    step_time_seconds = float(step_time_seconds)
    peak_flops = float(peak_flops)
    if (
        training_flops <= 0
        or step_time_seconds <= 0
        or peak_flops <= 0
        or not math.isfinite(training_flops)
        or not math.isfinite(step_time_seconds)
        or not math.isfinite(peak_flops)
    ):
        return None
    return {
        "mfu": training_flops / step_time_seconds / peak_flops,
        "flops_per_step_T": training_flops / 1e12,
        "flops_forward_T": forward_flops / 1e12,
        "total_flops": training_flops,
        "step_time_s": step_time_seconds,
        "flops_scope": flops_scope,
    }


def normalize_mfu_info(value: Any) -> Optional[dict[str, Any]]:
    """Reject missing/invalid legacy adapter results instead of raising KeyError."""
    if not isinstance(value, dict):
        return None
    if any(key not in value for key in _REQUIRED_KEYS):
        return None
    try:
        mfu = float(value["mfu"])
        flops = float(value["flops_per_step_T"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(mfu) or not math.isfinite(flops) or mfu < 0 or flops <= 0:
        return None
    return value


def mfu_info_from_module_payload(payload: dict) -> Optional[dict[str, Any]]:
    """Translate ModulePerformanceProfiler's public totals to the MFU mapping.

    Compiled models may have no forward hooks. In that case the backward hook's
    measured FLOPs are the only reliable source and use the documented 1.5x
    backward estimate instead of producing a misleading zero-MFU result.
    """
    if not isinstance(payload, dict):
        return None
    totals = payload.get("totals") or {}
    training = float(totals.get("training_flops_estimated", 0.0) or 0.0)
    forward = float(totals.get("forward_flops", 0.0) or 0.0)
    step_time = float(totals.get("step_time_s", 0.0) or 0.0)
    peak = float(payload.get("peak_tflops", 0.0) or 0.0) * 1e12
    scope = str(
        totals.get(
            "flops_scope", "3x_forward_plus_measured_recompute_estimate"
        )
    )
    backward = sum(
        _metric_value(item.get("backward_flops_estimated"))
        for item in (payload.get("modules") or {}).values()
    )
    compiled_forward_hidden = any(
        _metric_value(item.get("forward_calls")) == 0.0
        and _metric_value(item.get("backward_calls")) > 0.0
        for item in (payload.get("modules") or {}).values()
    )
    if training <= 0 or (compiled_forward_hidden and backward > 0):
        if backward > 0:
            training = 1.5 * backward
            forward = 0.0
            scope = "1.5x_backward_hook_estimate"
    return build_mfu_info(
        training_flops=training,
        forward_flops=forward,
        step_time_seconds=step_time,
        peak_flops=peak,
        flops_scope=scope,
    )


def resolve_mfu_info(adapter, model, step_time_seconds: float, module_payload=None):
    """Prefer public module telemetry, then fall back to an adapter's analytical MFU."""
    if module_payload is not None:
        info = mfu_info_from_module_payload(module_payload)
        if info is not None:
            return info
    compute = getattr(adapter, "compute_mfu", None)
    if compute is None:
        return None
    return normalize_mfu_info(compute(model, step_time_seconds))
