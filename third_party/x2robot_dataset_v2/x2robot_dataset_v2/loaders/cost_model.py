"""Pluggable per-sample cost model for packed-bin load balancing.

The packing greedy scores samples by a *cost* instead of raw token length so the
concurrent bins consumed by different DP groups end up with roughly equal COMPUTE
(minimising the straggler), not just equal padding. A bin's cost is additive over
its samples: ``bin_cost = b0(const) + sum_i cost(sample_i)`` -- the per-bin
constant ``b0`` (e.g. the padded-to-cutoff MLP) is identical for every bin and
cancels when balancing, so a CostModel only returns the per-sample part ``c_i``.

``uniform`` (the default) returns ``token_len`` -> ``sum(c_i) == sum(token_len)``
-> scoring by cost is byte-identical to the current padding-minimising packing.
Turning on balancing is therefore a config change with a zero-risk default.

Register model families the same way epilogues register (``@register_cost_model``);
the loader looks one up by name and feeds it the per-sample ``_cost_features``
that the epilogue's ``materialize_sample`` emits.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

COST_MODEL_REGISTRY: Dict[str, type] = {}


def register_cost_model(name: str):
    def deco(cls: type) -> type:
        if name in COST_MODEL_REGISTRY and COST_MODEL_REGISTRY[name] is not cls:
            raise ValueError(f"cost_model {name!r} already registered")
        COST_MODEL_REGISTRY[name] = cls
        return cls

    return deco


def get_cost_model(name: str, **kwargs: Any) -> "CostModel":
    if name not in COST_MODEL_REGISTRY:
        raise KeyError(
            f"unknown cost_model {name!r}; registered: {sorted(COST_MODEL_REGISTRY)}"
        )
    return COST_MODEL_REGISTRY[name](**kwargs)


def _f(feat: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    """First present key -> float (features may carry either 'token_len' or 'len')."""
    for k in keys:
        if k in feat and feat[k] is not None:
            return float(feat[k])
    return float(default)


class CostModel:
    """Per-sample scalar cost ``c_i``. ``bin_cost = b0 + sum_i c_i`` (b0 cancels)."""

    def cost(self, feat: Mapping[str, Any]) -> float:
        raise NotImplementedError

    def calibrate(self, profiled: Mapping[str, Any]) -> None:
        """Optionally fit coefficients from profiler output. No-op by default."""
        return None


@register_cost_model("uniform")
class UniformCost(CostModel):
    """``c_i = token_len`` -> balancing on cost == the existing padding-min packing.

    This is the default: it makes ``sum(c_i)`` equal to ``sum(token_len)``, so the
    cost-aware selection degenerates exactly to "fill the bin to cutoff". Zero risk.
    """

    def cost(self, feat: Mapping[str, Any]) -> float:
        return _f(feat, "token_len", "len")


@register_cost_model("vla_analytical")
class VLAAnalyticalCost(CostModel):
    """Analytical VLA per-sample cost (theoretical form + measured coefficients).

    ``c_i = b1 * L_i^2 / sp   (full-attention, quadratic in per-sample length)``
    ``   + b2 * n_img         (ViT / vision tower -- the measured driver)``
    ``   + b3 * n_action      (flow / action expert)``
    ``   + b4                 (per-sample block-diagonal mask + launch overhead)``

    The per-bin constant (padded-8192 MLP) is dropped: it is identical across bins
    and cancels when balancing. Defaults reflect a DP3/SP2 measurement:
    ViT dominates at ~9.4 ms/image, the quadratic-attention term washes out
    (b1~0). ``calibrate`` overrides any coefficient from profiler output.
    """

    def __init__(
        self,
        sp_degree: int = 1,
        b1: float = 0.0,     # quadratic attention (ΣLᵢ²/sp) -- negligible in the reference mix
        b2: float = 9.4,     # per-image ViT cost (ms), measured
        b3: float = 0.0,     # per-action-row cost
        b4: float = 0.0,     # per-sample fixed overhead
    ) -> None:
        self.sp = max(1, int(sp_degree))
        self.b1 = float(b1)
        self.b2 = float(b2)
        self.b3 = float(b3)
        self.b4 = float(b4)

    def cost(self, feat: Mapping[str, Any]) -> float:
        length = _f(feat, "len", "token_len")
        return (
            self.b1 * length * length / self.sp
            + self.b2 * _f(feat, "n_img", "n_images")
            + self.b3 * _f(feat, "n_action", "n_action_rows")
            + self.b4
        )

    def calibrate(self, profiled: Mapping[str, Any]) -> None:
        for k in ("b1", "b2", "b3", "b4"):
            if k in profiled and profiled[k] is not None:
                setattr(self, k, float(profiled[k]))
