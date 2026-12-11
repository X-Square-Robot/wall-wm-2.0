"""Sampled, model-agnostic module performance telemetry.

The common profiler owns hooks, events, aggregation and metric names. Model
adapters own module selection and FLOPs estimates. No hook runs unless the
current optimizer step is sampled, and no distributed collective is issued
outside ``collect``.
"""

from __future__ import annotations

import json
import math
import time
import weakref
from functools import wraps
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

import torch
import torch.distributed as dist
from torch import nn


FlopFn = Callable[[nn.Module, tuple, dict, Any], float]


@dataclass(frozen=True)
class ModulePerformanceSpec:
    """A named module group. Multiple modules are aggregated into one metric."""

    name: str
    modules: tuple[nn.Module, ...]
    flops_fn: Optional[FlopFn] = None
    flops_scope: str = "timing_only"
    backward: bool = True
    nested: bool = False
    method_name: Optional[str] = None

    def __post_init__(self):
        if not self.name or any(c in self.name for c in " /\t\n"):
            raise ValueError(f"Invalid module performance name: {self.name!r}")
        if self.method_name is not None and self.backward:
            raise ValueError("Method profiling requires backward=False")


@dataclass
class _CallRecord:
    module_id: int
    forward_start: Any
    forward_end: Any = None
    backward_start: Any = None
    backward_end: Any = None
    forward_flops: float = 0.0
    recompute: bool = False


@dataclass
class _GroupState:
    spec: ModulePerformanceSpec
    records: list[_CallRecord] = field(default_factory=list)


_LINEAR_WEIGHT_CACHE = weakref.WeakKeyDictionary()


def linear_weight_count(module: nn.Module) -> int:
    """Return unique nn.Linear weight elements, cached per module lifetime."""

    try:
        return _LINEAR_WEIGHT_CACHE[module]
    except KeyError:
        value = sum(
            child.weight.numel()
            for child in module.modules()
            if isinstance(child, nn.Linear) and child.weight is not None
        )
        _LINEAR_WEIGHT_CACHE[module] = value
        return value


def tensor_rows(value: Any) -> int:
    """Number of leading token rows for a [..., hidden] activation."""

    if not torch.is_tensor(value) or value.ndim < 2:
        return 0
    return math.prod(int(v) for v in value.shape[:-1])


def linear_flops(module: nn.Module, rows: int) -> float:
    return float(2 * int(rows) * linear_weight_count(module))


def first_tensor(values: Iterable[Any]) -> Optional[torch.Tensor]:
    for value in values:
        if torch.is_tensor(value):
            return value
    return None


class ModulePerformanceProfiler:
    """Own sampled forward/backward hooks for a set of model-owned specs."""

    def __init__(
        self,
        specs: Iterable[ModulePerformanceSpec],
        *,
        device,
        interval_steps: int = 50,
        first_step: int = 0,
        include_backward: bool = True,
        aggregate_ranks: bool = True,
        max_modules: int = 64,
        peak_flops: float,
        gpu_name: str = "",
        logger=None,
    ):
        if interval_steps <= 0:
            raise ValueError("module_metrics_interval_steps must be positive")
        if first_step < 0 or max_modules <= 0:
            raise ValueError("module metric first_step/max_modules are invalid")
        self.device = torch.device(device)
        self.interval_steps = int(interval_steps)
        self.first_step = int(first_step)
        self.include_backward = bool(include_backward)
        self.aggregate_ranks = bool(aggregate_ranks)
        self.peak_flops = float(peak_flops)
        self.gpu_name = gpu_name
        self.logger = logger
        self.active = False
        self.in_backward = False
        self.step = None
        self._handles = []
        self._method_restores = []
        self._groups: dict[str, _GroupState] = {}
        self._errors = set()
        module_count = 0
        for spec in specs:
            if not spec.modules:
                continue
            if spec.name in self._groups:
                raise ValueError(f"Duplicate module performance spec: {spec.name}")
            module_count += len(spec.modules)
            if module_count > max_modules:
                raise ValueError(
                    f"module_metrics_max_modules={max_modules} is too small for "
                    f"the adapter's {module_count} registered modules"
                )
            state = _GroupState(spec)
            self._groups[spec.name] = state
            for module in spec.modules:
                self._register(state, module)
        self.registered_modules = module_count

    @property
    def group_names(self) -> tuple[str, ...]:
        return tuple(self._groups)

    def _mark(self):
        if self.device.type == "cuda":
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            return event
        return time.perf_counter()

    @staticmethod
    def _elapsed_seconds(start, end) -> Optional[float]:
        if start is None or end is None:
            return None
        if isinstance(start, float):
            return max(0.0, end - start)
        try:
            return max(0.0, start.elapsed_time(end) * 1e-3)
        except (RuntimeError, ValueError):
            return None

    def _register(self, state: _GroupState, module: nn.Module) -> None:
        if state.spec.method_name is not None:
            self._register_method(state, module, state.spec.method_name)
            return

        def forward_pre(mod, args, kwargs):
            if self.active:
                state.records.append(
                    _CallRecord(
                        id(mod), self._mark(),
                        recompute=self.in_backward and state.spec.backward,
                    )
                )

        def forward_post(mod, args, kwargs, output):
            if not self.active:
                return
            record = self._find_record(state, mod, require_forward_end=False)
            if record is None:
                return
            record.forward_end = self._mark()
            if state.spec.flops_fn is not None:
                try:
                    record.forward_flops = max(
                        0.0, float(state.spec.flops_fn(mod, args, kwargs, output))
                    )
                except Exception as exc:  # Metrics must not corrupt training.
                    key = (state.spec.name, type(exc).__name__, str(exc))
                    if key not in self._errors:
                        self._errors.add(key)
                        if self.logger is not None:
                            self.logger.warning(
                                "[ModulePerf] FLOPs provider failed for %s: %s: %s",
                                state.spec.name, type(exc).__name__, exc,
                            )

        self._handles.append(
            module.register_forward_pre_hook(forward_pre, with_kwargs=True)
        )
        self._handles.append(
            module.register_forward_hook(forward_post, with_kwargs=True)
        )
        if not (self.include_backward and state.spec.backward):
            return

        def backward_pre(mod, grad_output):
            if not self.active:
                return
            record = self._find_record(
                state, mod, require_forward_end=True, require_backward_start=False,
                include_recompute=False,
            )
            if record is not None:
                record.backward_start = self._mark()

        def backward_post(mod, grad_input, grad_output):
            if not self.active:
                return
            record = self._find_record(
                state, mod, require_forward_end=True, require_backward_start=True,
                include_recompute=False,
            )
            if record is not None:
                record.backward_end = self._mark()

        self._handles.append(module.register_full_backward_pre_hook(backward_pre))
        self._handles.append(module.register_full_backward_hook(backward_post))

    def _register_method(
        self, state: _GroupState, owner: nn.Module, method_name: str
    ) -> None:
        original = getattr(owner, method_name, None)
        if not callable(original):
            raise AttributeError(
                f"{type(owner).__name__} has no callable {method_name}"
            )
        missing = object()
        original_instance_value = owner.__dict__.get(method_name, missing)

        @wraps(original)
        def timed(*args, **kwargs):
            if not self.active:
                return original(*args, **kwargs)
            record = _CallRecord(id(owner), self._mark())
            state.records.append(record)
            output = original(*args, **kwargs)
            record.forward_end = self._mark()
            if state.spec.flops_fn is not None:
                try:
                    record.forward_flops = max(
                        0.0,
                        float(state.spec.flops_fn(owner, args, kwargs, output)),
                    )
                except Exception as exc:
                    key = (state.spec.name, type(exc).__name__, str(exc))
                    if key not in self._errors:
                        self._errors.add(key)
                        if self.logger is not None:
                            self.logger.warning(
                                "[ModulePerf] FLOPs provider failed for %s: %s: %s",
                                state.spec.name, type(exc).__name__, exc,
                            )
            return output

        setattr(owner, method_name, timed)
        self._method_restores.append(
            (owner, method_name, original_instance_value, missing)
        )

    @staticmethod
    def _find_record(
        state: _GroupState,
        module: nn.Module,
        *,
        require_forward_end: bool = False,
        require_backward_start: Optional[bool] = None,
        include_recompute: bool = True,
    ) -> Optional[_CallRecord]:
        for record in reversed(state.records):
            if record.module_id != id(module):
                continue
            if not include_recompute and record.recompute:
                continue
            if require_forward_end and record.forward_end is None:
                continue
            if require_backward_start is False and record.backward_start is not None:
                continue
            if require_backward_start is True and record.backward_start is None:
                continue
            return record
        return None

    def begin(self, step: int) -> bool:
        self.step = int(step)
        self.in_backward = False
        self.active = bool(
            self._groups
            and self.step >= self.first_step
            and (self.step - self.first_step) % self.interval_steps == 0
        )
        return self.active

    def start_backward(self):
        if self.active:
            self.in_backward = True

    def _local_metrics(self) -> dict[str, dict]:
        result = {}
        for name, state in self._groups.items():
            forward_s = backward_s = 0.0
            recompute_s = 0.0
            forward_calls = backward_calls = recompute_calls = 0
            forward_flops = 0.0
            recompute_flops = 0.0
            backward_forward_flops = 0.0
            for record in state.records:
                elapsed = self._elapsed_seconds(
                    record.forward_start, record.forward_end
                )
                if elapsed is not None:
                    if record.recompute:
                        recompute_s += elapsed
                        recompute_calls += 1
                        recompute_flops += record.forward_flops
                    else:
                        forward_s += elapsed
                        forward_calls += 1
                        forward_flops += record.forward_flops
                elapsed = self._elapsed_seconds(
                    record.backward_start, record.backward_end
                )
                if elapsed is not None:
                    backward_s += elapsed
                    backward_calls += 1
                    backward_forward_flops += record.forward_flops
            backward_flops = (
                2.0 * backward_forward_flops + recompute_flops
                if backward_calls else 0.0
            )
            item = {
                "forward_calls": forward_calls,
                "backward_calls": backward_calls,
                "recompute_calls": recompute_calls,
                "forward_ms": forward_s * 1e3,
                "backward_ms": backward_s * 1e3,
                "recompute_ms": recompute_s * 1e3,
                "forward_flops": forward_flops,
                "recompute_flops": recompute_flops,
                "backward_flops_estimated": backward_flops,
                "forward_tflops": (
                    forward_flops / forward_s / 1e12 if forward_s > 0 else 0.0
                ),
                "estimated_forward_mfu": (
                    forward_flops / forward_s / self.peak_flops
                    if forward_s > 0 and self.peak_flops > 0 else 0.0
                ),
                "estimated_backward_mfu": (
                    backward_flops / backward_s / self.peak_flops
                    if backward_s > 0 and self.peak_flops > 0 else 0.0
                ),
                "estimated_recompute_mfu": (
                    recompute_flops / recompute_s / self.peak_flops
                    if recompute_s > 0 and self.peak_flops > 0 else 0.0
                ),
                "flops_scope": state.spec.flops_scope,
                "backward_flops_scope": "2x_forward_plus_measured_recompute_estimate",
                "nested": state.spec.nested,
                "estimated": True,
            }
            result[name] = item
            state.records.clear()
        self.active = False
        return result

    @staticmethod
    def _numeric_summary(values: list[float]) -> dict[str, float]:
        return {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }

    def _aggregate(self, local: dict[str, dict]) -> dict[str, dict]:
        if not (
            self.aggregate_ranks
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            return local
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, local)
        result = {}
        for name in self._groups:
            items = [rank[name] for rank in gathered if name in rank]
            if not items:
                continue
            merged = {
                "flops_scope": items[0]["flops_scope"],
                "backward_flops_scope": "2x_forward_plus_measured_recompute_estimate",
                "nested": items[0]["nested"],
                "estimated": True,
            }
            for key in (
                "forward_calls", "backward_calls", "recompute_calls",
                "forward_ms", "backward_ms", "recompute_ms", "forward_flops",
                "recompute_flops", "backward_flops_estimated", "forward_tflops",
                "estimated_forward_mfu", "estimated_backward_mfu",
                "estimated_recompute_mfu",
            ):
                merged[key] = self._numeric_summary(
                    [float(item[key]) for item in items]
                )
            result[name] = merged
        return result

    @staticmethod
    def flatten_metrics(metrics: dict[str, dict]) -> dict[str, float]:
        flat = {}
        for name, item in metrics.items():
            for key in (
                "forward_calls", "backward_calls", "recompute_calls",
                "forward_ms", "backward_ms", "recompute_ms", "forward_tflops",
                "estimated_forward_mfu", "estimated_backward_mfu",
                "estimated_recompute_mfu",
            ):
                value = item[key]
                if isinstance(value, dict):
                    for stat in ("mean", "min", "max"):
                        flat[f"module_perf/{name}/{key}_{stat}"] = float(value[stat])
                else:
                    flat[f"module_perf/{name}/{key}"] = float(value)
        return flat

    @staticmethod
    def flatten_overall(totals: dict) -> dict[str, float]:
        return {
            "module_perf/overall/forward_flops_T": totals["forward_flops"] / 1e12,
            "module_perf/overall/recompute_flops_T": totals["recompute_flops"] / 1e12,
            "module_perf/overall/training_flops_estimated_T": (
                totals["training_flops_estimated"] / 1e12
            ),
            "module_perf/overall/estimated_step_mfu": totals["estimated_step_mfu"],
        }

    def collect(
        self, *, step: int, step_time_seconds: Optional[float] = None
    ) -> Optional[dict]:
        if self.step != int(step) or not self.active:
            return None
        local = self._local_metrics()
        metrics = self._aggregate(local)
        top_level = [item for item in metrics.values() if not item["nested"]]

        def value(item, key):
            raw = item[key]
            return float(raw["mean"]) if isinstance(raw, dict) else float(raw)

        forward_flops = sum(value(item, "forward_flops") for item in top_level)
        # uni reports forward on its parent MoT and recompute on child
        # experts. No current provider registers recompute on both levels.
        recompute_flops = sum(
            value(item, "recompute_flops") for item in metrics.values()
        )
        training_flops = 3.0 * forward_flops + recompute_flops
        step_time = float(step_time_seconds or 0.0)
        totals = {
            "forward_flops": forward_flops,
            "recompute_flops": recompute_flops,
            "training_flops_estimated": training_flops,
            "step_time_s": step_time,
            "estimated_step_mfu": (
                training_flops / step_time / self.peak_flops
                if step_time > 0 and self.peak_flops > 0 else 0.0
            ),
            "flops_scope": "3x_forward_plus_measured_recompute_estimate",
        }
        return {
            "step": int(step),
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "gpu": self.gpu_name,
            "peak_tflops": self.peak_flops / 1e12,
            "backward_metrics_enabled": self.include_backward,
            "modules": metrics,
            "totals": totals,
        }

    def json_line(self, payload: dict) -> str:
        return "[ModulePerf] " + json.dumps(payload, sort_keys=True)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for owner, method_name, original, missing in self._method_restores:
            if original is missing:
                delattr(owner, method_name)
            else:
                setattr(owner, method_name, original)
        self._method_restores.clear()
        self._groups.clear()
        self.active = False


__all__ = [
    "FlopFn",
    "ModulePerformanceProfiler",
    "ModulePerformanceSpec",
    "first_tensor",
    "linear_flops",
    "linear_weight_count",
    "tensor_rows",
]
