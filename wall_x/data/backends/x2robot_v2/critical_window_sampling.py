"""Opt-in, training-only RoboDojo key-action window resampling.

Remap ONE episode-local anchor before vision/text/action/memory processing.
The ordinary sampler still owns episode/task frequencies, rank sharding,
epoch length and resume cursor. A0=[t,t+32), A1=[t+32,t+64); neither actions
nor their state anchors are modified here. Detection uses raw master grippers,
never normalized targets, future images, contact labels or policy inputs.

Supported contract: VAP/VAP, fixed V16/A32 or V8/A32 windows, default
frame sampler and unsliced episodes. Event/subcap/packing recipes fail closed.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import logging
import math
import multiprocessing as mp
import random
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
CONFIG_KEY = "vap_critical_window_sampling"
PROCESSOR_KEY = "vap_critical_window"


@dataclass(frozen=True)
class CriticalWindowConfig:
    enabled: bool = False
    version: int = 1
    mixture: float = 0.3
    max_density_ratio: float = 2.0
    chunk_size: int = 32
    protected_prefix: int = 32
    gripper_keys: tuple[str, str] = ("master_left_gripper", "master_right_gripper")
    derivative_epsilon: float = 0.002
    min_amplitude: float = 0.10
    plateau_frames: int = 3
    plateau_tolerance: float = 0.025
    merge_gap: int = 3
    seed: int = 10235
    cache_max_entries: int = 128
    cache_max_bytes: int = 16777216

    def __post_init__(self):
        if type(self.enabled) is not bool or self.version != 1:
            raise ValueError("critical sampling requires a boolean enabled and version=1")
        for name in ("mixture", "max_density_ratio", "derivative_epsilon",
                     "min_amplitude", "plateau_tolerance"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"critical sampling {name} must be finite")
        if not 0 <= self.mixture <= 1 or self.max_density_ratio < 1:
            raise ValueError("critical mixture must be in [0,1], density cap >= 1")
        for name in ("version", "chunk_size", "protected_prefix", "plateau_frames",
                     "merge_gap", "seed", "cache_max_entries", "cache_max_bytes"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"critical sampling {name} must be an integer")
        if self.chunk_size != 32 or not 1 <= self.protected_prefix <= self.chunk_size:
            raise ValueError("critical sampling requires A32 and prefix in [1,32]")
        if not 0 < self.derivative_epsilon < self.min_amplitude <= 1:
            raise ValueError("require 0 < derivative_epsilon < min_amplitude <= 1")
        if self.plateau_frames < 1 or self.plateau_tolerance < 0 or self.merge_gap < 0:
            raise ValueError("invalid critical transition plateau/gap settings")
        if self.seed < 0 or self.cache_max_entries < 1 or self.cache_max_bytes < 1:
            raise ValueError("critical seed must be nonnegative; cache limits positive")
        if tuple(self.gripper_keys) != ("master_left_gripper", "master_right_gripper"):
            raise ValueError("initial critical ablation supports raw master grippers only")

    @classmethod
    def from_dict(cls, value):
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError(f"{CONFIG_KEY} must be a mapping")
        args = dict(value)
        if "gripper_keys" in args:
            args["gripper_keys"] = tuple(args["gripper_keys"])
        return cls(**args)

    def to_dict(self):
        result = asdict(self)
        result["gripper_keys"] = list(self.gripper_keys)
        return result


def validate_contract(data_config: dict, model: Any, spec: CriticalWindowConfig, *, model_type=None):
    """Reject unimplemented anchor laws BEFORE starting loader workers."""
    if not spec.enabled:
        return
    get = model.get if isinstance(model, dict) else lambda k, d=None: getattr(model, k, d)
    if ((model_type or get("model_type")) not in ("vap",) or
            get("num_interleave_chunks", 2) != 2 or
            get("action_steps_per_chunk") != 32 or
            get("video_frames_per_chunk") not in (8, 16) or
            get("training_mode", "paired_ivava") != "paired_ivava"):
        raise ValueError("critical sampling requires VAP/VAP two A32 chunks")
    dataset = data_config["dataset"]
    sampler = dataset.get("sampler", {})
    if (sampler.get("type", "default") != "default" or
            sampler.get("adaptive_batch", {}).get("enabled", False) or
            sampler.get("sample_episode_prefix_ratio", 1.0) != 1.0):
        raise ValueError("critical sampling requires the ordinary full frame sampler")
    window = dataset.get("window", {})
    # Both contracts cover exactly the same raw [t,t+64] window. Only video
    # density changes; A0/A1 scores, padding protection and RNG stay identical.
    video_frames = get("video_frames_per_chunk")
    expected = dict(type="fixed_window", obs_horizon=1, history_length=0,
                    action_horizon=64, future_length=2 * video_frames,
                    future_interval=32 // video_frames)
    for key, value in expected.items():
        if window.get(key) != value:
            raise ValueError(f"critical sampling window requires {key}={value}")
    if dataset.get("filters"):
        raise ValueError("critical sampling v1 does not support filtered/subcap episodes")
    processors = dataset.get("processors", {})
    action = processors.get("action", {})
    params = action.get("params", {})
    if (action.get("type") != "default" or params.get("prediction_start_offset") != 0 or
            params.get("relative_action_chunk_size") != 32 or
            params.get("trunc_action_with_instruction", False)):
        raise ValueError("critical sampling requires same-index master, chunk-local A32, no truncation")
    if processors.get("epilogue", {}).get("type") != "vga":
        raise ValueError("critical sampling v1 requires unpacked VGA epilogue")
    for source in dataset.get("sources", []):
        if source.get("processors") or source.get("window") or source.get("filters"):
            raise ValueError("critical sampling v1 forbids source-local temporal/processor overrides")


def transition_core(grippers: np.ndarray, spec: CriticalWindowConfig) -> np.ndarray:
    """Mark sustained command transitions, not contact or successful grasps.

    Input [T,2] unnormalized command fractions in [0,1]. Median-3 suppresses
    isolated spikes; accepted signed ramps need stable pre/post plateaus.
    """
    values = np.asarray(grippers, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("critical sampling needs finite raw grippers [T,2]")
    if np.any(values < -1e-5) or np.any(values > 1 + 1e-5):
        raise ValueError("critical sampling expects raw gripper fractions [0,1], not normalized values")
    core = np.zeros(len(values), dtype=bool)
    if len(values) < 2 * spec.plateau_frames + 1:
        return core
    padded = np.pad(values, ((1, 1), (0, 0)), mode="edge")
    smooth = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    for channel in range(2):
        x = smooth[:, channel]
        delta = np.diff(x)
        moving = np.flatnonzero(np.abs(delta) > spec.derivative_epsilon)
        if not len(moving):
            continue
        split = np.flatnonzero((np.diff(moving) > spec.merge_gap + 1) |
                               (np.sign(delta[moving[1:]]) != np.sign(delta[moving[:-1]]))) + 1
        for group in np.split(moving, split):
            lo, hi = int(group[0]) + 1, int(group[-1]) + 2
            p = spec.plateau_frames
            if lo < p or hi - 1 + p > len(x):
                continue
            before, after = x[lo-p:lo], x[hi-1:hi-1+p]
            if (np.ptp(before) <= spec.plateau_tolerance and
                    np.ptp(after) <= spec.plateau_tolerance and
                    abs(float(np.median(after) - np.median(before))) >= spec.min_amplitude):
                core[lo:hi] = True
    return core


@dataclass
class WindowPlan:
    eligible_count: int
    rho: float
    score_cdf: np.ndarray
    audit: dict

    @property
    def nbytes(self):
        return self.score_cdf.nbytes

    def choose(self, old: int, rng: random.Random) -> int:
        # Padding/short episodes and ineffective distributions are exact identities.
        if old >= self.eligible_count or self.rho == 0:
            return old
        if rng.random() >= self.rho:
            return old
        return min(int(np.searchsorted(self.score_cdf, rng.random(), side="right")),
                   self.eligible_count - 1)


def make_window_plan(core: np.ndarray, *, anchor_start: int, anchor_count: int,
                     spec: CriticalWindowConfig) -> WindowPlan:
    """Mixture of original starts and score-weighted starts in the SAME episode.

    t+64 must exist for V1, even though A1 ends at t+63. Each padded start
    retains its original mass. Density r=1+rho*(score/mean(score)-1), cap <=2
    by default. Fall back to uniform if it would reduce core exposure in
    either A0, A1, or the configured executed prefix of either chunk.
    """
    core = np.asarray(core, dtype=bool)
    if core.ndim != 1 or anchor_start < 0 or anchor_count < 0 or anchor_start + anchor_count > len(core):
        raise ValueError("invalid critical episode anchor bounds")
    n = max(0, min(anchor_count, len(core) - anchor_start - 64))
    empty = WindowPlan(n, 0.0, np.empty(0, dtype=np.float64), {"reason": "uniform"})
    if not n or not spec.enabled or spec.mixture == 0 or spec.max_density_ratio == 1:
        return empty
    cumulative = np.concatenate(([0], np.cumsum(core, dtype=np.int64)))
    starts = np.arange(n) + anchor_start
    def fraction(offset, length):
        return (cumulative[starts+offset+length] - cumulative[starts+offset]) / length
    a0, a1 = fraction(0, 32), fraction(32, 32)
    scores = (a0 + a1) * 0.5
    if np.ptp(scores) == 0:
        return empty
    delta = scores / scores.mean() - 1
    rho = min(spec.mixture, (spec.max_density_ratio - 1) / float(delta.max()))
    protected = {"a0": a0, "a1": a1,
                 "a0_prefix": fraction(0, spec.protected_prefix),
                 "a1_prefix": fraction(32, spec.protected_prefix)}
    if any(float(delta @ value / n) < -1e-12 for value in protected.values()):
        empty.audit["reason"] = "protected_chunk_or_prefix"
        return empty
    density = 1 + rho * delta
    cdf = np.cumsum(scores, dtype=np.float64)
    cdf /= cdf[-1]
    audit = {"reason": "weighted", "rho": rho, "max_density": float(density.max())}
    for name, value in protected.items():
        audit[name] = {"before": float(value.mean()), "after": float(density @ value / n)}
    return WindowPlan(n, rho, cdf, audit)


class PlanCache:
    """One bounded, worker-local cache shared by all sources, no disk writes."""
    def __init__(self, spec):
        self.spec, self.plans, self.bytes = spec, OrderedDict(), 0

    def get_or_build(self, key, build):
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.plans[key]
        plan = build()
        if plan.nbytes <= self.spec.cache_max_bytes:
            while self.plans and (len(self.plans) >= self.spec.cache_max_entries or
                                  self.bytes + plan.nbytes > self.spec.cache_max_bytes):
                _, old = self.plans.popitem(last=False)
                self.bytes -= old.nbytes
            self.plans[key] = plan
            self.bytes += plan.nbytes
        return plan


class CriticalWindowProcessor:
    def __init__(self, action_processor, spec, epoch, cache):
        self.action, self.spec, self.epoch, self.cache = action_processor, spec, epoch, cache

    def __call__(self, data):
        if (not self.spec.enabled or not data.get("_is_train", False) or
                self.spec.mixture == 0 or self.spec.max_density_ratio == 1):
            return data
        episode = data["_episode"]
        if getattr(episode, "event_bounds", None) is not None:
            raise ValueError("critical sampling v1 cannot resample subcaption/event anchors")
        old = int(data["_frame_local_idx"])
        start, count = int(episode.iter_st or 0), int(episode.num_frames)
        if not 0 <= old < count:
            raise ValueError("critical sampling anchor outside resolved episode")
        valid = (np.arange(episode.st_frame, episode.ed_frame, dtype=np.int64)
                 if episode.no_static_frames is None else np.asarray(episode.no_static_frames, dtype=np.int64))
        if valid.ndim != 1 or np.any(np.diff(valid) <= 0) or start + count > len(valid):
            raise ValueError("invalid critical sampling episode frame mapping")
        # This check needs metadata only: padding never causes an action read.
        if old >= max(0, min(count, len(valid) - start - 64)):
            return data
        key = (episode.path, int(episode.st_frame), int(episode.ed_frame), start, count,
               hashlib.sha256(valid.tobytes()).digest())
        def build():
            pred, _ = self.action._load_actions(episode)
            if pred is None or any(k not in pred for k in self.spec.gripper_keys):
                raise ValueError(f"raw master grippers missing: {episode.path}")
            columns = []
            for k in self.spec.gripper_keys:
                x = np.asarray(pred[k])
                if x.ndim == 2 and x.shape[1] == 1:
                    x = x[:, 0]
                if x.ndim != 1 or valid[0] < 0 or valid[-1] >= len(x):
                    raise ValueError(f"critical raw gripper shape/frame mismatch: {k}, {episode.path}")
                columns.append(x[valid])
            values = np.stack(columns, axis=1)
            # Never invent a transition across gaps in filtered frame identity.
            core = np.zeros(len(valid), dtype=bool)
            for segment in np.split(np.arange(len(valid)), np.flatnonzero(np.diff(valid) != 1) + 1):
                core[segment] = transition_core(values[segment], self.spec)
            return make_window_plan(core, anchor_start=start, anchor_count=count, spec=self.spec)
        plan = self.cache.get_or_build(key, build)
        # Independent RNG: no perturbation of color/crop/text/A0-noise RNG streams.
        # Shared epoch remains visible with persistent DataLoader workers.
        seed = f"critical-v1:{self.spec.seed}:{int(self.epoch.value)}:{data['_tagged_idx']}"
        chosen = plan.choose(old, random.Random(seed))
        data["_frame_local_idx"] = chosen
        data["_critical_window_audit"] = {"old": old, "new": chosen, **plan.audit}
        return data


def attach_critical_window_processor(dataset, data_config, model, *, model_type=None):
    spec = CriticalWindowConfig.from_dict(data_config.get(CONFIG_KEY))
    if not spec.enabled or not dataset.is_train:
        return
    validate_contract(data_config, model, spec, model_type=model_type)
    if hasattr(dataset, "_vap_critical_window_epoch"):
        raise RuntimeError("critical sampler attached twice")
    pipeline = tuple(dataset._pipeline_order)
    if "vision" not in pipeline or "action" not in pipeline or "text" not in pipeline:
        raise ValueError("critical sampling requires vision/text/action pipeline")
    epoch = mp.Value("q", int(getattr(dataset, "_epoch", 0)))
    cache = PlanCache(spec)
    for source in dataset.sources:
        action = source.resolve_processor("action", dataset._processors.get("action"))
        if (type(action).__name__ != "ActionProcessor" or not hasattr(action, "_load_actions") or
                action.action_horizon != 64 or action.relative_action_chunk_size != 32 or
                action.prediction_start_offset != 0 or action.trunc_action_with_instruction):
            raise ValueError("installed action processor differs from critical sampling contract")
        source.set_processor(PROCESSOR_KEY, CriticalWindowProcessor(action, spec, epoch, cache))
    dataset._pipeline_order = (PROCESSOR_KEY, *pipeline)
    dataset._processors[PROCESSOR_KEY] = None
    dataset._vap_critical_window_epoch = epoch
    dataset._vap_critical_window_config = spec.to_dict()
    logger.info("Critical window sampling enabled: mixture=%s cap=%s A0/A1=32/32 "
                "protected_prefix=%s padding=unchanged cache=%s entries/%s bytes per worker",
                spec.mixture, spec.max_density_ratio, spec.protected_prefix,
                spec.cache_max_entries, spec.cache_max_bytes)
