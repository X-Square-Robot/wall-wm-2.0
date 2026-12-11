"""Estimate command/tracking delay on an already synchronized frame timeline.

Positive lag means ``follower[t] ~= master[t - lag]``. Estimate from Cartesian
position differences, then use the SAME lag to index every master target field
(position, rotation, gripper). Follower observations are never shifted here.
This is independent of video/action synchronization, coordinate transforms,
action normalization and chunk anchoring. Inputs must share frame rate, time
origin, coordinate axes and units; resample upstream if timestamps differ.

The module only depends on NumPy and the standard library. Run estimation once
on the full episode's raw arrays, before static-frame filtering or slicing into
chunks. ``result.to_dict()`` includes the settings and diagnostics needed by a
caller-owned episode cache or provenance record; no global or disk cache is
maintained here. Invalidate that cache when raw data or settings change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from typing import Dict, Mapping, Optional, Tuple

import numpy as np

LAG_CONVENTION = "aligned_master[t]=master[t-lag]"


def _integer(name: str, value: int, minimum: Optional[int] = None) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class MasterFollowerLagConfig:
    """Auto searches integer lags in [-max_lag, max_lag].

    ``fixed_lag`` is both the fixed-mode value and the auto fallback (default
    two frames). Auto accepts a nonzero peak only when its correlation exceeds
    ``min_corr`` AND beats lag zero by ``min_corr_gain``. A peak at zero only
    needs ``min_corr``. These thresholds are configurable heuristics, not a
    calibrated probability. ``min_motion_std`` is the minimum standard deviation
    of a position difference in input units/frame; constant velocity alone
    cannot identify delay. ``min_samples`` counts finite difference pairs on
    the common support of ALL candidates, after excluding boundary frames.
    """

    mode: str = "auto"
    max_lag: int = 8
    fixed_lag: int = 2
    min_corr_gain: float = 0.05
    min_corr: float = 0.3
    min_samples: int = 32
    min_motion_std: float = 1e-8

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "fixed", "off"):
            raise ValueError("mode must be 'auto', 'fixed' or 'off'")
        _integer("max_lag", self.max_lag, 0)
        _integer("fixed_lag", self.fixed_lag)
        _integer("min_samples", self.min_samples, 3)
        if abs(self.fixed_lag) > self.max_lag:
            raise ValueError("abs(fixed_lag) must not exceed max_lag")
        for name, upper in (("min_corr_gain", 2.0), ("min_corr", 1.0)):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or not 0 <= value <= upper
            ):
                raise ValueError(f"{name} must be finite and in [0, {upper}]")
        if (
            isinstance(self.min_motion_std, (bool, np.bool_))
            or not isinstance(self.min_motion_std, Real)
            or not np.isfinite(self.min_motion_std)
            or self.min_motion_std <= 0
        ):
            raise ValueError("min_motion_std must be finite and positive")
        # Accept NumPy scalar settings but keep metadata JSON-native.
        for name in ("max_lag", "fixed_lag", "min_samples"):
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ("min_corr_gain", "min_corr", "min_motion_std"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class ArmLagEstimate:
    """One arm's peak and complete correlation curve; None means unscorable."""

    reason: str
    valid_samples: int
    best_lag: Optional[int] = None
    best_corr: Optional[float] = None
    zero_corr: Optional[float] = None
    corr_gain: Optional[float] = None
    lags: Tuple[int, ...] = ()
    correlations: Tuple[Optional[float], ...] = ()


@dataclass(frozen=True)
class MasterFollowerLagResult:
    lag: int
    source: str
    reason: str
    config: MasterFollowerLagConfig
    arms: Dict[str, ArmLagEstimate] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-serializable episode metadata, including the sign convention."""
        return {"version": 1, "convention": LAG_CONVENTION, **asdict(self)}


def _estimate_arm(master, follower, config: MasterFollowerLagConfig) -> ArmLagEstimate:
    master = np.asarray(master, dtype=np.float64)
    follower = np.asarray(follower, dtype=np.float64)
    if master.ndim != 2 or master.shape != follower.shape or master.shape[1] < 1:
        raise ValueError(
            "paired positions must have the same [frames, coordinates] shape"
        )

    # Keep one follower time interval for every candidate; changing overlap
    # length with lag otherwise rewards a candidate for dropping difficult edges.
    lags = tuple(range(-config.max_lag, config.max_lag + 1))
    with np.errstate(invalid="ignore"):
        master_diff = np.diff(master, axis=0)
        follower_diff = np.diff(follower, axis=0)
    lo, hi = config.max_lag, len(master_diff) - config.max_lag
    if hi - lo < config.min_samples:
        return ArmLagEstimate("too_short", max(0, hi - lo))
    observed = follower_diff[lo:hi]
    valid = np.isfinite(observed).all(axis=1)
    for lag in lags:
        valid &= np.isfinite(master_diff[lo - lag : hi - lag]).all(axis=1)
    count = int(valid.sum())
    if count < config.min_samples:
        return ArmLagEstimate("insufficient_finite_samples", count)

    observed = observed[valid]
    observed = observed - observed.mean(axis=0)
    observed_std = np.sqrt(np.mean(observed**2, axis=0))
    # Use the same coordinates across lags too. Stationary coordinates add no
    # evidence; standardizing the others makes the score independent of scale.
    moving = observed_std > config.min_motion_std
    for lag in lags:
        candidate = master_diff[lo - lag : hi - lag][valid]
        moving &= candidate.std(axis=0) > config.min_motion_std
    if not moving.any():
        return ArmLagEstimate("insufficient_motion", count)
    observed = observed[:, moving] / observed_std[moving]
    scores = []
    for lag in lags:
        candidate = master_diff[lo - lag : hi - lag][valid][:, moving]
        candidate = (candidate - candidate.mean(axis=0)) / candidate.std(axis=0)
        scores.append(float(np.clip(np.mean(observed * candidate), -1.0, 1.0)))

    # Deterministic ties prefer zero / the smallest magnitude delay.
    peak = max(scores)
    peaks = [
        i
        for i, score in enumerate(scores)
        if np.isclose(score, peak, atol=1e-12, rtol=0)
    ]
    best = min(
        peaks,
        key=lambda i: (abs(lags[i]), lags[i]),
    )
    lag, corr, zero = lags[best], scores[best], scores[config.max_lag]
    gain = corr - zero
    reason = "accepted"
    if corr < config.min_corr:
        reason = "low_correlation"
    elif lag != 0 and len(peaks) > 1:
        reason = "ambiguous_peak"
    elif lag != 0 and gain < config.min_corr_gain:
        reason = "low_corr_gain"
    return ArmLagEstimate(reason, count, lag, corr, zero, gain, lags, tuple(scores))


def estimate_master_follower_lag(
    master_positions: Mapping[str, np.ndarray],
    follower_positions: Mapping[str, np.ndarray],
    *,
    config: Optional[MasterFollowerLagConfig] = None,
) -> MasterFollowerLagResult:
    """Resolve one episode lag from corresponding arms (arbitrary string keys).

    Each array is [T, D], normally D=3. Only paired arms contribute; no pairs
    means single-stream data and always returns lag zero, even in fixed mode.
    Off/fixed do not inspect array contents. In auto, moving arms must all be
    confident and agree EXACTLY on the integer lag; otherwise use fixed_lag
    with an explicit fallback reason. An unexcited arm is ignored when another
    arm provides evidence. A NaN/Inf row is excluded on all candidate lags.

    Apply the resulting lag to master fields only, using
    :func:`aligned_master_indices`. This function never mutates its inputs.
    """
    config = config if config is not None else MasterFollowerLagConfig()
    if not isinstance(config, MasterFollowerLagConfig):
        raise TypeError("config must be MasterFollowerLagConfig")
    if not isinstance(master_positions, Mapping) or not isinstance(
        follower_positions, Mapping
    ):
        raise TypeError("positions must be mappings from arm names to arrays")
    if any(
        not isinstance(key, str) for key in (*master_positions, *follower_positions)
    ):
        raise TypeError("arm names must be strings")
    paired = sorted(master_positions.keys() & follower_positions.keys())
    if config.mode == "off":
        return MasterFollowerLagResult(0, "off", "disabled", config)
    if not paired:
        return MasterFollowerLagResult(0, "single_stream", "no_paired_arms", config)
    if config.mode == "fixed":
        return MasterFollowerLagResult(config.fixed_lag, "fixed", "configured", config)

    arms = {
        name: _estimate_arm(master_positions[name], follower_positions[name], config)
        for name in paired
    }
    informative = [arm for arm in arms.values() if arm.reason != "insufficient_motion"]
    if not informative:
        reason = "insufficient_motion"
    elif any(arm.reason != "accepted" for arm in informative):
        reason = "unreliable_arm"
    elif len({arm.best_lag for arm in informative}) != 1:
        reason = "arm_disagreement"
    else:
        return MasterFollowerLagResult(
            int(informative[0].best_lag), "estimated", "arm_consensus", config, arms
        )
    return MasterFollowerLagResult(config.fixed_lag, "fallback", reason, config, arms)


def aligned_master_indices(
    indices, *, lag: int, length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(clip(indices - lag, 0, length - 1), in_bounds)``.

    Input indices are nonnegative positions on the follower timeline (possibly
    past the episode end for a padded window). Output indices can index any
    master field on that timeline. Both boundaries repeat the closest frame;
    ``in_bounds`` distinguishes real targets from edge padding for loss masks.
    Reuse these indices across position/rotation/gripper to keep them aligned.
    Add a video/action offset upstream, if applicable, before calling this.
    """
    _integer("lag", lag)
    _integer("length", length, 1)
    values = np.asarray(indices)
    if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
        raise ValueError("indices must be a one-dimensional integer sequence")
    # Restrict arithmetic to int64 so unsigned subtraction never wraps.
    limit = np.iinfo(np.int64).max
    if length > limit or abs(lag) > limit:
        raise ValueError("length and lag must fit signed int64")
    if values.size and (np.any(values < 0) or np.any(values > limit - max(0, -lag))):
        raise ValueError("indices must be nonnegative and indices - lag must fit int64")
    shifted = values.astype(np.int64) - int(lag)
    valid = (shifted >= 0) & (shifted < length)
    return np.clip(shifted, 0, length - 1), valid
