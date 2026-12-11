"""Velocity decomposition utilities -- migrated from x2robot_dataset (v1).

Computes a per-frame ``[vx_body, vy_body, vyaw]`` series from a chassis
``car_pose`` array of ``[x, y, theta]`` in the world frame. Mirrors the
v1 pipeline byte-for-byte (outlier removal -> jump correction ->
Savitzky-Golay smoothing -> numerical differentiation -> body-frame
projection), so existing v1-trained models can train on v2 data without
distribution shift.

Public API
----------
- :func:`maybe_compute_velocity_decomposed`: source-key fallback driver,
  calls into :func:`process_car_pose_to_base_velocity` only when no
  pre-computed velocity is available.
- :func:`process_car_pose_to_base_velocity`: pure math, returns
  ``(velocity_array, valid)``.

Both accept a flat ``Dict[str, list/np.ndarray]`` (one per-frame value
per key) -- the same shape used by ``ActionProcessor._load_actions``
after JSON flattening.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

# --------------------------------------------------------------------------- #
# Defaults (matching v1 behavior bit-for-bit)
# --------------------------------------------------------------------------- #


@dataclass
class VelocityComputeConfig:
    """Hyperparameters for ``process_car_pose_to_base_velocity``.

    Defaults match v1's hard-coded values so a config-less migration
    produces numerically identical results.
    """

    sampling_hz: float = 20.0          # v1 hardcoded dt = 1/20
    outlier_threshold: float = 3.0
    jump_threshold: float = 1.0
    smooth_iterations: int = 3
    strong_smooth: bool = True
    velocity_limits: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "vx": (-0.5, 0.5),
            "vy": (-0.5, 0.5),
            "vyaw": (-1.6, 1.6),
        }
    )

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]]) -> "VelocityComputeConfig":
        if not cfg:
            return cls()
        out = cls()
        for k, v in cfg.items():
            if not hasattr(out, k):
                continue
            if k == "velocity_limits" and isinstance(v, dict):
                merged = dict(out.velocity_limits)
                for axis, lim in v.items():
                    merged[axis] = tuple(lim)
                setattr(out, k, merged)
            else:
                setattr(out, k, v)
        return out


# --------------------------------------------------------------------------- #
# Top-level driver: source-key fallback
# --------------------------------------------------------------------------- #


def maybe_compute_velocity_decomposed(
    raw_data: Dict[str, Any],
    source_keys: List[str],
    compute_from: Optional[str],
    compute_config: Optional[Dict[str, Any]] = None,
    target_key: str = "velocity_decomposed",
) -> Dict[str, Any]:
    """Populate ``raw_data[target_key]`` if absent, following v1 fallback order.

    1. Try each ``source_keys`` in order; first valid array wins (direct copy).
    2. If none valid, derive from ``raw_data[compute_from]`` (typically
       ``car_pose``) via :func:`process_car_pose_to_base_velocity`.
    3. If derivation is invalid (e.g. NaN car_pose, speeds exceed limits),
       leave ``raw_data`` unchanged -- ActionProcessor will then either skip
       the key (current v2 behavior) or NaN-pad downstream.

    Returns the same dict (mutated in place for cheap chaining).
    """
    # 1) source_keys priority
    for key in source_keys:
        candidate = _to_velocity_array(raw_data.get(key))
        if _is_valid_velocity(candidate):
            raw_data[target_key] = candidate
            return raw_data

    # 2) compute from car_pose
    if not compute_from:
        return raw_data
    pose = _to_pose_array(raw_data.get(compute_from))
    if not _is_valid_pose(pose):
        return raw_data

    cfg = VelocityComputeConfig.from_dict(compute_config)
    velocity, valid = process_car_pose_to_base_velocity(pose, cfg)
    if valid:
        raw_data[target_key] = velocity
    return raw_data


def _to_velocity_array(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    return arr if arr.ndim == 2 and arr.shape[-1] == 3 else None


def _to_pose_array(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    return arr if arr.ndim == 2 and arr.shape[-1] == 3 else None


def _is_valid_velocity(arr: Optional[np.ndarray]) -> bool:
    return (
        isinstance(arr, np.ndarray)
        and arr.ndim == 2
        and arr.shape[-1] == 3
        and arr.size > 0
        and not np.isnan(arr).any()
    )


def _is_valid_pose(arr: Optional[np.ndarray]) -> bool:
    return (
        isinstance(arr, np.ndarray)
        and arr.ndim == 2
        and arr.shape[-1] == 3
        and arr.size > 0
        and not np.isnan(arr).any()
    )


# --------------------------------------------------------------------------- #
# Pure math: car_pose -> body-frame velocity (line-by-line port from v1)
# --------------------------------------------------------------------------- #


def process_car_pose_to_base_velocity(
    car_pose: np.ndarray,
    config: Optional[VelocityComputeConfig] = None,
) -> Tuple[np.ndarray, bool]:
    """Convert chassis ``[x, y, theta]`` series to body-frame velocity.

    Pipeline:
        unwrap angles -> remove_outliers -> remove_jumps -> Savitzky-Golay
        smoothing -> numerical diff -> rotate world-frame Δ into body frame.

    Returns
    -------
    (velocity, valid)
        velocity: shape ``(n, 3)`` ``[vx_body, vy_body, vyaw]``; first frame
        is zero-padded so length matches input.
        valid: False if pose is wildly out-of-bounds or any computed speed
        exceeds ``config.velocity_limits``. Caller decides what to do
        with invalid runs (v1 drops them; we just signal).
    """
    cfg = config or VelocityComputeConfig()
    car_pose = np.asarray(car_pose, dtype=np.float64)

    if len(car_pose) == 0:
        return np.zeros((0, 3), dtype=np.float64), False
    if len(car_pose) == 1:
        return np.zeros((1, 3), dtype=np.float64), True

    # Step 1: unwrap angles
    x_values = car_pose[:, 0].copy()
    y_values = car_pose[:, 1].copy()
    angle_values = car_pose[:, 2].copy()
    angle_unwrapped = np.unwrap(angle_values)

    # Steps 2-3: outlier removal + jump correction
    x_filtered = _remove_outliers(x_values, cfg.outlier_threshold)
    y_filtered = _remove_outliers(y_values, cfg.outlier_threshold)
    angle_filtered = _remove_outliers(angle_unwrapped, cfg.outlier_threshold)
    x_filtered = _remove_jumps(x_filtered, cfg.jump_threshold)
    y_filtered = _remove_jumps(y_filtered, cfg.jump_threshold)
    angle_filtered = _remove_jumps(angle_filtered, cfg.jump_threshold)

    # Step 4: Savitzky-Golay smoothing
    polyorder = 2 if cfg.strong_smooth else 3
    x_smooth = _smooth_savgol(
        x_filtered, polyorder=polyorder,
        iterations=cfg.smooth_iterations, strong_smooth=cfg.strong_smooth,
    )
    y_smooth = _smooth_savgol(
        y_filtered, polyorder=polyorder,
        iterations=cfg.smooth_iterations, strong_smooth=cfg.strong_smooth,
    )
    angle_smooth = _smooth_savgol(
        angle_filtered, polyorder=polyorder,
        iterations=cfg.smooth_iterations, strong_smooth=cfg.strong_smooth,
    )

    # Step 5: numerical diff + body-frame projection
    dt = 1.0 / cfg.sampling_hz
    x_diff = np.diff(x_smooth)
    y_diff = np.diff(y_smooth)
    angle_diff = np.diff(angle_smooth)
    current_theta = angle_smooth[:-1]
    cos_t = np.cos(current_theta)
    sin_t = np.sin(current_theta)
    vx_body = (x_diff * cos_t + y_diff * sin_t) / dt
    vy_body = (-x_diff * sin_t + y_diff * cos_t) / dt
    vyaw = angle_diff / dt

    # First frame: zero-pad to keep length consistent with input.
    velocity = np.stack(
        [
            np.concatenate([[0.0], vx_body]),
            np.concatenate([[0.0], vy_body]),
            np.concatenate([[0.0], vyaw]),
        ],
        axis=1,
    )

    # Step 6: validity check (matches v1's data_analysis_filter rules)
    valid = True
    if (
        np.abs(x_values).max() > 6
        or np.abs(y_values).max() > 6
        or np.abs(angle_values).max() > 6
    ):
        valid = False
    if valid:
        for axis, samples in (("vx", vx_body), ("vy", vy_body), ("vyaw", vyaw)):
            lo, hi = cfg.velocity_limits[axis]
            if (samples < lo).any() or (samples > hi).any():
                valid = False
                break

    return velocity, valid


# --------------------------------------------------------------------------- #
# Internal helpers (line-by-line ports from v1 data_utils.py)
# --------------------------------------------------------------------------- #


def _remove_outliers(data: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """Z-score based outlier removal with NaN-interpolation backfill.

    Mirrors v1 ``data_utils.remove_outliers``. Bails out (returns unchanged
    copy) when:
    - data has < 3 points
    - all values identical / std < 1e-10
    - more than 40% of points flagged outlier (data is just noisy)
    """
    if len(data) < 3 or np.all(data == data[0]):
        return data.copy()
    if np.std(data) < 1e-10:
        return data.copy()
    try:
        z_scores = np.abs(stats.zscore(data))
    except (ValueError, FloatingPointError, TypeError):
        return data.copy()

    mask = z_scores > threshold
    if mask.sum() > len(data) * 0.4:
        return data.copy()

    filtered = data.copy()
    filtered[mask] = np.nan
    if np.all(np.isnan(filtered)):
        return data.copy()
    nan_mask = np.isnan(filtered)
    if np.any(~nan_mask):
        filtered[nan_mask] = np.interp(
            np.flatnonzero(nan_mask),
            np.flatnonzero(~nan_mask),
            filtered[~nan_mask],
        )
    return filtered


def _remove_jumps(data: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    """Detect adjacent-point jumps > threshold; replace with neighbor avg.

    Mirrors v1 ``data_utils.remove_jumps``. Bails out if > 30% of points
    are jumps (assume series is just bumpy, not corrupt).
    """
    if len(data) < 3:
        return data.copy()
    result = data.copy()
    try:
        diffs = np.abs(np.diff(result))
    except (ValueError, FloatingPointError, TypeError):
        return data.copy()

    jump_indices = np.where(diffs > threshold)[0]
    if len(jump_indices) > len(data) * 0.3:
        return data.copy()

    for idx in jump_indices:
        if 0 < idx < len(result) - 2:
            result[idx + 1] = (result[idx] + result[idx + 2]) / 2.0
        elif idx == len(result) - 2:
            result[idx + 1] = result[idx]
    return result


def _smooth_savgol(
    data: np.ndarray,
    window_length: Optional[int] = None,
    polyorder: int = 3,
    iterations: int = 1,
    strong_smooth: bool = False,
) -> np.ndarray:
    """Savitzky-Golay smoothing with Gaussian fallback. Mirrors v1
    ``data_utils.smooth_data``.
    """
    if len(data) < 3:
        return data.copy()

    if window_length is None:
        window_length = min(51 if strong_smooth else 21, len(data) - 1)

    window_length = min(window_length, len(data) - 1)
    if window_length % 2 == 0:
        window_length -= 1
    window_length = max(3, window_length)

    if window_length >= len(data):
        sigma = 3.0 if strong_smooth else 1.0
        return gaussian_filter1d(data, sigma=sigma)

    if strong_smooth:
        polyorder = min(2, polyorder)
    polyorder = min(polyorder, window_length - 1)

    smoothed = data.copy()
    try:
        for _ in range(iterations):
            smoothed = savgol_filter(smoothed, window_length, polyorder)
        if strong_smooth:
            smoothed = gaussian_filter1d(smoothed, sigma=2.0)
        return smoothed
    except Exception:  # noqa: BLE001
        sigma = 3.0 if strong_smooth else 1.0
        return gaussian_filter1d(data, sigma=sigma)


__all__ = [
    "VelocityComputeConfig",
    "maybe_compute_velocity_decomposed",
    "process_car_pose_to_base_velocity",
]
