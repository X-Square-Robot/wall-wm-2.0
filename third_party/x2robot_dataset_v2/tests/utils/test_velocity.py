"""Unit tests for x2robot_dataset_v2.utils.velocity.

Covers the math (process_car_pose_to_base_velocity) and the source-key
fallback driver (maybe_compute_velocity_decomposed). Verifies that
v1-compatible defaults produce numerically reasonable output on
synthetic chassis trajectories and that the ``opt-in`` semantics
(disabled-by-default + explicit yaml-style override) behave as
documented.
"""

from __future__ import annotations

import numpy as np
import pytest

from x2robot_dataset_v2.utils.velocity import (
    VelocityComputeConfig,
    maybe_compute_velocity_decomposed,
    process_car_pose_to_base_velocity,
)


# --------------------------------------------------------------------------- #
# process_car_pose_to_base_velocity
# --------------------------------------------------------------------------- #


def test_straight_line_recovers_linear_velocity():
    # 0.3 m/s forward, 100 frames at 20 Hz, no rotation
    n, hz, vx_target = 100, 20.0, 0.3
    t = np.arange(n) / hz
    pose = np.stack([t * vx_target, np.zeros(n), np.zeros(n)], axis=1)

    velocity, valid = process_car_pose_to_base_velocity(pose)

    # Drop edges where smoothing tapers; check center is close to target
    mid = velocity[20:-20]
    assert mid[:, 0].mean() == pytest.approx(vx_target, abs=0.02)
    assert np.abs(mid[:, 1]).max() < 0.02
    assert np.abs(mid[:, 2]).max() < 0.02
    assert valid is True


def test_in_place_rotation_recovers_yaw_rate():
    # Rotate at 0.5 rad/s for 100 frames at 20 Hz, no translation
    n, hz, vyaw_target = 100, 20.0, 0.5
    t = np.arange(n) / hz
    pose = np.stack([np.zeros(n), np.zeros(n), t * vyaw_target], axis=1)

    velocity, valid = process_car_pose_to_base_velocity(pose)

    mid = velocity[20:-20]
    assert mid[:, 2].mean() == pytest.approx(vyaw_target, abs=0.02)
    assert np.abs(mid[:, 0]).max() < 0.02
    assert np.abs(mid[:, 1]).max() < 0.02
    assert valid is True


def test_empty_input_returns_empty_invalid():
    pose = np.zeros((0, 3))
    velocity, valid = process_car_pose_to_base_velocity(pose)
    assert velocity.shape == (0, 3)
    assert valid is False


def test_single_frame_returns_zero_valid():
    pose = np.array([[1.0, 2.0, 0.5]])
    velocity, valid = process_car_pose_to_base_velocity(pose)
    assert velocity.shape == (1, 3)
    assert (velocity == 0).all()
    assert valid is True


def test_velocity_limits_invalidate_speed_overshoot():
    # 1 m/s exceeds default vx limit of 0.5
    n, hz = 100, 20.0
    t = np.arange(n) / hz
    pose = np.stack([t * 1.0, np.zeros(n), np.zeros(n)], axis=1)
    _, valid = process_car_pose_to_base_velocity(pose)
    assert valid is False  # exceeds vx [-0.5, 0.5]


def test_relaxed_limits_let_higher_speeds_pass():
    n, hz = 100, 20.0
    t = np.arange(n) / hz
    pose = np.stack([t * 1.0, np.zeros(n), np.zeros(n)], axis=1)
    cfg = VelocityComputeConfig(
        velocity_limits={
            "vx": (-2.0, 2.0),
            "vy": (-2.0, 2.0),
            "vyaw": (-2.0, 2.0),
        }
    )
    _, valid = process_car_pose_to_base_velocity(pose, cfg)
    assert valid is True


def test_custom_sampling_hz_scales_velocity_correctly():
    # Same traj, sampled at 50 Hz means dt smaller -> higher inferred velocity.
    n, vx_target = 100, 0.3
    pose_20hz = np.stack(
        [np.arange(n) / 20.0 * vx_target, np.zeros(n), np.zeros(n)],
        axis=1,
    )
    cfg_50 = VelocityComputeConfig(
        sampling_hz=50.0,
        velocity_limits={"vx": (-5, 5), "vy": (-5, 5), "vyaw": (-5, 5)},
    )
    velocity, _ = process_car_pose_to_base_velocity(pose_20hz, cfg_50)
    # Same Δx between frames, but dt=1/50 vs 1/20 → 2.5× faster reading
    mid = velocity[20:-20]
    assert mid[:, 0].mean() == pytest.approx(vx_target * 50 / 20, abs=0.05)


# --------------------------------------------------------------------------- #
# maybe_compute_velocity_decomposed (source-key fallback)
# --------------------------------------------------------------------------- #


def test_source_key_priority_odom_wins():
    # If velocity_decomposed_odom exists and is valid, used directly.
    odom = np.full((10, 3), 0.1)
    raw = {
        "velocity_decomposed_odom": odom.tolist(),
        "car_pose": [[i * 0.05, 0, 0] for i in range(10)],
    }
    out = maybe_compute_velocity_decomposed(
        raw,
        source_keys=["velocity_decomposed_odom", "velocity_decomposed"],
        compute_from="car_pose",
    )
    assert "velocity_decomposed" in out
    np.testing.assert_array_equal(out["velocity_decomposed"], odom)


def test_source_key_falls_through_to_compute_from():
    # No usable source_keys -> derive from car_pose.
    n = 60
    raw = {
        "car_pose": [[i * 0.005, 0.0, 0.0] for i in range(n)],
    }
    out = maybe_compute_velocity_decomposed(
        raw,
        source_keys=["velocity_decomposed_odom"],  # absent
        compute_from="car_pose",
    )
    assert "velocity_decomposed" in out
    assert out["velocity_decomposed"].shape == (n, 3)


def test_no_pose_no_sources_leaves_data_alone():
    raw = {"follow_left_position": [[0, 0, 0]] * 10}
    out = maybe_compute_velocity_decomposed(
        raw,
        source_keys=["velocity_decomposed"],
        compute_from="car_pose",
    )
    assert "velocity_decomposed" not in out


def test_invalid_pose_does_not_corrupt_data():
    raw = {
        "car_pose": [[float("nan"), 0, 0]] * 10,
    }
    out = maybe_compute_velocity_decomposed(
        raw,
        source_keys=[],
        compute_from="car_pose",
    )
    assert "velocity_decomposed" not in out


def test_target_key_override():
    odom = np.zeros((5, 3))
    raw = {"my_odom_key": odom.tolist()}
    out = maybe_compute_velocity_decomposed(
        raw,
        source_keys=["my_odom_key"],
        compute_from=None,
        target_key="custom_velocity",
    )
    assert "custom_velocity" in out
    assert "velocity_decomposed" not in out


# --------------------------------------------------------------------------- #
# VelocityComputeConfig.from_dict
# --------------------------------------------------------------------------- #


def test_config_from_dict_partial_override_keeps_defaults():
    cfg = VelocityComputeConfig.from_dict({"sampling_hz": 30})
    assert cfg.sampling_hz == 30
    assert cfg.outlier_threshold == 3.0  # default preserved
    assert cfg.velocity_limits["vx"] == (-0.5, 0.5)


def test_config_from_dict_velocity_limits_partial():
    cfg = VelocityComputeConfig.from_dict({
        "velocity_limits": {"vx": [-2.0, 2.0]},
    })
    assert cfg.velocity_limits["vx"] == (-2.0, 2.0)
    # Other axes unchanged.
    assert cfg.velocity_limits["vy"] == (-0.5, 0.5)
    assert cfg.velocity_limits["vyaw"] == (-1.6, 1.6)


def test_config_from_dict_none_returns_defaults():
    cfg = VelocityComputeConfig.from_dict(None)
    assert cfg.sampling_hz == 20.0
    assert cfg.strong_smooth is True


# --------------------------------------------------------------------------- #
# v1 byte-for-byte compatibility (skipped if v1 source tree unavailable)
# --------------------------------------------------------------------------- #
#
# These tests load v1's ``process_car_pose_to_base_velocity`` directly from
# its source file and compare against our v2 port across a synthetic
# corner-case sweep. They prove the migration is bit-identical, so future
# v2 refactors that change v1-equivalent behavior get caught.
#
# Set ``X2ROBOT_DATASET_V1_PATH`` to the legacy source checkout for CI or
# local comparison. Without it these tests are skipped, not passed.


import importlib.util
import os
import sys
import unittest.mock as _mock


_V1_DEFAULT_ROOT = None


def _try_load_v1_process():
    """Best-effort load of v1 ``process_car_pose_to_base_velocity``.

    v1's ``common/data_utils.py`` imports ``x2robot_utils.geometry`` and a
    few other heavyweight deps that aren't installed in v2's environment.
    We mock them at import time so the standalone math function is
    importable. Returns None if the source file or symbol cannot be found.
    """
    root = os.environ.get("X2ROBOT_DATASET_V1_PATH", _V1_DEFAULT_ROOT)
    if not root:
        return None
    src = os.path.join(root, "x2robot_dataset", "common", "data_utils.py")
    if not os.path.isfile(src):
        return None

    # Block deps that v1 imports but we don't need for the math. Restore
    # sys.modules afterwards: leaving MagicMock entries behind makes unrelated
    # tests import mocked x2robot_utils modules depending on collection order.
    blocked_modules = (
        "x2robot_utils",
        "x2robot_utils.geometry",
        "x2robot_utils.tcp_helpers",
        "x2robot_dataset",
        "x2robot_dataset.common",
        "x2robot_dataset.common.constants",
    )
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in blocked_modules}
    for mod_name in blocked_modules:
        sys.modules.setdefault(mod_name, _mock.MagicMock())

    spec = importlib.util.spec_from_file_location("_v1_data_utils", src)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    try:
        try:
            spec.loader.exec_module(mod)
        except Exception:
            # Tolerate any unrelated import error inside v1; if our symbol still
            # bound earlier in the file, the partial module is enough.
            pass
    finally:
        for name, value in previous.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return getattr(mod, "process_car_pose_to_base_velocity", None)


_v1_process = _try_load_v1_process()
_v1_skip_reason = (
    "v1 source not found (set X2ROBOT_DATASET_V1_PATH or place at "
    f"{_V1_DEFAULT_ROOT})"
)


@pytest.fixture(scope="module")
def v1_process():
    if _v1_process is None:
        pytest.skip(_v1_skip_reason)
    return _v1_process


def _v1_v2_equal(v1_process_fn, pose: np.ndarray) -> bool:
    """Both implementations produce byte-identical (velocity, valid)."""
    v1_result = v1_process_fn(pose)
    v1_vel = v1_result["base_velocity_decomposed"]
    v1_valid = v1_result["valid"]
    v2_vel, v2_valid = process_car_pose_to_base_velocity(pose)
    return (
        v1_valid == v2_valid
        and v1_vel.shape == v2_vel.shape
        and np.array_equal(v1_vel, v2_vel)
    )


def test_v1_compat_noisy_straight(v1_process):
    rng = np.random.default_rng(0)
    n = 100
    x = np.linspace(0, 2, n) + 0.01 * rng.standard_normal(n)
    pose = np.stack([x, np.zeros(n), np.zeros(n)], axis=1)
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_jump_inserted(v1_process):
    pose = np.stack(
        [np.linspace(0, 1, 100), np.zeros(100), np.zeros(100)],
        axis=1,
    )
    pose[50, 0] = 5.0  # large jump in x
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_outliers(v1_process):
    rng = np.random.default_rng(1)
    pose = np.stack(
        [
            np.linspace(0, 1, 100),
            0.05 * rng.standard_normal(100),
            0.01 * rng.standard_normal(100),
        ],
        axis=1,
    )
    pose[30, 1] = 100.0   # y outlier
    pose[70, 2] = -50.0   # theta outlier
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_circular_with_yaw_drift(v1_process):
    n = 150
    s = np.linspace(0, 2 * np.pi, n)
    pose = np.stack([np.cos(s) - 1, np.sin(s), s], axis=1)
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_min_three_frames(v1_process):
    pose = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0]], dtype=float)
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_single_frame(v1_process):
    pose = np.array([[1.0, 2.0, 0.5]])
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_empty(v1_process):
    pose = np.zeros((0, 3))
    assert _v1_v2_equal(v1_process, pose)


def test_v1_compat_random_curved_trajectory(v1_process):
    """The non-trivial case used in the original interactive comparison."""
    rng = np.random.default_rng(42)
    n = 200
    t = np.arange(n) / 20.0
    x = np.sin(0.3 * t) + 0.005 * rng.standard_normal(n)
    y = (1 - np.cos(0.3 * t)) + 0.005 * rng.standard_normal(n)
    theta = 0.3 * t + 0.01 * rng.standard_normal(n)
    pose = np.stack([x, y, theta], axis=1)
    assert _v1_v2_equal(v1_process, pose)


# --------------------------------------------------------------------------- #
# Real-world car_pose episodes (skip when data unavailable)
# --------------------------------------------------------------------------- #
#
# Synthetic cases above already exercise every code path (outlier removal,
# jump correction, smoothing, body-frame projection, validity check). These
# real-data tests are the final proof that the port stays byte-identical
# on naturally-noisy chassis trajectories from the production pipeline.
#
# Path override: set ``X2ROBOT_VELOCITY_TEST_EPISODES`` to a colon-separated
# list of episode JSON paths to use a different fixture set.

import json


def _real_episode_paths():
    override = os.environ.get("X2ROBOT_VELOCITY_TEST_EPISODES", "")
    paths = [path for path in override.split(":") if path]
    return paths or [pytest.param(
        "", marks=pytest.mark.skip(
            reason="set X2ROBOT_VELOCITY_TEST_EPISODES for external real-data coverage"
        )
    )]


def _load_car_pose(json_path):
    """Load the ``car_pose`` field as ``(n, 3)`` float64 from an episode JSON."""
    with open(json_path) as f:
        episode = json.load(f)
    frames = episode.get("data") or []
    if not frames or "car_pose" not in frames[0]:
        return None
    return np.array(
        [frame["car_pose"] for frame in frames], dtype=np.float64,
    )


@pytest.mark.parametrize("episode_path", _real_episode_paths())
def test_v1_compat_real_episode(v1_process, episode_path):
    """v1 == v2 byte-for-byte on real production car_pose trajectories."""
    if not os.path.isfile(episode_path):
        pytest.skip(f"real-data fixture missing: {episode_path}")
    pose = _load_car_pose(episode_path)
    if pose is None or len(pose) < 3:
        pytest.skip(f"episode has no usable car_pose: {episode_path}")
    assert _v1_v2_equal(v1_process, pose), (
        f"v1/v2 disagree on real episode: {episode_path}"
    )
