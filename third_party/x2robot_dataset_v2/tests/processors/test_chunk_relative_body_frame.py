"""Body-frame chunk-relative deltas (contract v0: dp = R_a^T (p_t - p_a),
dR = R_a^T R_t), their inverse, the stats-file frame label, and the gripper
opening-ratio mapping."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from x2robot_dataset_v2.processors.action.chunk_relative_action import (
    EE20_LAYOUT,
    FRAME_BODY,
    FRAME_WORLD,
    _ChunkRelativeStatsAccumulator,
    apply_gripper_opening_ratio,
    compose_absolute_action_targets,
    compose_chunk_relative_to_absolute,
    compute_chunk_relative_targets,
    gripper_slot_indices,
    load_chunk_relative_action_stats,
)
from x2robot_dataset_v2.processors.action.rotation import RotationConverter

CHUNK = 4
HORIZON = 12


def _random_rot6d(rng, n):
    euler = rng.uniform(-1.5, 1.5, size=(n, 3))
    return RotationConverter.euler_to_6d(euler)


def _random_trajectory(rng, batch=2, horizon=HORIZON):
    """Absolute [B, 1+H, 20] trajectory (obs at index 0) and its t0-relative
    unnorm_action in the loader's world convention."""
    abs_traj = np.zeros((batch, horizon + 1, 20))
    for b in range(batch):
        for arm, (ps, rs, g) in enumerate(((slice(0, 3), slice(3, 9), 9), (slice(10, 13), slice(13, 19), 19))):
            abs_traj[b, :, ps] = np.cumsum(rng.normal(0, 0.02, size=(horizon + 1, 3)), axis=0) + rng.uniform(-0.5, 0.5, 3)
            abs_traj[b, :, rs] = _random_rot6d(rng, horizon + 1)
            abs_traj[b, :, g] = rng.uniform(0, 5, size=horizon + 1)
    obs = torch.tensor(abs_traj[:, :1, :])
    rel = np.zeros((batch, horizon, 20))
    for b in range(batch):
        for ps, rs, g in ((slice(0, 3), slice(3, 9), 9), (slice(10, 13), slice(13, 19), 19)):
            rel[b, :, ps] = abs_traj[b, 1:, ps] - abs_traj[b, 0, ps]
            R0 = RotationConverter.rotation_6d_to_matrix(abs_traj[b, :1, rs])[0]
            Rt = RotationConverter.rotation_6d_to_matrix(abs_traj[b, 1:, rs])
            rel[b, :, rs] = (Rt @ R0.T)[:, :2, :].reshape(-1, 6)          # world convention R_t R_0^T
            rel[b, :, g] = abs_traj[b, 1:, g]
    return abs_traj, obs, torch.tensor(rel)


class TestBodyFrame:
    def test_round_trip_body(self):
        rng = np.random.default_rng(0)
        abs_traj, obs, rel = _random_trajectory(rng)
        chunk_rel, chunk_start = compute_chunk_relative_targets(obs, rel, CHUNK, frame=FRAME_BODY)
        back = compose_chunk_relative_to_absolute(chunk_start, chunk_rel, chunk_size=CHUNK, frame=FRAME_BODY)
        np.testing.assert_allclose(back.numpy(), abs_traj[:, 1:, :], atol=1e-9)

    def test_round_trip_world_matches_legacy(self):
        rng = np.random.default_rng(1)
        abs_traj, obs, rel = _random_trajectory(rng)
        chunk_rel, chunk_start = compute_chunk_relative_targets(obs, rel, CHUNK, frame=FRAME_WORLD)
        legacy, legacy_start = compute_chunk_relative_targets(obs, rel, CHUNK)
        np.testing.assert_allclose(chunk_rel.numpy(), legacy.numpy())
        back = compose_chunk_relative_to_absolute(chunk_start, chunk_rel, chunk_size=CHUNK, frame=FRAME_WORLD)
        np.testing.assert_allclose(back.numpy(), abs_traj[:, 1:, :], atol=1e-9)
        np.testing.assert_allclose(back.numpy(), compose_absolute_action_targets(obs, rel).numpy(), atol=1e-9)

    def test_body_deltas_invariant_to_global_rigid_transform(self):
        """Rotating + translating the whole trajectory (a different base /
        first-frame convention) must leave body-frame targets unchanged and
        change world-frame ones."""
        rng = np.random.default_rng(2)
        abs_traj, obs, rel = _random_trajectory(rng)
        G = RotationConverter.rotation_6d_to_matrix(_random_rot6d(rng, 1))[0]
        t = rng.uniform(-1, 1, 3)
        moved = abs_traj.copy()
        for ps, rs, _ in ((slice(0, 3), slice(3, 9), 9), (slice(10, 13), slice(13, 19), 19)):
            moved[..., ps] = abs_traj[..., ps] @ G.T + t
            Rm = np.einsum("ij,btjk->btik", G, RotationConverter.rotation_6d_to_matrix(abs_traj[..., rs].reshape(-1, 6)).reshape(*abs_traj.shape[:2], 3, 3))
            moved[..., rs] = Rm[..., :2, :].reshape(*abs_traj.shape[:2], 6)
        # rebuild the loader-side t0-relative inputs for the moved trajectory
        obs_m = torch.tensor(moved[:, :1, :])
        rel_m = np.zeros_like(rel.numpy())
        for b in range(moved.shape[0]):
            for ps, rs, g in ((slice(0, 3), slice(3, 9), 9), (slice(10, 13), slice(13, 19), 19)):
                rel_m[b, :, ps] = moved[b, 1:, ps] - moved[b, 0, ps]
                R0 = RotationConverter.rotation_6d_to_matrix(moved[b, :1, rs])[0]
                Rt = RotationConverter.rotation_6d_to_matrix(moved[b, 1:, rs])
                rel_m[b, :, rs] = (Rt @ R0.T)[:, :2, :].reshape(-1, 6)
                rel_m[b, :, g] = moved[b, 1:, g]
        body, _ = compute_chunk_relative_targets(obs, rel, CHUNK, frame=FRAME_BODY)
        body_m, _ = compute_chunk_relative_targets(obs_m, torch.tensor(rel_m), CHUNK, frame=FRAME_BODY)
        np.testing.assert_allclose(body.numpy(), body_m.numpy(), atol=1e-9)
        world, _ = compute_chunk_relative_targets(obs, rel, CHUNK, frame=FRAME_WORLD)
        world_m, _ = compute_chunk_relative_targets(obs_m, torch.tensor(rel_m), CHUNK, frame=FRAME_WORLD)
        assert not np.allclose(world.numpy()[..., :3], world_m.numpy()[..., :3])

    def test_body_first_step_is_in_anchor_frame(self):
        """A pure forward move along the anchor's own x axis must read as +x."""
        obs = torch.zeros(1, 1, 20)
        yaw = np.pi / 2
        r6 = RotationConverter.euler_to_6d(np.array([[0.0, 0.0, yaw]]))[0]
        obs[0, 0, 3:9] = torch.tensor(r6); obs[0, 0, 13:19] = torch.tensor(r6)
        rel = torch.zeros(1, CHUNK, 20)
        # world-frame step: anchor x axis (yaw 90deg) is world +y
        rel[0, :, 1] = 0.1; rel[0, :, 11] = 0.1
        for i, v in enumerate((1, 0, 0, 0, 1, 0)):   # identity rotation delta (world convention)
            rel[0, :, 3 + i] = v; rel[0, :, 13 + i] = v
        body, _ = compute_chunk_relative_targets(obs, rel, CHUNK, frame=FRAME_BODY)
        np.testing.assert_allclose(body[0, :, :3].numpy(), np.tile([0.1, 0.0, 0.0], (CHUNK, 1)), atol=1e-9)

    def test_invalid_frame(self):
        obs = torch.zeros(1, 1, 20); rel = torch.zeros(1, CHUNK, 20)
        with pytest.raises(ValueError, match="frame must be one of"):
            compute_chunk_relative_targets(obs, rel, CHUNK, frame="camera")


class TestStatsFrameLabel:
    def test_provenance_frame_roundtrip_and_mismatch(self, tmp_path):
        rng = np.random.default_rng(3)
        _, obs, rel = _random_trajectory(rng)
        acc = _ChunkRelativeStatsAccumulator.new(CHUNK, frame=FRAME_BODY)
        acc.update(obs, rel)
        stats = acc.finalize(dataset_type="domain_x")
        assert stats["_provenance"]["frame"] == FRAME_BODY
        p = tmp_path / "stats.json"
        p.write_text(json.dumps(stats))
        mean, std = load_chunk_relative_action_stats(str(p), chunk_size=CHUNK, dataset_type="domain_x", frame=FRAME_BODY)
        assert mean.shape == (20,) and std.shape == (20,)
        with pytest.raises(ValueError, match="frame='body'"):
            load_chunk_relative_action_stats(str(p), chunk_size=CHUNK, dataset_type="domain_x", frame=FRAME_WORLD)

    def test_legacy_file_without_frame_is_world(self, tmp_path):
        rng = np.random.default_rng(4)
        _, obs, rel = _random_trajectory(rng)
        stats = _ChunkRelativeStatsAccumulator.new(CHUNK).finalize(dataset_type="domain_x") if False else None
        acc = _ChunkRelativeStatsAccumulator.new(CHUNK); acc.update(obs, rel)
        stats = acc.finalize(dataset_type="domain_x")
        del stats["_provenance"]["frame"]
        p = tmp_path / "legacy.json"; p.write_text(json.dumps(stats))
        load_chunk_relative_action_stats(str(p), chunk_size=CHUNK, dataset_type="domain_x")  # default world
        with pytest.raises(ValueError):
            load_chunk_relative_action_stats(str(p), chunk_size=CHUNK, dataset_type="domain_x", frame=FRAME_BODY)


class TestGripperRatio:
    def test_slots_and_mapping(self):
        assert gripper_slot_indices(EE20_LAYOUT) == (9, 19)
        v = torch.zeros(2, 3, 20); v[..., 9] = 5.0; v[..., 19] = 2.5; v[..., 0] = 7.0
        out = apply_gripper_opening_ratio(v, 0.0, 5.0)
        assert torch.allclose(out[..., 9], torch.ones(2, 3)) and torch.allclose(out[..., 19], torch.full((2, 3), 0.5))
        assert torch.allclose(out[..., 0], torch.full((2, 3), 7.0))
        # reversed polarity + clipping
        v2 = np.array([[0.2] + [0] * 8 + [0.0] + [0] * 9 + [1.5]])
        out2 = apply_gripper_opening_ratio(v2, 1.0, 0.0)          # 1 = closed, 0 = open
        assert out2[0, 9] == pytest.approx(1.0) and out2[0, 19] == pytest.approx(0.0)
        with pytest.raises(ValueError):
            apply_gripper_opening_ratio(v, 1.0, 1.0)


class TestProcessorPlumbing:
    """chunk_relative_targets.frame / gripper_ratio_by_domain reach the
    ee20chunkrel processor and fail closed against a mismatching stats file."""

    @staticmethod
    def _stats_file(tmp_path, *, frame, gripper_ratio=None, name="stats.json"):
        rng = np.random.default_rng(5)
        _, obs, rel = _random_trajectory(rng, horizon=16)
        acc = _ChunkRelativeStatsAccumulator.new(16, frame=frame)
        acc.update(obs, rel)
        stats = acc.finalize(dataset_type="domain_x")
        if gripper_ratio is not None:
            stats["_provenance"]["gripper_ratio_by_domain"] = gripper_ratio
        p = tmp_path / name
        p.write_text(json.dumps(stats))
        return str(p)

    @staticmethod
    def _processor(stats_path, **targets):
        from x2robot_dataset_v2.processors.action.chunk_relative_action import (
            ABS_PROPRIO_OBS_KEYS,
            CHUNK_RELATIVE_PREDICT_KEY_DIMS,
        )
        from x2robot_dataset_v2.processors.action.chunk_relative_ee20_action_processor import (
            ChunkRelativeEE20ActionProcessor,
        )
        return ChunkRelativeEE20ActionProcessor(
            predict_action_keys=dict(CHUNK_RELATIVE_PREDICT_KEY_DIMS),
            obs_action_keys=dict(zip(ABS_PROPRIO_OBS_KEYS, (3, 6, 1, 3, 6, 1))),
            rotation_keys=[k for k, d in CHUNK_RELATIVE_PREDICT_KEY_DIMS if d == 6],
            rotation_repr="rotation_6d",
            action_horizon=16,
            chunk_relative_targets={"chunk_size": 16, "action_stats_path": stats_path,
                                    "proprio_stats_path": stats_path, **targets},
        )

    def test_frame_body_loads_matching_stats(self, tmp_path):
        p = self._stats_file(tmp_path, frame=FRAME_BODY)
        proc = self._processor(p, frame="body")
        assert proc._frame == FRAME_BODY
        mean, std = proc._get_chunk_relative_action_stats("domain_x")
        assert mean.shape == (20,)

    def test_frame_mismatch_fails_closed(self, tmp_path):
        p = self._stats_file(tmp_path, frame=FRAME_WORLD)
        proc = self._processor(p, frame="body")
        with pytest.raises(ValueError, match="frame='world'"):
            proc._get_chunk_relative_action_stats("domain_x")

    def test_bad_frame_value(self, tmp_path):
        p = self._stats_file(tmp_path, frame=FRAME_WORLD)
        with pytest.raises(ValueError, match="frame must be one of"):
            self._processor(p, frame="camera")

    def test_gripper_ratio_requires_matching_provenance(self, tmp_path):
        ratio = {"domain_x": [0.0, 5.0], "domain_r": [0.0, 1.2]}
        p_ok = self._stats_file(tmp_path, frame=FRAME_WORLD, gripper_ratio=ratio, name="ok.json")
        proc = self._processor(p_ok, gripper_ratio_by_domain=ratio)
        assert proc._gripper_ratio_by_domain == {"domain_x": (0.0, 5.0), "domain_r": (0.0, 1.2)}
        proc._get_chunk_relative_action_stats("domain_x")            # matching provenance: fine
        with pytest.raises(ValueError, match="gripper_ratio_by_domain is not set"):
            self._processor(p_ok)._get_chunk_relative_action_stats("domain_x")   # stats in ratio units, rows in raw units
        p_none = self._stats_file(tmp_path, frame=FRAME_WORLD, name="none.json")
        proc_none = self._processor(p_none, gripper_ratio_by_domain=ratio)   # construction never touches the file
        with pytest.raises(ValueError, match="carries no _provenance.gripper_ratio_by_domain"):
            proc_none._get_chunk_relative_action_stats("domain_x")
        p_diff = self._stats_file(tmp_path, frame=FRAME_WORLD, gripper_ratio={"domain_x": [0.0, 4.0]}, name="diff.json")
        with pytest.raises(ValueError, match="differs from the stats file"):
            self._processor(p_diff, gripper_ratio_by_domain={"domain_x": [0.0, 5.0]})._get_chunk_relative_action_stats("domain_x")
        missing = self._processor(tmp_path / "does_not_exist.json", gripper_ratio_by_domain=ratio)   # e.g. cache warmup before stats exist
        assert missing._gripper_ratio_by_domain is not None
        with pytest.raises(ValueError, match="distinct values"):
            self._processor(p_ok, gripper_ratio_by_domain={"domain_x": [1.0, 1.0]})


# ---- normalization: q01_q99 ---------------------------------------------------

from x2robot_dataset_v2.processors.action.chunk_relative_action import (  # noqa: E402
    NORMALIZATION_Q01_Q99,
    _ChunkRelativeStatsAccumulator,
)


def _synthetic_batches(n_batches=6, batch=32, horizon=64, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        prop = torch.zeros(batch, 1, 20)
        prop[..., 3:9] = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
        prop[..., 13:19] = torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32)
        act = prop.repeat(1, horizon, 1).clone()
        # heavy-tailed translation deltas: a few 10x outliers must not set the scale
        drift = torch.from_numpy(rng.standard_t(2, size=(batch, horizon, 3)).astype(np.float32)) * 0.01
        act[..., 0:3] += drift.cumsum(1)
        act[..., 9:10] = torch.from_numpy(rng.uniform(0, 1, size=(batch, horizon, 1)).astype(np.float32))
        yield prop, act


def test_q01_q99_stats_are_the_quantile_affine_and_keep_moments():
    acc = _ChunkRelativeStatsAccumulator.new(chunk_size=16, reservoir_rows=5000, seed=1)
    for prop, act in _synthetic_batches():
        acc.update(prop, act)
    out = acc.finalize(dataset_type="synthetic", normalization=NORMALIZATION_Q01_Q99)
    e = out["synthetic"]["follow_left_ee_cartesian_pos_relative"]
    q01, q99, mean, std = (np.asarray(e[k]) for k in ("q01", "q99", "mean", "std"))
    np.testing.assert_allclose(mean, (q01 + q99) / 2, atol=1e-9)
    np.testing.assert_allclose(std, (q99 - q01) / 2, atol=1e-9)
    assert "raw_mean" in e and "raw_std" in e
    # (x - mean) / std == (x - q01) / (q99 - q01) * 2 - 1
    x = np.linspace(q01, q99, 5)
    np.testing.assert_allclose((x - mean) / std, (x - q01) / (q99 - q01) * 2 - 1, atol=1e-9)
    assert out["_provenance"]["normalization"] == "q01_q99"
    assert out["_provenance"]["reservoir_rows"] == 5000
    # the reservoir saw every row: capacity < rows seen, so it was sampled
    assert acc._res_seen == 6 * 32 * 64 and acc._res.shape[0] == 5000
    g = out["synthetic"]["follow_left_gripper"]
    assert 0.0 <= g["q01"][0] < 0.05 and 0.95 < g["q99"][0] <= 1.0  # uniform gripper ratio


def test_zscore_mode_is_unchanged_and_loaders_check_the_label(tmp_path):
    import json
    from x2robot_dataset_v2.processors.action.chunk_relative_action import (
        load_abs_proprio_zscore_stats,
        load_chunk_relative_action_stats,
    )
    acc = _ChunkRelativeStatsAccumulator.new(chunk_size=16, reservoir_rows=1000)
    for prop, act in _synthetic_batches(n_batches=2):
        acc.update(prop, act)
    z = acc.finalize(dataset_type="synthetic")
    assert "q01" not in z["synthetic"]["follow_left_ee_cartesian_pos_relative"]
    q = acc.finalize(dataset_type="synthetic", normalization=NORMALIZATION_Q01_Q99)
    for name, blob in (("z.json", z), ("q.json", q)):
        json.dump(blob, open(tmp_path / name, "w"))
    load_chunk_relative_action_stats(str(tmp_path / "q.json"), chunk_size=16, dataset_type="synthetic", normalization="q01_q99")
    load_abs_proprio_zscore_stats(str(tmp_path / "q.json"), dataset_type="synthetic", normalization="q01_q99")
    with pytest.raises(ValueError, match="normalization"):
        load_chunk_relative_action_stats(str(tmp_path / "q.json"), chunk_size=16, dataset_type="synthetic")
    with pytest.raises(ValueError, match="normalization"):
        load_abs_proprio_zscore_stats(str(tmp_path / "z.json"), dataset_type="synthetic", normalization="q01_q99")
