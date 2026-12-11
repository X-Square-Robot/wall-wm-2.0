"""Tests for the optional normalizer and proprio-augmentation levers:
  - MinMaxNormalizer ``clip`` flag (+ build_action_normalizer plumbing)
  - _StateAugmentor proprio augmentation
  - ActionProcessor wires augmentor_config + normalizer_config(clip=False)

Both default to current behavior (clip=True, no augmentor).
"""

import json
import os
import tempfile

import numpy as np
import pytest


@pytest.fixture
def stats_file():
    stats = {"domain_e": {"k": {"min": [0.0, 0.0], "delta": [1.0, 1.0]}}}
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(stats, f)
    f.close()
    yield f.name
    os.unlink(f.name)


class TestMinMaxClamp:
    def _norm(self, stats_file, **extra):
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        cfg = {
            "type": "min_max",
            "stats_file": stats_file,
            "min_key": "min",
            "delta_key": "delta",
        }
        cfg.update(extra)
        return build_action_normalizer(cfg, key_dims={"k": 2})

    def test_clamp_on_default(self, stats_file):
        n = self._norm(stats_file)
        assert n.clip is True
        # 2*(5-0)/1 - 1 = 9 -> clipped to 1
        out = n.normalize(np.array([[5.0, 5.0]]), ["k"], "domain_e")
        assert np.allclose(out, 1.0)

    def test_clamp_off_preserves_outliers(self, stats_file):
        n = self._norm(stats_file, clip=False)
        assert n.clip is False
        out = n.normalize(np.array([[5.0, 5.0]]), ["k"], "domain_e")
        assert np.allclose(out, 9.0)

    def test_in_range_identical_regardless_of_clamp(self, stats_file):
        # within [min,max] both paths agree (the clip is a no-op there)
        x = np.array([[0.25, 0.75]])  # normalizes to [-0.5, 0.5]
        a = self._norm(stats_file).normalize(x, ["k"], "domain_e")
        b = self._norm(stats_file, clip=False).normalize(x, ["k"], "domain_e")
        assert np.allclose(a, b)


class TestStateAugmentor:
    def _aug(self, **kw):
        from x2robot_dataset_v2.processors.action.action_processor import _StateAugmentor

        return _StateAugmentor(**kw)

    def test_full_dropout(self):
        a = self._aug(dropout_prob=1.0)
        out = a.augment(np.ones((4, 14)), rng=np.random.RandomState(0))
        assert np.allclose(out, 0.0)

    def test_identity_when_off(self):
        a = self._aug(dropout_prob=0.0, augmentation_ratio=0.0)
        x = np.random.RandomState(1).randn(4, 14)
        out = a.augment(x, rng=np.random.RandomState(2))
        assert np.allclose(out, x)  # copy, unmodified
        assert out is not x

    def test_noise_only_on_selected_dims(self):
        a = self._aug(augmentation_ratio=1.0, noise_std=1.0, augmentation_dims=[0, 7])
        x = np.zeros((3, 14))
        out = a.augment(x, rng=np.random.RandomState(3))
        changed = ~np.isclose(out, 0.0)
        # only dims 0 and 7 may have changed
        assert changed[:, [0, 7]].any()
        other = [d for d in range(14) if d not in (0, 7)]
        assert np.allclose(out[:, other], 0.0)


class TestPerStepNormalizer:
    """Per-step [T,D] stats: normalize/unnormalize round-trip + coexistence with
    per-DOF [D] keys in one normalizer (train-normalize == serve-unnormalize)."""

    def _norm(self, T=4, D=2):
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        amin = np.array([[-(i + 1.0)] * D for i in range(T)])
        adelta = np.array([[2.0 * (i + 1.0)] * D for i in range(T)])
        stats = {
            "domain_e": {
                "act_rel": {"min": amin.tolist(), "delta": adelta.tolist()},  # [T,D]
                "prop": {"min": [0.0, 0.0], "delta": [10.0, 10.0]},  # [D]
            }
        }
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(stats, f)
        f.close()
        n = build_action_normalizer(
            {
                "type": "min_max",
                "stats_file": f.name,
                "min_key": "min",
                "delta_key": "delta",
                "clip": False,
            },
            key_dims={"act_rel": D, "prop": 2},
        )
        return n, f.name, T, D

    def test_per_step_vec_shape(self):
        n, path, T, D = self._norm()
        mn, dl = n._get_params(["act_rel"], "domain_e")
        assert mn.shape == (T, D) and dl.shape == (T, D)
        # proprio key in the SAME normalizer stays per-DOF [D]
        pmn, _ = n._get_params(["prop"], "domain_e")
        assert pmn.shape == (2,)
        os.unlink(path)

    def test_round_trip_TD_and_BTD(self):
        n, path, T, D = self._norm()
        raw = np.random.RandomState(0).uniform(-1, 1, (T, D)) * np.arange(1, T + 1)[:, None]
        rt = n.unnormalize(n.normalize(raw, ["act_rel"], "domain_e"), ["act_rel"], "domain_e")
        assert np.allclose(rt, raw, atol=1e-5)
        b = np.stack([raw, raw + 0.1])  # (2,T,D) — serving batched
        rtb = n.unnormalize(n.normalize(b, ["act_rel"], "domain_e"), ["act_rel"], "domain_e")
        assert np.allclose(rtb, b, atol=1e-5)
        os.unlink(path)

    def test_per_step_actually_differs_across_steps(self):
        n, path, T, D = self._norm()
        same = np.ones((T, D)) * 0.5
        out = n.normalize(same, ["act_rel"], "domain_e")
        assert not np.allclose(out[0], out[-1])  # different range per step
        os.unlink(path)

    def test_inconsistent_T_raises(self):
        from x2robot_dataset_v2.common.normalizer import build_action_normalizer

        stats = {
            "domain_e": {
                "a": {"min": [[-1.0], [-1.0]], "delta": [[2.0], [2.0]]},  # T=2
                "b": {"min": [[-1.0], [-1.0], [-1.0]], "delta": [[2.0], [2.0], [2.0]]},  # T=3
            }
        }
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(stats, f)
        f.close()
        n = build_action_normalizer(
            {"type": "min_max", "stats_file": f.name, "min_key": "min", "delta_key": "delta"},
            key_dims={"a": 1, "b": 1},
        )
        with pytest.raises(ValueError):
            n._get_params(["a", "b"], "domain_e")
        os.unlink(f.name)


class TestActionProcessorWiring:
    def test_augmentor_and_clamp_flag_built(self, stats_file):
        from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor

        ap = ActionProcessor(
            predict_action_keys={"k": 2},
            obs_action_keys={"k": 2},
            normalizer_config={
                "type": "min_max",
                "stats_file": stats_file,
                "min_key": "min",
                "delta_key": "delta",
                "clip": False,
            },
            augmentor_config={
                "dropout_prob": 0.001,
                "augmentation_ratio": 0.1,
                "noise_std": 0.01,
                "augmentation_dims": [0, 1],
            },
        )
        assert ap._augmentor is not None
        assert ap._augmentor.dropout_prob == 0.001
        assert ap._normalizer is not None
        assert ap._normalizer.clip is False

    def test_defaults_no_augmentor_clamp_on(self, stats_file):
        from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor

        ap = ActionProcessor(
            predict_action_keys={"k": 2},
            obs_action_keys={"k": 2},
            normalizer_config={
                "type": "min_max",
                "stats_file": stats_file,
                "min_key": "min",
                "delta_key": "delta",
            },
        )
        assert ap._augmentor is None
        assert ap._normalizer.clip is True
