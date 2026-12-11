"""ChunkRelativeActionProcessor distrusts an implausible action .npy sidecar."""
from __future__ import annotations

import numpy as np

from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
from x2robot_dataset_v2.processors.action.chunk_relative_ee20_action_processor import (
    ChunkRelativeActionProcessor,
)


def _bare(limit=3.0):
    proc = object.__new__(ChunkRelativeActionProcessor)
    proc._sidecar_position_limit = limit
    return proc


def _patch(monkeypatch, payload):
    monkeypatch.setattr(
        ActionProcessor, "_load_actions_from_sidecar",
        lambda self, episode, json_path, *, key_mapping=None: payload,
    )
    monkeypatch.setattr(
        ActionProcessor, "_sidecar_paths",
        staticmethod(lambda json_path: (json_path[:-5] + ".npy", json_path[:-5] + ".npy.meta.json")),
    )


SANE = {
    "follow_right_ee_cartesian_pos_relative": np.array([[0.45, -0.14, 0.05]] * 4),
    "follow_right_ee_rotation_6D_relative": np.array([[0.4, 0.5, 0.1]] * 4),
    "follow_right_gripper": np.array([[0.9]] * 4),
}


def test_sane_sidecar_passes_through(monkeypatch):
    _patch(monkeypatch, SANE)
    assert _bare()._load_actions_from_sidecar(None, "/x/ep.json") is SANE


def test_implausible_position_falls_back_to_json(monkeypatch):
    bad = dict(SANE, follow_right_ee_cartesian_pos_relative=np.array([[143.4, 0.3, 17.9]] * 4))
    _patch(monkeypatch, bad)
    assert _bare()._load_actions_from_sidecar(None, "/x/ep.json") is None


def test_master_arm_a_few_metres_off_is_caught(monkeypatch):
    bad = dict(SANE, follow_right_ee_cartesian_pos_relative=np.array([[-4.13, 0.0, 0.2]] * 4))
    _patch(monkeypatch, bad)
    assert _bare()._load_actions_from_sidecar(None, "/x/ep.json") is None


def test_implausible_rotation_falls_back_to_json(monkeypatch):
    bad = dict(SANE, follow_right_ee_rotation_6D_relative=np.array([[212.0, 0.5, 0.1]] * 4))
    _patch(monkeypatch, bad)
    assert _bare()._load_actions_from_sidecar(None, "/x/ep.json") is None


def test_gripper_is_not_range_checked(monkeypatch):
    ok = dict(SANE, follow_right_gripper=np.array([[120.0]] * 4))  # agibot raw gripper
    _patch(monkeypatch, ok)
    assert _bare()._load_actions_from_sidecar(None, "/x/ep.json") is ok


def test_limit_none_trusts_the_sidecar(monkeypatch):
    bad = dict(SANE, follow_right_ee_cartesian_pos_relative=np.array([[143.4, 0.3, 17.9]] * 4))
    _patch(monkeypatch, bad)
    assert _bare(limit=None)._load_actions_from_sidecar(None, "/x/ep.json") is bad


def test_missing_sidecar_stays_none(monkeypatch):
    _patch(monkeypatch, None)
    assert _bare()._load_actions_from_sidecar(None, "/x/ep.json") is None
