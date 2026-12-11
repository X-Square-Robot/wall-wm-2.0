import json

import pytest

from wall_x.model.core.action.normalizer import Normalizer
from x2robot_utils.constants.action_stats import _load


def test_missing_path_yields_empty_tables():
    assert _load(None) == ({}, {})


def test_nested_table_loads_and_merges(tmp_path):
    path = tmp_path / "stats.json"
    base = {"d1": {"j": {"min": [0.0], "delta": [1.0]}}}
    robo = {"d2": {"j": {"min": [1.0], "delta": [2.0]}}}
    path.write_text(json.dumps({
        "action_statistic_dof": base,
        "robochallenge_action_statistic_dof": robo,
    }))
    loaded, robochallenge = _load(path)
    assert robochallenge == robo
    assert loaded["d1"] == base["d1"]
    assert loaded["d2"] == robo["d2"]


def test_flat_table_is_accepted(tmp_path):
    path = tmp_path / "stats.json"
    table = {"d1": {"j": {"min": [0.0], "delta": [1.0]}}}
    path.write_text(json.dumps(table))
    assert _load(path) == (table, {})


def test_non_object_table_is_rejected(tmp_path):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="must contain an object"):
        _load(path)


def test_normalizer_rejects_empty_statistics():
    with pytest.raises(ValueError, match="Action statistics are empty"):
        Normalizer({}, {"follow_left_gripper": 1})
