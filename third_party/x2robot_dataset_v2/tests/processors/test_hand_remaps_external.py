import json

import pytest

from x2robot_dataset_v2.processors.action.hand_joint_maps import (
    HUMAN_HAND_DOF,
    load_hand_remaps,
)


def _table(canon_to_raw):
    return {"raw_dof": 3, "canon_to_raw": canon_to_raw}


def test_missing_path_yields_empty_table():
    assert load_hand_remaps(None) == {}
    assert load_hand_remaps("") == {}


def test_valid_external_table_loads(tmp_path):
    path = tmp_path / "hand_remaps.json"
    mapping = [2, None, 0] + [None] * (HUMAN_HAND_DOF - 3)
    path.write_text(json.dumps({"hand_remaps": {"test-hand": _table(mapping)}}))
    loaded = load_hand_remaps(path)
    assert loaded == {"test-hand": {"raw_dof": 3, "canon_to_raw": mapping}}


def test_wrong_table_length_is_rejected(tmp_path):
    path = tmp_path / "hand_remaps.json"
    path.write_text(json.dumps({"hand_remaps": {"test-hand": _table([0, 1])}}))
    with pytest.raises(ValueError, match="canon_to_raw must be length"):
        load_hand_remaps(path)


def test_out_of_range_raw_index_is_rejected(tmp_path):
    path = tmp_path / "hand_remaps.json"
    mapping = [0, 5] + [None] * (HUMAN_HAND_DOF - 2)
    path.write_text(json.dumps({"hand_remaps": {"test-hand": _table(mapping)}}))
    with pytest.raises(ValueError, match="out of range"):
        load_hand_remaps(path)
