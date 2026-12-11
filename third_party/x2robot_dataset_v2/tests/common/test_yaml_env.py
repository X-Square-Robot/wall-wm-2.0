"""Dataset YAML deployment variables are expanded exactly once per file."""

import pytest

from x2robot_dataset_v2.common.yaml_env import load_dataset_yaml


def test_dataset_yaml_expands_nested_values_without_touching_other_dollars(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "mounted data"))
    monkeypatch.setenv("CAPTION", "value containing $DATA_ROOT")
    path = tmp_path / "data.yml"
    path.write_text(
        "dataset:\n"
        "  path: ${DATA_ROOT}/robot\n"
        "  caption: ${CAPTION}\n"
        "  literal: 'regex \\$tail and $NOT_AN_ENV_REFERENCE'\n"
        "  numeric: 1.0e13\n"
    )
    assert load_dataset_yaml(path)["dataset"] == {
        "path": str(tmp_path / "mounted data" / "robot"),
        "caption": "value containing $DATA_ROOT",
        "literal": "regex \\$tail and $NOT_AN_ENV_REFERENCE",
        "numeric": "1.0e13",
    }


def test_dataset_yaml_undefined_variable_fails(tmp_path, monkeypatch):
    monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
    path = tmp_path / "data.yml"
    path.write_text("dataset: {path: ${UNSET_DATASET_ROOT}/robot}\n")
    with pytest.raises(ValueError, match="UNSET_DATASET_ROOT"):
        load_dataset_yaml(path)
