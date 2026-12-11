"""An exported catalog is refused when the inputs it was built from have changed."""
import json
import os

import pytest

from x2robot_dataset_v2.samplers.shared_episode_catalog_config import (
    check_manifest_export_sidecar,
    export_inputs_of,
    export_sidecar_path,
)


def _cfg(tmp_path, lag_table_text="{}", mapping=None):
    lists = tmp_path / "x2.yml"; lists.write_text("sources: []\n")
    table = tmp_path / "lag.json"; table.write_text(lag_table_text)
    return {
        "sources_include": [str(lists)],
        "filters": [{"type": "reject", "params": {"dirty_episodes_files": []}}],
        "av_sync": {"enabled": True, "table_path": str(table), "source_anchor": "/test-volume"},
        "processors": {"action": {"params": {"action_key_mapping": mapping or {"a": ["b"]}}}},
    }


def _export(tmp_path, cfg):
    manifest = tmp_path / "hq.train.json"
    manifest.write_text("{}")
    with open(export_sidecar_path(str(manifest)), "w") as f:
        json.dump({"inputs_sha256": export_inputs_of(cfg)}, f)
    return str(manifest)


def test_unchanged_inputs_open(tmp_path):
    cfg = _cfg(tmp_path)
    check_manifest_export_sidecar(_export(tmp_path, cfg), cfg)


def test_a_changed_lag_table_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    manifest = _export(tmp_path, cfg)
    (tmp_path / "lag.json").write_text('{"_meta": "new"}')
    with pytest.raises(ValueError, match="re-exported"):
        check_manifest_export_sidecar(manifest, cfg)


def test_a_changed_key_mapping_is_refused(tmp_path):
    cfg = _cfg(tmp_path)
    manifest = _export(tmp_path, cfg)
    changed = _cfg(tmp_path, mapping={"a": ["c"]})
    with pytest.raises(ValueError, match="action_key_mapping"):
        check_manifest_export_sidecar(manifest, changed)


def test_the_override_downgrades_to_a_warning(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    manifest = _export(tmp_path, cfg)
    (tmp_path / "lag.json").write_text("{}\n")
    monkeypatch.setenv("X2ROBOT_SHARED_CATALOG_IGNORE_STALE", "1")
    check_manifest_export_sidecar(manifest, cfg)


def test_a_catalog_without_a_sidecar_opens_as_before(tmp_path):
    manifest = tmp_path / "old.train.json"; manifest.write_text("{}")
    check_manifest_export_sidecar(str(manifest), _cfg(tmp_path))
