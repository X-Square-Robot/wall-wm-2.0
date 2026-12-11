"""Shared episode json load cache."""
import json

import numpy as np

from x2robot_dataset_v2.filters._episode_meta import (
    _load_action_array_legacy_ok,
    _load_episode_json_ok,
    _load_keyed_frames_ok,
    episode_json_path,
    load_action_array_legacy,
    load_episode_json,
    load_keyed_frames,
)


def _clear_all():
    _load_episode_json_ok.cache_clear()
    _load_keyed_frames_ok.cache_clear()
    _load_action_array_legacy_ok.cache_clear()


def _ep(tmp_path, name="ep_0"):
    d = tmp_path / name
    d.mkdir()
    (d / f"{name}.json").write_text(json.dumps(
        {"total": 41,
         "data": [{"joint": [1.0, 2.0]}, {"joint": [3.0, 4.0]}]}))
    return str(d)


class TestSharedLoad:
    def test_single_parse_across_consumers(self, tmp_path, monkeypatch):
        """discovery/static.slice/static.apply parse the same file only once."""
        p = episode_json_path(_ep(tmp_path))
        _clear_all()
        calls = {"n": 0}
        real = json.load

        def counting(f):
            calls["n"] += 1
            return real(f)
        monkeypatch.setattr(json, "load", counting)
        assert load_episode_json(p)["total"] == 41
        assert load_keyed_frames(p)["joint"] == [[1.0, 2.0], [3.0, 4.0]]
        assert load_episode_json(p)["total"] == 41   # second read: hit
        assert calls["n"] == 1

    def test_cache_object_not_polluted_by_velocity_style_insert(
            self, tmp_path):
        """A consumer inserting keys after a shallow copy (velocity semantics) must not write into the shared object."""
        p = episode_json_path(_ep(tmp_path, "ep_v"))
        _clear_all()
        raw = dict(load_keyed_frames(p))
        raw["velocity_decomposed"] = [0, 0]          # simulate in-place injection
        assert "velocity_decomposed" not in load_keyed_frames(p)

    def test_legacy_array_semantics_and_readonly(self, tmp_path):
        p = episode_json_path(_ep(tmp_path, "ep_a"))
        _clear_all()
        arr = load_action_array_legacy(p)
        assert arr.shape == (2, 2) and arr.dtype == np.float32
        assert not arr.flags.writeable                # shared, read-only

    def test_bad_not_cached_fix_visible(self, tmp_path):
        """Failures are not cached: a fixed file is
        visible immediately; UnicodeDecodeError (truncated multi-byte) is a
        bad file, not raised (#2)."""
        d = tmp_path / "bad"
        d.mkdir()
        jp = d / "bad.json"
        jp.write_text("{not json")
        _clear_all()
        assert load_episode_json(str(jp)) is None
        assert load_episode_json(str(tmp_path / "nope.json")) is None
        jp.write_bytes('{"total": 5, "中"'.encode("utf-8")[:-2])  # truncated multi-byte
        assert load_episode_json(str(jp)) is None                # no raise, not cached
        jp.write_text('{"total": 5}')
        assert load_episode_json(str(jp))["total"] == 5          # visible once fixed
