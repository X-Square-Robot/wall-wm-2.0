"""tests/cache/test_cache.py -- Unit tests for EpisodeCache (x2robot_dataset_v2/cache.py).

Tests
-----
- from_config disabled/enabled
- compute_key determinism and sensitivity
- load miss (empty dir)
- save → load round-trip (Episode serialization)
- rebuild flag causes cache miss
- atomic write: .json.gz file present, no .tmp residue
"""

from __future__ import annotations

import gzip
import json
import os

import pytest

from x2robot_dataset_v2.cache import EpisodeCache, _SCHEMA_VERSION
from x2robot_dataset_v2.common.episode import Episode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_episode(path: str, num_frames: int = 10, task_name: str = "test_task") -> Episode:
    """Construct a minimal Episode for testing (no real data required)."""
    return Episode(
        path=path,
        num_frames=num_frames,
        st_frame=0,
        ed_frame=num_frames,
        length=num_frames,
        episode_type="domain_x",
        task_name=task_name,
        cam_mapping={"rightImg": "0"},
    )


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class TestEpisodeCache:

    def test_from_config_disabled_returns_none(self):
        """EpisodeCache.from_config with enabled=false returns None."""
        cfg = {"enabled": False}
        assert EpisodeCache.from_config(cfg) is None

    def test_from_config_disabled_missing_key_returns_none(self):
        """EpisodeCache.from_config with no 'enabled' key (defaults false) returns None."""
        assert EpisodeCache.from_config({}) is None

    def test_from_config_enabled_returns_instance(self, tmp_path):
        """EpisodeCache.from_config with enabled=true returns an EpisodeCache instance."""
        cfg = {"enabled": True, "dir": str(tmp_path), "rebuild": False}
        cache = EpisodeCache.from_config(cfg)
        assert isinstance(cache, EpisodeCache)
        assert cache.rebuild is False

    def test_from_config_enabled_uses_default_dir(self, tmp_path, monkeypatch):
        """EpisodeCache.from_config uses default dir when 'dir' is absent."""
        # Patch os.makedirs to avoid creating ~/.cache/... in tests
        created_dirs = []
        real_makedirs = os.makedirs

        def _fake_makedirs(path, exist_ok=False):
            created_dirs.append(path)

        monkeypatch.setattr(os, "makedirs", _fake_makedirs)
        cfg = {"enabled": True}
        cache = EpisodeCache.from_config(cfg)
        assert isinstance(cache, EpisodeCache)
        # Default dir contains 'x2robot_dataset_v2'
        assert "x2robot_dataset_v2" in cache.cache_dir

    # ------------------------------------------------------------------
    # compute_key
    # ------------------------------------------------------------------

    def test_compute_key_deterministic(self, tmp_path):
        """Same inputs always produce the same SHA-256 key."""
        filter_configs = [{"type": "static_frame", "threshold": 0.01}]
        k1 = EpisodeCache.compute_key(str(tmp_path), filter_configs, 0.9)
        k2 = EpisodeCache.compute_key(str(tmp_path), filter_configs, 0.9)
        assert k1 == k2
        assert len(k1) == 64  # SHA-256 hex digest

    def test_compute_key_uses_static_frame_threshold(self, tmp_path):
        """Different static_frame thresholds produce different keys."""
        fc_a = [{"type": "static_frame", "threshold": 0.01}]
        fc_b = [{"type": "static_frame", "threshold": 0.99}]
        k_a = EpisodeCache.compute_key(str(tmp_path), fc_a, 0.9)
        k_b = EpisodeCache.compute_key(str(tmp_path), fc_b, 0.9)
        assert k_a != k_b

    def test_compute_key_uses_static_frame_mode(self, tmp_path):
        """Different static_frame modes produce different keys."""
        fc_a = [{"type": "static_frame", "params": {"mode": "strict"}}]
        fc_b = [{"type": "static_frame", "params": {"mode": "ratio"}}]
        k_a = EpisodeCache.compute_key(str(tmp_path), fc_a, 0.9)
        k_b = EpisodeCache.compute_key(str(tmp_path), fc_b, 0.9)
        assert k_a != k_b

    def test_compute_key_ignores_other_static_frame_params(self, tmp_path):
        """Non-slicing static_frame params stay out of the cache identity.

        ``normalizer_config`` DOES enter the key since the stats-content
        fingerprint joined it (stats values feed the static threshold math)
        -- hold it constant here; the fingerprint itself is covered by
        :class:`TestStatsFingerprintInCacheKey`.
        """
        fc_a = [{
            "type": "static_frame",
            "params": {
                "mode": "strict",
                "threshold": 0.004,
                "action_keys": {"a": 1},
                "normalizer_config": {"stats_file": {"sha256": "same"}},
                "action_key_mapping": {"a": ["raw_a"]},
                "rotation_repr": "rotation_6d",
                "compute_velocity_decomposed": {"enabled": True},
            },
        }]
        fc_b = [{
            "type": "static_frame",
            "params": {
                "mode": "strict",
                "threshold": 0.004,
                "action_keys": {"b": 2},
                "normalizer_config": {"stats_file": {"sha256": "same"}},
                "action_key_mapping": {"b": ["raw_b"]},
                "rotation_repr": "quat",
                "compute_velocity_decomposed": {"enabled": False},
            },
        }]
        k_a = EpisodeCache.compute_key(str(tmp_path), fc_a, 0.9)
        k_b = EpisodeCache.compute_key(str(tmp_path), fc_b, 0.9)
        assert k_a == k_b

    def test_compute_key_ignores_undeclared_filter_configs(self, tmp_path):
        """Filters that declare no cache identity reuse the same key."""
        fc_a = [{"type": "takeover", "params": {"mode": "exclude"}}]
        fc_b = [{"type": "takeover", "params": {"mode": "only"}}]
        k_a = EpisodeCache.compute_key(str(tmp_path), fc_a, 0.9)
        k_b = EpisodeCache.compute_key(str(tmp_path), fc_b, 0.9)
        assert k_a == k_b

    def test_compute_key_includes_reject_filter_params(self, tmp_path):
        """Reject checks decide which episodes exist in the cached payload,
        so their params must miss old caches when they change (the old
        whitelist silently dropped them). The pre-rename "report" alias
        resolves to the same class and the same key."""
        fc_a = [{"type": "reject", "params": {"check_frame_alignment": False}}]
        fc_b = [{"type": "reject", "params": {"check_frame_alignment": True}}]
        k_a = EpisodeCache.compute_key(str(tmp_path), fc_a, 0.9)
        k_b = EpisodeCache.compute_key(str(tmp_path), fc_b, 0.9)
        assert k_a != k_b
        # Fingerprinted dirty-file contents enter the key too.
        fc_c = [{"type": "reject", "params": {
            "check_frame_alignment": False,
            "dirty_files": [{"sha256": "aaaa", "lines": 10}],
        }}]
        fc_d = [{"type": "reject", "params": {
            "check_frame_alignment": False,
            "dirty_files": [{"sha256": "bbbb", "lines": 10}],
        }}]
        assert EpisodeCache.compute_key(str(tmp_path), fc_c, 0.9) != \
            EpisodeCache.compute_key(str(tmp_path), fc_d, 0.9)

    def test_compute_key_different_for_different_topic_paths(self, tmp_path):
        """Different topic paths produce different keys."""
        filter_configs: list = []
        k1 = EpisodeCache.compute_key(str(tmp_path / "topic_a"), filter_configs, 0.9)
        k2 = EpisodeCache.compute_key(str(tmp_path / "topic_b"), filter_configs, 0.9)
        assert k1 != k2

    def test_compute_key_different_for_different_split_ratio(self, tmp_path):
        """Different train_ratio values produce different keys."""
        filter_configs: list = []
        k1 = EpisodeCache.compute_key(str(tmp_path), filter_configs, 0.8)
        k2 = EpisodeCache.compute_key(str(tmp_path), filter_configs, 0.9)
        assert k1 != k2

    def test_compute_episode_list_key_uses_static_frame_threshold(self, tmp_path):
        """Curated episode-list keys include static_frame threshold."""
        paths = [str(tmp_path / "ep0"), str(tmp_path / "ep1")]
        fc_a = [{"type": "static_frame", "threshold": 0.01}]
        fc_b = [{"type": "static_frame", "threshold": 0.99}]
        k_a = EpisodeCache.compute_episode_list_key(paths, fc_a, "ratio")
        k_b = EpisodeCache.compute_episode_list_key(paths, fc_b, "ratio")
        assert k_a != k_b

    def test_compute_episode_list_key_ignores_undeclared_filter_configs(self, tmp_path):
        """Curated episode-list keys ignore filters with no declared identity."""
        paths = [str(tmp_path / "ep0"), str(tmp_path / "ep1")]
        fc_a = [{"type": "takeover", "params": {"mode": "exclude"}}]
        fc_b = [{"type": "takeover", "params": {"mode": "only"}}]
        k_a = EpisodeCache.compute_episode_list_key(paths, fc_a, "ratio")
        k_b = EpisodeCache.compute_episode_list_key(paths, fc_b, "ratio")
        assert k_a == k_b

    def test_compute_episode_list_key_includes_reject_filter_params(self, tmp_path):
        paths = [str(tmp_path / "ep0"), str(tmp_path / "ep1")]
        fc_a = [{"type": "reject", "params": {"check_frame_alignment": False}}]
        fc_b = [{"type": "reject", "params": {"check_frame_alignment": True}}]
        k_a = EpisodeCache.compute_episode_list_key(paths, fc_a, "ratio")
        k_b = EpisodeCache.compute_episode_list_key(paths, fc_b, "ratio")
        assert k_a != k_b

    def test_filter_sensitive_key_preserves_legacy_full_filter_identity(self, tmp_path):
        """Legacy fallback keys still include all filter configs."""
        fc_a = [{"type": "report", "params": {"check_frame_alignment": False}}]
        fc_b = [{"type": "report", "params": {"check_frame_alignment": True}}]
        k_a = EpisodeCache.compute_filter_sensitive_key(str(tmp_path), fc_a, 0.9)
        k_b = EpisodeCache.compute_filter_sensitive_key(str(tmp_path), fc_b, 0.9)
        assert k_a != k_b

    def test_key_candidates_deduplicates_identical_keys(self):
        assert EpisodeCache.key_candidates("a", "a") == ["a"]
        assert EpisodeCache.key_candidates("a", "b") == ["a", "b"]

    # ------------------------------------------------------------------
    # load miss
    # ------------------------------------------------------------------

    def test_load_miss_returns_none_empty_dir(self, tmp_path):
        """load() returns None when cache directory is empty (cache miss)."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)
        result = cache.load(key)
        assert result is None

    def test_load_miss_returns_none_wrong_key(self, tmp_path):
        """load() returns None when given a key for which no file exists."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        result = cache.load("nonexistent_key_abc123")
        assert result is None

    def test_exists_is_lightweight_presence_check(self, tmp_path):
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)
        assert cache.exists(key) is False

        cache.save(key, [_make_episode(str(tmp_path / "ep0"))], [])
        assert cache.exists(key) is True
        assert EpisodeCache(cache_dir=str(tmp_path), rebuild=True).exists(key) is False

    # ------------------------------------------------------------------
    # save / load round-trip
    # ------------------------------------------------------------------

    def test_save_and_load_roundtrip(self, tmp_path):
        """save() then load() returns episodes with structural fields preserved.

        The four metadata fields (task_name, cam_mapping, instruction,
        action_key_mapping) are intentionally stripped from the cache --
        YAML is their single source of truth -- so they reset to dataclass
        defaults on load. See ``cache._CACHE_OMIT_FIELDS``.
        """
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)

        train_eps = [
            _make_episode(str(tmp_path / "ep0"), num_frames=5, task_name="task_a"),
            _make_episode(str(tmp_path / "ep1"), num_frames=10, task_name="task_b"),
        ]
        val_eps = [
            _make_episode(str(tmp_path / "ep2"), num_frames=8, task_name="task_a"),
        ]

        cache.save(key, train_eps, val_eps)
        result = cache.load(key)

        assert result is not None
        loaded_train, loaded_val = result

        assert len(loaded_train) == len(train_eps)
        assert len(loaded_val) == len(val_eps)

        # Structural fields survive the round-trip
        for orig, loaded in zip(train_eps, loaded_train):
            assert loaded.path == orig.path
            assert loaded.num_frames == orig.num_frames
            assert loaded.st_frame == orig.st_frame
            assert loaded.ed_frame == orig.ed_frame
            assert loaded.length == orig.length
            assert loaded.episode_type == orig.episode_type

        # Metadata fields are stripped — load returns dataclass defaults
        for loaded in loaded_train:
            assert loaded.task_name == "others"
            assert loaded.cam_mapping == {}
            assert loaded.instruction is None
            assert loaded.action_key_mapping is None

        orig_val = val_eps[0]
        loaded_val_ep = loaded_val[0]
        assert loaded_val_ep.path == orig_val.path
        assert loaded_val_ep.num_frames == orig_val.num_frames
        assert loaded_val_ep.task_name == "others"

    def test_save_and_load_empty_lists(self, tmp_path):
        """save() / load() handles empty episode lists correctly."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 1.0)

        cache.save(key, [], [])
        result = cache.load(key)

        assert result is not None
        train_eps, val_eps = result
        assert train_eps == []
        assert val_eps == []

    def test_legacy_failed_entries_are_cache_misses(self, tmp_path):
        """Old failed-topic entries are ignored instead of reused as cache hits."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 1.0)
        path = tmp_path / f"{key}.json.gz"

        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(
                {
                    "_v": _SCHEMA_VERSION,
                    "status": "failed",
                    "topic_path": str(tmp_path),
                    "error_type": "ValueError",
                    "error_msg": "No valid episodes discovered",
                },
                f,
            )

        assert not hasattr(cache, "save_failed")
        assert cache.exists(key) is False
        assert cache.load(key) is None
        status, payload, meta = cache.load_with_status(key)
        assert status == "miss"
        assert payload is None
        assert meta is None

    def test_save_and_load_episodes_with_optional_fields(self, tmp_path):
        """Filter-product fields survive; source metadata is stripped."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)

        ep = Episode(
            path=str(tmp_path / "ep_opt"),
            num_frames=20,
            st_frame=2,
            ed_frame=22,
            length=30,
            episode_type="domain_x",
            task_name="task_optional",
            cam_mapping={"cam0": "0", "cam1": "1"},
            no_static_frames=[3, 5, 7, 9],
            iter_st=1,
            iter_ed=4,
            is_takeover_data=True,
            instruction="pick up the cup",
        )

        cache.save(key, [ep], [])
        result = cache.load(key)
        assert result is not None
        loaded_ep = result[0][0]

        assert loaded_ep.no_static_frames == [3, 5, 7, 9]
        assert loaded_ep.iter_st == 1
        assert loaded_ep.iter_ed == 4
        assert loaded_ep.is_takeover_data is True
        # instruction is stripped from cache; YAML is the single source of truth
        assert loaded_ep.instruction is None

    def test_metadata_fields_stripped_from_serialized_cache(self, tmp_path):
        """The on-disk JSON does not contain omitted source metadata keys."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)

        ep = Episode(
            path=str(tmp_path / "ep_meta"),
            num_frames=10,
            st_frame=0,
            ed_frame=10,
            length=10,
            episode_type="domain_x",
            task_name="task_meta",
            cam_mapping={"cam0": "0"},
            instruction="do something",
            action_key_mapping={"a": "b"},
        )

        cache.save(key, [ep], [])

        gz_path = os.path.join(str(tmp_path), f"{key}.json.gz")
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            data = json.load(f)

        ep_dict = data["train"][0]
        for omitted in (
            "task_name",
            "source_type",
            "cam_mapping",
            "instruction",
            "action_key_mapping",
        ):
            assert omitted not in ep_dict, (
                f"{omitted!r} should be stripped from cache but was found in {ep_dict}"
            )

    # ------------------------------------------------------------------
    # rebuild flag
    # ------------------------------------------------------------------

    def test_rebuild_flag_causes_miss(self, tmp_path):
        """rebuild=True cache always returns None on load, even after save."""
        # First, save with a normal cache
        normal_cache = EpisodeCache(cache_dir=str(tmp_path), rebuild=False)
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)
        train_eps = [_make_episode(str(tmp_path / "ep0"))]
        normal_cache.save(key, train_eps, [])

        # Verify the file exists
        gz_path = os.path.join(str(tmp_path), f"{key}.json.gz")
        assert os.path.exists(gz_path), "Cache file should exist after save"

        # Now load with rebuild=True -- should be a miss despite file existing
        rebuild_cache = EpisodeCache(cache_dir=str(tmp_path), rebuild=True)
        result = rebuild_cache.load(key)
        assert result is None, "rebuild=True should always return None from load()"

    # ------------------------------------------------------------------
    # atomic write
    # ------------------------------------------------------------------

    def test_atomic_write_creates_gz_file(self, tmp_path):
        """save() produces a .json.gz file and leaves no .tmp residue."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)
        eps = [_make_episode(str(tmp_path / "ep0"))]

        cache.save(key, eps, [])

        # Expected cache file
        gz_path = os.path.join(str(tmp_path), f"{key}.json.gz")
        assert os.path.exists(gz_path), ".json.gz file should exist after save"

        # No .tmp files should remain
        tmp_files = [f for f in os.listdir(str(tmp_path)) if ".tmp." in f]
        assert tmp_files == [], f"Unexpected .tmp files after save: {tmp_files}"

    def test_atomic_write_produces_valid_gzip_json(self, tmp_path):
        """The saved .json.gz file is a valid gzip-compressed JSON document."""
        cache = EpisodeCache(cache_dir=str(tmp_path))
        key = EpisodeCache.compute_key(str(tmp_path), [], 0.9)
        eps = [_make_episode(str(tmp_path / "ep0"))]

        cache.save(key, eps, [])

        gz_path = os.path.join(str(tmp_path), f"{key}.json.gz")
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            data = json.load(f)

        assert "_v" in data
        assert "train" in data
        assert "val" in data
        assert isinstance(data["train"], list)
        assert isinstance(data["val"], list)

    # ------------------------------------------------------------------
    # Episode to_dict / from_dict
    # ------------------------------------------------------------------

    def test_episode_to_dict_from_dict_roundtrip(self, tmp_path):
        """Episode.to_dict() / Episode.from_dict() are perfect inverses."""
        ep = _make_episode(str(tmp_path / "ep_serial"), num_frames=15)
        d = ep.to_dict()
        restored = Episode.from_dict(d)
        assert restored == ep

    def test_episode_to_dict_is_json_serializable(self, tmp_path):
        """Episode.to_dict() output can be serialized to JSON without error."""
        ep = _make_episode(str(tmp_path / "ep_json"))
        d = ep.to_dict()
        serialized = json.dumps(d)  # Should not raise
        assert isinstance(serialized, str)


class TestStatsFingerprintInCacheKey:
    """normalizer stats CONTENT joins static_frame's cache identity."""

    def _key(self, tmp, stats_path):
        cfgs = [{"type": "static_frame",
                 "params": {"mode": "strict", "threshold": 0.004,
                            "normalizer_config": {"stats_file": stats_path}}}]
        return EpisodeCache.compute_key(str(tmp), cfgs, 0.99)

    def test_content_change_rekeys(self, tmp_path):
        a = tmp_path / "a.json"; a.write_text('{"domain_x": 1}')
        k1 = self._key(tmp_path, str(a))
        a.write_text('{"domain_x": 2}')
        k2 = self._key(tmp_path, str(a))
        assert k1 != k2

    def test_path_move_same_content_keeps_key(self, tmp_path):
        a = tmp_path / "a.json"; a.write_text('{"s": 1}')
        b = tmp_path / "moved" / "b.json"
        b.parent.mkdir(); b.write_text('{"s": 1}')
        assert self._key(tmp_path, str(a)) == self._key(tmp_path, str(b))

    def test_no_normalizer_config_key_unchanged(self, tmp_path):
        # Configs without a normalizer keep their historical keys.
        cfgs = [{"type": "static_frame",
                 "params": {"mode": "strict", "threshold": 0.004}}]
        legacy_style = EpisodeCache.compute_key(str(tmp_path), cfgs, 0.99)
        pre_stats = EpisodeCache.compute_pre_stats_key(str(tmp_path), cfgs, 0.99)
        assert legacy_style == pre_stats

    def test_pre_stats_key_equals_key_without_fingerprint(self, tmp_path):
        a = tmp_path / "a.json"; a.write_text('{"s": 1}')
        with_stats = [{"type": "static_frame",
                       "params": {"mode": "strict", "threshold": 0.004,
                                  "normalizer_config": {"stats_file": str(a)}}}]
        without = [{"type": "static_frame",
                    "params": {"mode": "strict", "threshold": 0.004}}]
        # transitional key of the stats-bearing config == old primary key
        assert (EpisodeCache.compute_pre_stats_key(str(tmp_path), with_stats, 0.99)
                == EpisodeCache.compute_key(str(tmp_path), without, 0.99))

    def test_lookup_accepts_pre_stats_key_when_opted_in(self, tmp_path, monkeypatch):
        from x2robot_dataset_v2.samplers.frame_index import _topic_cache_lookup_keys
        a = tmp_path / "a.json"; a.write_text('{"s": 1}')
        cfgs = [{"type": "static_frame",
                 "params": {"mode": "strict", "threshold": 0.004,
                            "normalizer_config": {"stats_file": str(a)}}}]
        primary = EpisodeCache.compute_key(str(tmp_path), cfgs, 0.99)
        pre = EpisodeCache.compute_pre_stats_key(str(tmp_path), cfgs, 0.99)
        monkeypatch.delenv("X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS", raising=False)
        keys_off = _topic_cache_lookup_keys(
            EpisodeCache, primary, str(tmp_path), cfgs, 0.99)
        assert pre not in keys_off
        monkeypatch.setenv("X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS", "1")
        keys_on = _topic_cache_lookup_keys(
            EpisodeCache, primary, str(tmp_path), cfgs, 0.99)
        assert keys_on[0] == primary and pre in keys_on
