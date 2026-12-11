"""Filter cache-key protocol: filters declare their own cache identity.

Verifies two things:

1. Protocol mechanics -- ``BaseFilter.cache_key_params`` / the type registry
   drive ``_cache_key_filter_configs``; cache.py holds no per-filter names.
2. Byte compatibility -- the protocol-driven projection reproduces the
   previous hardcoded whitelist EXACTLY (same dicts, hence same SHA-256
   keys), for both the primary and the frozen pre-slice formulas.

One INTENTIONAL divergence: reject-filter params now enter the primary key
(the whitelist silently dropped them although rejection decides which
episodes exist in the cached payload) -- covered by
``TestIntentionalDivergence``.
"""

from __future__ import annotations

import pytest

from x2robot_dataset_v2.cache import (
    EpisodeCache,
    _cache_key_filter_configs,
    _pre_slice_filter_configs,
)
from x2robot_dataset_v2.filters.base_filter import (
    BaseFilter,
    filter_class_for_type,
)


# ---------------------------------------------------------------------------
# Reference implementation: the removed whitelist, verbatim
# ---------------------------------------------------------------------------


def _legacy_whitelist(filter_configs, include_slice_identity=True):
    result = []
    for cfg in filter_configs or []:
        if not isinstance(cfg, dict):
            continue
        ftype = cfg.get("type")
        params = cfg.get("params", {})
        if not isinstance(params, dict):
            params = {}
        if ftype == "static_frame":
            key_params = {}
            for name in ("mode", "threshold"):
                if name in params:
                    key_params[name] = params[name]
                elif name in cfg:
                    key_params[name] = cfg[name]
            if include_slice_identity:
                if params.get("scene_change_dims"):
                    key_params["scene_change_dims"] = params["scene_change_dims"]
                rel = params.get("relative_key_substrings")
                if rel is not None and list(rel) != ["velocity"]:
                    key_params["relative_key_substrings"] = list(rel)
            key_cfg = {"type": "static_frame"}
            if key_params:
                key_cfg["params"] = key_params
            result.append(key_cfg)
        elif ftype == "event_clip" and include_slice_identity:
            key_cfg = {"type": "event_clip"}
            if params:
                key_cfg["params"] = params
            result.append(key_cfg)
    return result


REPRESENTATIVE_CONFIGS = [
    # Plain static_frame (historical default shape)
    [{"type": "static_frame", "params": {"mode": "strict", "threshold": 0.004}}],
    # static_frame with unrelated params that must NOT enter the key
    [{
        "type": "static_frame",
        "params": {
            "mode": "ratio", "threshold": 0.01, "keep_tail_ratio": 0.1,
            "normalize_mode": "global_stats", "rotation_source_repr": "euler",
        },
    }],
    # static_frame with scene-change params (VGA event chain)
    [{
        "type": "static_frame",
        "params": {
            "mode": "strict", "threshold": 0.004,
            "scene_change_dims": {"follow_right_ee_cartesian_pos_relative": [0, 1]},
            "relative_key_substrings": ["velocity", "relative"],
        },
    }],
    # relative_key_substrings at its default must stay OUT of the key
    [{
        "type": "static_frame",
        "params": {"mode": "strict", "threshold": 0.004,
                   "relative_key_substrings": ["velocity"]},
    }],
    # Flattened legacy shape (old tests/callers)
    [{"type": "static_frame", "mode": "strict", "threshold": 0.002}],
    # event_clip: all params in the key
    [{
        "type": "event_clip",
        "params": {"min_clip_length": 5, "skip_interval": 2, "hq_caption": True,
                   "no_subtask_generation": False, "min_required": 9,
                   "instruction_path": None},
    }],
    # Filters with no declared cache identity are excluded
    [{"type": "takeover", "params": {"mode": "only"}}],
    [{"type": "angle_outlier", "params": {"threshold": 3.0}}],
    [{"type": "window_margin", "params": {"left": 2, "right": 4}}],
    # Unknown type / malformed entries are skipped
    [{"type": "no_such_filter", "params": {"x": 1}}],
    ["not-a-dict", 42, None],
    # Mixed chain in execution order (reject excluded here: its key
    # participation is an intentional divergence, tested separately)
    [
        {"type": "static_frame", "params": {"mode": "strict", "threshold": 0.004}},
        {"type": "takeover", "params": {"mode": "exclude"}},
        {"type": "event_clip", "params": {"min_clip_length": 5, "skip_interval": 2}},
    ],
]


class TestByteCompatibility:
    @pytest.mark.parametrize("configs", REPRESENTATIVE_CONFIGS)
    def test_primary_projection_matches_legacy_whitelist(self, configs):
        assert _cache_key_filter_configs(configs) == _legacy_whitelist(
            configs, include_slice_identity=True
        )

    @pytest.mark.parametrize("configs", REPRESENTATIVE_CONFIGS)
    def test_pre_slice_projection_matches_legacy_whitelist(self, configs):
        assert _pre_slice_filter_configs(configs) == _legacy_whitelist(
            configs, include_slice_identity=False
        )

    def test_compute_key_hash_unchanged_for_static_only_config(self, tmp_path):
        # End-to-end: the SHA-256 for the most common historical config shape
        # must not move (existing cache files keep hitting).
        configs = [
            {"type": "static_frame", "params": {"mode": "strict", "threshold": 0.004}}
        ]
        key = EpisodeCache.compute_key(str(tmp_path), configs, 0.9)
        legacy_equivalent = EpisodeCache.compute_key(
            str(tmp_path),
            _legacy_whitelist(configs),
            0.9,
        )
        # Projection is idempotent: projecting an already-projected config is
        # a no-op, so both hashes agree iff the projections agree.
        assert key == legacy_equivalent


class TestIntentionalDivergence:
    """Reject params now enter the primary key (latent whitelist bug fix)."""

    REJECT_CFG = [{"type": "reject", "params": {"check_frame_alignment": True}}]

    def test_reject_params_enter_primary_projection(self):
        assert _cache_key_filter_configs(self.REJECT_CFG) == [
            {"type": "reject", "params": {"check_frame_alignment": True}}
        ]
        # The legacy whitelist dropped the entry entirely.
        assert _legacy_whitelist(self.REJECT_CFG) == []

    def test_report_alias_projects_like_reject(self):
        # Alias spelling normalizes to the canonical type: both produce
        # the same key material.
        aliased = [{"type": "report", "params": {"check_frame_alignment": True}}]
        assert _cache_key_filter_configs(aliased) == _cache_key_filter_configs(
            self.REJECT_CFG
        )

    def test_reject_stays_out_of_frozen_pre_slice_key(self):
        # The transitional formula reproduces the historical static-only
        # scheme and must not absorb the fix.
        assert _pre_slice_filter_configs(self.REJECT_CFG) == []


class TestProtocolMechanics:
    def test_registry_resolves_builtin_types(self):
        for ftype in ("static_frame", "event_clip", "reject", "takeover"):
            cls = filter_class_for_type(ftype)
            assert cls is not None and cls.filter_type == ftype

    def test_report_alias_resolves_to_reject_filter(self):
        # Pre-rename configs carry type "report"; the alias keeps them
        # resolving to RejectFilter.
        reject_cls = filter_class_for_type("reject")
        assert filter_class_for_type("report") is reject_cls

    def test_registry_unknown_type_returns_none(self):
        assert filter_class_for_type("no_such_filter") is None
        assert filter_class_for_type(None) is None

    def test_default_cache_key_params_is_none_without_fields(self):
        class _NullFilter(BaseFilter):
            filter_type = "_test_null"

            def apply(self, episode, frame_indices=None):
                return frame_indices or []

        assert _NullFilter.cache_key_params({"a": 1}) is None

    def test_declared_fields_projection(self):
        class _DeclaredFilter(BaseFilter):
            filter_type = "_test_declared"
            CACHE_KEY_FIELDS = ("alpha", "beta")

            def apply(self, episode, frame_indices=None):
                return frame_indices or []

        assert _DeclaredFilter.cache_key_params(
            {"alpha": 1, "beta": 2, "gamma": 3}
        ) == {"alpha": 1, "beta": 2}
        # Registered via __init_subclass__, usable by the cache layer
        assert filter_class_for_type("_test_declared") is _DeclaredFilter
        projected = _cache_key_filter_configs(
            [{"type": "_test_declared", "params": {"alpha": 1, "gamma": 3}}]
        )
        assert projected == [{"type": "_test_declared", "params": {"alpha": 1}}]

    def test_scene_params_change_primary_key_but_not_pre_slice_key(self, tmp_path):
        base = [
            {"type": "static_frame", "params": {"mode": "strict", "threshold": 0.004}}
        ]
        scene = [
            {"type": "static_frame", "params": {
                "mode": "strict", "threshold": 0.004,
                "scene_change_dims": {"k": [0]},
            }}
        ]
        assert EpisodeCache.compute_key(str(tmp_path), base, 0.9) != \
            EpisodeCache.compute_key(str(tmp_path), scene, 0.9)
        assert EpisodeCache.compute_pre_slice_key(str(tmp_path), base, 0.9) == \
            EpisodeCache.compute_pre_slice_key(str(tmp_path), scene, 0.9)
