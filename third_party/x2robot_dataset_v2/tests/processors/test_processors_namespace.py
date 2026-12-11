"""Tests for the processors namespace and globals injection into processors/filters.

Validates:
- processors: {action: ..., text: ..., ...} is correctly parsed
- per-source processor overrides (including anti-define via null)
- globals injection into processor and filter params
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest

from x2robot_dataset_v2.common.globals_config import (
    extract_globals,
    merge_globals_into_params,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dataset_cfg(
    *,
    globals_dict: Optional[Dict[str, Any]] = None,
    processors: Optional[Dict[str, Any]] = None,
    filters: Optional[list] = None,
    sources: Optional[list] = None,
) -> Dict[str, Any]:
    """Build a minimal dataset config dict for testing."""
    cfg: Dict[str, Any] = {}
    if globals_dict is not None:
        cfg["globals"] = globals_dict
    if processors is not None:
        cfg["processors"] = processors
    if filters is not None:
        cfg["filters"] = filters
    if sources is not None:
        cfg["sources"] = sources
    return cfg


# ---------------------------------------------------------------------------
# Processors namespace reading
# ---------------------------------------------------------------------------


class TestProcessorsNamespace:

    def test_processors_action_read(self):
        """processors: {action: ...} is correctly extracted from config."""
        cfg = _make_dataset_cfg(
            processors={
                "action": {
                    "predict_action_keys": {"pos": 3},
                },
                "text": {
                    "type": "embodied",
                    "params": {"instruction_drop_ratio": 0.1},
                },
            }
        )
        procs = cfg["processors"]
        assert "action" in procs
        assert procs["action"]["predict_action_keys"] == {"pos": 3}
        assert procs["text"]["type"] == "embodied"

    def test_processors_empty_is_valid(self):
        """Empty processors: {} is a valid config (no processors built)."""
        cfg = _make_dataset_cfg(processors={})
        assert cfg["processors"] == {}

    def test_processors_all_keys(self):
        """All processor namespace keys can coexist."""
        cfg = _make_dataset_cfg(
            processors={
                "action": {"type": "default"},
                "vision": {"resolution": {}},
                "text": {"type": "embodied"},
                "grounding": {"enabled": True},
                "epilogue": {"type": "vla"},
            }
        )
        assert set(cfg["processors"].keys()) == {
            "action", "vision", "text", "grounding", "epilogue",
        }


# ---------------------------------------------------------------------------
# Per-source processor overrides
# ---------------------------------------------------------------------------


class TestPerSourceProcessors:

    def test_source_processor_override(self):
        """Source-level processors override global processors."""
        cfg = _make_dataset_cfg(
            processors={
                "text": {"type": "embodied", "params": {}},
            },
            sources=[
                {
                    "name": "multimodal",
                    "processors": {
                        "text": {
                            "type": "multimodal",
                            "params": {"cot_ratio": 0.05},
                        },
                    },
                    "paths": [],
                },
            ],
        )
        src_procs = cfg["sources"][0]["processors"]
        assert src_procs["text"]["type"] == "multimodal"
        assert src_procs["text"]["params"]["cot_ratio"] == 0.05

    def test_source_anti_define_null(self):
        """processors: {action: null} at source level disables the processor."""
        cfg = _make_dataset_cfg(
            processors={
                "action": {"predict_action_keys": {"pos": 3}},
            },
            sources=[
                {
                    "name": "multimodal",
                    "processors": {"action": None},
                    "paths": [],
                },
            ],
        )
        src_procs = cfg["sources"][0]["processors"]
        assert "action" in src_procs
        assert src_procs["action"] is None

    def test_source_inherits_when_not_declared(self):
        """Source without processors section inherits all global processors."""
        cfg = _make_dataset_cfg(
            processors={
                "text": {"type": "embodied", "params": {}},
                "action": {"predict_action_keys": {"pos": 3}},
            },
            sources=[
                {
                    "name": "action_source",
                    "paths": [],
                    # No processors key -> inherits global
                },
            ],
        )
        assert "processors" not in cfg["sources"][0]


# ---------------------------------------------------------------------------
# Globals injection into processor params
# ---------------------------------------------------------------------------


class TestGlobalsInjectionProcessors:

    def test_globals_injected_into_flat_processor(self):
        """Globals merge into processor config when no type/params nesting."""
        globals_dict = {
            "action_key_mapping": {"a": "b"},
            "rotation_repr": "rotation_6d",
        }
        proc_cfg = {"predict_action_keys": {"pos": 3}}

        # Simulate what from_config does for flat-style processors
        merged = merge_globals_into_params(globals_dict, proc_cfg)

        assert merged["action_key_mapping"] == {"a": "b"}
        assert merged["rotation_repr"] == "rotation_6d"
        assert merged["predict_action_keys"] == {"pos": 3}

    def test_globals_injected_into_typed_processor_params(self):
        """For typed processors, globals merge into the params sub-dict."""
        globals_dict = {
            "action_key_mapping": {"a": "b"},
        }
        proc_cfg = {
            "type": "embodied",
            "params": {"instruction_drop_ratio": 0.1},
        }

        # Simulate from_config: merge into params
        merged_params = merge_globals_into_params(
            globals_dict, proc_cfg.get("params", {})
        )
        assert merged_params["action_key_mapping"] == {"a": "b"}
        assert merged_params["instruction_drop_ratio"] == 0.1

    def test_globals_local_override_in_processor(self):
        """Processor-local params override globals."""
        globals_dict = {"rotation_repr": "rotation_6d"}
        proc_cfg = {"rotation_repr": "quaternion", "threshold": 0.004}

        merged = merge_globals_into_params(globals_dict, proc_cfg)
        assert merged["rotation_repr"] == "quaternion"

    def test_globals_injected_into_source_processor(self):
        """Source-level processor overrides also receive globals injection."""
        globals_dict = {
            "normalizer_config": {"stats_file": "/tmp/stats.json"},
        }
        src_proc_cfg = {
            "predict_action_keys": {"pos": 3},
        }

        merged = merge_globals_into_params(globals_dict, src_proc_cfg)
        assert merged["normalizer_config"] == {"stats_file": "/tmp/stats.json"}
        assert merged["predict_action_keys"] == {"pos": 3}


# ---------------------------------------------------------------------------
# Globals injection into filter params
# ---------------------------------------------------------------------------


class TestGlobalsInjectionFilters:

    def test_globals_injected_into_filter_with_constructor(self):
        """Filter receives only globals params accepted by its constructor."""

        class MockStaticFrameFilter:
            def __init__(
                self,
                mode="strict",
                threshold=0.004,
                normalizer_config=None,
                rotation_keys=None,
                rotation_repr=None,
                rotation_source_repr=None,
                action_keys=None,
                keep_tail_ratio=0.1,
            ):
                self.mode = mode
                self.threshold = threshold
                self.normalizer_config = normalizer_config
                self.rotation_keys = rotation_keys

        globals_dict = {
            "normalizer_config": {"stats_file": "/tmp/stats.json"},
            "rotation_keys": ["rot_a", "rot_b"],
            "rotation_repr": "rotation_6d",
            "action_key_mapping": {"a": "b"},  # NOT in filter signature
        }
        filter_params = {"mode": "strict", "threshold": 0.004}

        merged = merge_globals_into_params(
            globals_dict, filter_params, constructor=MockStaticFrameFilter
        )

        assert merged["mode"] == "strict"
        assert merged["threshold"] == 0.004
        assert merged["normalizer_config"] == {"stats_file": "/tmp/stats.json"}
        assert merged["rotation_keys"] == ["rot_a", "rot_b"]
        assert merged["rotation_repr"] == "rotation_6d"
        # action_key_mapping not in MockStaticFrameFilter.__init__ signature
        assert "action_key_mapping" not in merged

    def test_filter_local_params_override_globals(self):
        """Filter-local params override globals even with constructor filtering."""

        class MockFilter:
            def __init__(self, rotation_repr=None):
                self.rotation_repr = rotation_repr

        globals_dict = {"rotation_repr": "rotation_6d"}
        local_params = {"rotation_repr": "euler"}

        merged = merge_globals_into_params(
            globals_dict, local_params, constructor=MockFilter
        )
        assert merged["rotation_repr"] == "euler"

    def test_empty_globals_no_effect_on_filter(self):
        """Empty globals does not alter filter params."""

        class MockFilter:
            def __init__(self, mode="strict"):
                self.mode = mode

        local_params = {"mode": "ratio"}
        merged = merge_globals_into_params({}, local_params, constructor=MockFilter)
        assert merged == {"mode": "ratio"}


# ---------------------------------------------------------------------------
# End-to-end config construction
# ---------------------------------------------------------------------------


class TestEndToEndConfig:

    def test_full_config_globals_extraction_and_merge(self):
        """Full round-trip: extract globals from config, merge into processor params."""
        cfg = _make_dataset_cfg(
            globals_dict={
                "action_key_mapping": {"raw_pos": "position"},
                "rotation_repr": "rotation_6d",
                "normalizer_config": {
                    "stats_file": "/data/stats.json",
                    "min_key": "q001",
                    "delta_key": "delta_001",
                },
            },
            processors={
                "action": {
                    "predict_action_keys": {"position": 3},
                },
            },
            filters=[
                {
                    "type": "static_frame",
                    "params": {"mode": "strict", "threshold": 0.004},
                },
            ],
        )

        # Step 1: extract globals
        globals_dict = extract_globals(cfg)
        assert globals_dict["rotation_repr"] == "rotation_6d"

        # Step 2: merge into processor
        action_cfg = cfg["processors"]["action"]
        merged_proc = merge_globals_into_params(globals_dict, action_cfg)
        assert merged_proc["action_key_mapping"] == {"raw_pos": "position"}
        assert merged_proc["rotation_repr"] == "rotation_6d"
        assert merged_proc["predict_action_keys"] == {"position": 3}

        # Step 3: merge into filter with constructor filtering
        class MockStaticFilter:
            def __init__(self, mode="strict", threshold=0.004, normalizer_config=None):
                pass

        filter_params = cfg["filters"][0]["params"]
        merged_filter = merge_globals_into_params(
            globals_dict, filter_params, constructor=MockStaticFilter
        )
        assert merged_filter["normalizer_config"]["stats_file"] == "/data/stats.json"
        assert merged_filter["mode"] == "strict"
        # action_key_mapping not in MockStaticFilter signature
        assert "action_key_mapping" not in merged_filter

    def test_static_filter_velocity_config_uses_explicit_global_ref(self):
        class MockStaticFilter:
            def __init__(self, compute_velocity_decomposed=None):
                pass

        globals_dict = {
            "action_derivations": {
                "velocity_decomposed": {
                    "enabled": True,
                    "source_keys": [
                        "velocity_decomposed_odom",
                        "velocity_decomposed",
                    ],
                    "compute_from": "car_pose",
                    "target_key": "velocity_decomposed",
                    "compute_config": {"sampling_hz": 20},
                }
            }
        }
        merged = merge_globals_into_params(
            globals_dict,
            {
                "use_globals": {
                    "compute_velocity_decomposed": (
                        "action_derivations.velocity_decomposed"
                    )
                }
            },
            constructor=MockStaticFilter,
        )

        assert merged["compute_velocity_decomposed"] == {
            "enabled": True,
            "source_keys": ["velocity_decomposed_odom", "velocity_decomposed"],
            "compute_from": "car_pose",
            "target_key": "velocity_decomposed",
            "compute_config": {"sampling_hz": 20},
        }
