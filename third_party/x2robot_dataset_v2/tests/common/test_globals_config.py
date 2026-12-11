"""Tests for the globals configuration system (extract_globals, merge_globals_into_params)."""

from __future__ import annotations

import pytest

from x2robot_dataset_v2.common.globals_config import (
    GLOBAL_KEYS,
    extract_globals,
    get_global_by_path,
    merge_globals_into_params,
    normalize_use_globals,
    resolve_params_with_globals,
)


# ---------------------------------------------------------------------------
# extract_globals
# ---------------------------------------------------------------------------


class TestExtractGlobals:

    def test_returns_empty_dict_when_no_globals(self):
        """Config without a globals key returns empty dict."""
        cfg = {"processors": {"action": {}}}
        result = extract_globals(cfg)
        assert result == {}

    def test_returns_globals_section(self):
        """Config with globals returns a copy of that section."""
        cfg = {
            "globals": {
                "action_key_mapping": {"a": "b"},
                "rotation_repr": "rotation_6d",
            }
        }
        result = extract_globals(cfg)
        assert result == {
            "action_key_mapping": {"a": "b"},
            "rotation_repr": "rotation_6d",
        }
        # Should be a copy, not the original dict
        result["extra"] = True
        assert "extra" not in cfg["globals"]

    def test_returns_empty_dict_for_empty_globals(self):
        """Config with empty globals: {} returns empty dict."""
        cfg = {"globals": {}}
        assert extract_globals(cfg) == {}


# ---------------------------------------------------------------------------
# merge_globals_into_params
# ---------------------------------------------------------------------------


class TestMergeGlobalsIntoParams:

    def test_local_overrides_globals(self):
        """Local params take precedence over globals."""
        globals_dict = {"rotation_repr": "rotation_6d", "rotation_keys": ["a"]}
        local_params = {"rotation_repr": "quaternion"}
        result = merge_globals_into_params(globals_dict, local_params)
        assert result["rotation_repr"] == "quaternion"
        assert result["rotation_keys"] == ["a"]

    def test_constructor_filtering(self):
        """Only globals keys accepted by the constructor signature are injected."""

        class MyFilter:
            def __init__(self, mode="strict", normalizer_config=None):
                self.mode = mode
                self.normalizer_config = normalizer_config

        globals_dict = {
            "normalizer_config": {"stats_file": "/tmp/stats.json"},
            "action_key_mapping": {"a": "b"},  # not in MyFilter.__init__
            "rotation_repr": "rotation_6d",    # not in MyFilter.__init__
        }
        local_params = {"mode": "ratio"}

        result = merge_globals_into_params(
            globals_dict, local_params, constructor=MyFilter
        )
        assert result["mode"] == "ratio"
        assert result["normalizer_config"] == {"stats_file": "/tmp/stats.json"}
        # These should NOT be injected (not in constructor signature)
        assert "action_key_mapping" not in result
        assert "rotation_repr" not in result

    def test_empty_globals_is_noop(self):
        """Empty globals dict returns a copy of local_params unchanged."""
        local_params = {"mode": "strict", "threshold": 0.004}
        result = merge_globals_into_params({}, local_params)
        assert result == local_params
        # Should be a new dict, not the same object
        assert result is not local_params

    def test_no_constructor_injects_all(self):
        """Without constructor, all globals keys are eligible."""
        globals_dict = {
            "action_key_mapping": {"x": "y"},
            "rotation_repr": "rotation_6d",
        }
        local_params = {"threshold": 0.004}
        result = merge_globals_into_params(globals_dict, local_params)
        assert result["action_key_mapping"] == {"x": "y"}
        assert result["rotation_repr"] == "rotation_6d"
        assert result["threshold"] == 0.004

    def test_local_params_not_mutated(self):
        """The original local_params dict is not modified."""
        globals_dict = {"rotation_repr": "rotation_6d"}
        local_params = {"mode": "strict"}
        result = merge_globals_into_params(globals_dict, local_params)
        assert "rotation_repr" not in local_params
        assert "rotation_repr" in result

    def test_constructor_with_kwargs_only(self):
        """Constructor with only **kwargs has no named params -- globals are not injected.

        inspect.signature for **kwargs does not list specific names, so
        the intersection with globals keys is empty.
        """

        class Flexible:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        globals_dict = {"rotation_repr": "rotation_6d", "action_key_mapping": {"a": "b"}}
        local_params = {}
        result = merge_globals_into_params(
            globals_dict, local_params, constructor=Flexible
        )
        # **kwargs alone means no named parameters matched -- nothing injected
        assert "rotation_repr" not in result
        assert "action_key_mapping" not in result

    def test_constructor_with_named_and_kwargs(self):
        """Constructor with named params + **kwargs: named params are injected."""

        class Mixed:
            def __init__(self, rotation_repr=None, **kwargs):
                pass

        globals_dict = {"rotation_repr": "rotation_6d", "action_key_mapping": {"a": "b"}}
        local_params = {}
        result = merge_globals_into_params(
            globals_dict, local_params, constructor=Mixed
        )
        # rotation_repr is a named param -> injected
        assert result["rotation_repr"] == "rotation_6d"
        # action_key_mapping is not named (only captured by **kwargs) -> not injected
        assert "action_key_mapping" not in result

    def test_use_globals_explicit_mapping(self):
        """Explicit use_globals references are resolved into local params."""

        class ActionLike:
            def __init__(self, normalizer_config=None, rotation_repr=None):
                pass

        globals_dict = {
            "normalizer_config": {"stats_file": "/tmp/stats.json"},
            "rotation_repr": "rotation_6d",
        }
        local_params = {
            "use_globals": {
                "normalizer_config": "normalizer_config",
                "rotation_repr": "rotation_repr",
            }
        }

        result = merge_globals_into_params(
            globals_dict, local_params, constructor=ActionLike
        )
        assert result == {
            "normalizer_config": {"stats_file": "/tmp/stats.json"},
            "rotation_repr": "rotation_6d",
        }

    def test_use_globals_dotted_path(self):
        """Explicit refs can point at nested globals by dotted path."""

        class ActionLike:
            def __init__(self, compute_velocity_decomposed=None):
                pass

        globals_dict = {
            "action_derivations": {
                "velocity_decomposed": {"enabled": True, "compute_from": "car_pose"}
            }
        }
        result = merge_globals_into_params(
            globals_dict,
            {
                "use_globals": {
                    "compute_velocity_decomposed": (
                        "action_derivations.velocity_decomposed"
                    )
                }
            },
            constructor=ActionLike,
        )
        assert result["compute_velocity_decomposed"] == {
            "enabled": True,
            "compute_from": "car_pose",
        }

    def test_use_globals_rejects_missing_path(self):
        class ActionLike:
            def __init__(self, normalizer_config=None):
                pass

        with pytest.raises(KeyError):
            merge_globals_into_params(
                {},
                {"use_globals": {"normalizer_config": "normalizer_config"}},
                constructor=ActionLike,
            )

    def test_use_globals_rejects_unknown_constructor_param(self):
        class ActionLike:
            def __init__(self, normalizer_config=None):
                pass

        with pytest.raises(ValueError, match="does not accept"):
            merge_globals_into_params(
                {"normalizer_config": {}},
                {"use_globals": {"rotation_repr": "normalizer_config"}},
                constructor=ActionLike,
            )

    def test_use_globals_rejects_local_conflict(self):
        class ActionLike:
            def __init__(self, normalizer_config=None):
                pass

        with pytest.raises(ValueError, match="conflicts"):
            merge_globals_into_params(
                {"normalizer_config": {"stats_file": "/tmp/stats.json"}},
                {
                    "use_globals": {"normalizer_config": "normalizer_config"},
                    "normalizer_config": {"stats_file": "/other.json"},
                },
                constructor=ActionLike,
            )


class TestUseGlobalsHelpers:

    def test_get_global_by_path(self):
        globals_dict = {"a": {"b": {"c": 1}}}
        assert get_global_by_path(globals_dict, "a.b.c") == 1

    def test_get_global_by_path_missing(self):
        with pytest.raises(KeyError):
            get_global_by_path({"a": {}}, "a.b")

    def test_normalize_use_globals_requires_mapping(self):
        with pytest.raises(TypeError):
            normalize_use_globals(["normalizer_config"])

    def test_resolve_params_with_globals_rejects_missing_globals(self):
        class ActionLike:
            def __init__(self, normalizer_config=None):
                pass

        cfg = {
            "type": "default",
            "params": {
                "use_globals": {
                    "normalizer_config": "normalizer_config",
                }
            },
        }

        with pytest.raises(KeyError):
            resolve_params_with_globals(cfg, ActionLike)


# ---------------------------------------------------------------------------
# GLOBAL_KEYS constant
# ---------------------------------------------------------------------------


class TestGlobalKeys:

    def test_expected_keys_present(self):
        """GLOBAL_KEYS contains all documented global parameter names."""
        expected = {
            "action_key_mapping",
            "rotation_repr",
            "rotation_source_repr",
            "rotation_keys",
            "normalizer_config",
            "action_derivations",
        }
        assert expected == GLOBAL_KEYS
