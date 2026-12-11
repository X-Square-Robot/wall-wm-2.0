"""Deployment-supplied registry for non-public dataset and robot identifiers.

The public package only ships well-known open datasets and generic robot
families.  Deployments that use additional internal dataset names, robot type
codes or capture frequencies provide them through a JSON file named by
``X2ROBOT_DOMAIN_REGISTRY_PATH``.  When the variable is unset the registry is
empty and the internal identifiers are simply absent.

The file must be a JSON object with any of the following keys; unknown keys or
wrong value types are rejected so a typo cannot silently drop a mapping.

- ``robot_name_mapping`` / ``freq_mapping`` / ``robot_type_mapping``: shared
  dataset, frequency and robot type entries.
- ``text_processor_robot_name_mapping`` / ``text_processor_freq_mapping``:
  extra entries used only by the wall-x text prompt processor.
- ``vga_camera_backends``: dataset name to VGA camera backend name.
- ``serving_robot_type_aliases``: deployment robot names accepted as
  ``robot.type`` by the serving layer, mapped to its built-in serializer types.
- ``action_dataset_names``: additional action dataset names.
- ``x2_dataset_names`` / ``rd_dataset_names`` / ``ex_dataset_names``: raw
  report/path robot types grouped by canonical dataset family.
- ``raw_to_canonical_dataset_type``: explicit raw type to canonical type map.
- ``robot_type_lookup_datasets``: datasets whose display name is refined by
  robot type and robot id in the dataset text processor.
- ``text_template_robot_type_lookup_datasets``: datasets whose display name is
  refined by robot id in ``x2robot_utils.text_templates``.
- ``default_dataset_type``: fallback type for unrecognized legacy paths.
- ``rl_default_dataset_type``: distinct default for RL data sources.
- ``rl_offline_task_id``: task id recorded on offline RL episodes read from a
  local directory when the source has no task filter (default ``"offline"``).
- ``vr_command_controller``: name of the teleoperation controller whose
  filtered command topics mark an episode as carrying a VR command stream.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional

REGISTRY_ENV = "X2ROBOT_DOMAIN_REGISTRY_PATH"


def _expect(condition: bool, name: str, expected: str) -> None:
    if not condition:
        raise ValueError(
            f"{REGISTRY_ENV}: entry {name!r} must be {expected}"
        )


def _validate(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{REGISTRY_ENV}: file must contain a JSON object")
    mapping_keys = (
        "robot_name_mapping",
        "freq_mapping",
        "robot_type_mapping",
        "text_processor_robot_name_mapping",
        "text_processor_freq_mapping",
        "vga_camera_backends",
        "serving_robot_type_aliases",
    )
    list_keys = (
        "action_dataset_names",
        "x2_dataset_names",
        "rd_dataset_names",
        "ex_dataset_names",
        "robot_type_lookup_datasets",
        "text_template_robot_type_lookup_datasets",
        "pretrain_multimodal_cache_path_markers",
    )
    raw_key = "raw_to_canonical_dataset_type"
    scalar_keys = (
        "default_dataset_type",
        "rl_default_dataset_type",
        "rl_offline_task_id",
        "vr_command_controller",
    )
    allowed = set(mapping_keys) | set(list_keys) | {raw_key} | set(scalar_keys)
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(
            f"{REGISTRY_ENV}: unknown keys {unknown}; allowed keys are "
            f"{sorted(allowed)}"
        )
    for key in mapping_keys:
        if key in data:
            value = data[key]
            _expect(isinstance(value, dict), key, "an object")
            for entry_key, entry_value in value.items():
                _expect(isinstance(entry_key, str), key, "an object with string keys")
                if key in ("freq_mapping", "text_processor_freq_mapping"):
                    _expect(
                        isinstance(entry_value, (int, float))
                        and not isinstance(entry_value, bool),
                        key,
                        "an object with numeric values",
                    )
                else:
                    _expect(isinstance(entry_value, str), key, "an object with string values")
    if raw_key in data:
        value = data[raw_key]
        _expect(isinstance(value, dict), raw_key, "an object")
        for entry_key, entry_value in value.items():
            _expect(isinstance(entry_key, str), raw_key, "an object with string keys")
            _expect(isinstance(entry_value, str), raw_key, "an object with string values")
    for key in list_keys:
        if key in data:
            value = data[key]
            _expect(isinstance(value, list), key, "a list of strings")
            _expect(all(isinstance(item, str) for item in value), key, "a list of strings")
    for key in scalar_keys:
        if key in data:
            _expect(isinstance(data[key], str), key, "a string")
    return dict(data)


def load_domain_registry(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Load and validate the external registry; unset means an empty registry."""
    resolved = path if path is not None else os.getenv(REGISTRY_ENV)
    if not resolved:
        return {}
    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(
            f"{REGISTRY_ENV} points at {resolved!r}, which does not exist"
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"cannot read {REGISTRY_ENV} file {resolved!r}: {exc}"
        ) from exc
    return _validate(raw)


@lru_cache(maxsize=4)
def _cached(path: str | None) -> Dict[str, Any]:
    return load_domain_registry(path)


def domain_registry() -> Mapping[str, Any]:
    """Return the registry for the path currently named by the environment."""
    return _cached(os.getenv(REGISTRY_ENV) or None)


def clear_registry_cache() -> None:
    """Drop cached parses; call after changing the registry path or file."""
    _cached.cache_clear()


def registry_list(key: str) -> List[str]:
    return list(domain_registry().get(key, ()))


def registry_mapping(key: str) -> Dict[str, Any]:
    return dict(domain_registry().get(key, {}))


class _RegistryDefault:
    """Marker for "argument not given; use the registry default"."""

    def __repr__(self) -> str:
        return "REGISTRY_DEFAULT"


#: Default value of dataset-type parameters whose fallback comes from the
#: registry.  It is distinct from ``None`` so an explicit ``None`` is passed
#: through unchanged.
REGISTRY_DEFAULT: Any = _RegistryDefault()


def default_dataset_type() -> Optional[str]:
    """Fallback dataset type for paths that carry no report type."""
    value = domain_registry().get("default_dataset_type")
    return str(value) if value is not None else None


def rl_default_dataset_type() -> Optional[str]:
    """Fallback dataset type for RL sources, independent of legacy SL paths."""
    value = domain_registry().get("rl_default_dataset_type")
    return str(value) if value is not None else None


def rl_offline_task_id() -> str:
    """Task id recorded on offline RL episodes that carry no task filter."""
    return str(domain_registry().get("rl_offline_task_id", "offline"))


def pretrain_multimodal_cache_path_markers() -> List[str]:
    """Path markers whose topics pin the cache-key split ratio.

    Multimodal pretraining caches are warmed up with
    ``train_test_split=1.0`` while mixed action+multimodal configs commonly
    use a global ``0.95``.  Deployments that keep such caches under a known
    storage prefix list that prefix here so the warmed-up files stay
    reusable.  With no entry the split ratio of the config is used as is.
    """
    return registry_list("pretrain_multimodal_cache_path_markers")


__all__ = [
    "REGISTRY_DEFAULT",
    "REGISTRY_ENV",
    "clear_registry_cache",
    "default_dataset_type",
    "domain_registry",
    "load_domain_registry",
    "pretrain_multimodal_cache_path_markers",
    "registry_list",
    "registry_mapping",
    "rl_default_dataset_type",
    "rl_offline_task_id",
]
