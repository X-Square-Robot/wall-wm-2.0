"""Compatibility re-export for shared constants.

The canonical definitions live in ``x2robot_utils.constants``. This module
keeps legacy Wall-X imports working while new code should import from
``x2robot_utils.constants`` directly.
"""

from __future__ import annotations

from collections.abc import Iterable

from x2robot_utils.constants import (  # noqa: F401  -- re-export
    ACTION_DATASET_NAMES,
    ACTION_KEY_FULL_MAPPING,
    ARM_KEY_MAPPING,
    CAM_NAME_MAPPING,
    FREQ_MAPPING,
    GALAXEA_KEY_MAPPING,
    GRIPPER_FORCE_MAPPING,
    HAND_MAPPING,
    JAKA_MAPPING,
    MOBILE_PLATFORM_MAPPING,
    MULTIMODAL_DATASET_NAMES,
    PHYSICAL_VIEW_IDS,
    ROBOCHALLENGE_MAPPING,
    ROBOT_NAME_MAPPING,
    ROBOT_TYPE_MAPPING,
    SIMULATOR_MAPPING,
    VIEW_SLOT_KEYS,
    X2ROBOT_ID_TO_NAME,
    action_statistic_dof,
    cam_mapping,
    dataset_name_keywords,
    dof_config,
    dof_list,
    get_view_slot_keys,
    load_x2robot_id_to_name,
    map_dataset_name,
    name_of_robots,
    robochallenge_action_statistic_dof,
)
from x2robot_utils.constants import (  # noqa: F401  -- legacy aliases
    ACTION_DATASET_NAMES as _ACTION_DATASET_NAMES,
    ACTION_KEY_FULL_MAPPING as _ACTION_KEY_FULL_MAPPING,
    ARM_KEY_MAPPING as _ARM_KEY_MAPPING,
    CAM_NAME_MAPPING as _CAM_NAME_MAPPING,
    FREQ_MAPPING as _FREQ_MAPPING,
    GALAXEA_KEY_MAPPING as _GALAXEA_KEY_MAPPING,
    GRIPPER_FORCE_MAPPING as _GRIPPER_FORCE_MAPPING,
    HAND_MAPPING as _HAND_MAPPING,
    JAKA_MAPPING as _JAKA_MAPPING,
    MOBILE_PLATFORM_MAPPING as _MOBILE_PLATFORM_MAPPING,
    MULTIMODAL_DATASET_NAMES as _MULTIMODAL_DATASET_NAMES,
    ROBOCHALLENGE_MAPPING as _ROBOCHALLENGE_MAPPING,
    ROBOT_NAME_MAPPING as _ROBOT_NAME_MAPPING,
    ROBOT_TYPE_MAPPING as _ROBOT_TYPE_MAPPING,
    SIMULATOR_MAPPING as _SIMULATOR_MAPPING,
    X2ROBOT_ID_TO_NAME as _X2ROBOT_ID_TO_NAME,
)


def is_multimodal_dataset_name(dataset_name: str | None) -> bool:
    """Return whether a dataset name is explicitly marked as multimodal."""
    return dataset_name in MULTIMODAL_DATASET_NAMES


def is_action_dataset_name(dataset_name: str | None) -> bool:
    """Return whether a dataset should be handled as an action dataset."""
    if dataset_name is None:
        return False
    return not is_multimodal_dataset_name(dataset_name)


def iter_action_dataset_names(dataset_names: Iterable[str]) -> list[str]:
    """Filter a sequence down to action dataset names."""
    return [name for name in dataset_names if is_action_dataset_name(name)]


__all__ = [
    "ACTION_DATASET_NAMES",
    "MULTIMODAL_DATASET_NAMES",
    "ACTION_KEY_FULL_MAPPING",
    "ARM_KEY_MAPPING",
    "CAM_NAME_MAPPING",
    "FREQ_MAPPING",
    "GALAXEA_KEY_MAPPING",
    "GRIPPER_FORCE_MAPPING",
    "HAND_MAPPING",
    "JAKA_MAPPING",
    "MOBILE_PLATFORM_MAPPING",
    "PHYSICAL_VIEW_IDS",
    "ROBOCHALLENGE_MAPPING",
    "ROBOT_NAME_MAPPING",
    "ROBOT_TYPE_MAPPING",
    "SIMULATOR_MAPPING",
    "VIEW_SLOT_KEYS",
    "X2ROBOT_ID_TO_NAME",
    "action_statistic_dof",
    "cam_mapping",
    "dataset_name_keywords",
    "dof_config",
    "dof_list",
    "get_view_slot_keys",
    "load_x2robot_id_to_name",
    "map_dataset_name",
    "name_of_robots",
    "robochallenge_action_statistic_dof",
    "is_action_dataset_name",
    "is_multimodal_dataset_name",
    "iter_action_dataset_names",
    "_ACTION_DATASET_NAMES",
    "_MULTIMODAL_DATASET_NAMES",
    "_ACTION_KEY_FULL_MAPPING",
    "_ARM_KEY_MAPPING",
    "_CAM_NAME_MAPPING",
    "_FREQ_MAPPING",
    "_GALAXEA_KEY_MAPPING",
    "_GRIPPER_FORCE_MAPPING",
    "_HAND_MAPPING",
    "_JAKA_MAPPING",
    "_MOBILE_PLATFORM_MAPPING",
    "_ROBOCHALLENGE_MAPPING",
    "_ROBOT_NAME_MAPPING",
    "_ROBOT_TYPE_MAPPING",
    "_SIMULATOR_MAPPING",
    "_X2ROBOT_ID_TO_NAME",
]
