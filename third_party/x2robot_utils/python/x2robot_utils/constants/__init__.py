"""Single home for cross-cutting constants used by wall-x and x2robot_dataset.

Submodules group related entries (camera / robot / dataset / action_keys /
action_stats); this ``__init__`` re-exports the full public surface so
``from x2robot_utils.constants import <name>`` keeps working regardless
of which file ``<name>`` actually lives in.
"""

from x2robot_utils.constants.action_keys import (  # noqa: F401
    ACTION_KEY_FULL_MAPPING,
    ARM_KEY_MAPPING,
    GALAXEA_KEY_MAPPING,
    GRIPPER_FORCE_MAPPING,
    HAND_MAPPING,
    JAKA_MAPPING,
    MOBILE_PLATFORM_MAPPING,
    ROBOCHALLENGE_MAPPING,
    SIMULATOR_MAPPING,
    dof_config,
    dof_list,
)
from x2robot_utils.constants.action_stats import (  # noqa: F401
    action_statistic_dof,
    robochallenge_action_statistic_dof,
)
from x2robot_utils.constants.camera import (  # noqa: F401
    CAM_NAME_MAPPING,
    PHYSICAL_VIEW_IDS,
    VIEW_SLOT_KEYS,
    cam_mapping,
    get_view_slot_keys,
)
from x2robot_utils.constants.dataset import (  # noqa: F401
    ACTION_DATASET_NAMES,
    MULTIMODAL_DATASET_NAMES,
    dataset_name_keywords,
    map_dataset_name,
)
from x2robot_utils.constants.robot import (  # noqa: F401
    FREQ_MAPPING,
    ROBOT_NAME_MAPPING,
    ROBOT_TYPE_MAPPING,
    X2ROBOT_ID_TO_NAME,
    load_x2robot_id_to_name,
    name_of_robots,
)

__all__ = [
    # camera
    "CAM_NAME_MAPPING",
    "cam_mapping",
    "PHYSICAL_VIEW_IDS",
    "VIEW_SLOT_KEYS",
    "get_view_slot_keys",
    # robot
    "ROBOT_NAME_MAPPING",
    "FREQ_MAPPING",
    "ROBOT_TYPE_MAPPING",
    "X2ROBOT_ID_TO_NAME",
    "name_of_robots",
    "load_x2robot_id_to_name",
    # dataset
    "ACTION_DATASET_NAMES",
    "MULTIMODAL_DATASET_NAMES",
    "dataset_name_keywords",
    "map_dataset_name",
    # action keys
    "ARM_KEY_MAPPING",
    "JAKA_MAPPING",
    "MOBILE_PLATFORM_MAPPING",
    "HAND_MAPPING",
    "GRIPPER_FORCE_MAPPING",
    "ROBOCHALLENGE_MAPPING",
    "SIMULATOR_MAPPING",
    "GALAXEA_KEY_MAPPING",
    "ACTION_KEY_FULL_MAPPING",
    "dof_config",
    "dof_list",
    # action stats
    "action_statistic_dof",
    "robochallenge_action_statistic_dof",
]
