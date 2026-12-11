"""Dataset name catalogues + dataset-name normalization helper.

Both wall-x and x2robot_dataset reason about which datasets are
"action" vs "multimodal" — the lists must stay aligned or processors
silently route the wrong samples through the wrong pipeline.
"""

from x2robot_utils.constants.registry import registry_list
from x2robot_utils.constants.robot import name_of_robots


# Datasets that produce robot trajectories (action prediction).
ACTION_DATASET_NAMES = [
    "agibotworld_alpha",
    "droid",
    "fractal",
    "bridge_data_v2",
    "DobbE",
    "RH20T",
    "UMI-biarm",
    "austin_buds",
    "austin_sailor",
    "austin_sirius",
    "bc_z",
    "berkeley_autolab_ur5",
    "berkeley_cable_routing",
    "berkeley_fanuc_manipulation",
    "dlr_edan_shared_control",
    "fmb",
    "furniture_bench",
    "jaco_play",
    "nyu_rot",
    "stanford_hydra",
    "stanford_kuka_multimodal",
    "taco_play",
    "utaustin_mutex",
    "viola",
    "robochallenge_Franka",
    "robochallenge_UR5",
    "robochallenge_aloha",
    "robochallenge_arx5",
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_all",
    "widowx",
    "google_robot",
    "robotwin_arx5",
    "robotwin_franka",
    "robotwin_piper",
    "robotwin_ur5",
    "robotwin_agilex",
    "robocasa",
    "robomind_v2_0_agilex_mobile",
    "robomind_v2_0_franka",
    "robomind_v2_0_ur5",
    "robomind_v2_0_agilex",
    "robomind_v2_0_ur5_dex",
    "robocoin_cobot",
    "robocoin_aloha",
    "robocoin_galaxea_r1_lite",
    "robocoin_realman_rmc",
    "robocoin_ruantong_a2d",
    "robocoin_alpha_bot",
    "robocoin_leju",
    "robocoin_aitbot_mmk2",
    "robomind_franka",
    "robomind_agilex_mobile",
    "robomind_ur",
    "galaxea_lerobot_v21",
]

# Deployment-supplied dataset names are appended so the existing public list
# keeps its order and contents.
ACTION_DATASET_NAMES.extend(registry_list("action_dataset_names"))


# Datasets that produce vision-language samples (no action target).
MULTIMODAL_DATASET_NAMES = [
    "x2_multimodal_from_action",
    "x2_multimodal_from_action_2dtraj",
    "x2_multimodal_from_action_eef",
    "x2_multimodal_from_action_2dpoint",
    "x2_multimodal_from_action_bbox",
    "x2_multimodal_from_action_caption",
    "x2_multimodal_from_action_next_action",
    "x2_multimodal",
    "x2_subtask_generation",
    "multimodal_CapsFusion",
    "multimodal_Robo2VLM",
    "multimodal_RoboPoint",
    "multimodal_EQA",
    "multimodal_Cambrian",
    "multimodal_pixmo",
    "multimodal_VQAv2",
    "multimodal_COCO",
]


# Wall-x dataset name keyword index (used to fuzzy-match a dataset
# directory name back to a canonical identifier).
dataset_name_keywords = {
    "bridge_data_v2": "bridge_data_v2",
    "droid": "droid",
    "stanford_kuka_multimodal": "stanford_kuka_multimodal",
    "kuka": "kuka",
    "bc_z": "bc_z",
    "viola": "viola",
    "berkeley_autolab_ur5": "berkeley_autolab_ur5",
    "berkeley_fanuc_manipulation": "berkeley_fanuc_manipulation",
    "stanford_hydra": "stanford_hydra",
    "fractal": "fractal",
    "taco_play": "taco_play",
    "dlr_edan_shared_control": "dlr_edan_shared_control",
    "berkeley_cable_routing": "berkeley_cable_routing",
    "furniture_bench": "furniture_bench",
    "nyu_rot": "nyu_rot",
    "austin_buds": "austin_buds",
    "austin_sailor": "austin_sailor",
    "austin_sirius": "austin_sirius",
    "utaustin_mutex": "utaustin_mutex",
    "fmb": "fmb",
    "jaco_play": "jaco_play",
    "libero_10": "libero_10",
    "libero_spatial": "libero_spatial",
    "libero_object": "libero_object",
    "libero_goal": "libero_goal",
    "libero_all": "libero_all",
    "physical-intelligence/libero": "physical-intelligence/libero",
    "robotwin_arx5": "robotwin_arx5",
    "robotwin_franka": "robotwin_franka",
    "robotwin_piper": "robotwin_piper",
    "robotwin_ur5": "robotwin_ur5",
    "robotwin_agilex": "robotwin_agilex",
    "robocasa": "robocasa",
    "behavior1k": "behavior1k",
}


def map_dataset_name(dataset_names):
    """Resolve a free-form dataset name (or list of names) to its canonical robot label.

    Falls back to ``"x2"`` for unknown names; ``"vqa"`` is treated as a
    distinct sentinel.
    """
    if isinstance(dataset_names, str):
        if dataset_names in name_of_robots:
            return name_of_robots[dataset_names]
        elif dataset_names == "vqa":
            return "vqa"
        else:
            return "x2"
    names = []
    for dataset_name in dataset_names:
        if dataset_name in name_of_robots:
            names.append(name_of_robots[dataset_name])
        elif dataset_name == "vqa":
            names.append("vqa")
        else:
            names.append("x2")
    return names


__all__ = [
    "ACTION_DATASET_NAMES",
    "MULTIMODAL_DATASET_NAMES",
    "dataset_name_keywords",
    "map_dataset_name",
]
