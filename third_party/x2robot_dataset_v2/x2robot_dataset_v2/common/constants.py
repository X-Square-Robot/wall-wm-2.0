"""Dataset name constants -- copied from the legacy x2robot_dataset package."""

from x2robot_utils.constants.registry import registry_list

_ACTION_DATASET_NAMES = [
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
    "robotwin30_arx5",
    "robodojo_ee",
    "robocasa",
    "robomind_v2_0_agilex_mobile",
    "robomind_v2_0_franka",
    "robomind_v2_0_ur5",
    "robomind_v2_0_agilex",
    "robomind_v2_0_ark",
    "robomind_v2_0_ark_mobile",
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
    "LQ_DEX_HAND",
    "airbot_play",  # Dexora 开源数据集（AIRBOT 双臂 + XHAND 灵巧手，纯关节空间）
    # 2605 pretrain embodiments present in action/video_pretrain_stats.json but
    # previously unregistered (classifier would silently drop these episodes).
    "robotwin_agilex_lingbot",
    "robomind_simulation",
    "robomind_tienkung_gello",
    "robomind_tienkung_xsens",
    "robomind_v2_0_franka_sim",
    "robomind_v2_0_tianyi",
    "robomind_v2_0_tianyi_mobile",
    "robomind_v2_0_tienkung",
    "robomind_v2_0_tienkung_sim",
]

# Deployment-supplied dataset names and robot type groups.
_ACTION_DATASET_NAMES.extend(registry_list("action_dataset_names"))

_MULTIMODAL_DATASET_NAMES = [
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

_X2_DATASET_NAMES = registry_list("x2_dataset_names")

_RD_DATASET_NAMES = registry_list("rd_dataset_names")

_EX_DATASET_NAMES = registry_list("ex_dataset_names")


# Canonical order of *logical* camera names used for VGA view slots.  The
# packing sampler and VGAEpilogueProcessor both order views by this list so
# two topics whose cam_mapping covers the same logical views always share the
# same slot layout (and therefore pack together) regardless of how their raw
# camera files are named.  Unknown logical names sort after the known ones,
# alphabetically; ties fall back to the raw camera name.
CANONICAL_VIEW_ORDER = [
    "face_view",
    "left_wrist_view",
    "right_wrist_view",
    "move1_view",
    "move2_view",
    "wall_view",
    "top_view",
    "third_view",
    "side_view",
    "left_side_view",
    "right_side_view",
]
_CANONICAL_VIEW_RANK = {name: i for i, name in enumerate(CANONICAL_VIEW_ORDER)}


def canonical_view_sort_key(logical_name: str, raw_name: str = ""):
    """Sort key placing ``logical_name`` at its canonical view position."""
    rank = _CANONICAL_VIEW_RANK.get(str(logical_name), len(CANONICAL_VIEW_ORDER))
    return (rank, str(logical_name), str(raw_name))


def canonical_view_names(cam_mapping) -> tuple:
    """Logical camera names of ``cam_mapping`` in canonical slot order."""
    pairs = sorted(
        ((str(logical), str(raw)) for raw, logical in dict(cam_mapping).items()),
        key=lambda p: canonical_view_sort_key(p[0], p[1]),
    )
    return tuple(logical for logical, _ in pairs)
