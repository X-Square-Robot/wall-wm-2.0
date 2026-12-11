"""Robot embodiment / capture-frequency / robot-id constants.

Mappings used by both wall-x prompts (``get_prologue_with_embodied_information``)
and x2robot_dataset processors when normalizing dataset metadata.
"""

import json
import logging
import os

from .registry import registry_mapping

logger = logging.getLogger(__name__)


# Dataset identifier → human-readable robot embodiment name.
ROBOT_NAME_MAPPING = {
    "fractal": "Google Robot",
    "bridge_data_v2": "WidowX",
    "droid": "Single Franka",
    "DobbE": "Hello Stretch Robot",
    "UMI-biarm": "UMI",
    "austin_buds": "Single Franka",
    "austin_sailor": "Single Franka",
    "austin_sirius": "Single Franka",
    "bc_z": "Google Robot",
    "berkeley_autolab_ur5": "Single UR",
    "berkeley_cable_routing": "Single Franka",
    "berkeley_fanuc_manipulation": "FANUC Robot",
    "dlr_edan_shared_control": "DLR Robot",
    "fmb": "Single Franka",
    "furniture_bench": "Single Franka",
    "jaco_play": "Jackal Robot",
    "stanford_hydra": "Single Franka",
    "stanford_kuka_multimodal": "Kuka iiwa",
    "taco_play": "Single Franka",
    "utaustin_mutex": "Single Franka",
    "agibotworld_alpha": "AGIBOT",
    "libero_all": "Single Franka",
    "libero_spatial": "Single Franka",
    "libero_object": "Single Franka",
    "libero_goal": "Single Franka",
    "libero_10": "Single Franka",
    "physical-intelligence/libero": "Single Franka",
    "robochallenge_Franka": "Single Franka",
    "robochallenge_UR5": "Single UR",
    "robochallenge_aloha": "Double Aloha",
    "robochallenge_arx5": "Single ARX",
    "widowx": "WidowX",
    "google_robot": "Google Robot",
    "robotwin_arx5": "Double ARX",
    "robotwin_franka": "Double Franka",
    "robotwin_piper": "Double Franka",
    "robotwin_ur5": "Double UR",
    "robotwin_agilex": "Double AgileX",
    "robocasa": "Single Franka",
    "galaxea_lerobot_v21": "Galaxea R1 Lite",
    "robocoin_aitbot_mmk2": "Airbot MMK2",
    "robocoin_aloha": "Agilex Split ALOHA",
    "robocoin_alpha_bot": "Agilex Split ALOHA",
    "robocoin_cobot": "Agilex Cobot Magic",
    "robocoin_galaxea_r1_lite": "Galaxea R1 Lite",
    "robocoin_leju": "Leju Kuavo 4",
    "robocoin_realman_rmc": "Realman RMC-AIDA-L",
    "robomind_agilex_mobile": "AgileX Cobot Magic",
    "robomind_franka": "Franka",
    "robomind_tienkung_gello": "Tien Kung",
    "robomind_ur": "UR5e",
    "robomind_v2_0_agilex": "AgileX Cobot Magic",
    "robomind_v2_0_agilex_mobile": "AgileX Cobot Magic",
    "robomind_v2_0_ark": "ARK",
    "robomind_v2_0_ark_mobile": "ARK Mobile",
    "robomind_v2_0_franka": "Franka",
    "robomind_v2_0_franka_sim": "Franka",
    "robomind_v2_0_tianyi": "Tian Yi",
    "robomind_v2_0_tianyi_mobile": "Tian Yi",
    "robomind_v2_0_tienkung": "Tien Kung",
    "robomind_v2_0_tienkung_sim": "Tien Kung",
    "robomind_v2_0_ur5": "UR5e",
    "robomind_v2_0_ur5_dex": "UR5e",
}


# Dataset identifier → recording fps.
FREQ_MAPPING = {
    "fractal": 5,
    "bridge_data_v2": 5,
    "droid": 15,
    "agibotworld_alpha": 32,
    "DobbE": 30,
    "RH20T": 10,
    "UMI-biarm": 10,
    "austin_buds": 20,
    "austin_sailor": 20,
    "austin_sirius": 20,
    "bc_z": 10,
    "berkeley_autolab_ur5": 5,
    "berkeley_cable_routing": 10,
    "berkeley_fanuc_manipulation": 10,
    "dlr_edan_shared_control": 5,
    "fmb": 10,
    "furniture_bench": 10,
    "jaco_play": 10,
    "nyu_rot": 10,
    "stanford_hydra": 10,
    "stanford_kuka_multimodal": 20,
    "taco_play": 30,
    "utaustin_mutex": 20,
    "viola": 20,
    "libero_all": 10,
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
    "physical-intelligence/libero": 10,
    "robochallenge_Franka": 32,
    "robochallenge_UR5": 32,
    "robochallenge_aloha": 32,
    "robochallenge_arx5": 32,
    "widowx": 5,
    "google_robot": 5,
    "robotwin_arx5": 32,
    "robotwin_franka": 32,
    "robotwin_piper": 32,
    "robotwin_ur5": 32,
    "robotwin_agilex": 32,
    "robocasa": 32,
    "robomind_v2_0_agilex_mobile": 32,
    "robomind_v2_0_franka": 32,
    "robomind_v2_0_ur5": 32,
    "robomind_v2_0_agilex": 32,
    "robomind_v2_0_ur5_dex": 32,
    "robomind_franka": 32,
    "robomind_agilex_mobile": 32,
    "robomind_ur": 32,
    "robocoin_cobot": 32,
    "robocoin_aloha": 32,
    "robocoin_galaxea_r1_lite": 32,
    "robocoin_realman_rmc": 32,
    "robocoin_ruantong_a2d": 32,
    "robocoin_alpha_bot": 32,
    "robocoin_leju": 32,
    "robocoin_aitbot_mmk2": 32,
    "galaxea_lerobot_v21": 15,
}


# Robot type code → human-readable type label.  Deployments that use robot
# type codes supply this mapping through ``X2ROBOT_DOMAIN_REGISTRY_PATH``.
ROBOT_TYPE_MAPPING: dict = {}

# Merge deployment-supplied entries for datasets, frequencies and robot types.
ROBOT_NAME_MAPPING.update(registry_mapping("robot_name_mapping"))
FREQ_MAPPING.update(registry_mapping("freq_mapping"))
ROBOT_TYPE_MAPPING.update(registry_mapping("robot_type_mapping"))


# Wall-x specific: free-form dataset name aliases that resolve to the
# canonical dataset identifier used elsewhere.
name_of_robots = {
    "x2": "x2",
    "leju": "x2",
    "bridge_data_v2_img1": "bridge_data_v2",
    "bridge_data_v2_img3": "bridge_data_v2",
    "bridge_data_v2_img4": "bridge_data_v2",
    "open-bridge_data_v2_img1": "bridge_data_v2",
    "open-bridge_data_v2_img3": "bridge_data_v2",
    "open-bridge_data_v2_img4": "bridge_data_v2",
    "droid_dataset": "droid",
    "open-droid": "droid",
    "droid": "droid",
    "stanford_hydra_dataset_converted_externally_to_rlds": "stanford_hydra",
    "open-stanford_hydra": "stanford_hydra",
    "stanford_hydra": "stanford_hydra",
    "fractal20220817_data": "fractal",
    "open-fractal20220817_data": "fractal",
    "taco_play": "taco_play",
    "open-taco_play": "taco_play",
    "open-bc_z": "bc_z",
    "bc_z": "bc_z",
    "open-utaustin_mutex": "utaustin_mutex",
    "utaustin_mutex": "utaustin_mutex",
    "open-kuka": "kuka",
    "kuka": "kuka",
    "open-dlr_edan_shared_control": "dlr_edan_shared_control",
    "dlr_edan_shared_control": "dlr_edan_shared_control",
    "open-berkeley_autolab_ur5": "berkeley_autolab_ur5",
    "berkeley_autolab_ur5": "berkeley_autolab_ur5",
    "open-berkeley_fanuc_manipulation": "berkeley_fanuc_manipulation",
    "berkeley_fanuc_manipulation": "berkeley_fanuc_manipulation",
    "open-viola": "viola",
    "viola": "viola",
    "open-jaco_play": "jaco_play",
    "jaco_play": "jaco_play",
    "open-austin_buds": "austin_buds",
    "austin_buds": "austin_buds",
    "open-austin_sailor": "austin_sailor",
    "austin_sailor": "austin_sailor",
    "open-austin_sirius": "austin_sirius",
    "austin_sirius": "austin_sirius",
    "open-fmb": "fmb",
    "fmb": "fmb",
    "open-berkeley_cable_routing": "berkeley_cable_routing",
    "berkeley_cable_routing": "berkeley_cable_routing",
    "open-nyu_rot": "nyu_rot",
    "nyu_rot": "nyu_rot",
    "open-furniture_bench": "furniture_bench",
    "furniture_bench": "furniture_bench",
    "stanford_kuka_multimodal": "stanford_kuka_multimodal",
    "robotwin_arx5": "robotwin_arx5",
    "robocasa": "robocasa",
    "behavior1k": "behavior1k",
}


def load_x2robot_id_to_name(path: str | os.PathLike | None = None) -> dict:
    """Build a ``{robot_id → 'X2 <type>'}`` map from a robot-type JSON config.

    Lookup order:
    1. explicit ``path`` argument
    2. ``X2ROBOT_TYPE_MAP_PATH`` environment variable

    Returns an empty dict (not an exception) if no mapping is configured or the
    file is missing or malformed so that downstream callers can handle absent
    mappings.
    """
    candidates = []
    if path is not None:
        candidates.append(path)
    env_path = os.getenv("X2ROBOT_TYPE_MAP_PATH")
    if env_path:
        candidates.append(env_path)

    for resolved_path in candidates:
        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return {
                robot_name: "X2 " + ROBOT_TYPE_MAPPING[robot_type]
                for robot_name, robot_type in raw.items()
                if robot_type in ROBOT_TYPE_MAPPING
            }
        except FileNotFoundError:
            logger.warning("robot_type_map not found at %s", resolved_path)
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("failed to parse robot_type_map at %s: %s", resolved_path, e)

    return {}


# Eagerly populate so consumers can ``from x2robot_utils.constants import X2ROBOT_ID_TO_NAME``
# without triggering filesystem I/O at every reference site.
X2ROBOT_ID_TO_NAME = load_x2robot_id_to_name()


__all__ = [
    "ROBOT_NAME_MAPPING",
    "FREQ_MAPPING",
    "ROBOT_TYPE_MAPPING",
    "X2ROBOT_ID_TO_NAME",
    "name_of_robots",
    "load_x2robot_id_to_name",
]
