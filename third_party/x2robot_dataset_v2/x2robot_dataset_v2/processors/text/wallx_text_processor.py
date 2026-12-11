"""WallxTextProcessor -- exact wall-x template equivalence."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.episode_identity import resolve_episode_identity
from x2robot_utils.constants.registry import registry_list, registry_mapping
from x2robot_dataset_v2.processors.text.base import (
    BaseTextProcessor,
    _InstructionLoaderMixin,
    register_text_processor,
)


# ---------------------------------------------------------------
# Default wall-x constant mappings
# ---------------------------------------------------------------

_DEFAULT_CAM_NAME_MAPPING: Dict[str, str] = {
    "face_view": "front view",
    "left_wrist_view": "left wrist view",
    "right_wrist_view": "right wrist view",
    "move1_view": "move view",
    "move2_view": "move view",
    "wall_view": "wall view",
    "top_view": "top view",
    "side_view": "side view",
    "global_view": "global view",
    "camera_left_wrist": "left wrist view",
    "camera_right_wrist": "right wrist view",
    "left_side_view": "left side view",
    "third_view": "third view",
    "right_side_view": "right side view",
}

_DEFAULT_ROBOT_NAME_MAPPING: Dict[str, str] = {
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

_DEFAULT_ROBOT_NAME_MAPPING.update(registry_mapping("robot_name_mapping"))
_DEFAULT_ROBOT_NAME_MAPPING.update(
    registry_mapping("text_processor_robot_name_mapping")
)

_DEFAULT_FREQ_MAPPING: Dict[str, int] = {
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
    "robomind_v2_0_ark": 32,
    "robomind_v2_0_ark_mobile": 32,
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

_DEFAULT_FREQ_MAPPING.update(registry_mapping("freq_mapping"))
_DEFAULT_FREQ_MAPPING.update(registry_mapping("text_processor_freq_mapping"))

# Datasets whose display name is refined by robot type / robot id.
_DEFAULT_ROBOT_TYPE_LOOKUP_DATASETS = set(registry_list("robot_type_lookup_datasets"))


@register_text_processor("wallx")
class WallxTextProcessor(BaseTextProcessor, _InstructionLoaderMixin):
    """Wall-x compatible text processor -- exact template equivalence.

    Replicates ``get_wallx_normal_text()`` from the wall-x codebase, including:

    - Embodied system prompt with robot name, camera setup, frequency, action space
    - Per-camera observation placeholders with ``<|vision_start|>/<|vision_end|>``
    - ``"Predict the next action in robot action."`` prompt line
    - Subtask generation (VQA mode) with CoT support
    - Optional robot-type and robot-id lookup for datasets configured by the
      deployment

    Parameters
    ----------
    instruction_path :
        Instruction file path templates.
    instruction_key_prob :
        ``{key: probability}`` for multi-source instruction sampling.
    instruction_augmented_replace_ratio :
        Probability of replacing ``instruction`` with
        ``instruction_augmented`` after frame-level instruction resolution.
    cot_ratio :
        Probability of generating CoT in subtask mode.
    use_embodied_prompt_ratio :
        Probability of including embodied system prompt (vs generic).
    generate_subtask_ratio :
        Probability of generating subtask prediction (VQA mode).
    subtask_target_keys :
        Ordered list of frame_info keys whose presence triggers the VQA
        (subtask-prediction) branch, and whose value is used as the
        prediction target.  First existing key wins.  Defaults to
        ``["subtask_generation", "distribute"]`` for backward compat.
    action_chunk_size :
        Number of ``<|action|>`` tokens in the output template.
    put_ar_predict_in_postfix :
        Whether to put AR prediction tokens in postfix_text.
    cam_name_mapping :
        ``{cam_type: display_name}``.  Defaults to wall-x constants.
    robot_name_mapping :
        ``{dataset_name: robot_display_name}``.  Defaults to wall-x constants.
    freq_mapping :
        ``{dataset_name: frequency_hz}``.  Defaults to wall-x constants.
    x2robot_id_to_name :
        ``{robot_id: display_name}`` for datasets that resolve display names
        by robot id.
    robot_type_lookup_datasets :
        Dataset names whose display name is refined by robot type / robot id.
        Defaults to the deployment registry entry ``robot_type_lookup_datasets``.
    use_relative_action :
        If True, action space is "Rel EEF"; otherwise "Abs EEF".
    """

    # Special tokens (matching wall-x exactly)
    ROLE_START = "<|im_start|>"
    ROLE_END = "<|im_end|>"
    VISION_START = "<|vision_start|>"
    VISION_END = "<|vision_end|>"
    IMAGE_PAD = "<|image_pad|>"
    PROPRI = "<|propri|>"
    ACTION = "<|action|>"
    ACTION_AR = "<|action_ar|>"

    def __init__(
        self,
        instruction_path: Optional[List[str]] = None,
        instruction_key_prob: Optional[Dict[str, float]] = None,
        instruction_augmented_replace_ratio: float = 0.0,
        cot_ratio: float = 0.0,
        use_embodied_prompt_ratio: float = 0.0,
        generate_subtask_ratio: float = 0.0,
        subtask_target_keys: Optional[List[str]] = None,
        action_chunk_size: int = 10,
        put_ar_predict_in_postfix: bool = False,
        cam_name_mapping: Optional[Dict[str, str]] = None,
        robot_name_mapping: Optional[Dict[str, str]] = None,
        freq_mapping: Optional[Dict[str, int]] = None,
        x2robot_id_to_name: Optional[Dict[str, str]] = None,
        robot_type_lookup_datasets: Optional[List[str]] = None,
        use_relative_action: bool = False,
    ) -> None:
        _InstructionLoaderMixin.__init__(self, instruction_path=instruction_path)
        if not 0.0 <= instruction_augmented_replace_ratio <= 1.0:
            raise ValueError(
                "instruction_augmented_replace_ratio must be between 0.0 and 1.0"
            )
        self.instruction_key_prob = instruction_key_prob or {"instruction": 1.0}
        self.instruction_augmented_replace_ratio = instruction_augmented_replace_ratio
        self.cot_ratio = cot_ratio
        self.use_embodied_prompt_ratio = use_embodied_prompt_ratio
        self.generate_subtask_ratio = generate_subtask_ratio
        self.subtask_target_keys = (
            list(subtask_target_keys)
            if subtask_target_keys is not None
            else ["subtask_generation", "distribute"]
        )
        self.action_chunk_size = action_chunk_size
        self.put_ar_predict_in_postfix = put_ar_predict_in_postfix
        self.use_relative_action = use_relative_action

        # Default to wall-x constants if not provided
        self.cam_name_mapping = cam_name_mapping if cam_name_mapping is not None else dict(_DEFAULT_CAM_NAME_MAPPING)
        self.robot_name_mapping = robot_name_mapping if robot_name_mapping is not None else dict(_DEFAULT_ROBOT_NAME_MAPPING)
        self.freq_mapping = freq_mapping if freq_mapping is not None else dict(_DEFAULT_FREQ_MAPPING)
        self.x2robot_id_to_name = x2robot_id_to_name or {}
        self.robot_type_lookup_datasets = set(
            robot_type_lookup_datasets
            if robot_type_lookup_datasets is not None
            else _DEFAULT_ROBOT_TYPE_LOOKUP_DATASETS
        )
        self._output_keys = frozenset({"prefix_text", "postfix_text", "generate_subtask"})

    def process(
        self,
        episode: Episode,
        sample_name: Optional[str] = None,
        frame_idx: int = 0,
        rng: Optional[random.Random] = None,
        event_caption: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build wall-x format prompt.

        Returns
        -------
        dict
            ``"instruction_text"``, ``"prefix_text"``, ``"postfix_text"``,
            ``"generate_subtask"`` (bool), ``"instruction_info"``.
        """
        if rng is None:
            rng = random.Random()
        # wall-x creates a local rng seeded from parent for determinism
        local_rng = random.Random(rng.getrandbits(64))

        info = self._get_instruction_info(episode)
        # Resolve per-episode sub-dict (e.g. instruction.json keyed by
        # "trajectory_0": {"instruction": "..."})
        if sample_name and sample_name in info:
            info = info[sample_name]
        frame_info, _ = self._get_frame_instruction(info, frame_idx)
        self._maybe_replace_instruction_with_augmented(frame_info, local_rng)

        dataset_name = kwargs.get("dataset_name", episode.episode_type)
        cam_mapping = kwargs.get("cam_mapping", episode.cam_mapping)

        identity = resolve_episode_identity(episode.path)
        robot_id = identity.robot_id or ""
        robot_type = identity.robot_type
        uid = kwargs.get(
            "uid", f"{identity.uid_prefix}_{identity.episode_id}"
        )

        is_train = kwargs.get("is_train", True)

        # Build per-camera observation string (shared between both modes)
        user_request = f"{self.ROLE_START}user\nObservation:"
        for _cam_file_name, cam_name in cam_mapping.items():
            display = self.cam_name_mapping.get(cam_name, cam_name)
            user_request += (
                f" {display}: "
                f"{self.VISION_START}{self.IMAGE_PAD}{self.VISION_END}"
            )
        user_request += "\nInstruction:"

        # Check subtask generation (VQA mode)
        priority_keys = self.subtask_target_keys
        has_priority = bool(set(frame_info.keys()) & set(priority_keys))

        if has_priority and local_rng.random() < self.generate_subtask_ratio:
            result = self._build_subtask_prompt(
                frame_info, priority_keys, user_request, info, local_rng,
            )
            period_ed = None
        else:
            result = self._build_action_prompt(
                frame_info, info, dataset_name, cam_mapping,
                robot_id, uid, user_request, is_train, local_rng,
                robot_type=robot_type,
            )
            selected_key = result.pop("_selected_instruction_key", None)
            period_ed = self._get_instruction_period_end(
                info, frame_idx, selected_key,
            )
        result["period_ed"] = period_ed
        return result

    def _maybe_replace_instruction_with_augmented(
        self,
        frame_info: Dict[str, Any],
        rng: random.Random,
    ) -> None:
        """Optionally replace instruction with instruction_augmented in-place."""
        if self.instruction_augmented_replace_ratio <= 0:
            return
        augmented = frame_info.get("instruction_augmented")
        if not augmented:
            return
        if rng.random() >= self.instruction_augmented_replace_ratio:
            return
        frame_info["instruction"] = augmented

    def _build_subtask_prompt(
        self,
        frame_info: Dict[str, Any],
        priority_keys: List[str],
        user_request: str,
        info: Dict[str, Any],
        rng: random.Random,
    ) -> Dict[str, Any]:
        """Build subtask (VQA) prompt -- matches wall-x exactly."""
        prologue = (
            f"{self.ROLE_START}system\n"
            f"You are a helpful assistant.{self.ROLE_END}\n"
        )

        instruction = frame_info.get("instruction", "")
        text_prompt = "\nPredict the next action in language.\n"
        user_message = f"{user_request} {instruction}{text_prompt}{self.ROLE_END}\n"

        # Find subtask output
        output_instruction = ""
        for key in priority_keys:
            if key in frame_info:
                output_instruction = frame_info[key]
                break

        # Optional CoT
        cot = ""
        if self.cot_ratio > 0 and rng.random() < self.cot_ratio:
            cot = frame_info.get("reasoning", "")
        cot_text = f"\n<think>{cot}</think>" if cot else ""

        assistant = (
            f"{self.ROLE_START}assistant{cot_text}\n"
            f"{output_instruction}\n{self.ROLE_END}"
        )

        prefix_text = prologue + user_message + assistant
        return {
            "instruction_text": instruction,
            "prefix_text": prefix_text,
            "postfix_text": "",
            "generate_subtask": True,
            "instruction_info": info,
        }

    def _build_action_prompt(
        self,
        frame_info: Dict[str, Any],
        info: Dict[str, Any],
        dataset_name: str,
        cam_mapping: Dict[str, str],
        robot_id: str,
        uid: str,
        user_request: str,
        is_train: bool,
        rng: random.Random,
        robot_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build action generation prompt -- matches wall-x exactly."""
        # Prologue: embodied or generic
        if rng.random() < self.use_embodied_prompt_ratio or (
            self.use_embodied_prompt_ratio > 0 and not is_train
        ):
            prologue = self._build_embodied_prologue(
                dataset_name, cam_mapping, robot_id, uid,
                robot_type=robot_type,
            )
        else:
            prologue = (
                f"{self.ROLE_START}system\n"
                f"You are a helpful assistant.{self.ROLE_END}\n"
            )

        # Instruction sampling
        instruction, selected_key = self._sample_instruction_from_keys(
            frame_info, self.instruction_key_prob, rng, return_key=True,
        )

        # Text prompt with "Predict the next action" line (wall-x specific)
        text_prompt = (
            f"\nPredict the next action in robot action.\n"
            f"Proprioception: {self.PROPRI}\n"
        )
        user_message = f"{user_request} {instruction}{text_prompt}{self.ROLE_END}\n"

        assistant = f"{self.ROLE_START}assistant\n"
        prefix_text = prologue + user_message + assistant

        # Postfix: action tokens (no closing tag — action tokens are handled
        # by flow loss, not cross-entropy; matches v1 behavior exactly)
        action_tokens = self.ACTION * self.action_chunk_size

        ar_text = f"{self.ACTION_AR}{self.ROLE_END}\n"
        if self.put_ar_predict_in_postfix:
            postfix_text = ar_text + action_tokens
        else:
            prefix_text = prefix_text + ar_text
            postfix_text = action_tokens

        return {
            "instruction_text": instruction,
            "prefix_text": prefix_text,
            "postfix_text": postfix_text,
            "generate_subtask": False,
            "instruction_info": info,
            "_selected_instruction_key": selected_key,
        }

    def _build_embodied_prologue(
        self,
        dataset_name: str,
        cam_mapping: Dict[str, str],
        robot_id: str,
        uid: str,
        robot_type: Optional[str] = None,
    ) -> str:
        """Build system prompt with embodied info -- matches wall-x exactly."""
        prologue = (
            f"{self.ROLE_START}system\n"
            "You are an embodied vision-language-action (VLA) model "
            "controlling the robot with language instructions."
        )

        # Robot name, optionally refined by robot type / robot id.
        if dataset_name in self.robot_name_mapping:
            if dataset_name in self.robot_type_lookup_datasets:
                type_default = self.robot_name_mapping.get(
                    robot_type or "", self.robot_name_mapping[dataset_name]
                )
                robot_display = self.x2robot_id_to_name.get(
                    robot_id, type_default,
                )
                prologue += f"\n Embodiment: {robot_display}"
            else:
                prologue += f"\n Embodiment: {self.robot_name_mapping[dataset_name]}"

        # Camera setup
        prologue += "\n Camera Setup:"
        for _cam_file_name, cam_name in cam_mapping.items():
            display = self.cam_name_mapping.get(cam_name, cam_name)
            prologue += f" {display},"

        # Frequency
        freq = self.freq_mapping.get(dataset_name)
        if freq is not None:
            prologue += f"\n Frequency: {freq}HZ"

        # Action space
        if not self.use_relative_action:
            prologue += "\n Action Space: Abs EEF"
        else:
            prologue += "\n Action Space: Rel EEF"

        prologue += f"\n{self.ROLE_END}\n"
        return prologue


__all__ = [
    "WallxTextProcessor",
    "_DEFAULT_CAM_NAME_MAPPING",
    "_DEFAULT_ROBOT_NAME_MAPPING",
    "_DEFAULT_FREQ_MAPPING",
]
