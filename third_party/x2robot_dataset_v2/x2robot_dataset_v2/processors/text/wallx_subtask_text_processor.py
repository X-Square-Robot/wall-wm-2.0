"""WallxSubtaskTextProcessor -- deterministic Wall-X subtask prediction."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple, Union

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import register_text_processor
from x2robot_dataset_v2.processors.text.wallx_text_processor import WallxTextProcessor


@register_text_processor("wallx_subtask")
class WallxSubtaskTextProcessor(WallxTextProcessor):
    """Wall-X text processor that always builds the subtask/VQA prompt."""

    def __init__(
        self,
        instruction_path: Optional[List[str]] = None,
        instruction_augmented_replace_ratio: float = 0.0,
        base_instruction_key_prob: Optional[Dict[str, float]] = None,
        cot_ratio: float = 0.0,
        subtask_target_keys: Optional[List[str]] = None,
        next_prediction_target: Union[str, Dict[str, str]] = "action",
        cam_name_mapping: Optional[Dict[str, str]] = None,
        **_unused_params: Any,
    ) -> None:
        super().__init__(
            instruction_path=instruction_path,
            instruction_key_prob=base_instruction_key_prob or {"instruction": 1.0},
            instruction_augmented_replace_ratio=instruction_augmented_replace_ratio,
            cot_ratio=cot_ratio,
            use_embodied_prompt_ratio=0.0,
            generate_subtask_ratio=1.0,
            subtask_target_keys=subtask_target_keys,
            action_chunk_size=0,
            put_ar_predict_in_postfix=False,
            cam_name_mapping=cam_name_mapping,
            robot_name_mapping=None,
            freq_mapping=None,
            x2robot_id_to_name=None,
            use_relative_action=False,
        )
        self.base_instruction_key_prob = base_instruction_key_prob or {
            "instruction": 1.0,
        }
        self.next_prediction_target = next_prediction_target

    def process(
        self,
        episode: Episode,
        sample_name: Optional[str] = None,
        frame_idx: int = 0,
        rng: Optional[random.Random] = None,
        event_caption: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build a deterministic subtask prediction prompt."""
        if rng is None:
            rng = random.Random()
        local_rng = random.Random(rng.getrandbits(64))

        info = self._get_instruction_info(episode)
        if sample_name and sample_name in info:
            info = info[sample_name]
        frame_info, _ = self._get_frame_instruction(info, frame_idx)
        self._maybe_replace_instruction_with_augmented(frame_info, local_rng)

        priority_keys = self.subtask_target_keys
        selected_key = next((key for key in priority_keys if key in frame_info), None)
        if selected_key is None:
            raise ValueError(
                "wallx_subtask requires a subtask target for every sample: "
                f"episode={episode.path!r}, frame_idx={frame_idx}, "
                f"target_keys={priority_keys!r}"
            )

        cam_mapping = kwargs.get("cam_mapping", episode.cam_mapping)
        user_request = f"{self.ROLE_START}user\nObservation:"
        for _cam_file_name, cam_name in cam_mapping.items():
            display = self.cam_name_mapping.get(cam_name, cam_name)
            user_request += (
                f" {display}: "
                f"{self.VISION_START}{self.IMAGE_PAD}{self.VISION_END}"
            )
        user_request += "\nInstruction:"

        result = self._build_subtask_task_prompt(
            frame_info, priority_keys, user_request, info, local_rng,
        )
        result["period_ed"] = None
        return result

    def _build_subtask_task_prompt(
        self,
        frame_info: Dict[str, Any],
        priority_keys: List[str],
        user_request: str,
        info: Dict[str, Any],
        rng: random.Random,
    ) -> Dict[str, Any]:
        """Build deterministic subtask prompt with a Task-only user request."""
        prologue = (
            f"{self.ROLE_START}system\n"
            f"You are a helpful assistant.{self.ROLE_END}\n"
        )

        task_instruction, task_key = self._build_task_instruction(frame_info, rng)
        target = self._resolve_next_prediction_target(task_key)
        text_prompt = f"\nPredict the next {target} in language.\n"
        user_request = user_request.removesuffix("\nInstruction:")
        user_message = (
            f"{user_request}\n{task_instruction}{text_prompt}{self.ROLE_END}\n"
        )

        output_instruction = ""
        for key in priority_keys:
            if key in frame_info:
                output_instruction = frame_info[key]
                break

        cot = ""
        if self.cot_ratio > 0 and rng.random() < self.cot_ratio:
            cot = frame_info.get("reasoning", "")
        cot_text = f"\n<think>{cot}</think>" if cot else ""

        assistant = (
            f"{self.ROLE_START}assistant{cot_text}\n"
            f"{output_instruction}\n{self.ROLE_END}"
        )
        return {
            "instruction_text": task_instruction,
            "prefix_text": prologue + user_message + assistant,
            "postfix_text": "",
            "generate_subtask": True,
            "instruction_info": info,
        }

    def _build_task_instruction(
        self,
        frame_info: Dict[str, Any],
        rng: random.Random,
    ) -> Tuple[str, Optional[str]]:
        task, task_key = self._sample_instruction_from_keys(
            frame_info, self.base_instruction_key_prob, rng, return_key=True,
        )
        return (f"Task: {task}" if task else ""), task_key

    def _resolve_next_prediction_target(self, task_key: Optional[str]) -> str:
        if isinstance(self.next_prediction_target, dict):
            if task_key is not None and task_key in self.next_prediction_target:
                return self.next_prediction_target[task_key]
            return self.next_prediction_target.get("default", "action")
        return self.next_prediction_target


__all__ = ["WallxSubtaskTextProcessor"]
