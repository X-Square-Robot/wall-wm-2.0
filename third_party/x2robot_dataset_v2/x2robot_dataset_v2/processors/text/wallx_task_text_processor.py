"""WallxTaskInstructionTextProcessor -- wall-x prompt with task/detail mix."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from x2robot_dataset_v2.processors.text.base import register_text_processor
from x2robot_dataset_v2.processors.text.wallx_text_processor import (
    WallxTextProcessor,
)


@register_text_processor("wallx_task_instruction")
class WallxTaskInstructionTextProcessor(WallxTextProcessor):
    """Wall-x text processor with a fixed task plus optional detail caption.

    The action prompt samples the base task from ``base_instruction_key_prob``.
    With ``base_instruction_only_ratio`` probability the prompt text is
    ``"Task: {task}"``.  Otherwise, a detail key is sampled from
    ``sub_instruction_key_prob`` and the prompt text becomes
    ``"Task: {task}\nInstruction: {detail}"``.
    """

    def __init__(
        self,
        instruction_path: Optional[List[str]] = None,
        instruction_key_prob: Optional[Dict[str, float]] = None,
        instruction_augmented_replace_ratio: float = 0.0,
        base_instruction_only_ratio: float = 0.0,
        base_instruction_key_prob: Optional[Dict[str, float]] = None,
        sub_instruction_key_prob: Optional[Dict[str, float]] = None,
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
        use_relative_action: bool = False,
    ) -> None:
        super().__init__(
            instruction_path=instruction_path,
            instruction_key_prob=instruction_key_prob or {"instruction": 1.0},
            instruction_augmented_replace_ratio=instruction_augmented_replace_ratio,
            cot_ratio=cot_ratio,
            use_embodied_prompt_ratio=use_embodied_prompt_ratio,
            generate_subtask_ratio=generate_subtask_ratio,
            subtask_target_keys=subtask_target_keys,
            action_chunk_size=action_chunk_size,
            put_ar_predict_in_postfix=put_ar_predict_in_postfix,
            cam_name_mapping=cam_name_mapping,
            robot_name_mapping=robot_name_mapping,
            freq_mapping=freq_mapping,
            x2robot_id_to_name=x2robot_id_to_name,
            use_relative_action=use_relative_action,
        )
        self.base_instruction_only_ratio = base_instruction_only_ratio
        self.base_instruction_key_prob = base_instruction_key_prob or {
            "instruction": 1.0,
        }
        self.sub_instruction_key_prob = sub_instruction_key_prob or {
            "subtask_caption": 1.0,
            "action_caption": 1.0,
            "task_caption": 1.0,
            "human_segment_caption": 1.0,
            "distribute": 1.0,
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
        """Build action generation prompt with Task/Instruction text."""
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

        instruction, selected_key = self._build_task_instruction(frame_info, rng)

        text_prompt = (
            f"\nPredict the next action in robot action.\n"
            f"Proprioception: {self.PROPRI}\n"
        )
        user_request = user_request.removesuffix("\nInstruction:")
        user_message = f"{user_request}\n{instruction}{text_prompt}{self.ROLE_END}\n"

        assistant = f"{self.ROLE_START}assistant\n"
        prefix_text = prologue + user_message + assistant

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

    def _build_task_instruction(
        self,
        frame_info: Dict[str, Any],
        rng: random.Random,
    ) -> Tuple[str, Optional[str]]:
        task, task_key = self._sample_instruction_from_keys(
            frame_info, self.base_instruction_key_prob, rng, return_key=True,
        )
        instruction = f"Task: {task}" if task else ""

        if rng.random() < self.base_instruction_only_ratio:
            return instruction, task_key

        detail, selected_key = self._sample_detail_instruction(frame_info, rng)
        if not detail:
            return instruction, task_key

        if not instruction:
            return f"Instruction: {detail}", selected_key

        return f"{instruction}\nInstruction: {detail}", selected_key

    def _sample_detail_instruction(
        self,
        frame_info: Dict[str, Any],
        rng: random.Random,
    ) -> Tuple[str, Optional[str]]:
        candidates = {
            key: prob
            for key, prob in self.sub_instruction_key_prob.items()
            if prob > 0 and key in frame_info and frame_info[key] != ""
        }
        if not candidates:
            return "", None

        keys = list(candidates.keys())
        weights = list(candidates.values())
        selected_key = rng.choices(keys, weights=weights, k=1)[0]
        return self._sample_text_value(frame_info[selected_key], rng), selected_key

    @staticmethod
    def _sample_text_value(value: Any, rng: random.Random) -> str:
        if isinstance(value, list):
            if not value:
                return ""
            value = rng.choice(value)
        text = "" if value is None else str(value)
        words = text.split(" ")
        if len(words) > 128:
            text = " ".join(words[:128])
        return text


__all__ = ["WallxTaskInstructionTextProcessor"]
