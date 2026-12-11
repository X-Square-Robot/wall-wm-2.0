"""MultimodalTextProcessor -- dialogue / VQA scenario."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import (
    BaseTextProcessor,
    _InstructionLoaderMixin,
    register_text_processor,
)
from x2robot_dataset_v2.utils.multimodal_schema import normalize_multimodal_dialogues


@register_text_processor("multimodal")
class MultimodalTextProcessor(BaseTextProcessor, _InstructionLoaderMixin):
    """Multimodal text processor for dialogue / VQA training.

    Handles multi-turn QA, image descriptions, and optional CoT formatting.
    Designed for pure visual-language tasks (no action prediction).

    Supports two dialogue sources:

    1. **Direct** (from ``__getitem__``): raw dialogues passed via
       ``dialogues`` kwarg.  Runs ``process_dialogue`` to apply template
       transforms, then replaces ``<image>`` with vision tokens.
    2. **From instruction info**: dialogues stored in the episode's
       instruction file under ``dialogue_key``.

    Parameters
    ----------
    instruction_path :
        Instruction file path templates.
    cot_ratio :
        Probability of wrapping assistant response in CoT format.
    system_prompt :
        System prompt text.
    dialogue_key :
        Key in episode data that contains the dialogue list.
    put_ar_predict_in_postfix :
        If True, the last dialogue turn becomes ``postfix_text``.
    """

    ROLE_START = "<|im_start|>"
    ROLE_END = "<|im_end|>"
    VISION_START = "<|vision_start|>"
    VISION_END = "<|vision_end|>"
    IMAGE_PAD = "<|image_pad|>"

    def __init__(
        self,
        instruction_path: Optional[List[str]] = None,
        cot_ratio: float = 0.0,
        system_prompt: str = "You are a helpful assistant.",
        dialogue_key: str = "dialogues",
        put_ar_predict_in_postfix: bool = False,
    ) -> None:
        _InstructionLoaderMixin.__init__(self, instruction_path=instruction_path)
        self.cot_ratio = cot_ratio
        self.system_prompt = system_prompt
        self.dialogue_key = dialogue_key
        self.put_ar_predict_in_postfix = put_ar_predict_in_postfix
        self._output_keys = frozenset({"prefix_text", "postfix_text", "generate_subtask"})

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline entry: load dialogues from data.json and format text.

        Reads the episode's ``data.json`` to get the dialogue list for the
        current sample, runs ``process_dialogue``, and formats into
        prefix_text / postfix_text.

        Skips if the episode has no ``img_path`` (i.e. not multimodal data).
        """
        episode = data.get("_episode")
        if episode is None or not episode.img_path:
            return data

        from x2robot_dataset_v2.readers.multimodal_reader import _load_data_json

        frame_local_idx = data.get("_frame_local_idx", 0)
        st_index = episode.st_index or 0
        global_idx = st_index + frame_local_idx

        # Load dialogues from data.json
        data_list = _load_data_json(episode.path)
        if global_idx >= len(data_list):
            return data
        data_item = data_list[global_idx]
        dialogues = (
            normalize_multimodal_dialogues(data_item)
            if isinstance(data_item, dict)
            else []
        )

        import os
        ep_sample_name = os.path.basename(episode.path)
        text_result = self.process(
            episode,
            sample_name=ep_sample_name,
            frame_idx=data.get("frame_idx", 0),
            rng=data.get("_rng"),
            dataset_name=episode.episode_type,
            cam_mapping=data.get("_cam_mapping", episode.cam_mapping),
            is_train=data.get("_is_train", True),
            dialogues=dialogues,
        )

        if "prefix_text" in text_result:
            data["prefix_text"] = text_result["prefix_text"]
            data["postfix_text"] = text_result.get("postfix_text", "")
        else:
            data["prefix_text"] = text_result.get("instruction_text", "")
            data["postfix_text"] = ""
        if "generate_subtask" in text_result:
            data["generate_subtask"] = text_result["generate_subtask"]
        if "input_ids" in text_result:
            data["input_ids"] = text_result["input_ids"]
        # Store expected image count for downstream validation.
        # Do NOT clear text here -- vision_processor has not loaded images yet
        # (text_processor runs before vision_processor in the pipeline).
        image_token_count = text_result.get("image_token_count", 0)
        if image_token_count > 0:
            data["_expected_image_count"] = image_token_count

        # Apply grounding coordinate transformation if resize info is available.
        # Vision processor runs BEFORE text processor and stores resize ratios.
        resize_info = data.get("_grounding_resize_info")
        if resize_info is not None:
            from x2robot_dataset_v2.processors.vision.multimodal_vision_processor import (
                _transform_grounding_coords,
            )
            model_type = "qwen2_5"  # default; could be passed via config
            for text_key in ("prefix_text", "postfix_text"):
                if text_key in data and data[text_key]:
                    data[text_key] = _transform_grounding_coords(
                        data[text_key],
                        resize_info["orig_height"],
                        resize_info["orig_width"],
                        resize_info["resized_height"],
                        resize_info["resized_width"],
                        model_type,
                    )

        return data

    def process(
        self,
        episode: Episode,
        sample_name: Optional[str] = None,
        frame_idx: int = 0,
        rng: Optional[random.Random] = None,
        event_caption: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build multi-turn dialogue prompt.

        If ``dialogues`` is passed in *kwargs* (from ``__getitem__`` for
        multimodal sources), uses those directly after running
        ``process_dialogue``.  Otherwise loads from instruction info.

        Returns
        -------
        dict
            ``"instruction_text"``, ``"prefix_text"``, ``"postfix_text"``,
            ``"image_token_count"`` (int, number of ``<image>`` tokens found),
            ``"instruction_info"``.
        """
        if rng is None:
            rng = random.Random()

        # Direct dialogues from __getitem__ (multimodal data path)
        direct_dialogues = kwargs.get("dialogues")
        if direct_dialogues is not None and isinstance(direct_dialogues, list):
            from x2robot_dataset_v2.utils.multimodal_utils import process_dialogue
            dialogue_seed = rng.getrandbits(64)
            processed = process_dialogue(
                direct_dialogues,
                seed=dialogue_seed,
                num_images=kwargs.get("num_images"),
            )
            return self._build_multimodal_prompt(processed, rng)

        # Standard path: load from instruction info
        info = self._get_instruction_info(episode)

        dialogues = info.get(self.dialogue_key)
        if dialogues and isinstance(dialogues, list):
            return self._build_dialogue_prompt(dialogues, info, rng)

        # Fallback: use event_caption or simple instruction
        if event_caption:
            text = event_caption
        else:
            text = info.get("instruction", "")

        prefix_text = (
            f"{self.ROLE_START}system\n{self.system_prompt}{self.ROLE_END}\n"
            f"{self.ROLE_START}user\n{text}{self.ROLE_END}\n"
            f"{self.ROLE_START}assistant\n"
        )
        return {
            "instruction_text": text,
            "prefix_text": prefix_text,
            "postfix_text": f"{self.ROLE_END}\n",
            "image_token_count": 0,
            "instruction_info": info,
        }

    def _build_multimodal_prompt(
        self,
        dialogues: List[Dict[str, str]],
        rng: random.Random,
    ) -> Dict[str, Any]:
        """Format dialogues from multimodal data (with <image> -> vision tokens)."""
        vision_token = f"{self.VISION_START}{self.IMAGE_PAD}{self.VISION_END}"
        prologue = f"{self.ROLE_START}system\n{self.system_prompt}{self.ROLE_END}\n"

        dialogue_lines: List[str] = []
        image_token_count = 0

        for turn in dialogues:
            role = turn.get("role", "user")
            text = turn.get("text", "")
            image_token_count += text.count("<image>")
            text = text.replace("<image>", vision_token)

            if role == "assistant" and self.cot_ratio > 0 and rng.random() < self.cot_ratio:
                reasoning = turn.get("reasoning", "")
                if reasoning:
                    text = f"<think>{reasoning}</think>\n{text}"

            dialogue_lines.append(f"{self.ROLE_START}{role}\n{text}{self.ROLE_END}\n")

        if self.put_ar_predict_in_postfix and len(dialogue_lines) > 1:
            prefix_text = prologue + "".join(dialogue_lines[:-1])
            postfix_text = dialogue_lines[-1]
        else:
            prefix_text = prologue + "".join(dialogue_lines)
            postfix_text = ""

        return {
            "instruction_text": "",
            "prefix_text": prefix_text,
            "postfix_text": postfix_text,
            "image_token_count": image_token_count,
            "instruction_info": {},
        }

    def _build_dialogue_prompt(
        self,
        dialogues: List[Dict[str, str]],
        info: Dict[str, Any],
        rng: random.Random,
    ) -> Dict[str, Any]:
        """Format multi-turn dialogues into a chat template."""
        parts = [
            f"{self.ROLE_START}system\n{self.system_prompt}{self.ROLE_END}\n"
        ]
        instruction_text = ""

        for turn in dialogues:
            role = turn.get("role", "user")
            text = turn.get("text", "")

            if role == "user":
                parts.append(
                    f"{self.ROLE_START}user\n{text}{self.ROLE_END}\n"
                )
                if not instruction_text:
                    instruction_text = text
            elif role == "assistant":
                if self.cot_ratio > 0 and rng.random() < self.cot_ratio:
                    reasoning = turn.get("reasoning", "")
                    if reasoning:
                        text = f"<think>{reasoning}</think>\n{text}"
                parts.append(
                    f"{self.ROLE_START}assistant\n{text}{self.ROLE_END}\n"
                )

        prefix_text = "".join(parts)
        return {
            "instruction_text": instruction_text,
            "prefix_text": prefix_text,
            "postfix_text": "",
            "image_token_count": 0,
            "instruction_info": info,
        }


__all__ = ["MultimodalTextProcessor"]
