"""Text processor for indexed JSONL multimodal datasets."""

from __future__ import annotations

import os
from typing import Any, Dict

from x2robot_dataset_v2.processors.text.base import register_text_processor
from x2robot_dataset_v2.processors.text.multimodal_text_processor import (
    MultimodalTextProcessor,
)
from x2robot_dataset_v2.processors.vision.multimodal_jsonl_vision_processor import (
    _resolve_multimodal_sample_idx,
)
from x2robot_dataset_v2.readers.multimodal_jsonl_reader import load_indexed_jsonl_item
from x2robot_dataset_v2.utils.multimodal_schema import normalize_multimodal_dialogues


@register_text_processor("multimodal_jsonl")
class MultimodalJsonlTextProcessor(MultimodalTextProcessor):
    """Load dialogues from one indexed JSONL row and reuse prompt formatting."""

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        if episode is None:
            return data

        frame_local_idx = data.get("_frame_local_idx", 0)
        sample_idx = _resolve_multimodal_sample_idx(episode, frame_local_idx)
        item = load_indexed_jsonl_item(episode.path, sample_idx)
        dialogues = normalize_multimodal_dialogues(item)

        # Actual image count for this sample -- read exactly the same field and
        # filtered the same way the vision processor loads images (only the
        # "image" key; every non-empty string ref). Passed through so the prompt
        # template emits exactly this many <image> placeholders, matching the
        # images the vision processor produces (1/2/3/4/8 ...).
        image_refs = item.get("image", [])
        if image_refs is None:
            image_refs = []
        elif isinstance(image_refs, str):
            image_refs = [image_refs]
        num_images = sum(
            1 for r in image_refs if isinstance(r, str) and r.strip()
        )

        sample_name = os.path.basename(os.path.dirname(episode.path)) or os.path.basename(
            episode.path
        )
        text_result = self.process(
            episode,
            sample_name=sample_name,
            frame_idx=data.get("frame_idx", sample_idx),
            rng=data.get("_rng"),
            dataset_name=episode.episode_type,
            cam_mapping=data.get("_cam_mapping", episode.cam_mapping),
            is_train=data.get("_is_train", True),
            dialogues=dialogues,
            num_images=num_images,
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

        image_token_count = text_result.get("image_token_count", 0)
        if image_token_count > 0:
            data["_expected_image_count"] = image_token_count

        # NOTE: indexed-JSONL grounding coordinates are stored already
        # normalized to the resolution-independent [0, 1000) space, so they are
        # passed through to the model unchanged. We deliberately do NOT call the
        # pixel-space rescaler (_transform_grounding_coords / qwen2_5), which
        # assumes original-pixel input and would corrupt 0-1000 values by
        # rescaling them with the resize ratio. (That pixel variant is still
        # used on the episode/action path in multimodal_text_processor.)
        # resize_info = data.get("_grounding_resize_info")
        # if resize_info is not None:
        #     from x2robot_dataset_v2.processors.vision.multimodal_vision_processor import (
        #         _transform_grounding_coords,
        #     )

        #     model_type = "qwen2_5"
        #     for text_key in ("prefix_text", "postfix_text"):
        #         if text_key in data and data[text_key]:
        #             data[text_key] = _transform_grounding_coords(
        #                 data[text_key],
        #                 resize_info["orig_height"],
        #                 resize_info["orig_width"],
        #                 resize_info["resized_height"],
        #                 resize_info["resized_width"],
        #                 model_type,
        #             )

        return data


__all__ = ["MultimodalJsonlTextProcessor"]
