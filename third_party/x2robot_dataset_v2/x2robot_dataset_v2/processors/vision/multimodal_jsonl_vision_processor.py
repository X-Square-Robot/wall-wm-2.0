"""Vision processor for indexed JSONL multimodal datasets."""

from __future__ import annotations

from typing import Any, Dict, List

from PIL import Image

from x2robot_dataset_v2.processors.vision.base import register_vision_processor
from x2robot_dataset_v2.processors.vision.multimodal_vision_processor import (
    MultimodalVisionProcessor,
)
from x2robot_dataset_v2.readers.multimodal_jsonl_reader import (
    load_indexed_jsonl_item,
    load_jsonl_image,
)


def _resolve_multimodal_sample_idx(episode: Any, frame_local_idx: int) -> int:
    st_index = episode.st_index or 0
    if episode.no_static_frames is not None:
        frame_idx = episode.no_static_frames[episode.iter_st + frame_local_idx]
        return st_index + frame_idx
    return st_index + frame_local_idx


@register_vision_processor("multimodal_jsonl")
class MultimodalJsonlVisionProcessor(MultimodalVisionProcessor):
    """Load JSONL-indexed images and reuse multimodal resize/augmentation."""

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        if episode is None:
            return data

        frame_local_idx = data.get("_frame_local_idx", 0)
        sample_idx = _resolve_multimodal_sample_idx(episode, frame_local_idx)
        data["frame_idx"] = sample_idx
        data["uid"] = episode.path

        item = load_indexed_jsonl_item(episode.path, sample_idx)
        image_refs = item.get("image", [])
        if image_refs is None:
            image_refs = []
        elif isinstance(image_refs, str):
            image_refs = [image_refs]

        images: List[Image.Image] = []
        for image_ref in image_refs:
            if image_ref is None:
                continue
            if not isinstance(image_ref, str):
                raise TypeError(
                    f"Expected image ref string in {episode.path} "
                    f"sample {sample_idx}, got {type(image_ref).__name__}"
                )
            image_ref = image_ref.strip()
            if not image_ref:
                continue
            images.append(load_jsonl_image(image_ref, episode.path))

        is_train = data.get("_is_train", True)
        rng = data.get("_rng")
        self._aug_seed = rng.getrandbits(32) if rng is not None else None
        result = self.process_multimodal(
            images,
            episode_type=episode.episode_type,
            is_train=is_train,
        )
        self._aug_seed = None
        data.update(result)

        orig_h = result.get("orig_height", 0)
        orig_w = result.get("orig_width", 0)
        resized_h = result.get("resized_height", 0)
        resized_w = result.get("resized_width", 0)
        if orig_h > 0 and orig_w > 0:
            data["_grounding_resize_info"] = {
                "orig_height": orig_h,
                "orig_width": orig_w,
                "resized_height": resized_h,
                "resized_width": resized_w,
            }

        return data


__all__ = ["MultimodalJsonlVisionProcessor"]
