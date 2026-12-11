"""MultimodalVisionProcessor -- resize and augmentation for flat PIL image lists.

Handles multimodal data where images arrive as a pre-built ``List[PIL.Image]``
rather than per-camera decoded video frames.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from x2robot_dataset_v2.processors.vision.base import (
    BaseVisionProcessor,
    VisionProcessorMixin,
    register_vision_processor,
)


@register_vision_processor("multimodal")
class MultimodalVisionProcessor(VisionProcessorMixin, BaseVisionProcessor):
    """Resize/augment a flat list of PIL images for multimodal data.

    Unlike :class:`VideoVisionProcessor` (which takes per-camera np.ndarray
    frames), this accepts raw PIL images directly -- no camera mapping needed.

    Resolution is determined by ``episode_type``:

    - Action-derived types (``x2_multimodal_from_action_*``): first image
      uses ``"face_view"`` resolution, rest use ``"left_wrist_view"``.
      Single-image items use ``"multi_modal"``.
    - All other types: ``"multi_modal"`` resolution for every image.

    Parameters
    ----------
    image_factor:
        Grid factor for Qwen-style ``smart_resize`` (default 28).
    min_pixels / max_pixels:
        Pixel-count bounds for smart resize.
    resolution:
        ``{cam_type: target_size}`` -- per-camera resolution limit.
        ``-1`` means no constraint.
    cam_augmentation_args:
        Dict with augmentation hyper-parameters.  If empty, no training
        augmentation is applied.
    """

    # Episode types where per-image camera resolution applies
    _ACTION_DERIVED_MM_TYPES = frozenset({
        "x2_multimodal_from_action_2dtraj",
        "x2_multimodal_from_action_eef",
        "x2_multimodal_from_action_2dpoint",
        "x2_multimodal_from_action_bbox",
        "x2_multimodal_from_action_caption",
        "x2_multimodal_from_action_next_action",
    })

    def __init__(
        self,
        image_factor: int = 28,
        min_pixels: int = 56 * 56,
        max_pixels: int = 1280 * 28 * 28,
        resolution: Optional[Dict[str, int]] = None,
        cam_augmentation_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.image_factor = image_factor
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.resolution = resolution or {}
        self.cam_augmentation_args = cam_augmentation_args or {}

        keys = {
            "image_observations",
            "orig_height", "orig_width",
            "resized_height", "resized_width",
        }
        self._output_keys = frozenset(keys)

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline entry: load images from ZIP and process them.

        Reads the episode's ``img_path`` ZIP archive, extracts the images
        for the current sample, then applies resize + augmentation.

        Skips if the episode has no ``img_path`` (e.g. action video data).
        """
        episode = data.get("_episode")
        # MultimodalVisionProcessor should only be called on multimodal episodes
        # (those with an img_path). Per-source routing in DataSource.resolve_processor
        # guarantees this. Raise if violated so misrouting is caught early.
        assert episode is not None and episode.img_path, (
            f"MultimodalVisionProcessor called on episode without img_path: {episode}. "
            "Check per-source processors.vision routing."
        )

        import logging
        from x2robot_dataset_v2.readers.multimodal_reader import (
            _load_data_json,
            _load_zip_images,
            _resolve_image,
        )

        logger = logging.getLogger(__name__)
        frame_local_idx = data.get("_frame_local_idx", 0)
        st_index = episode.st_index or 0
        global_idx = st_index + frame_local_idx
        data["frame_idx"] = global_idx
        data["uid"] = episode.path

        # Load data.json to get image paths for this sample
        data_list = _load_data_json(episode.path)
        if global_idx >= len(data_list):
            raise IndexError(
                f"global_idx {global_idx} out of bounds for data_list "
                f"(len={len(data_list)}) in episode {episode.path}. "
                "data.json may have changed since dataset construction."
            )
        data_item = data_list[global_idx]

        # Load images from ZIP — propagate exceptions so bad data surfaces loudly
        img_dict = _load_zip_images(episode.img_path)
        images: List[Image.Image] = []
        for img_ref_path in data_item.get("image", []):
            images.append(_resolve_image(img_dict, img_ref_path))

        # Process (resize + augment)
        is_train = data.get("_is_train", True)
        _rng = data.get("_rng")
        self._aug_seed = _rng.getrandbits(32) if _rng is not None else None
        result = self.process_multimodal(
            images,
            episode_type=episode.episode_type,
            is_train=is_train,
        )
        self._aug_seed = None
        data.update(result)

        # Store resize info for downstream coordinate transformation.
        # Text processor runs AFTER vision processor but may re-build text,
        # so we store the ratio and let text processor or a later step apply it.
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

    # ------------------------------------------------------------------
    # Abstract method implementation (required by BaseVisionProcessor)
    # ------------------------------------------------------------------

    def process_auto(
        self,
        decoded_images: Dict[str, list],
        cam_mapping: Dict[str, Any],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Not used by MultimodalVisionProcessor; raises NotImplementedError."""
        raise NotImplementedError(
            "MultimodalVisionProcessor does not support decoded_images. "
            "Use process_multimodal() or pass 'images' via __call__."
        )

    # ------------------------------------------------------------------
    # Multimodal interface
    # ------------------------------------------------------------------

    def process_multimodal(
        self,
        images: List[Image.Image],
        episode_type: str = "x2_multimodal",
        is_train: bool = True,
    ) -> Dict[str, Any]:
        """Resize/augment a flat list of PIL images for multimodal data.

        Returns
        -------
        dict
            ``image_observations``, ``orig_height``, ``orig_width``,
            ``resized_height``, ``resized_width``.
        """
        result_images: List[Image.Image] = []
        orig_height = orig_width = 0
        resized_height = resized_width = 0

        for i, img in enumerate(images):
            cam_type = self._multimodal_cam_type(episode_type, len(images), i)
            rh, rw = self._compute_resize_dims(img.height, img.width, cam_type)

            if i == 0:
                orig_height, orig_width = img.height, img.width
                resized_height, resized_width = rh, rw

            transform = self._build_transform(rh, rw, is_train)
            if hasattr(transform, 'set_seed') and hasattr(self, '_aug_seed') and self._aug_seed is not None:
                transform.set_seed(self._aug_seed)
            result_images.append(transform(img))

        return {
            # Each image as its own single-frame "camera" so that
            # _process_vision's cam_frames[-1] extracts every image,
            # matching the action data format [[cam1_frames], [cam2_frames], ...].
            "image_observations": [[img] for img in result_images],
            "orig_height": orig_height,
            "orig_width": orig_width,
            "resized_height": resized_height,
            "resized_width": resized_width,
        }

    def _multimodal_cam_type(
        self, episode_type: str, total_images: int, image_index: int
    ) -> str:
        """Determine the resolution cam_type key for a multimodal image."""
        if episode_type in self._ACTION_DERIVED_MM_TYPES:
            if total_images == 1:
                return "multi_modal"
            return "face_view" if image_index == 0 else "left_wrist_view"
        return "multi_modal"


def _transform_grounding_coords(
    text: str,
    orig_height: int,
    orig_width: int,
    resized_height: int,
    resized_width: int,
    model_type: str = "qwen2_5",
) -> str:
    """Transform ``<point>`` and ``<bbox>`` coordinates based on resize ratio.

    Replicates V1's ``process_grounding_points`` from grounding_utils.py.
    """
    _COORD_RE = re.compile(r"<(point|box|bbox)>(.*?)</\1>")

    scale_w = resized_width / orig_width
    scale_h = resized_height / orig_height

    def _replace(match):
        tag = match.group(1)
        coords_str = match.group(2)
        try:
            coords = list(map(int, re.findall(r"\d+", coords_str)))
            if len(coords) == 2:
                x, y = coords
                if model_type == "qwen2_5":
                    x = max(0, min(round(x * scale_w), resized_width - 1))
                    y = max(0, min(round(y * scale_h), resized_height - 1))
                else:
                    x = max(0, min(999.999, (x / orig_width) * 1000))
                    y = max(0, min(999.999, (y / orig_height) * 1000))
                coords = [x, y]
            elif len(coords) == 4:
                x1, y1, x2, y2 = coords
                if model_type == "qwen2_5":
                    x1 = max(0, min(round(x1 * scale_w), resized_width - 1))
                    y1 = max(0, min(round(y1 * scale_h), resized_height - 1))
                    x2 = max(0, min(round(x2 * scale_w), resized_width - 1))
                    y2 = max(0, min(round(y2 * scale_h), resized_height - 1))
                else:
                    x1 = max(0, min(999.999, (x1 / orig_width) * 1000))
                    y1 = max(0, min(999.999, (y1 / orig_height) * 1000))
                    x2 = max(0, min(999.999, (x2 / orig_width) * 1000))
                    y2 = max(0, min(999.999, (y2 / orig_height) * 1000))
                coords = [x1, y1, x2, y2]
            return f"<{tag}>[{', '.join(map(str, coords))}]</{tag}>"
        except (ValueError, TypeError):
            return match.group(0)

    return _COORD_RE.sub(_replace, text)


__all__ = [
    "MultimodalVisionProcessor",
]
