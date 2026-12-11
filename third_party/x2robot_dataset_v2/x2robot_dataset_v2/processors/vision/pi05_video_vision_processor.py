"""PI0.5-specific video vision processor.

This processor keeps the generic video decode/window/augmentation behavior in
``VideoVisionProcessor`` and adds the PI model input contract: select the
current frame from each camera, run the configured final image backend, and
emit ``pixel_values[N, C, H, W]`` in ``[-1, 1]`` before collation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from x2robot_dataset_v2.processors.vision.base import register_vision_processor
from x2robot_dataset_v2.processors.vision.video_vision_processor import (
    VideoVisionProcessor,
)


@register_vision_processor("pi05")
class Pi05VideoVisionProcessor(VideoVisionProcessor):
    """Video processor that additionally produces PI0.5 ``pixel_values``.

    ``image_preprocess`` selects the final current-frame backend:

    - ``pil``: PIL bilinear resize followed by ``[-1, 1]`` normalization.
    - ``hf``: the checkpoint's Hugging Face image processor.
    - ``interpolate_antialias``: Torch bilinear resize with antialiasing and
      the legacy uint8 round-trip before normalization.
    """

    def __init__(
        self,
        image_factor: int = 28,
        min_pixels: int = 56 * 56,
        max_pixels: int = 1280 * 28 * 28,
        resolution: Optional[Dict[str, int]] = None,
        cam_augmentation_args: Optional[Dict[str, Any]] = None,
        cam_augmentation_list: Optional[List[str]] = None,
        resize_mode: str = "smart_resize",
        fixed_height: Optional[int] = None,
        fixed_width: Optional[int] = None,
        image_preprocess: str = "pil",
        image_resolution: int = 224,
        processor_path: Optional[str] = None,
        hf_processor_instance: Optional[Any] = None,
    ) -> None:
        super().__init__(
            image_factor=image_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            resolution=resolution,
            cam_augmentation_args=cam_augmentation_args,
            cam_augmentation_list=cam_augmentation_list,
            resize_mode=resize_mode,
            fixed_height=fixed_height,
            fixed_width=fixed_width,
        )

        self.image_preprocess = str(image_preprocess).lower()
        if self.image_preprocess not in ("pil", "hf", "interpolate_antialias"):
            raise ValueError(
                "Pi05VideoVisionProcessor: image_preprocess must be 'pil', "
                f"'hf', or 'interpolate_antialias', got {image_preprocess!r}"
            )
        if (
            isinstance(image_resolution, bool)
            or not isinstance(image_resolution, int)
            or image_resolution <= 0
        ):
            raise ValueError(
                "Pi05VideoVisionProcessor: image_resolution must be a positive int"
            )
        self.image_resolution = image_resolution
        self.hf_processor = hf_processor_instance
        if self.image_preprocess == "hf" and self.hf_processor is None:
            if not processor_path:
                raise ValueError(
                    "Pi05VideoVisionProcessor(image_preprocess='hf') requires "
                    "processor_path or hf_processor_instance"
                )
            self._load_hf_image_processor(processor_path)

        self._output_keys = self.output_keys | {"pixel_values"}

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = super().__call__(data)
        current_frames = [frames[-1] for frames in data["image_observations"]]
        pixel_values = self._transform_current_frames(current_frames)
        data["pixel_values"] = pixel_values
        data["resized_height"] = int(pixel_values.shape[-2])
        data["resized_width"] = int(pixel_values.shape[-1])
        return data

    def _transform_current_frames(self, images: List[Any]) -> torch.Tensor:
        if not images:
            raise RuntimeError("Pi05VideoVisionProcessor: no camera observations")
        pixel_values = self._resize_to_unit_float(images)
        return pixel_values.clamp(0.0, 1.0) * 2.0 - 1.0

    def _resize_to_unit_float(self, images: List[Any]) -> torch.Tensor:
        """Apply the configured final resize backend and return ``[0, 1]`` pixels."""
        if self.image_preprocess == "hf":
            outputs = self.hf_processor.image_processor(
                images=images, return_tensors="pt"
            )
            pixel_values = (outputs["pixel_values"] + 1.0) / 2.0
        elif self.image_preprocess == "interpolate_antialias":
            arrays = [np.asarray(image) for image in images]
            groups: Dict[Tuple[int, int], List[int]] = {}
            for index, array in enumerate(arrays):
                groups.setdefault((array.shape[0], array.shape[1]), []).append(index)

            output: List[Optional[torch.Tensor]] = [None] * len(arrays)
            size = self.image_resolution
            for (height, width), indices in groups.items():
                stacked = np.stack([arrays[index] for index in indices], axis=0)
                tensor = (
                    torch.from_numpy(stacked.copy())
                    .to(torch.float32)
                    .permute(0, 3, 1, 2)
                )
                if (height, width) != (size, size):
                    tensor = torch.nn.functional.interpolate(
                        tensor,
                        size=(size, size),
                        mode="bilinear",
                        antialias=True,
                    )
                tensor = tensor.to(torch.uint8).to(torch.float32) / 255.0
                for row, original_index in enumerate(indices):
                    output[original_index] = tensor[row]
            pixel_values = torch.stack(output, dim=0)  # type: ignore[arg-type]
        else:
            size = self.image_resolution
            output = []
            for image in images:
                if isinstance(image, Image.Image):
                    if image.size != (size, size):
                        image = image.resize((size, size), Image.BILINEAR)
                    array = np.asarray(image)
                else:
                    array = np.asarray(image)
                    if array.shape[:2] != (size, size):
                        array = np.asarray(
                            Image.fromarray(array).resize((size, size), Image.BILINEAR)
                        )
                tensor = (
                    torch.from_numpy(array.copy()).to(torch.float32).permute(2, 0, 1)
                )
                output.append(tensor / 255.0)
            pixel_values = torch.stack(output, dim=0)

        if pixel_values.ndim != 4 or pixel_values.shape[0] != len(images):
            raise RuntimeError(
                "Pi05VideoVisionProcessor: image backend returned invalid shape "
                f"{tuple(pixel_values.shape)} for {len(images)} cameras"
            )
        return pixel_values

    def _load_hf_image_processor(self, processor_path: str) -> None:
        from transformers import AutoProcessor

        hf = AutoProcessor.from_pretrained(processor_path, use_fast=True)
        if not hasattr(hf, "image_processor"):
            raise RuntimeError(
                "Pi05VideoVisionProcessor: AutoProcessor returned "
                f"{type(hf).__name__} without image_processor for "
                f"{processor_path!r}"
            )
        self.hf_processor = hf


__all__ = ["Pi05VideoVisionProcessor"]
