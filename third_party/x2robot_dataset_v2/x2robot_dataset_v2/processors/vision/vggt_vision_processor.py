"""VGGT vision processor.

This processor prepares a separate ``vggt_images`` tensor for VGGT-Omega. It
intentionally does not touch Qwen-specific ``pixel_values`` or
``image_grid_thw`` fields.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, List

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from x2robot_dataset_v2.processors.vision.base import BaseVisionProcessor


class VGGTVisionProcessor(BaseVisionProcessor):
    """Create VGGT-ready RGB tensors from existing processed PIL images."""

    REQUIRED_INPUT_KEYS = frozenset({"image_observations"})

    def __init__(
        self,
        image_resolution: int = 512,
        mode: str = "balanced",
        patch_size: int = 16,
        source_key: str = "image_observations",
        output_key: str = "vggt_images",
        frame_selection: str = "current",
    ) -> None:
        super().__init__()
        if mode not in {"balanced", "max_size"}:
            raise ValueError("mode must be either 'balanced' or 'max_size'")
        if frame_selection not in {"current", "all"}:
            raise ValueError("frame_selection must be either 'current' or 'all'")
        if image_resolution <= 0:
            raise ValueError("image_resolution must be positive")
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if image_resolution % patch_size != 0:
            raise ValueError("image_resolution must be divisible by patch_size")

        self.image_resolution = image_resolution
        self.mode = mode
        self.patch_size = patch_size
        self.source_key = source_key
        self.output_key = output_key
        self.frame_selection = frame_selection
        self.to_tensor = T.ToTensor()

        self.REQUIRED_INPUT_KEYS = frozenset({source_key})
        self._output_keys = frozenset({output_key})

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "VGGTVisionProcessor":
        from x2robot_dataset_v2.common.globals_config import resolve_params_with_globals

        return cls(**resolve_params_with_globals(cfg, cls))

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        image_groups = data.get(self.source_key)
        if image_groups is None:
            raise ValueError(f"VGGTVisionProcessor requires {self.source_key!r}")

        images = self._select_images(image_groups)
        data[self.output_key] = self.process_images(images)
        return data

    def process_auto(
        self,
        decoded_images: Dict[str, List[np.ndarray]],
        cam_mapping: Dict[str, Any],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        images = []
        for frames in decoded_images.values():
            if not frames:
                continue
            if self.frame_selection == "current":
                images.append(frames[-1])
            else:
                images.extend(frames)
        return {self.output_key: self.process_images(images)}

    def process_images(self, images: Iterable[Any]) -> torch.Tensor:
        processed = []
        shapes = set()
        for image in images:
            image = _to_rgb_pil(image)
            image = _crop_to_supported_aspect_ratio(image)
            width, height = image.size
            aspect_ratio = height / max(width, 1)
            if self.mode == "balanced":
                target_h, target_w = _balanced_target_shape(
                    aspect_ratio, self.image_resolution, self.patch_size
                )
            else:
                target_h, target_w = _max_size_target_shape(
                    aspect_ratio, self.image_resolution, self.patch_size
                )
            image = image.resize((target_w, target_h), Image.Resampling.BICUBIC)
            tensor = self.to_tensor(image)
            processed.append(tensor)
            shapes.add((tensor.shape[1], tensor.shape[2]))

        if not processed:
            raise ValueError("VGGTVisionProcessor received no images")
        if len(shapes) > 1:
            warnings.warn(
                f"Found VGGT images with different shapes: {shapes}; "
                "padding to a common size.",
                stacklevel=2,
            )
            processed = _pad_images_to_common_size(processed, shapes)
        return torch.stack(processed)

    def _select_images(self, image_groups: Any) -> List[Any]:
        if not isinstance(image_groups, list):
            raise ValueError(f"{self.source_key!r} must be a list")
        selected = []
        for group in image_groups:
            if isinstance(group, list):
                if not group:
                    continue
                if self.frame_selection == "current":
                    selected.append(group[-1])
                else:
                    selected.extend(group)
            else:
                selected.append(group)
        return selected


def _to_rgb_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        pil = image
    elif isinstance(image, np.ndarray):
        pil = Image.fromarray(image)
    else:
        raise TypeError(f"Unsupported image type for VGGT processing: {type(image)!r}")

    if pil.mode == "RGBA":
        background = Image.new("RGBA", pil.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(background, pil)
    return pil.convert("RGB")


def _crop_to_supported_aspect_ratio(
    image: Image.Image,
    min_aspect_ratio: float = 0.5,
    max_aspect_ratio: float = 2.0,
) -> Image.Image:
    width, height = image.size
    aspect_ratio = height / max(width, 1)
    if aspect_ratio < min_aspect_ratio:
        crop_width = min(width, max(1, int(round(height / min_aspect_ratio))))
        left = max((width - crop_width) // 2, 0)
        return image.crop((left, 0, left + crop_width, height))
    if aspect_ratio > max_aspect_ratio:
        crop_height = min(height, max(1, int(round(width * max_aspect_ratio))))
        top = max((height - crop_height) // 2, 0)
        return image.crop((0, top, width, top + crop_height))
    return image


def _balanced_target_shape(
    aspect_ratio: float,
    image_resolution: int,
    patch_size: int,
) -> tuple[int, int]:
    token_number = (image_resolution // patch_size) ** 2
    w_patches = np.sqrt(token_number / aspect_ratio)
    h_patches = token_number / w_patches
    w_patches = max(1, int(np.round(w_patches)))
    h_patches = max(1, int(np.round(h_patches)))
    return h_patches * patch_size, w_patches * patch_size


def _max_size_target_shape(
    aspect_ratio: float,
    image_resolution: int,
    patch_size: int,
) -> tuple[int, int]:
    if aspect_ratio >= 1.0:
        height = image_resolution
        width = _round_to_patch_multiple(image_resolution / aspect_ratio, patch_size)
    else:
        width = image_resolution
        height = _round_to_patch_multiple(image_resolution * aspect_ratio, patch_size)
    return height, width


def _round_to_patch_multiple(value: float, patch_size: int) -> int:
    return max(patch_size, int(np.round(float(value) / patch_size)) * patch_size)


def _pad_images_to_common_size(
    images: List[torch.Tensor],
    shapes: set[tuple[int, int]],
) -> List[torch.Tensor]:
    max_height = max(shape[0] for shape in shapes)
    max_width = max(shape[1] for shape in shapes)
    padded = []
    for image in images:
        h_padding = max_height - image.shape[1]
        w_padding = max_width - image.shape[2]
        if h_padding > 0 or w_padding > 0:
            pad_top = h_padding // 2
            pad_bottom = h_padding - pad_top
            pad_left = w_padding // 2
            pad_right = w_padding - pad_left
            image = torch.nn.functional.pad(
                image,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="constant",
                value=1.0,
            )
        padded.append(image)
    return padded


__all__ = ["VGGTVisionProcessor"]
