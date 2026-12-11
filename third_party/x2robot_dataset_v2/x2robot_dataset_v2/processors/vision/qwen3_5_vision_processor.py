"""Qwen3.5-specific vision processor.

Thin subclass of :class:`VideoVisionProcessor` that swaps the default
``image_factor / min_pixels / max_pixels`` to the Qwen3.5 presets so that
post-``smart_resize`` H/W always lands on multiples of
``patch_size × spatial_merge_size = 16 × 2 = 32``.

All behavior (per-frame resize, augmentation, output keys) is inherited
unchanged. Registered under ``type: qwen3_5`` in the yaml:

.. code-block:: yaml

    processors:
      vision:
        type: qwen3_5
        params:
          resolution:
            face_view: 256
            right_wrist_view: 256

For Qwen2.5 use ``type: video`` (alias ``default``) which uses factor=28.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from x2robot_dataset_v2.processors.vision.base import register_vision_processor
from x2robot_dataset_v2.processors.vision.video_vision_processor import (
    VideoVisionProcessor,
)


# Qwen3.5 ViT: patch_size=16, spatial_merge_size=2 → factor = 32.
_QWEN35_IMAGE_FACTOR = 32
_QWEN35_MIN_PIXELS = 4 * _QWEN35_IMAGE_FACTOR * _QWEN35_IMAGE_FACTOR          # 4096
_QWEN35_MAX_PIXELS = 16384 * _QWEN35_IMAGE_FACTOR * _QWEN35_IMAGE_FACTOR      # ~16.8M


@register_vision_processor("qwen3_5")
@register_vision_processor("qwen3")
class Qwen3_5VideoVisionProcessor(VideoVisionProcessor):
    """VideoVisionProcessor with Qwen3 / Qwen3.5-compatible smart_resize defaults."""

    def __init__(
        self,
        image_factor: int = _QWEN35_IMAGE_FACTOR,
        min_pixels: int = _QWEN35_MIN_PIXELS,
        max_pixels: int = _QWEN35_MAX_PIXELS,
        resolution: Optional[Dict[str, int]] = None,
        cam_augmentation_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            image_factor=image_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            resolution=resolution,
            cam_augmentation_args=cam_augmentation_args,
        )
