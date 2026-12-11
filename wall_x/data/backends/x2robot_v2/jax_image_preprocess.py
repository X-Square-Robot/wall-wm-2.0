"""Canonical deterministic image preprocessing for x2robot-v2 JAX PI0/PI0.5.

The supervised-training path has two stages:

1. ``VideoVisionProcessor`` applies the dataset YAML's aspect-preserving
   ``smart_resize`` with bicubic interpolation.
2. ``Pi0V2JaxPostprocessor`` resizes that intermediate image to the JAX
   model's square input with bilinear interpolation.

RLT ingest and JAX serving must call the same implementations in the same
order. Keeping this contract here prevents OpenPI's automatic letterbox
fallback, or a serving-only direct square resize, from silently changing the
vision latent distribution.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
import yaml

from x2robot_dataset_v2.common.globals_config import extract_globals
from x2robot_dataset_v2.processors.vision.base import BaseVisionProcessor

JAX_V2_IMAGE_PREPROCESS_ABI = "v2_sft_eval_smartresize_bicubic_square224_bilinear_v1"
JAX_V2_IMAGE_TARGET_SIZE = 224

_InputRange = Literal["uint8", "minus_one_one"]


def _as_rgb_uint8(image: Any, *, input_range: _InputRange) -> np.ndarray:
    """Return a contiguous HWC RGB uint8 image without guessing float semantics."""

    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    else:
        array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB image, got shape={array.shape}")

    if input_range == "uint8":
        if array.dtype != np.uint8:
            raise TypeError(
                "uint8 image preprocessing requires np.uint8/PIL input, "
                f"got dtype={array.dtype}"
            )
        return np.ascontiguousarray(array)

    if input_range == "minus_one_one":
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(
                "minus_one_one preprocessing requires floating input, "
                f"got dtype={array.dtype}"
            )
        if not np.isfinite(array).all():
            raise ValueError("image contains non-finite values")
        tolerance = 1e-5
        if (
            float(array.min()) < -1.0 - tolerance
            or float(array.max()) > 1.0 + tolerance
        ):
            raise ValueError(
                "minus_one_one image is outside [-1, 1]: "
                f"min={float(array.min()):.6g}, max={float(array.max()):.6g}"
            )
        restored = np.rint((np.clip(array, -1.0, 1.0) + 1.0) * 127.5)
        return np.ascontiguousarray(restored.astype(np.uint8))

    raise ValueError(f"unsupported input_range={input_range!r}")


def resize_raw_frame_like_sft(
    vision_processor: Any,
    cam_type: str,
    frame_hwc_uint8: np.ndarray,
) -> np.ndarray:
    """Apply the exact deterministic first-stage SFT vision processor."""

    frame = _as_rgb_uint8(frame_hwc_uint8, input_range="uint8")
    processed = vision_processor.process(
        {cam_type: [frame]},
        cam_mapping={cam_type: cam_type},
        num_history=0,
        num_future=0,
        is_train=False,
    )
    return np.ascontiguousarray(
        np.asarray(processed["image_observations"][0][0], dtype=np.uint8)
    )


def resize_sft_frame_to_jax_square(
    image: Any,
    *,
    target_size: int = JAX_V2_IMAGE_TARGET_SIZE,
) -> np.ndarray:
    """Apply the exact second-stage SFT JAX bridge resize."""

    frame = _as_rgb_uint8(image, input_range="uint8")
    pil = Image.fromarray(frame)
    if pil.size != (target_size, target_size):
        resampling = getattr(Image, "Resampling", Image)
        pil = pil.resize((target_size, target_size), resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))


def resolve_v2_dataset_config_path(
    training_config_path: str | os.PathLike[str],
    dataset_config_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the v2 dataset YAML used by a JAX training config."""

    train_path = Path(training_config_path).expanduser().resolve()
    with train_path.open() as file:
        train_config = yaml.safe_load(file) or {}

    configured = dataset_config_path or train_config.get("v2_dataset_config_path")
    if not configured:
        raise ValueError(
            f"JAX training config {train_path} has no v2_dataset_config_path; "
            "pass an explicit dataset_config_path"
        )

    configured_path = Path(os.path.expandvars(str(configured))).expanduser()
    repo_root = Path(__file__).resolve().parents[4]
    candidates = [
        configured_path,
        train_path.parent / configured_path,
        Path.cwd() / configured_path,
        repo_root / configured_path,
        train_path.parent / configured_path.name,
    ]
    tried: list[Path] = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in tried:
            continue
        tried.append(candidate)
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "could not resolve JAX v2 dataset config; tried: "
        + ", ".join(str(path) for path in tried)
    )


@dataclass
class JaxV2SftImagePreprocessor:
    """The deterministic SFT-eval image pipeline shared by ingest and serving."""

    vision_processor: Any
    target_size: int = JAX_V2_IMAGE_TARGET_SIZE
    dataset_config_path: Path | None = None

    @classmethod
    def from_training_config(
        cls,
        training_config_path: str | os.PathLike[str],
        *,
        dataset_config_path: str | os.PathLike[str] | None = None,
        target_size: int = JAX_V2_IMAGE_TARGET_SIZE,
    ) -> "JaxV2SftImagePreprocessor":
        resolved = resolve_v2_dataset_config_path(
            training_config_path, dataset_config_path
        )
        with resolved.open() as file:
            config = yaml.safe_load(file) or {}
        dataset = config.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError(f"{resolved} has no mapping at top-level 'dataset'")
        vision_config = (
            dataset.get("processors", {}).get("vision")
            if isinstance(dataset.get("processors"), dict)
            else None
        )
        if not isinstance(vision_config, dict):
            raise ValueError(f"{resolved} has no dataset.processors.vision config")

        vision_config = dict(vision_config)
        vision_config["_globals"] = extract_globals(dataset)
        processor = BaseVisionProcessor.from_config(vision_config)
        if not hasattr(processor, "process"):
            raise TypeError(
                f"vision processor {type(processor).__name__} does not support "
                "the video SFT process contract"
            )
        return cls(
            vision_processor=processor,
            target_size=target_size,
            dataset_config_path=resolved,
        )

    def preprocess_raw(
        self,
        image: Any,
        *,
        cam_type: str,
        input_range: _InputRange = "uint8",
    ) -> np.ndarray:
        """Run both deterministic SFT stages and return square RGB uint8."""

        raw = _as_rgb_uint8(image, input_range=input_range)
        sft_frame = resize_raw_frame_like_sft(self.vision_processor, cam_type, raw)
        return resize_sft_frame_to_jax_square(sft_frame, target_size=self.target_size)

    def prepare_model_input(
        self,
        image: Any,
        *,
        cam_type: str,
        input_range: _InputRange = "uint8",
    ) -> np.ndarray:
        """Return canonical square uint8, accepting an already-canonical input."""

        frame = _as_rgb_uint8(image, input_range=input_range)
        if frame.shape[:2] == (self.target_size, self.target_size):
            return frame
        return self.preprocess_raw(frame, cam_type=cam_type)


def jax_uint8_to_normalized_float(image: np.ndarray) -> np.ndarray:
    """Match OpenPI's uint8-to-[-1,1] normalization for serving-side reuse."""

    image = _as_rgb_uint8(image, input_range="uint8")
    return image.astype(np.float32) / 255.0 * 2.0 - 1.0
