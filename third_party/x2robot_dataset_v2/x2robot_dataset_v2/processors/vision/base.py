"""Base classes, registry, and utilities for vision processors."""

from __future__ import annotations

import hashlib
import importlib
import math
from abc import abstractmethod
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

from x2robot_dataset_v2.processors.base import Processor
from x2robot_dataset_v2.processors.vision.transforms import (
    GaussianNoisePIL,
    RandomDirectionalMotionBlurPIL,
    RandomEdgeTranslatePIL,
)


# ======================================================================
# Registry
# ======================================================================

VISION_PROCESSOR_REGISTRY: Dict[str, type] = {}

_LAZY_VISION_PROCESSOR_MODULES = {
    "motion_required_views": "x2robot_dataset_v2.processors.vision.motion_required_views",
    "pi05": "x2robot_dataset_v2.processors.vision.pi05_video_vision_processor",
    "qwen3": "x2robot_dataset_v2.processors.vision.qwen3_5_vision_processor",
    "qwen3_5": "x2robot_dataset_v2.processors.vision.qwen3_5_vision_processor",
    "fastwam_video": "x2robot_dataset_v2.processors.vision.fastwam_video_processor",
    "video_required_views": "x2robot_dataset_v2.processors.vision.video_vision_required_views",
}


def register_vision_processor(name: str) -> Callable:
    """Decorator to register a VisionProcessor implementation."""
    def decorator(cls: type) -> type:
        VISION_PROCESSOR_REGISTRY[name] = cls
        return cls
    return decorator


def _available_processor_types() -> List[str]:
    return sorted(set(VISION_PROCESSOR_REGISTRY) | set(_LAZY_VISION_PROCESSOR_MODULES))


def _ensure_lazy_processor_registered(proc_type: str) -> None:
    module_name = _LAZY_VISION_PROCESSOR_MODULES.get(proc_type)
    if module_name is None or proc_type in VISION_PROCESSOR_REGISTRY:
        return
    try:
        importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Failed to import vision processor type {proc_type!r} from "
            f"{module_name!r}. This processor may require optional dependencies "
            "that are not installed in the current environment."
        ) from exc


# ======================================================================
# Abstract base
# ======================================================================

class BaseVisionProcessor(Processor):
    """Abstract base for vision processing strategies."""

    @abstractmethod
    def process_auto(
        self,
        decoded_images: Dict[str, List[np.ndarray]],
        cam_mapping: Dict[str, Any],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Unified entry point for image processing."""
        ...

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "BaseVisionProcessor":
        """Build a VisionProcessor from a config dict.

        Supports both ``{"type": "default", "params": {...}}`` and
        flat format ``{"image_factor": 28, ...}`` (treated as default
        type with the entire dict as params).

        Globals: if ``cfg`` contains ``"_globals"`` (injected by
        ``X2RobotDataset.from_config``), ``params.use_globals`` references are
        resolved into constructor params via ``resolve_params_with_globals``.
        Only keys accepted by the concrete processor class are allowed.
        """
        proc_type = cfg.get("type", "default")
        proc_cls = VISION_PROCESSOR_REGISTRY.get(proc_type)
        if proc_cls is None:
            _ensure_lazy_processor_registered(proc_type)
            proc_cls = VISION_PROCESSOR_REGISTRY.get(proc_type)
        if proc_cls is None:
            raise ValueError(
                f"Unknown vision processor type {proc_type!r}. "
                f"Available: {_available_processor_types()}"
            )
        from x2robot_dataset_v2.common.globals_config import resolve_params_with_globals
        params = resolve_params_with_globals(cfg, proc_cls)
        return proc_cls(**params)


# ======================================================================
# Shared helpers
# ======================================================================

class _SeededCompose:
    """Compose that seeds torch RNG before applying transforms for reproducibility."""

    def __init__(self, transforms):
        self._transforms = T.Compose(transforms)
        self._seed = None

    def set_seed(self, seed: int):
        self._seed = seed

    def __call__(self, img):
        if self._seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self._seed)
                return self._transforms(img)
        return self._transforms(img)


class VisionProcessorMixin:
    """Mixin providing shared resize/transform helpers for vision processors.

    Expects the using class to define ``image_factor``, ``min_pixels``,
    ``max_pixels``, ``resolution``, and ``cam_augmentation_args`` attributes.
    """

    image_factor: int
    min_pixels: int
    max_pixels: int
    resolution: Dict[str, int]
    cam_augmentation_args: Dict[str, Any]

    _CAMERA_GATE_OPERATIONS = frozenset({
        "random_rotation",
        "random_crop_resize",
        "random_translate",
        "random_directional_motion_blur",
        "color_jitter",
        "gaussian_blur",
        "gaussian_noise",
    })

    @staticmethod
    def _cam_seed_offset(cam_type: Any) -> int:
        """Stable per-camera seed offset (used when views must be independent).

        Must not depend on dict ordering or process-level hash randomisation, so
        this is a plain deterministic digest of the view name rather than
        ``hash()``.
        """
        digest = hashlib.md5(str(cam_type).encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "little")

    def _compute_resize_dims(
        self, orig_height: int, orig_width: int, cam_type: Any
    ) -> Tuple[int, int]:
        """Compute target (resized_height, resized_width) for a camera."""
        target_size = self.resolution.get(str(cam_type), -1)
        if target_size != -1:
            if orig_width > orig_height:
                new_width = target_size
                new_height = int(target_size * orig_height / orig_width)
            else:
                new_height = target_size
                new_width = int(target_size * orig_width / orig_height)
        else:
            new_width, new_height = orig_width, orig_height

        return smart_resize(
            new_height,
            new_width,
            factor=self.image_factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

    def _camera_gate_allows(self, operation: str, cam_type: Any) -> bool:
        """Return whether one operation is enabled for ``cam_type``.

        Missing ``camera_gate`` entries mean all cameras. An explicit list
        restricts only that operation; transform ordering remains fixed in code.
        """
        aug = self.cam_augmentation_args or {}
        if "transform_order" in aug:
            raise ValueError(
                "cam_augmentation_args.transform_order is not supported; "
                "use camera_gate to select cameras while keeping the fixed "
                "augmentation order"
            )
        camera_gate = aug.get("camera_gate")
        if camera_gate is None:
            return True
        if not isinstance(camera_gate, dict):
            raise ValueError("cam_augmentation_args.camera_gate must be a mapping")

        unknown = set(camera_gate) - self._CAMERA_GATE_OPERATIONS
        if unknown:
            raise ValueError(
                "cam_augmentation_args.camera_gate contains unknown operations: "
                f"{sorted(unknown)}; available={sorted(self._CAMERA_GATE_OPERATIONS)}"
            )
        if operation not in camera_gate:
            return True
        cameras = camera_gate[operation]
        if not isinstance(cameras, (list, tuple)) or not all(
            isinstance(camera, str) for camera in cameras
        ):
            raise ValueError(
                f"cam_augmentation_args.camera_gate.{operation} must be a list "
                "of camera names"
            )
        return str(cam_type) in cameras

    def _build_transform(
        self,
        resized_height: int,
        resized_width: int,
        is_train: bool,
        cam_type: Any = None,
    ) -> Callable:
        """Build a torchvision transform pipeline.

        ``cam_type`` is the *standard view name* (e.g. ``face_view`` /
        ``left_wrist_view``). It is optional so existing callers keep working; it
        is only needed by the camera-scoped options (``cam_augmentation_list``,
        ``rotate_wrist_exempt``).

        Augmentation chain (imaging order — photometric -> blur -> noise):

            rotation (wrist-exempt) -> random resized crop -> edge translation
            -> directional motion blur -> photometric jitter -> gaussian blur
            -> gaussian noise

        ``camera_gate`` may restrict individual operations to named cameras.
        Missing gate entries apply to every camera. Operation order is fixed.

        ⚠️ **Defaults are chosen so that behaviour is unchanged for every existing
        caller.** The keys below did not exist in this repo before; anyone whose
        yaml omits them gets exactly the previous pipeline. Note this means two
        defaults intentionally differ from the reference line's defaults —
        ``rotate_wrist_exempt`` (ref: True) and ``cross_camera_consistent_aug``
        (ref: False) — because matching the reference there would silently change
        results for existing users of this shared library. Configs that want the
        reference recipe must set them explicitly.

        Final pixel preprocessing is separate from this shared augmentation
        path and therefore does not change ``cam_augmentation_args`` semantics.
        """
        aug = self.cam_augmentation_args or {}

        # Camera-level gate: empty/absent list -> augment all cameras (backward
        # compatible); non-empty -> only cameras in the list, others get a
        # deterministic resize.
        cam_aug_list = getattr(self, "cam_augmentation_list", None) or []
        cam_in_aug_list = not cam_aug_list or str(cam_type) in cam_aug_list
        do_augment = bool(is_train and aug and cam_in_aug_list)

        if do_augment:
            resized_ratio = resized_width / max(resized_height, 1)
            rel_ratio = aug.get("random_resized_crop_relative_ratio", (0.9, 1.1))
            crop_ratio = [resized_ratio * rel_ratio[0], resized_ratio * rel_ratio[1]]
            rotation_deg = aug.get("rotation_degrees", 5)
            crop_scale = aug.get("random_resized_crop_scale", (0.9, 1.0))

            transforms_list = []

            # 1. Rotation. Wrist cameras are rigidly attached to the end-effector,
            #    so rotating them breaks the image<->EE-pose correspondence.
            #    Default False = previous behaviour (rotate everything).
            skip_rotation = aug.get("rotate_wrist_exempt", False) and "wrist" in str(
                cam_type
            )
            if not skip_rotation and self._camera_gate_allows(
                "random_rotation", cam_type
            ):
                transforms_list.append(
                    T.RandomRotation(degrees=(-rotation_deg, rotation_deg))
                )

            # 2. Random resized crop (the only resize on the augmented path).
            if self._camera_gate_allows("random_crop_resize", cam_type):
                transforms_list.append(
                    T.RandomResizedCrop(
                        (resized_height, resized_width),
                        scale=crop_scale,
                        ratio=crop_ratio,
                        interpolation=InterpolationMode.BICUBIC,
                    )
                )
            else:
                transforms_list.append(
                    T.Resize(
                        (resized_height, resized_width),
                        interpolation=InterpolationMode.BICUBIC,
                    )
                )

            # 3. Edge-replicated translation. Default off.
            translate = aug.get("random_translate")
            if translate and self._camera_gate_allows("random_translate", cam_type):
                max_dx = int(translate.get("max_dx", 0))
                max_dy = int(translate.get("max_dy", 0))
                if max_dx > 0 or max_dy > 0:
                    transforms_list.append(RandomEdgeTranslatePIL(max_dx, max_dy))

            # 4. Directional motion blur. Default off.
            motion_blur = aug.get("directional_motion_blur")
            if motion_blur and self._camera_gate_allows(
                "random_directional_motion_blur", cam_type
            ):
                probability = float(motion_blur.get("probability", 1.0))
                if probability > 0:
                    transforms_list.append(
                        RandomDirectionalMotionBlurPIL(
                            probability=probability,
                            angle_radians=motion_blur.get(
                                "angle_radians", [0.0, math.pi]
                            ),
                            length=motion_blur.get("length", [1.0, 1.0]),
                            kernel_size=int(motion_blur.get("kernel_size", 11)),
                        )
                    )

            # 5. Photometric jitter.
            #
            #    Legacy shape (no probability key present): ONE ColorJitter carrying
            #    all four strengths. torchvision applies its four ops in a random
            #    order *within a single call*, so splitting it into two changes both
            #    the semantics and the RNG consumption -- i.e. it is NOT a no-op.
            #    Therefore the split only happens when the caller opts in by setting
            #    at least one of the probability keys.
            #
            #    Opted-in shape (reference semantics):
            #    two independent groups -- luminance = brightness + contrast,
            #    chroma = saturation + hue -- each gated by its own probability, and
            #    an outer probability deciding whether the frame gets any photometric
            #    perturbation at all (this is what produces the clean-image fraction).
            brightness = aug.get("color_jitter_brightness", 0.1)
            contrast = aug.get("color_jitter_contrast", 0.1)
            saturation = aug.get("color_jitter_saturation", 0.1)
            hue = aug.get("color_jitter_hue", 0.05)

            uses_photometric_groups = any(
                k in aug
                for k in (
                    "photometric_jitter_prob",
                    "luminance_jitter_prob",
                    "chroma_jitter_prob",
                )
            )

            if not self._camera_gate_allows("color_jitter", cam_type):
                pass
            elif not uses_photometric_groups:
                transforms_list.append(
                    T.ColorJitter(
                        brightness=brightness,
                        contrast=contrast,
                        saturation=saturation,
                        hue=hue,
                    )
                )
            else:
                photometric_prob = aug.get("photometric_jitter_prob", 1.0)
                luminance_prob = aug.get("luminance_jitter_prob", 1.0)
                chroma_prob = aug.get("chroma_jitter_prob", 1.0)

                photometric_inner: List[Any] = []
                if luminance_prob > 0 and (brightness > 0 or contrast > 0):
                    jitter = T.ColorJitter(brightness=brightness, contrast=contrast)
                    photometric_inner.append(
                        jitter if luminance_prob >= 1.0
                        else T.RandomApply([jitter], p=luminance_prob)
                    )
                if chroma_prob > 0 and (saturation > 0 or hue > 0):
                    jitter = T.ColorJitter(saturation=saturation, hue=hue)
                    photometric_inner.append(
                        jitter if chroma_prob >= 1.0
                        else T.RandomApply([jitter], p=chroma_prob)
                    )
                if photometric_inner and photometric_prob > 0:
                    if photometric_prob >= 1.0:
                        transforms_list.extend(photometric_inner)
                    else:
                        transforms_list.append(
                            T.RandomApply(
                                [T.Compose(photometric_inner)], p=photometric_prob
                            )
                        )

            # 6. Lens blur (defocus / slight motion blur). Default off.
            blur_prob = aug.get("gaussian_blur_prob", 0.0)
            if blur_prob > 0 and self._camera_gate_allows("gaussian_blur", cam_type):
                transforms_list.append(
                    T.RandomApply(
                        [
                            T.GaussianBlur(
                                kernel_size=aug.get("gaussian_blur_kernel_size", 5),
                                sigma=tuple(aug.get("gaussian_blur_sigma", [0.1, 1.5])),
                            )
                        ],
                        p=blur_prob,
                    )
                )

            # 7. Sensor noise (last step of the imaging chain). Default off.
            noise_prob = aug.get("gaussian_noise_prob", 0.0)
            if noise_prob > 0 and self._camera_gate_allows("gaussian_noise", cam_type):
                transforms_list.append(
                    T.RandomApply(
                        [GaussianNoisePIL(aug.get("gaussian_noise_sigma", [0.0, 0.05]))],
                        p=noise_prob,
                    )
                )
        else:
            transforms_list = [
                T.Resize(
                    (resized_height, resized_width),
                    interpolation=InterpolationMode.BICUBIC,
                ),
            ]

        if do_augment:
            return _SeededCompose(transforms_list)
        return T.Compose(transforms_list)


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 56 * 56,
    max_pixels: int = 1280 * 28 * 28,
) -> Tuple[int, int]:
    """Qwen-style smart resize: find the closest ``(h, w)`` that are multiples
    of *factor* while keeping pixel count within ``[min_pixels, max_pixels]``.

    Standalone re-implementation so we do not depend on ``qwen_vl_utils``.
    """
    if height < 1 or width < 1:
        return factor, factor

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        scale = math.sqrt(max_pixels / (height * width))
        h_bar = max(factor, round(height * scale / factor) * factor)
        w_bar = max(factor, round(width * scale / factor) * factor)

    if h_bar * w_bar < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, round(height * scale / factor) * factor)
        w_bar = max(factor, round(width * scale / factor) * factor)

    return h_bar, w_bar


__all__ = [
    "VISION_PROCESSOR_REGISTRY",
    "register_vision_processor",
    "BaseVisionProcessor",
    "VisionProcessorMixin",
    "smart_resize",
]
