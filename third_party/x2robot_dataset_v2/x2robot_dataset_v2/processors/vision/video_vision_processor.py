"""VideoVisionProcessor -- resize, augmentation, and format conversion for video frames.

Supports both single-frame (legacy) and multi-frame (history + current + future)
modes.  When a ``WindowStrategy`` is used, the caller supplies frame indices
split into history / current / future groups, and this processor returns the
corresponding processed image lists.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from x2robot_dataset_v2.common.cam_video import resolve_cam_mp4
from x2robot_dataset_v2.processors.vision.base import (
    BaseVisionProcessor,
    VisionProcessorMixin,
    register_vision_processor,
)


@register_vision_processor("default")
@register_vision_processor("video")
class VideoVisionProcessor(VisionProcessorMixin, BaseVisionProcessor):
    """Handles raw decoded video frames: resize, augmentation, format conversion.

    This is the **default** vision processor (registered as both ``"default"``
    and ``"video"``).  Use ``type: video`` in YAML for clarity, or
    ``type: default`` for backward compatibility.

    Decoupled from video decoding (which lives in ``X2RobotFrameDecoder``).
    Takes ``np.ndarray`` frames in HWC/RGB uint8 layout and produces
    PIL Images ready for the model's vision encoder.

    The processor works in two modes:

    1. **Legacy mode** (``process``): raw_frames is ``{cam: [current, future...]}``.
       Returns ``image_observations`` (current per camera as last element) and ``image_future``.
    2. **Strategy mode** (``process_multi``): raw_frames is ``{cam: [frame0, frame1, ...]}``
       and the caller provides ``num_history`` / ``num_future`` counts derived
       from :class:`~x2robot_dataset_v2.strategies.WindowStrategy`.
       Returns ``image_observations`` and ``image_future`` lists.

    In both modes, ``smart_resize`` is computed once from the first frame's
    dimensions, ensuring spatial consistency across the entire sequence.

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
        Dict with augmentation hyper-parameters -- see
        :meth:`VisionProcessorMixin._build_transform` for the full key list and
        defaults (rotation_degrees, random_resized_crop_scale,
        random_resized_crop_relative_ratio, color_jitter_*, photometric/blur/
        noise probabilities, rotate_wrist_exempt, cross_camera_consistent_aug).
        If empty, no training augmentation is applied.

        ⚠️ Unknown keys in this dict are **silently ignored** (it is read with
        ``.get(key, default)``), so a typo quietly disables an augmentation.
    fixed_interpolation:
        Kernel for deterministic fixed resize: bilinear (legacy) or bicubic.
    fixed_size_by_camera:
        Optional ``{logical_camera: [height, width]}`` override for
        ``resize_mode="fixed"`` (keys are ``cam_mapping`` values such as
        ``face_view``); unlisted cameras use ``fixed_height``/``fixed_width``.
    cam_augmentation_list:
        Camera-level gate, using standard view names (same namespace as
        ``resolution``).  Empty/None = augment every camera (backward
        compatible); non-empty = only augment the listed cameras, others get a
        deterministic resize.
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
        fixed_size_by_camera: Optional[Dict[str, Any]] = None,
        fixed_letterbox: bool = False,
        fixed_interpolation: str = "bilinear",
    ) -> None:
        super().__init__()
        self.image_factor = image_factor
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.resolution = resolution or {}
        self.cam_augmentation_args = cam_augmentation_args or {}
        self.cam_augmentation_list = cam_augmentation_list or []
        # resize_mode:
        #   "smart_resize" (default): T.Resize(InterpolationMode.BICUBIC) +
        #       qwen-style smart_resize sizing. Existing behavior.
        #   "none": skip resize entirely; raw PIL frames flow downstream.
        #       Use when the consumer (e.g. Pi0EpilogueProcessor with
        #       image_preprocess="interpolate_antialias") wants raw input so it
        #       can run a single F.interpolate(bilinear, antialias=True) to the
        #       target resolution and stay bit-exact with the JAX baseline.
        #   "fixed": resize every frame to exactly (fixed_height, fixed_width)
        #       with bilinear interpolation, ignoring aspect ratio -- the v1
        #       VG/VGA ``fixed_resolution`` behavior (vg_processor F.resize).
        if resize_mode not in ("smart_resize", "none", "fixed"):
            raise ValueError(
                f"VideoVisionProcessor: resize_mode must be 'smart_resize', "
                f"'none', or 'fixed', got {resize_mode!r}."
            )
        if resize_mode == "fixed" and (not fixed_height or not fixed_width):
            raise ValueError(
                "VideoVisionProcessor: resize_mode='fixed' requires "
                "fixed_height and fixed_width."
            )
        self.resize_mode = resize_mode
        if fixed_interpolation not in ("bilinear", "bicubic"):
            raise ValueError("fixed_interpolation must be bilinear or bicubic")
        self.fixed_interpolation = fixed_interpolation
        self.fixed_letterbox = bool(fixed_letterbox)
        if self.fixed_letterbox and resize_mode != "fixed":
            raise ValueError("fixed_letterbox requires fixed resize")
        self.fixed_height = fixed_height
        self.fixed_width = fixed_width
        # Optional per-LOGICAL-camera (cam_mapping value, e.g. "face_view")
        # target size for resize_mode="fixed": {cam_type: [height, width]}.
        # Cameras not listed fall back to (fixed_height, fixed_width). Lets a
        # recipe decode each camera straight to the tile size its model
        # composes instead of one shared size plus a second resample.
        if fixed_size_by_camera and resize_mode != "fixed":
            raise ValueError(
                "VideoVisionProcessor: fixed_size_by_camera only applies to "
                f"resize_mode='fixed', got resize_mode={resize_mode!r}."
            )
        self.fixed_size_by_camera: Dict[str, Tuple[int, int]] = {}
        for cam_type, size in (fixed_size_by_camera or {}).items():
            if (
                isinstance(size, str)
                or not isinstance(size, (list, tuple))
                or len(size) != 2
                or not all(isinstance(v, int) and v > 0 for v in size)
            ):
                raise ValueError(
                    "VideoVisionProcessor: fixed_size_by_camera entries must "
                    f"be [height, width] positive ints, got {cam_type!r}: {size!r}."
                )
            self.fixed_size_by_camera[str(cam_type)] = (int(size[0]), int(size[1]))

        # Compute output keys based on capabilities.
        keys = {
            "image_observations",  # per-camera observation frames (including current as last)
            "image_future",  # per-camera future frames
            "image_sequence",  # per-camera full sequence (history + future)
            "camera_raw_names",  # raw camera file-stem names (decode order)
            "camera_names",  # mapped logical camera names (decode order)
            "orig_height",
            "orig_width",
            "resized_height",
            "resized_width",
        }
        self._output_keys = frozenset(keys)

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline entry: decode video frames and process them.

        Reads ``.mp4`` files for each camera in the episode, decodes the
        required frame indices, then applies resize + augmentation.

        Skips if the episode has no ``cam_mapping`` (e.g. multimodal data).
        """
        episode = data.get("_episode")
        # VideoVisionProcessor should only be called on action episodes (with cam_mapping).
        # Per-source routing guarantees this. Raise if violated.
        assert episode is not None and episode.cam_mapping, (
            f"VideoVisionProcessor called on episode without cam_mapping: {episode}. "
            "Check per-source processors.vision routing."
        )

        # Validate cam_mapping values against resolution config
        if self.resolution:
            unknown_cam_types = {
                v for v in episode.cam_mapping.values() if v not in self.resolution
            }
            if unknown_cam_types:
                raise ValueError(
                    f"cam_mapping maps to camera types {unknown_cam_types} "
                    f"which are not defined in processors.vision.params.resolution "
                    f"(available: {set(self.resolution.keys())}). "
                    f"Episode: {episode.path}"
                )

        # Compute frame index
        frame_local_idx = data.get("_frame_local_idx", 0)
        frame_idx = self._local_to_video_frame(episode, frame_local_idx)
        data["frame_idx"] = frame_idx

        # Compute all image indices to decode
        window_strategy = data.get("_window_strategy")
        frame_index_result = None
        if window_strategy is not None:
            frame_index_result = window_strategy.compute(
                episode, frame_idx, rng=data.get("_rng")
            )
            image_indices = frame_index_result["all_indices"].tolist()
        else:
            # No window strategy configured — decode current frame only
            image_indices = [frame_idx]
        data["frame_index_result"] = frame_index_result

        # Decode video frames
        decoder = data.get("_decoder")
        assert (
            decoder is not None
        ), "VideoVisionProcessor: _decoder not set in data context."

        decoded_images: Dict[str, list] = {}
        for cam_name in episode.cam_mapping:
            video_path = resolve_cam_mp4(episode, cam_name)
            decoded_images[cam_name] = decoder.decode_frames(
                video_path, image_indices
            )

        # Process (resize + augment)
        is_train = data.get("_is_train", True)
        _rng = data.get("_rng")
        self._aug_seed = _rng.getrandbits(32) if _rng is not None else None
        data.update(
            self.process_auto(
                decoded_images,
                episode.cam_mapping,
                frame_index_result=frame_index_result,
                is_train=is_train,
            )
        )
        self._aug_seed = None
        return data

    # ------------------------------------------------------------------
    # Frame index helpers (moved from X2RobotDataset)
    # ------------------------------------------------------------------

    @staticmethod
    def _local_to_video_frame(episode, frame_local_idx: int) -> int:
        """Convert a local frame index to the actual frame number in the video."""
        if episode.no_static_frames is not None:
            return episode.no_static_frames[episode.iter_st + frame_local_idx]
        return episode.st_frame + episode.iter_st + frame_local_idx

    # ------------------------------------------------------------------
    # Core processing interface
    # ------------------------------------------------------------------

    def process(
        self,
        raw_frames: Dict[str, List[np.ndarray]],
        cam_mapping: Dict[str, Any],
        num_history: int,
        num_future: int,
        is_train: bool = True,
    ) -> Dict[str, Any]:
        """Process multi-frame sequences produced by a WindowStrategy.

        The decoded frames for each camera are expected to be ordered as::

            [history_0, ..., history_{N-1}, current, future_0, ..., future_{M-1}]

        where ``N = num_history`` and ``M = num_future``.

        ``smart_resize`` is computed once from the first frame's dimensions so
        that all frames in the sequence share the same spatial resolution.

        Parameters
        ----------
        raw_frames:
            ``{cam_name: List[np.ndarray]}`` -- ordered sequence of decoded
            frames (history + current + future) for each camera.
        cam_mapping:
            ``{cam_name: cam_type_or_index}`` for resolution lookup.
        num_history:
            Number of history frames before the current (anchor) frame.
        num_future:
            Number of future frames after the current frame.
        is_train:
            Controls whether augmentation is applied.

        Returns
        -------
        dict with keys:
            ``image_observations``: list of lists of PIL Images per camera.
                Includes all observation frames with **current as the last
                element**.  Always has at least one frame (the current).
            ``image_future``: list of lists of PIL Images (future per camera)
            ``image_sequence``: list of lists of PIL Images (full sequence per camera)
            ``orig_height``, ``orig_width``: original frame dimensions
            ``resized_height``, ``resized_width``: dimensions after smart resize
        """
        image_observations: List[List[Image.Image]] = []
        image_future: List[List[Image.Image]] = []
        image_sequence: List[List[Image.Image]] = []
        camera_raw_names: List[str] = []
        camera_names: List[str] = []
        resized_height = resized_width = 0
        orig_height = orig_width = 0

        for cam_name, frames in raw_frames.items():
            if not frames:
                continue
            camera_raw_names.append(cam_name)
            camera_names.append(str(cam_mapping.get(cam_name, cam_name)))

            orig_height, orig_width = frames[0].shape[:2]

            cam_type = cam_mapping.get(cam_name, cam_name)

            if self.resize_mode == "none":
                # Skip resize: hand raw decoded PIL frames downstream. Consumer
                # is expected to resize itself (see Pi0EpilogueProcessor with
                # image_preprocess="interpolate_antialias").
                resized_height, resized_width = orig_height, orig_width
                processed = [Image.fromarray(f) for f in frames]
            elif self.resize_mode == "fixed":
                # v1 VG/VGA fixed_resolution: exact (H, W), aspect ignored,
                # bilinear (vg_processor F.resize BILINEAR parity).  Training
                # augmentation still applies when configured.
                resized_height, resized_width = self.fixed_size_by_camera.get(
                    str(cam_type), (self.fixed_height, self.fixed_width)
                )
                if self.fixed_letterbox:
                    if is_train and self.cam_augmentation_args:
                        raise ValueError("letterbox does not support geometric camera augmentation")
                    from PIL import ImageOps
                    cache = {}
                    processed = []
                    for frame in frames:
                        key = id(frame)
                        if key not in cache:
                            cache[key] = ImageOps.pad(Image.fromarray(frame),
                                (resized_width, resized_height), method=(Image.Resampling.BICUBIC if self.fixed_interpolation == "bicubic" else Image.Resampling.BILINEAR),
                                color=(0, 0, 0), centering=(0.5, 0.5))
                        processed.append(cache[key])
                elif is_train and self.cam_augmentation_args:
                    transform = self._build_transform(
                        resized_height, resized_width, is_train, cam_type=cam_type
                    )
                    if (
                        hasattr(transform, "set_seed")
                        and getattr(self, "_aug_seed", None) is not None
                    ):
                        transform.set_seed(self._aug_seed)
                    processed = [transform(Image.fromarray(f)) for f in frames]
                else:
                    # Bit-exact v1 parity: vg_processor resizes the whole
                    # uint8 [T,C,H,W] clip with torchvision F.resize; the PIL
                    # Image.resize kernel rounds differently on ~10% of
                    # pixels (off-by-one), so PIL here would break bitwise
                    # equivalence with v1-trained data.
                    import torch as _torch
                    from torchvision.transforms import InterpolationMode as _IM
                    from torchvision.transforms import functional as _TF

                    # Decoder padding repeats references to the same decoded
                    # ndarray. Resize each unique reference once, retaining
                    # every output position and the exact Tensor resize kernel.
                    # This branch has no stochastic augmentation; augmented
                    # clips retain their existing per-frame transform calls.
                    unique_frames, frame_slots, slots_by_id = [], [], {}
                    for frame in frames:
                        key = id(frame)
                        if key not in slots_by_id:
                            slots_by_id[key] = len(unique_frames)
                            unique_frames.append(frame)
                        frame_slots.append(slots_by_id[key])
                    # torchvision casts uint8 to FP32 before interpolation.
                    # Bound that temporary to one frame, rather than an entire
                    # clip (129 full-HD RGB frames would take ~3 GiB). Batch
                    # elements resize independently with the same rounding.
                    arr = []
                    for frame in unique_frames:
                        chunk = _torch.from_numpy(np.ascontiguousarray(frame))
                        chunk = chunk.permute(2, 0, 1).unsqueeze(0)
                        chunk = _TF.resize(
                            chunk,
                            [resized_height, resized_width],
                            interpolation=(_IM.BICUBIC if self.fixed_interpolation == "bicubic" else _IM.BILINEAR),
                        )
                        arr.append(chunk[0].permute(1, 2, 0).numpy())
                    processed = [Image.fromarray(arr[i]) for i in frame_slots]
            else:
                # Resolution constraint + smart resize (computed once per camera
                # from the first frame, applied uniformly to all frames)
                resized_height, resized_width = self._compute_resize_dims(
                    orig_height, orig_width, cam_type
                )

                # Build and apply transform to all frames at once
                transform = self._build_transform(
                    resized_height, resized_width, is_train, cam_type=cam_type
                )
                if (
                    hasattr(transform, "set_seed")
                    and hasattr(self, "_aug_seed")
                    and self._aug_seed is not None
                ):
                    # One seed per (sample, camera). _SeededCompose re-seeds before
                    # every frame, so all frames of a camera share one draw of
                    # augmentation params -> temporal consistency (always on).
                    #
                    # Across cameras: same seed => identical params for every view.
                    # cross_camera_consistent_aug defaults to True = the previous
                    # behaviour of this repo. Set it False (the reference line's
                    # default, matching jax openpi) to make views independent by
                    # offsetting the seed per camera.
                    seed = self._aug_seed
                    if not self.cam_augmentation_args.get(
                        "cross_camera_consistent_aug", True
                    ):
                        seed = (seed + self._cam_seed_offset(cam_type)) % (2**32)
                    transform.set_seed(seed)
                processed = [transform(Image.fromarray(f)) for f in frames]

            # Split: history (including current) / future
            # Layout: [hist_0, ..., hist_{N-1}, current, fut_0, ..., fut_{M-1}]
            obs_end = num_history + 1  # history + current
            cam_history = processed[:obs_end]
            cam_future = processed[obs_end : obs_end + num_future]

            image_observations.append(cam_history)
            image_future.append(cam_future)
            image_sequence.append(processed)

        return {
            "image_observations": image_observations,
            "image_future": image_future,
            "image_sequence": image_sequence,
            # Camera identities aligned with the per-camera lists above
            # (decode order = episode.cam_mapping insertion order).  Raw
            # file-stem names + mapped logical names; consumed by the VGA
            # epilogue to build v1-style view slots.
            "camera_raw_names": camera_raw_names,
            "camera_names": camera_names,
            "orig_height": orig_height,
            "orig_width": orig_width,
            "resized_height": resized_height,
            "resized_width": resized_width,
        }

    # ------------------------------------------------------------------
    # Unified interface (auto-detect mode)
    # ------------------------------------------------------------------

    def process_auto(
        self,
        raw_frames: Dict[str, List[np.ndarray]],
        cam_mapping: Dict[str, Any],
        frame_index_result: Optional[Dict[str, Any]] = None,
        is_train: bool = True,
    ) -> Dict[str, Any]:
        """Unified entry point: extracts history/future counts from
        ``frame_index_result`` and delegates to :meth:`process`.

        When no ``WindowStrategy`` is configured (``frame_index_result``
        is ``None``), ``num_history`` and ``num_future`` default to 0,
        meaning only the current frame is processed.
        """
        if frame_index_result is not None:
            num_history = len(frame_index_result.get("history_indices", []))
            num_future = len(frame_index_result.get("future_indices", []))
        else:
            num_history = 0
            num_future = 0
        return self.process(raw_frames, cam_mapping, num_history, num_future, is_train)


# Backward compatibility alias
VisionProcessor = VideoVisionProcessor


__all__ = [
    "VideoVisionProcessor",
    "VisionProcessor",
]
