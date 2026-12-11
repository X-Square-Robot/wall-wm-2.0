"""FastWAMVideoProcessor -- pack multi-camera video into a single tensor for
Wan2.2-style VAE training.

Output contract:
    data["video"]:        torch.Tensor [C=3, T, H, W_total], float32, in [-1, 1]
    data["image_is_pad"]: torch.Tensor [T], bool

Where T comes from the active ``WindowStrategy`` (history + 1 + future).
W_total / H depend on ``concat_mode`` and per-camera ``frame_size``.

Drop-in replacement for ``VideoVisionProcessor`` when the downstream model
consumes a single packed VAE-input tensor (instead of ``image_sequence``
PIL lists).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from x2robot_dataset_v2.processors.vision.base import (
    BaseVisionProcessor,
    register_vision_processor,
)


@register_vision_processor("fastwam_video")
class FastWAMVideoProcessor(BaseVisionProcessor):
    """Multi-camera packed-video processor.

    Parameters
    ----------
    cam_order :
        Explicit ordering of typed camera names (the **values** of
        ``episode.cam_mapping``) used when concatenating. The order must
        match what the model expects. Cameras present in cam_mapping but
        not in cam_order are dropped; missing ones raise.
    frame_size :
        ``[H, W]`` per camera before concat. Each decoded frame is resized
        to exactly this with bilinear interpolation. No smart-resize, no
        aspect-preserving — final spatial dims must be deterministic for
        the VAE.
    concat_mode :
        ``"horizontal"`` (W stacks), ``"vertical"`` (H stacks), or
        ``"robotwin"`` (3-camera top + (left,right) layout matching
        FastWAM's existing convention).
    normalize_mean / normalize_std :
        Pixel normalization, applied after `[0, 1]` scaling. Defaults
        ``0.5/0.5`` give the FastWAM `[-1, 1]` range.
    """

    def __init__(
        self,
        cam_order: List[str],
        frame_size: List[int],
        concat_mode: str = "horizontal",
        normalize_mean: float = 0.5,
        normalize_std: float = 0.5,
        **_ignored: Any,
    ) -> None:
        super().__init__()
        if not cam_order:
            raise ValueError("`cam_order` must list at least one camera.")
        if len(frame_size) != 2:
            raise ValueError(f"`frame_size` must be [H, W], got {frame_size!r}")
        if concat_mode not in ("horizontal", "vertical", "robotwin"):
            raise ValueError(
                f"`concat_mode` must be horizontal | vertical | robotwin, got {concat_mode!r}"
            )
        if concat_mode == "robotwin" and len(cam_order) != 3:
            raise ValueError(
                f"concat_mode='robotwin' requires exactly 3 cams, got cam_order={cam_order}"
            )

        self.cam_order = list(cam_order)
        self.frame_h, self.frame_w = int(frame_size[0]), int(frame_size[1])
        self.concat_mode = concat_mode
        self.normalize_mean = float(normalize_mean)
        self.normalize_std = float(normalize_std)

        self._output_keys = frozenset({"video", "image_is_pad"})

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        assert episode is not None and episode.cam_mapping, (
            f"FastWAMVideoProcessor called on episode without cam_mapping: {episode}"
        )

        # Validate cam_order against episode.cam_mapping (typed names = values)
        typed_present = set(episode.cam_mapping.values())
        missing = [c for c in self.cam_order if c not in typed_present]
        if missing:
            raise ValueError(
                f"cam_order entries {missing} not in episode.cam_mapping values "
                f"{sorted(typed_present)} for {episode.path}"
            )
        # raw_name -> typed_name lookup; we need to know which mp4 file to read for
        # each typed camera in cam_order
        typed_to_raw = {typed: raw for raw, typed in episode.cam_mapping.items()}

        # Frame indices to decode (matches VideoVisionProcessor)
        frame_local_idx = data.get("_frame_local_idx", 0)
        frame_idx = self._local_to_video_frame(episode, frame_local_idx)
        data["frame_idx"] = frame_idx

        window_strategy = data.get("_window_strategy")
        frame_index_result = None
        if window_strategy is not None:
            frame_index_result = window_strategy.compute(
                episode, frame_idx, rng=data.get("_rng")
            )
            image_indices = frame_index_result["all_indices"].tolist()
        else:
            image_indices = [frame_idx]
        data["frame_index_result"] = frame_index_result

        decoder = data.get("_decoder")
        assert decoder is not None, "FastWAMVideoProcessor: _decoder not in data context."

        # Decode each camera (only the ones in cam_order)
        per_cam_tensors: List[torch.Tensor] = []
        for typed in self.cam_order:
            raw_name = typed_to_raw[typed]
            video_path = os.path.join(episode.path, f"{raw_name}.mp4")
            frames = decoder.decode_frames(video_path, image_indices)  # List[np.ndarray HWC uint8]
            per_cam_tensors.append(self._frames_to_tensor(frames))

        # Pack: each cam tensor is [T, 3, H, W] after resize. Concat / merge → [T, 3, H_total, W_total]
        packed = self._pack(per_cam_tensors)

        # Normalize to [-1, 1] (or whatever mean/std specifies)
        packed = (packed - self.normalize_mean) / self.normalize_std

        # Final layout for FastWAM: [C, T, H, W]
        video = packed.permute(1, 0, 2, 3).contiguous()  # [3, T, H, W]
        T = video.shape[1]

        data["video"] = video
        data["image_is_pad"] = torch.zeros(T, dtype=torch.bool)
        return data

    # Required by BaseVisionProcessor abc; we don't use the legacy multi-mode dispatch.
    def process_auto(
        self,
        decoded_images: Dict[str, List[np.ndarray]],
        cam_mapping: Dict[str, Any],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        raise NotImplementedError(
            "FastWAMVideoProcessor uses __call__ directly; process_auto is not supported."
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _frames_to_tensor(self, frames: List[np.ndarray]) -> torch.Tensor:
        """Convert ``List[ndarray HWC uint8]`` → ``Tensor[T, 3, H, W] float32`` in [0, 1]."""
        if not frames:
            raise RuntimeError("FastWAMVideoProcessor: decoder returned no frames.")
        arr = np.stack(frames, axis=0)  # [T, H, W, 3]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise RuntimeError(f"unexpected frame shape: {arr.shape}")
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # [T, 3, H, W] uint8
        # Resize per-frame to the configured per-camera (H, W). Bilinear keeps
        # things deterministic and reasonably cheap; antialias=True for stability.
        t = TF.resize(
            t, size=[self.frame_h, self.frame_w],
            interpolation=InterpolationMode.BILINEAR, antialias=True,
        )
        return t.float() / 255.0  # [T, 3, H, W] in [0, 1]

    def _pack(self, per_cam: List[torch.Tensor]) -> torch.Tensor:
        """Stitch ``List[Tensor[T, 3, H, W]]`` into a single ``Tensor[T, 3, H_total, W_total]``."""
        if self.concat_mode == "horizontal":
            return torch.cat(per_cam, dim=-1)  # widen
        if self.concat_mode == "vertical":
            return torch.cat(per_cam, dim=-2)  # taller
        # robotwin: 3 cams at fixed sub-tiles, top spans full width, bottom is left+right
        if len(per_cam) != 3:
            raise ValueError(f"robotwin expects 3 cams, got {len(per_cam)}")
        cam_top = TF.resize(
            per_cam[0].flatten(0, 1) if per_cam[0].ndim == 5 else per_cam[0],
            size=[256, 320],
            interpolation=InterpolationMode.BILINEAR, antialias=True,
        )
        cam_left = TF.resize(
            per_cam[1], size=[128, 160],
            interpolation=InterpolationMode.BILINEAR, antialias=True,
        )
        cam_right = TF.resize(
            per_cam[2], size=[128, 160],
            interpolation=InterpolationMode.BILINEAR, antialias=True,
        )
        bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T, 3, 128, 320]
        return torch.cat([cam_top, bottom], dim=-2)        # [T, 3, 384, 320]

    @staticmethod
    def _local_to_video_frame(episode, frame_local_idx: int) -> int:
        if episode.no_static_frames is not None:
            return episode.no_static_frames[episode.iter_st + frame_local_idx]
        return episode.st_frame + episode.iter_st + frame_local_idx


__all__ = ["FastWAMVideoProcessor"]
