"""VideoVisionProcessor for mixed camera rigs: every sample carries the same
logical views in the same order, with black tiles for the views a rig lacks.

``type: video_required_views`` in YAML. Same parameters as ``type: video``
plus:

required_views:
    Logical camera names (``cam_mapping`` VALUES, e.g. ``["face_view",
    "left_wrist_view", "right_wrist_view"]``) every sample must carry, in
    this order. A rig without one of them (a single-camera or wrists-only
    source) gets that view synthesised as a black clip of the tile size the
    view would have had, and ``camera_names`` / the per-camera lists are
    emitted in exactly this order for every row, so a mosaic consumer that
    composes fixed tiles can batch mixed rigs. A rig mapping to a view
    outside this list is refused.
missing_view_fill:
    How a missing view is synthesised; only ``"black"`` for now.

Extra output key: ``camera_valid_mask`` -- one bool per required view,
``True`` for a real camera, ``False`` for a synthesised tile.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from x2robot_dataset_v2.processors.vision.base import register_vision_processor
from x2robot_dataset_v2.processors.vision.video_vision_processor import (
    VideoVisionProcessor,
)

MISSING_VIEW_FILL_BLACK = "black"
MISSING_VIEW_FILL_CHOICES = (MISSING_VIEW_FILL_BLACK,)


@register_vision_processor("video_required_views")
class RequiredViewsVideoVisionProcessor(VideoVisionProcessor):
    """:class:`VideoVisionProcessor` whose output always has the views in
    ``required_views``, in that order, black-filled where the rig has none."""

    def __init__(
        self,
        *,
        required_views: List[str],
        missing_view_fill: str = MISSING_VIEW_FILL_BLACK,
        **kwargs: Any,
    ) -> None:
        if isinstance(required_views, str) or not required_views:
            raise ValueError(
                "video_required_views: required_views must be a non-empty list "
                "of logical camera names (cam_mapping values)"
            )
        required_views = [str(v) for v in required_views]
        if len(set(required_views)) != len(required_views):
            raise ValueError(
                f"video_required_views: required_views has duplicates: {required_views}"
            )
        if missing_view_fill not in MISSING_VIEW_FILL_CHOICES:
            raise ValueError(
                "video_required_views: missing_view_fill must be one of "
                f"{MISSING_VIEW_FILL_CHOICES}, got {missing_view_fill!r}"
            )
        super().__init__(**kwargs)
        self.required_views = required_views
        self.missing_view_fill = missing_view_fill
        # per required view: True = real camera, False = synthesised tile
        self._output_keys = frozenset(set(self._output_keys) | {"camera_valid_mask"})

    def process(
        self,
        raw_frames: Dict[str, List[np.ndarray]],
        cam_mapping: Dict[str, Any],
        num_history: int,
        num_future: int,
        is_train: bool = True,
    ) -> Dict[str, Any]:
        extra = {str(v) for v in cam_mapping.values() if str(v) not in self.required_views}
        if extra:
            raise ValueError(
                f"cam_mapping maps to logical cameras {sorted(extra)} outside "
                f"processors.vision.params.required_views {self.required_views}"
            )
        result = super().process(raw_frames, cam_mapping, num_history, num_future, is_train)
        return self._fill_required_views(result, num_history, num_future)

    def _fill_required_views(
        self, result: Dict[str, Any], num_history: int, num_future: int
    ) -> Dict[str, Any]:
        """Reorder the per-camera lists into ``required_views`` order and
        synthesise a black clip for every required view the rig lacks."""
        by_view: Dict[str, int] = {}
        for i, name in enumerate(result["camera_names"]):
            if name in by_view:
                raise ValueError(
                    f"video_required_views: two cameras map to logical view {name!r}"
                )
            by_view[name] = i
        seq_len = num_history + 1 + num_future
        obs_len = num_history + 1
        black_cache: Dict[Tuple[int, int], Image.Image] = {}

        def black(view: str) -> Image.Image:
            if self.resize_mode == "fixed":
                h, w = self.fixed_size_by_camera.get(view, (self.fixed_height, self.fixed_width))
            else:
                h, w = result["resized_height"], result["resized_width"]
                if not h or not w:
                    h, w = result["orig_height"], result["orig_width"]
            key = (int(h), int(w))
            if key not in black_cache:
                black_cache[key] = Image.new("RGB", (key[1], key[0]))
            return black_cache[key]

        obs, fut, seq, raw, names, valid = [], [], [], [], [], []
        for view in self.required_views:
            idx = by_view.get(view)
            if idx is not None:
                obs.append(result["image_observations"][idx])
                fut.append(result["image_future"][idx])
                seq.append(result["image_sequence"][idx])
                raw.append(result["camera_raw_names"][idx])
                valid.append(True)
            else:
                frame = black(view)
                obs.append([frame] * obs_len)
                fut.append([frame] * num_future)
                seq.append([frame] * seq_len)
                raw.append(f"<{self.missing_view_fill}:{view}>")
                valid.append(False)
            names.append(view)
        result.update(
            image_observations=obs,
            image_future=fut,
            image_sequence=seq,
            camera_raw_names=raw,
            camera_names=names,
            camera_valid_mask=valid,
        )
        return result


__all__ = ["RequiredViewsVideoVisionProcessor"]
