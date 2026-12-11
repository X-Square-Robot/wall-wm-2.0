"""GroundingProcessor -- optional visual grounding (3D->2D projection, point/bbox processing).

Handles:

- 3D EEF (end-effector) point projection to 2D image coordinates
- 2D trajectory point rescaling across resolution changes
- Bounding box rescaling
- Text injection of coordinate information (``<point>``, ``<box>`` tags)
- Optional drawing of grounding markers on images

This is an **optional** processor.  It depends on outputs from both
``ActionProcessor`` (EEF positions) and ``ImageProcessor`` (image
dimensions), and asserts their presence at runtime.

Usage::

    proc = GroundingProcessor(
        point_format="normalized",  # or "pixel"
        inject_text=True,
        draw_on_image=False,
        model_type="qwen2_5",
    )
    sample = proc.process(sample)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from x2robot_dataset_v2.processors.grounding.base import (
    BaseGroundingProcessor,
    register_grounding_processor,
)


# ======================================================================
# Default implementation
# ======================================================================

@register_grounding_processor("default")
class GroundingProcessor(BaseGroundingProcessor):
    """Visual grounding processor (optional, cross-modal bridge).

    Projects 3D spatial information to 2D image coordinates and injects
    the results into text and/or image modalities.

    Dependencies (asserted at runtime):
    - ``ActionProcessor`` output: EEF positions via ``obs.agent_pos`` or
      ``proprioception`` in the sample dict.
    - ``VisionProcessor`` output: image dimensions via ``resized_height``,
      ``resized_width``, ``orig_height``, ``orig_width``.

    Parameters
    ----------
    point_format : str
        Output coordinate format:
        - ``"normalized"``: coordinates in ``[0, 1000)`` (Qwen2 style).
        - ``"pixel"``: coordinates in actual pixel space.
    inject_text : bool
        Whether to inject coordinate text into the sample's text field.
    draw_on_image : bool
        Whether to draw grounding markers on the sample's images.
    model_type : str
        Model type for coordinate format: ``"qwen2"``, ``"qwen2_5"``, ``"qwen3"``.
    marker_radius : int
        Radius of drawn point markers (only used when ``draw_on_image=True``).
    marker_color : tuple
        RGB color for drawn markers.
    """

    def __init__(
        self,
        point_format: str = "normalized",
        inject_text: bool = True,
        draw_on_image: bool = False,
        model_type: str = "qwen2_5",
        marker_radius: int = 5,
        marker_color: Tuple[int, int, int] = (255, 0, 0),
    ) -> None:
        super().__init__()
        self.point_format = point_format
        self.inject_text = inject_text
        self.draw_on_image = draw_on_image
        self.model_type = model_type
        self.marker_radius = marker_radius
        self.marker_color = marker_color

        # Upstream dependencies: requires ActionProcessor + VisionProcessor outputs
        self.REQUIRED_INPUT_KEYS = frozenset({
            "resized_height", "resized_width",
        })

        # Output keys: this processor modifies text fields and images in-place,
        # it does not add new top-level keys to the sample dict.
        self._output_keys = frozenset()

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline entry: run grounding on the data dict.

        Two modes:

        - **Full mode** (action data present): run 3D->2D projection +
          text coordinate scaling + optional visualization.  This is the
          ``process()`` path.
        - **Scale-only mode** (no action data, but resize dims present):
          just rescale ``<point>``/``<box>`` coordinates in text fields.
          Used for multimodal data where coordinates are already in 2D.
        """
        has_action = (
            "action" in data
            or "proprioception" in data
            or ("obs" in data and "agent_pos" in data.get("obs", {}))
        )
        has_dims = "resized_height" in data and "resized_width" in data

        if has_action and has_dims:
            return self.process(data)

        # Scale-only mode: just rescale text coordinates
        if has_dims and self.inject_text:
            self._process_grounding_text(data)

        return data

    def process(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process a sample dict, injecting grounding information.

        Parameters
        ----------
        sample : dict
            The sample dict produced by upstream processors. Must contain
            action and image outputs.

        Returns
        -------
        dict
            The (possibly modified) sample dict with grounding fields added.
        """
        # Process grounding text if present
        if self.inject_text:
            self._process_grounding_text(sample)

        # Process grounding points for visualization
        if self.draw_on_image and "image_observations" in sample:
            self._draw_on_images(sample)

        return sample

    # ------------------------------------------------------------------
    # 3D -> 2D Projection
    # ------------------------------------------------------------------

    @staticmethod
    def project_3d_to_2d(
        points_3d: np.ndarray,
        camera_intrinsics: np.ndarray,
        camera_extrinsics: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Project 3D points to 2D image coordinates.

        Parameters
        ----------
        points_3d : np.ndarray
            Shape ``(N, 3)`` -- 3D points in world frame.
        camera_intrinsics : np.ndarray
            Shape ``(3, 3)`` -- camera intrinsic matrix.
        camera_extrinsics : np.ndarray or None
            Shape ``(4, 4)`` -- world-to-camera transform. If ``None``,
            assumes points are already in camera frame.

        Returns
        -------
        np.ndarray
            Shape ``(N, 2)`` -- 2D pixel coordinates ``[x, y]``.
        """
        if points_3d.ndim == 1:
            points_3d = points_3d[np.newaxis, :]

        N = points_3d.shape[0]

        # Transform to camera frame if extrinsics provided
        if camera_extrinsics is not None:
            # Homogeneous coordinates
            ones = np.ones((N, 1), dtype=points_3d.dtype)
            pts_h = np.concatenate([points_3d, ones], axis=1)  # (N, 4)
            pts_cam = (camera_extrinsics @ pts_h.T).T[:, :3]  # (N, 3)
        else:
            pts_cam = points_3d

        # Project: p = K * [X/Z, Y/Z, 1]
        z = pts_cam[:, 2:3]
        z = np.where(np.abs(z) < 1e-8, 1e-8, z)  # Avoid division by zero
        pts_normalized = pts_cam[:, :2] / z

        # Apply intrinsics
        fx, fy = camera_intrinsics[0, 0], camera_intrinsics[1, 1]
        cx, cy = camera_intrinsics[0, 2], camera_intrinsics[1, 2]

        points_2d = np.empty((N, 2), dtype=np.float64)
        points_2d[:, 0] = pts_normalized[:, 0] * fx + cx
        points_2d[:, 1] = pts_normalized[:, 1] * fy + cy

        return points_2d

    # ------------------------------------------------------------------
    # 2D Point / Box Rescaling
    # ------------------------------------------------------------------

    @staticmethod
    def rescale_points(
        points: np.ndarray,
        orig_height: int,
        orig_width: int,
        resized_height: int,
        resized_width: int,
    ) -> np.ndarray:
        """Rescale 2D points from original to resized image coordinates.

        Parameters
        ----------
        points : np.ndarray
            Shape ``(N, 2)`` as ``[x, y]``.
        orig_height, orig_width : int
            Original image dimensions.
        resized_height, resized_width : int
            Target image dimensions.

        Returns
        -------
        np.ndarray
            Rescaled points, shape ``(N, 2)``.
        """
        if points.ndim == 1:
            points = points[np.newaxis, :]
        scale_x = resized_width / max(orig_width, 1)
        scale_y = resized_height / max(orig_height, 1)
        result = points.copy().astype(np.float64)
        result[:, 0] *= scale_x
        result[:, 1] *= scale_y
        return result

    @staticmethod
    def rescale_bbox(
        bbox: np.ndarray,
        orig_height: int,
        orig_width: int,
        resized_height: int,
        resized_width: int,
    ) -> np.ndarray:
        """Rescale bounding boxes from original to resized image coordinates.

        Parameters
        ----------
        bbox : np.ndarray
            Shape ``(N, 4)`` as ``[x1, y1, x2, y2]``.

        Returns
        -------
        np.ndarray
            Rescaled bboxes.
        """
        if bbox.ndim == 1:
            bbox = bbox[np.newaxis, :]
        scale_x = resized_width / max(orig_width, 1)
        scale_y = resized_height / max(orig_height, 1)
        result = bbox.copy().astype(np.float64)
        result[:, 0] *= scale_x
        result[:, 1] *= scale_y
        result[:, 2] *= scale_x
        result[:, 3] *= scale_y
        return result

    # ------------------------------------------------------------------
    # Text Processing (point/box tag rescaling in text)
    # ------------------------------------------------------------------

    def process_grounding_text(
        self,
        text: str,
        orig_height: int,
        orig_width: int,
        resized_height: int,
        resized_width: int,
    ) -> str:
        """Rescale point/box coordinates embedded in text.

        Finds ``<point>[x, y]</point>`` and ``<box>[x1, y1, x2, y2]</box>``
        patterns and rescales coordinates according to the model type.

        Parameters
        ----------
        text : str
            Text containing grounding tags.
        orig_height, orig_width : int
            Original image dimensions.
        resized_height, resized_width : int
            Target image dimensions.

        Returns
        -------
        str
            Text with rescaled coordinates.
        """
        pattern = re.compile(r"<(point|box)>(.*?)</\1>")

        def _process_match(match: re.Match) -> str:
            tag_name = match.group(1)
            coords_str = match.group(2)
            try:
                coords = list(map(int, re.findall(r"\d+", coords_str)))
                scale_w = resized_width / max(orig_width, 1)
                scale_h = resized_height / max(orig_height, 1)

                if len(coords) == 2:
                    x, y = coords
                    new_x, new_y = self._transform_point(
                        x, y, orig_width, orig_height,
                        resized_width, resized_height, scale_w, scale_h,
                    )
                    coords = [new_x, new_y]
                elif len(coords) == 4:
                    x1, y1, x2, y2 = coords
                    new_x1, new_y1 = self._transform_point(
                        x1, y1, orig_width, orig_height,
                        resized_width, resized_height, scale_w, scale_h,
                    )
                    new_x2, new_y2 = self._transform_point(
                        x2, y2, orig_width, orig_height,
                        resized_width, resized_height, scale_w, scale_h,
                    )
                    coords = [new_x1, new_y1, new_x2, new_y2]

                return f'<{tag_name}>[{", ".join(map(str, coords))}]</{tag_name}>'
            except (ValueError, TypeError):
                return match.group(0)

        return pattern.sub(_process_match, text)

    def _transform_point(
        self,
        x: int,
        y: int,
        orig_width: int,
        orig_height: int,
        resized_width: int,
        resized_height: int,
        scale_w: float,
        scale_h: float,
    ) -> Tuple:
        """Transform a single point based on model_type."""
        if self.model_type == "qwen2_5":
            new_x = max(0, min(round(x * scale_w), resized_width - 1))
            new_y = max(0, min(round(y * scale_h), resized_height - 1))
        elif self.model_type in ("qwen2", "qwen3"):
            new_x = max(0, min(999.999, (x / max(orig_width, 1)) * 1000))
            new_y = max(0, min(999.999, (y / max(orig_height, 1)) * 1000))
        else:
            new_x = max(0, min(round(x * scale_w), resized_width - 1))
            new_y = max(0, min(round(y * scale_h), resized_height - 1))
        return new_x, new_y

    @staticmethod
    def extract_grounding_points(text: str) -> List[List[float]]:
        """Extract all point/box coordinates from text.

        Parameters
        ----------
        text : str
            Text containing ``<point>[x, y]</point>`` or
            ``<box>[x1, y1, x2, y2]</box>`` patterns.

        Returns
        -------
        list of list of float
            Extracted coordinate lists.
        """
        pattern = re.compile(r"<(point|box)>\s*\[([^\]]+)\]\s*</\1>")
        points: List[List[float]] = []
        for match in pattern.finditer(text):
            raw = re.findall(r"-?\d+\.?\d*", match.group(2))
            converted = []
            for v in raw:
                num = float(v)
                converted.append(int(num) if num.is_integer() else num)
            if converted:
                points.append(converted)
        return points

    @staticmethod
    def reverse_grounding_points(
        text: str,
        orig_height: int,
        orig_width: int,
        resized_height: int,
        resized_width: int,
        model_type: str = "qwen2_5",
    ) -> str:
        """Reverse-transform processed coordinates back to original pixel space.

        Parameters
        ----------
        text : str
            Text with processed coordinates.
        orig_height, orig_width : int
            Original image dimensions.
        resized_height, resized_width : int
            Processed image dimensions.
        model_type : str
            Model type used during forward processing.

        Returns
        -------
        str
            Text with coordinates in original pixel space.
        """
        pattern = re.compile(r"<(point|box)>(.*?)</\1>")

        def _reverse(match: re.Match) -> str:
            tag = match.group(1)
            coords_str = match.group(2)
            try:
                coords = list(map(float, re.findall(r"-?\d+\.?\d*", coords_str)))
                scale_w = resized_width / max(orig_width, 1)
                scale_h = resized_height / max(orig_height, 1)

                def _rev_pt(x: float, y: float) -> Tuple[int, int]:
                    if model_type == "qwen2_5":
                        ox = max(0, min(orig_width - 1, round(x / scale_w)))
                        oy = max(0, min(orig_height - 1, round(y / scale_h)))
                    elif model_type in ("qwen2", "qwen3"):
                        ox = max(0, min(orig_width - 1, round((x / 1000) * orig_width)))
                        oy = max(0, min(orig_height - 1, round((y / 1000) * orig_height)))
                    else:
                        ox = max(0, min(orig_width - 1, round(x / scale_w)))
                        oy = max(0, min(orig_height - 1, round(y / scale_h)))
                    return ox, oy

                if len(coords) == 2:
                    ox, oy = _rev_pt(coords[0], coords[1])
                    coords = [ox, oy]
                elif len(coords) == 4:
                    ox1, oy1 = _rev_pt(coords[0], coords[1])
                    ox2, oy2 = _rev_pt(coords[2], coords[3])
                    coords = [ox1, oy1, ox2, oy2]

                return f'<{tag}>[{", ".join(map(str, map(int, coords)))}]</{tag}>'
            except (ValueError, TypeError):
                return match.group(0)

        return pattern.sub(_reverse, text)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_grounding_text(self, sample: Dict[str, Any]) -> None:
        """Rescale grounding coordinates in the sample's text fields."""
        orig_h = sample.get("orig_height", 0)
        orig_w = sample.get("orig_width", 0)
        resized_h = sample.get("resized_height", 0)
        resized_w = sample.get("resized_width", 0)

        if orig_h == 0 or orig_w == 0:
            return

        for text_key in ("prefix_text", "postfix_text", "instruction_text"):
            if text_key in sample and isinstance(sample[text_key], str):
                sample[text_key] = self.process_grounding_text(
                    sample[text_key], orig_h, orig_w, resized_h, resized_w,
                )

    def _draw_on_images(self, sample: Dict[str, Any]) -> None:
        """Draw grounding markers on sample images.

        Looks for grounding points in text fields and draws them on
        the current frame (last element) of the first camera in
        ``image_observations``.
        """
        try:
            from PIL import ImageDraw
        except ImportError:
            return

        # Collect points from text
        all_text = ""
        for key in ("prefix_text", "postfix_text", "instruction_text"):
            if key in sample and isinstance(sample[key], str):
                all_text += sample[key]

        points = self.extract_grounding_points(all_text)
        if not points:
            return

        # Get current frame images from image_observations (last per camera)
        image_observations = sample.get("image_observations", [])
        if not image_observations:
            return
        current_images = [cam[-1] for cam in image_observations]
        if not current_images:
            return

        # Draw on a copy of the first camera's current frame
        from PIL import Image as PILImage
        img = current_images[0]
        if not isinstance(img, PILImage.Image):
            return

        img_draw = img.copy()
        draw = ImageDraw.Draw(img_draw)
        r = self.marker_radius

        for pt in points:
            if len(pt) == 2:
                x, y = pt[0], pt[1]
                draw.ellipse(
                    [x - r, y - r, x + r, y + r],
                    fill=self.marker_color,
                    outline=self.marker_color,
                )
            elif len(pt) == 4:
                x1, y1, x2, y2 = pt
                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline=self.marker_color,
                    width=2,
                )

        # Update the current frame in image_observations
        image_observations[0][-1] = img_draw


__all__ = [
    "GroundingProcessor",
]
