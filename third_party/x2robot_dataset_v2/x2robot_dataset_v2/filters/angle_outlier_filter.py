"""AngleOutlierFilter -- remove frames with joint-angle statistical outliers.

v1 reference: ``data_preprocessing.smooth_action`` / ``filter_angle_outliers``.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import numpy as np

from ..common.episode import Episode
from .base_filter import BaseFilter, FilterResult

logger = logging.getLogger(__name__)

# Joint-angle keys that are inspected for outlier detection.  These are the
# "rotation" / "euler" keys commonly found in the episode JSON.
_ANGLE_KEYS = (
    "follow_right_ee_rotation",
    "follow_left_ee_rotation",
    "master_right_ee_rotation",
    "master_left_ee_rotation",
)


class AngleOutlierFilter(BaseFilter):
    """Remove frames whose joint-angle values are statistical outliers.

    For each rotation key present in the episode's action data, the filter
    computes per-dimension mean and standard deviation over the episode.
    Frames where **any** angle dimension deviates by more than
    ``sigma_threshold`` standard deviations from the mean are flagged as
    outliers.

    The flagged frames -- plus a configurable neighbourhood
    (``window_extend``) around each spike -- are removed from the index list.

    Parameters
    ----------
    sigma_threshold:
        Number of standard deviations beyond which a value is considered an
        outlier.  Default ``3.0``.
    window_extend:
        Number of frames on each side of a detected outlier to also remove.
        Default ``5``.
    angle_keys:
        Tuple of action-data keys to inspect.  Default covers the standard
        rotation keys.
    """

    filter_type = "angle_outlier"
    DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)
    guarantees_sorted_unique_output = True

    def __init__(
        self,
        sigma_threshold: float = 3.0,
        window_extend: int = 5,
        angle_keys: tuple = _ANGLE_KEYS,
    ) -> None:
        self.sigma_threshold = sigma_threshold
        self.window_extend = window_extend
        self.angle_keys = angle_keys

    # --------------------------------------------------------------------- #
    # Core interface
    # --------------------------------------------------------------------- #

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Remove angle-outlier frames.

        Parameters
        ----------
        episode:
            Episode metadata.
        frame_indices:
            Incoming frame indices.  ``None`` -> all frames in the episode.

        Returns
        -------
        List[int]
            Frame indices with outliers removed.
        """
        if frame_indices is None:
            frame_indices = list(range(episode.st_frame, episode.ed_frame))

        if not frame_indices:
            return frame_indices

        angle_data = self._load_angle_data(episode)
        if not angle_data:
            # No rotation data found -- nothing to filter
            return frame_indices

        outlier_frames = self._detect_outliers(angle_data)
        if not outlier_frames:
            return frame_indices

        # Extend the outlier neighbourhood
        extended_action_indices: set = set()
        for idx in outlier_frames:
            for offset in range(-self.window_extend, self.window_extend + 1):
                extended_action_indices.add(idx + offset)
        extended = set(
            self.video_indices_for_action(
                episode,
                sorted(extended_action_indices),
            )
        )

        return [i for i in frame_indices if i not in extended]

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _load_angle_data(self, episode: Episode) -> Dict[str, np.ndarray]:
        """Load rotation arrays from the episode JSON.

        Returns a dict ``{key: ndarray(T, D)}`` for each angle key present.
        """
        ep_name = os.path.basename(episode.path)
        json_path = os.path.join(episode.path, f"{ep_name}.json")
        from ._episode_meta import load_episode_json
        raw = load_episode_json(json_path)           # shared cache
        if raw is None:
            return {}

        data_list = raw.get("data", [])
        if not data_list:
            return {}

        result: Dict[str, List[list]] = {}
        for key in self.angle_keys:
            frames_for_key = []
            for frame_dict in data_list:
                if key in frame_dict:
                    val = frame_dict[key]
                    if isinstance(val, list):
                        frames_for_key.append(val)
            if frames_for_key:
                result[key] = frames_for_key

        # Convert to numpy
        arrays: Dict[str, np.ndarray] = {}
        for key, vals in result.items():
            try:
                arrays[key] = np.array(vals, dtype=np.float32)
            except (ValueError, TypeError):
                continue

        return arrays

    def _detect_outliers(
        self, angle_data: Dict[str, np.ndarray]
    ) -> set:
        """Return the set of frame indices that are outliers.

        A frame is an outlier if, for any angle key and any dimension, the
        absolute **derivative** (frame-to-frame difference) exceeds
        ``sigma_threshold`` standard deviations.
        """
        outlier_indices: set = set()

        for key, arr in angle_data.items():
            if arr.ndim != 2 or arr.shape[0] < 3:
                continue

            # Compute first-order differences
            diffs = np.diff(arr, axis=0)  # (T-1, D)

            # Per-dimension statistics
            mean = diffs.mean(axis=0)
            std = diffs.std(axis=0)
            std[std < 1e-8] = 1.0  # avoid div-by-zero on constant dims

            # Detect spikes
            z_scores = np.abs((diffs - mean) / std)  # (T-1, D)
            spike_mask = z_scores > self.sigma_threshold  # bool (T-1, D)

            # Any dimension spiking -> frame is outlier
            spike_frames = np.where(spike_mask.any(axis=1))[0]  # diff index

            # The diff at index *i* corresponds to the transition from frame
            # *i* to *i+1*.  Flag both frames.
            for idx in spike_frames:
                outlier_indices.add(int(idx))
                outlier_indices.add(int(idx) + 1)

        return outlier_indices
