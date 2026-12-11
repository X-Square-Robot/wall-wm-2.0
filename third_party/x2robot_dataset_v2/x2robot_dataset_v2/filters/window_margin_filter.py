"""WindowMarginFilter -- exclude boundary frames with insufficient history/future.

When ``allow_boundary_padding`` is False in ``WindowConfig``, frames near
episode (or sub-episode) boundaries cannot provide enough temporal context
for the window strategy.  This filter trims them.

The filter removes:
- The first ``left_margin`` frames (insufficient history for observation)
- The last ``right_margin`` frames (insufficient future for action prediction)

This filter should always run **last** in the chain (priority 5) so it
operates on sub-episodes produced by segment-level slicing.
"""

from __future__ import annotations

from typing import List, Optional

from ..common.episode import Episode
from .base_filter import BaseFilter, FilterResult


class WindowMarginFilter(BaseFilter):
    """Exclude boundary frames that lack sufficient history or future context.

    Parameters
    ----------
    left_margin :
        Number of frames to trim from the start.  Typically
        ``window.history_length * window.history_interval``.
    right_margin :
        Number of frames to trim from the end.  Typically
        ``max(window.future_length * window.future_interval, window.action_horizon)``.
    """

    filter_type = "window_margin"
    DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)
    guarantees_sorted_unique_output = True

    def __init__(self, left_margin: int = 0, right_margin: int = 0) -> None:
        self.left_margin = left_margin
        self.right_margin = right_margin

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Trim boundary frames from *frame_indices*.

        Parameters
        ----------
        episode :
            Episode metadata (unused beyond default index generation).
        frame_indices :
            Incoming frame indices.  ``None`` → all frames in the episode.

        Returns
        -------
        List[int]
            Frame indices with boundaries trimmed.  Empty if the episode
            is too short to satisfy margin requirements.
        """
        if frame_indices is None:
            frame_indices = list(range(episode.st_frame, episode.ed_frame))

        if not frame_indices:
            return frame_indices

        n = len(frame_indices)
        start = self.left_margin
        end = n - self.right_margin

        if start >= end:
            return []

        return frame_indices[start:end]
