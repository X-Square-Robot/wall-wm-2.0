"""TakeoverFilter -- include or exclude takeover segments."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import replace
from typing import List, Optional, Tuple

from ..common.episode import Episode
from .base_filter import BaseFilter, FilterResult

logger = logging.getLogger(__name__)

# a takeover segment whose remaining length after start_trim falls below this is dropped
_TAKEOVER_MIN_LEN = 10


class TakeoverFilter(BaseFilter):
    """Filter frames based on takeover annotations.

    Takeover segments are recorded in the episode's JSON file under the
    ``file_list`` key.  Entries whose key contains "接管" (Chinese for
    "takeover") are considered takeover segments, with values of the form
    ``"start_frame end_frame"``.

    Two operating modes:

    ``only`` (default)
        Keep **only** frames inside takeover segments, discard the rest.
    ``exclude``
        Remove frames that fall inside any takeover segment.

    If the :class:`Episode` is already marked as ``is_takeover_data=True``
    (i.e. the episode was pre-split into a takeover segment during data
    ingestion), the filter acts on the episode-level flag directly without
    re-parsing the JSON.

    ``only_if_present`` (mixed corpora)
        Episodes WITH takeover annotations are sliced into their takeover
        segments (like ``only``); episodes WITHOUT any annotation pass
        through untouched. Every takeover sub-episode carries
        ``context_st_frame`` = the parent's ``st_frame`` so the observation
        history can still reach the preceding autonomous (policy) frames --
        "the wrong part as context, the correction as target".

    Parameters
    ----------
    mode:
        ``"exclude"``, ``"only"`` or ``"only_if_present"``.
    annotated_name_regex:
        ``only_if_present`` only: an episode whose directory name does not
        match is assumed unannotated and passes through with NO file I/O
        (default ``"@TAKE_OVER_MODE@"``; ``None`` = inspect every episode).
    min_segment_frames:
        Takeover segments shorter than this (after ``start_trim_count``)
        are dropped (default 10).
    read_episode_json_file_list:
        Also look for ``file_list`` "接管" ranges in the episode's (large)
        action JSON when ``diversity.json`` has none (default True; set
        False on corpora whose annotated batches all carry
        ``diversity.json``).
    reject_unannotated_takeover:
        Fail closed for matching takeover names with no usable annotation.
        Non-matching ordinary episodes still pass in only_if_present mode.
    """

    filter_type = "takeover"
    DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)
    guarantees_sorted_unique_output = True
    MODES = ("exclude", "only", "only_if_present")

    @classmethod
    def cache_key_params(cls, params):
        # Preserve legacy cache identities; strict admission must never reuse
        # a cache built by the old pass-through-on-missing-annotation policy.
        return dict(params) if params.get("reject_unannotated_takeover") else None

    def __init__(
        self,
        mode: str = "only",
        annotated_name_regex: Optional[str] = "@TAKE_OVER_MODE@",
        min_segment_frames: int = _TAKEOVER_MIN_LEN,
        read_episode_json_file_list: bool = True,
        reject_unannotated_takeover: bool = False,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        self.annotated_name_regex = annotated_name_regex
        self.min_segment_frames = int(min_segment_frames)
        self.read_episode_json_file_list = bool(read_episode_json_file_list)
        self.reject_unannotated_takeover = bool(reject_unannotated_takeover)
        self._annotated_re = (
            re.compile(annotated_name_regex) if annotated_name_regex else None
        )

    def to_config(self) -> dict:
        result = super().to_config()
        result.get("params", {}).pop("_annotated_re", None)
        return result

    def _maybe_annotated(self, episode: Episode) -> bool:
        """Cheap name gate for ``only_if_present``: skip all file I/O for
        episodes that cannot be takeover recordings."""
        if self.mode != "only_if_present" or self._annotated_re is None:
            return True
        return bool(self._annotated_re.search(os.path.basename(episode.path)))

    # --------------------------------------------------------------------- #
    # Slice interface (episode splitting)
    # --------------------------------------------------------------------- #

    def slice_data(self, episode: Episode) -> List[Episode]:
        """Split episode into takeover sub-episodes.

        - If ``is_takeover_data`` is True: already a segment, return as-is.
        - If mode is ``"exclude"``: no slicing needed (frame masking only).
        - If mode is ``"only"``: parse takeover ranges and create sub-episodes.
        """
        # Already a takeover segment -- no further splitting needed
        if episode.is_takeover_data:
            return [episode]

        # Exclude mode: slicing not needed, apply() handles frame masking
        if self.mode == "exclude":
            return [episode]

        # only / only_if_present: split into takeover sub-episodes
        takeover_ranges = (
            self._load_takeover_ranges(episode)
            if self._maybe_annotated(episode)
            else []
        )
        if not takeover_ranges:
            if self.reject_unannotated_takeover and self._maybe_annotated(episode):
                return []
            # only: nothing to keep; only_if_present: an unannotated episode
            # is ordinary data and passes through untouched.
            return [episode] if self.mode == "only_if_present" else []
        parent_context = (
            int(episode.context_st_frame)
            if getattr(episode, "context_st_frame", None) is not None
            else int(episode.st_frame)
        )

        nsf = episode.no_static_frames
        sub_episodes: List[Episode] = []
        for seg_start, seg_end in takeover_ranges:
            seg_start = max(seg_start, episode.st_frame)
            seg_end = min(seg_end, episode.ed_frame)
            if self.reject_unannotated_takeover and seg_end - seg_start < self.min_segment_frames:
                continue
            if nsf is not None:
                # Static frames already computed upstream -- intersect with seg.
                seg_frames = [f for f in nsf if seg_start <= f < seg_end]
                if not seg_frames:
                    continue
                sub_no_static = seg_frames
                sub_num = len(seg_frames)
            else:
                # Leave no_static_frames unset (None) so a downstream
                # StaticFrameFilter can still compute static removal *within*
                # this segment. Pre-filling it with the full range would make
                # StaticFrameFilter.apply() hit its "already computed" fast path
                # and skip static removal entirely.
                if seg_end <= seg_start:
                    continue
                sub_no_static = None
                sub_num = seg_end - seg_start

            # Narrow st_frame/ed_frame to the segment bounds. The fast path in
            # apply() treats an is_takeover_data episode as "all frames are
            # takeover" and returns range(st_frame, ed_frame); without tightening
            # the bounds here the sub-episode would still span the whole parent.
            sub_ep = replace(
                episode,
                st_frame=seg_start,
                ed_frame=seg_end,
                no_static_frames=sub_no_static,
                num_frames=sub_num,
                iter_st=0,
                iter_ed=None,
                is_takeover_data=True,
                context_st_frame=parent_context,
            )
            sub_episodes.append(sub_ep)

        return sub_episodes

    # --------------------------------------------------------------------- #
    # Core interface
    # --------------------------------------------------------------------- #

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Filter frames based on takeover annotations.

        Parameters
        ----------
        episode:
            Episode metadata.
        frame_indices:
            Incoming frame indices.  ``None`` -> all frames in the episode.

        Returns
        -------
        List[int]
            Filtered frame indices.
        """
        if frame_indices is None:
            frame_indices = list(range(episode.st_frame, episode.ed_frame))

        if not frame_indices:
            return frame_indices

        # ---- Fast path: episode-level takeover flag ----
        # If the episode was pre-split (by slice() or during ingestion),
        # decide purely based on the ``is_takeover_data`` flag.
        if episode.is_takeover_data:
            if self.mode in ("only", "only_if_present"):
                return frame_indices  # Keep everything -- it's all takeover
            else:
                return []  # Exclude everything

        # Episode is NOT a takeover episode.
        # Try to find takeover segments in the JSON to do frame-level filtering.
        takeover_ranges = (
            self._load_takeover_ranges(episode)
            if self._maybe_annotated(episode)
            else []
        )

        if not takeover_ranges:
            if self.reject_unannotated_takeover and self._maybe_annotated(episode):
                return []
            # No takeover annotation found at all.
            if self.mode == "only":
                return []  # Nothing to keep
            else:
                return frame_indices  # Nothing to exclude / ordinary data

        return self._filter_by_ranges(frame_indices, takeover_ranges)

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _load_takeover_ranges(self, episode: Episode) -> List[Tuple[int, int]]:
        """Parse takeover segments for an episode.

        Resolution order (mirrors v1 ``wallx_processor``):

        1. Episode JSON ``file_list`` -- legacy data, entries whose key
           contains "接管" with value ``"start end"``.
        2. Fallback to ``diversity.json`` (or ``diversity.before_correction
           .json``) ``take_over`` field -- newer TAKE_OVER_MODE batches have no
           ``file_list``; takeover ranges live there, keyed by ``"start end"``
           with ``mode_type == "接管"``.

        These controller annotations use action-row coordinates. Returned
        ranges are converted to canonical video coordinates (end exclusive).
        """
        ep_name = os.path.basename(episode.path)
        json_path = os.path.join(episode.path, f"{ep_name}.json")

        # diversity.json is small and holds the ranges; the episode JSON
        # (tens of MB) is only opened for ``file_list`` annotations when
        # nothing was found there -- and then through the process-wide
        # shared loader, so a probe that already parsed it does not reload.
        segments: List[Tuple[int, int]] = self._load_from_diversity(episode.path)
        if segments or not self.read_episode_json_file_list:
            return [
                tuple(self.video_indices_for_action(episode, segment))
                for segment in segments
            ]
        from ._episode_meta import load_episode_json
        raw = load_episode_json(json_path) or {}

        file_list = raw.get("file_list", {})
        for key, value in file_list.items():
            if "接管" in key:  # Chinese for "takeover"
                try:
                    parts = str(value).split()
                    start_frame, end_frame = int(parts[0]), int(parts[1])
                    segments.append((start_frame, end_frame))
                except (ValueError, IndexError):
                    logger.warning(
                        "TakeoverFilter: cannot parse takeover segment %r: %r",
                        key,
                        value,
                    )

        return [
            tuple(self.video_indices_for_action(episode, segment))
            for segment in segments
        ]

    def _load_from_diversity(self, ep_path: str) -> List[Tuple[int, int]]:
        """Parse ``mode_type == "接管"`` ranges from ``diversity*.json``.

        Also honours per-segment ``take_over_trim[seg].start_trim_count``: the
        leading frames are dropped from the segment start. This trims the
        hardware gripper auto-close transient that occurs at the policy->takeover
        switch (uncommanded gripper motion that should not enter training). A
        segment whose remaining length falls below ``_TAKEOVER_MIN_LEN`` is
        dropped.
        """
        candidates = [
            os.path.join(ep_path, "diversity.json"),
            os.path.join(ep_path, "diversity.before_correction.json"),
        ]
        diversity_path = next((c for c in candidates if os.path.isfile(c)), None)
        if diversity_path is None:
            return []

        try:
            with open(diversity_path, "r", encoding="utf-8") as f:
                diversity_data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("TakeoverFilter: cannot read %s: %s", diversity_path, e)
            return []

        trims = diversity_data.get("take_over_trim", {})
        segments: List[Tuple[int, int]] = []
        for seg_key, seg_meta in diversity_data.get("take_over", {}).items():
            if not isinstance(seg_meta, dict) or seg_meta.get("mode_type") != "接管":
                continue
            try:
                parts = str(seg_key).split()
                start_frame, end_frame = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                logger.warning(
                    "TakeoverFilter: cannot parse diversity takeover segment "
                    "%r in %s",
                    seg_key,
                    diversity_path,
                )
                continue
            trim_meta = trims.get(seg_key, {})
            trim = (
                int(trim_meta.get("start_trim_count", 0))
                if isinstance(trim_meta, dict)
                else 0
            )
            start_frame += max(0, trim)
            if end_frame - start_frame >= self.min_segment_frames:
                segments.append((start_frame, end_frame))
        return segments

    def _filter_by_ranges(
        self,
        frame_indices: List[int],
        takeover_ranges: List[Tuple[int, int]],
    ) -> List[int]:
        """Include or exclude frames falling inside takeover ranges.

        Parameters
        ----------
        frame_indices:
            Candidate frame indices.
        takeover_ranges:
            List of ``(start, end)`` where *end* is exclusive.

        Returns
        -------
        List[int]
            Filtered frame indices.
        """
        # Build a set of takeover frames for O(1) lookup
        takeover_set = set()
        for start, end in takeover_ranges:
            takeover_set.update(range(start, end))

        if self.mode == "only":
            return [i for i in frame_indices if i in takeover_set]
        else:  # exclude
            return [i for i in frame_indices if i not in takeover_set]
