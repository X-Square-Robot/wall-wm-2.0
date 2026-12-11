"""EventClipFilter -- slice episodes into per-event sub-episodes.

v1 reference: ``vg_processor._process_episode_event_level``.

In slice mode (the path used by ``FilterChain.slice_and_apply``), each
annotated event becomes its own sub-episode carrying ``event_bounds`` and
``event_caption_source``.  Caption *text* resolution (distribute field
weighting, CFG drop, normalization) is deferred to ``VGTextProcessor`` at
``__getitem__`` time; this filter decides *which events become samples*:

- ``hq_caption=False`` (default, LQ mode): ``distribute`` events take
  priority; ``subtask_generation`` is used only when ``distribute`` is
  empty (and not disabled via ``no_subtask_generation``).  When neither
  exists, a whole-episode sub-episode is emitted with the plain
  ``instruction`` as caption source (v1 fallback).
- ``hq_caption=True``: only ``human_segment_caption`` / ``action_caption``
  events are used -- both sources independently, so the same frame range
  may yield two sub-episodes with different captions (v1 intended
  behavior).  No instruction fallback.
- Single-word LQ captions are dropped (HQ captions are human-annotated and
  kept even when single-word).  Dict-valued captions (Action100M
  ``distribute`` fields) always pass; field selection happens at sample
  time.
- Events with fewer than ``(min_clip_length - 1) * skip_interval + 1``
  valid frames (after intersecting ``no_static_frames``) are dropped --
  they cannot produce a ``min_clip_length``-frame clip.
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

from ..common.caption_utils import (
    HQ_CAPTION_KEYS,
    load_event_instruction_info,
    normalize_caption_text,
    validate_structured_instruction_path,
)
from ..common.episode import Episode
from .base_filter import BaseFilter, FilterResult

logger = logging.getLogger(__name__)


class EventClipFilter(BaseFilter):
    """Slice episodes into per-event sub-episodes (see module docstring).

    Parameters
    ----------
    min_clip_length:
        Minimum clip length in *sampled* frames (default ``5``).  Together
        with ``skip_interval`` this defines the raw-frame threshold
        ``(min_clip_length - 1) * skip_interval + 1``.  Must match the
        ``event_window`` strategy params.
    skip_interval:
        Raw-frame subsampling interval used by the ``event_window`` strategy
        (default ``2``).
    hq_caption:
        Use HQ caption sources only (``human_segment_caption`` /
        ``action_caption``).  Default ``False`` = LQ mode.
    no_subtask_generation:
        In LQ mode, never fall back to ``subtask_generation`` events.
    instruction_path:
        Optional list of instruction-file path templates (v1
        ``config.instruction_path``), formatted with ``{robot_id}``,
        ``{topic_id}``, ``{topic_path}``.  Files are keyed by episode
        basename.  Earlier templates take precedence.  When unset, falls
        back to ``<topic>/instruction.json`` and the episode's own JSON.
    min_length:
        Deprecated raw-frame threshold override (pre-v1-parity behavior).
        When set, it is used directly instead of the derived
        ``(min_clip_length - 1) * skip_interval + 1``.
    instruction_fallback:
        LQ mode only: an episode whose caption file has no usable event
        source becomes ONE whole-episode sub-episode captioned with its
        plain ``instruction`` (v1 parity, default ``True``). ``False``
        yields nothing for it, so the corpus is exactly the annotated events.
    """

    filter_type = "event_clip"
    DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)
    guarantees_sorted_unique_output = True

    @classmethod
    def cache_key_params(cls, params):
        """Cache identity: ALL params.

        Slicing defines the cached payload structure (one sub-episode per
        event, with ``event_bounds``/``event_caption_source``), and every
        constructor param -- caption source selection, length thresholds,
        instruction file locations -- changes which sub-episodes exist.
        """
        return dict(params)

    def __init__(
        self,
        min_clip_length: int = 5,
        skip_interval: int = 2,
        hq_caption: bool = False,
        no_subtask_generation: bool = False,
        instruction_path: Any = None,  # flat list (legacy) or {"hq": [...], "lq": [...]}
        caption_sources: Optional[Dict[str, List[Any]]] = None,
        min_length: Optional[int] = None,
        instruction_fallback: bool = True,
    ) -> None:
        self.min_clip_length = int(min_clip_length)
        self.skip_interval = int(skip_interval)
        self.hq_caption = bool(hq_caption)
        self.no_subtask_generation = bool(no_subtask_generation)
        # Validate eagerly
        validate_structured_instruction_path(instruction_path)
        self.instruction_path = instruction_path
        # Config-driven caption field priority, per quality tier:
        # ``{"hq": [...], "lq": [...]}``. A flat list of field names is
        # first-win (single source); a list of groups
        # (``[[aug_field, plain_field], ...]``) emits every group, first-win
        # within each group. See ``_select_event_sources``. When None, the
        # legacy hardcoded HQ/LQ keys are used.
        self.caption_sources = caption_sources
        self.instruction_fallback = bool(instruction_fallback)
        if min_length is not None:
            self.min_required = int(min_length)
        else:
            self.min_required = (self.min_clip_length - 1) * self.skip_interval + 1

    # --------------------------------------------------------------------- #
    # Per-episode policy resolution
    # --------------------------------------------------------------------- #

    def _effective_flags(self, episode: Episode) -> Tuple[bool, bool]:
        """Resolve ``(hq_caption, no_subtask_generation)`` for this episode.

        A per-episode value (from the YAML source, via ``Episode``) overrides
        the filter's constructor default; ``None`` means "unset -> use the
        filter default". This is how v1's per-topic ``hq_caption`` /
        ``no_subtask_generation`` flags reach event selection.
        """
        hq = (
            self.hq_caption
            if episode.hq_caption is None
            else bool(episode.hq_caption)
        )
        no_subtask = (
            self.no_subtask_generation
            if episode.no_subtask_generation is None
            else bool(episode.no_subtask_generation)
        )
        return hq, no_subtask

    # --------------------------------------------------------------------- #
    # Slice interface (episode splitting)
    # --------------------------------------------------------------------- #

    def slice_meta(self, episode: Episode) -> List[Episode]:
        """Phase-A method: slice events by caption annotations (reads only the KB-sized caption JSON).

        Mirrors v1 ``_process_episode_event_level``:

        - HQ mode: one sub-episode per event per HQ source.
        - LQ mode: ``distribute`` if non-empty else ``subtask_generation``;
          whole-episode ``instruction`` fallback when no event source exists
          (``instruction_fallback``, default on).
        - Returns ``[]`` (reject) when nothing usable is found.

        Scene-change frame dropping (a StaticFrameFilter B product) is not
        done here; ``slice_data`` re-checks each sliced sub-episode — the
        composite entry slice() chains the two, equivalent per episode to
        the pre-split behaviour (static priority 1 < 3, so scene frames are
        already stamped on the episode before this filter runs).

        Streaming phase-A sentinel: ``ed_frame <= st_frame`` means the frame
        count is unknown (the MB-sized metadata json is unavailable before
        ingest) — event frame lists follow the caption ranges as given and
        min_clip is judged conservatively by range span; real truncation /
        static frames are left to phase B (the indexed path always knows
        ed_frame and never takes this branch)."""
        hq, no_subtask = self._effective_flags(episode)
        instruction_info = self._load_instruction_info(episode, hq)
        if instruction_info is None:
            return []

        event_sources = self._select_event_sources(
            instruction_info, hq, no_subtask
        )

        nsf = episode.no_static_frames
        length_unknown = episode.ed_frame <= episode.st_frame
        sub_episodes: List[Episode] = []

        for source_key, events, is_hq in event_sources:
            for event_index, caption in events.items():
                if isinstance(caption, str):
                    normalized = normalize_caption_text(caption)
                    # HQ captions are human-annotated: keep even single-word.
                    # LQ single-word captions carry no signal -> drop event.
                    # NOTE v1 parity: "word" = whitespace token, so an
                    # unsegmented CJK caption counts as one word and is
                    # dropped -- same as v1.
                    if not is_hq and normalized and len(normalized.split()) == 1:
                        continue

                bounds = self._parse_event_index(event_index)
                if bounds is None:
                    continue
                start_idx, end_idx = bounds

                if nsf is not None:
                    # nsf is sorted (guarantees_sorted_unique_output).
                    filtered = nsf[
                        bisect.bisect_left(nsf, start_idx):
                        bisect.bisect_left(nsf, end_idx)
                    ]
                elif length_unknown:
                    # a span too short means too few real frames
                    # (conservative); long enough is not materialised — a
                    # dirty label like "0 999999999" as a list would OOM,
                    # screen only checks existence
                    if end_idx - start_idx < self.min_required:
                        continue
                    filtered = None
                else:
                    filtered = list(
                        range(
                            max(start_idx, episode.st_frame),
                            min(end_idx, episode.ed_frame),
                        )
                    )

                if filtered is not None and len(filtered) < self.min_required:
                    continue

                sub_episodes.append(
                    replace(
                        episode,
                        no_static_frames=filtered,
                        num_frames=(len(filtered) if filtered is not None
                                    else end_idx - start_idx),
                        iter_st=0,
                        iter_ed=None,
                        event_bounds=[start_idx, end_idx],
                        event_caption_source=source_key,
                        # Stamp the resolved tier so sample-time resolution
                        # loads the same instruction partition without having
                        # to infer it from the source-field name (a
                        # caption_sources field may not be a legacy HQ key).
                        hq_caption=is_hq,
                    )
                )

        if event_sources:
            return sub_episodes

        # ---- v1 fallback: whole-episode plain instruction (LQ mode only) ----
        if hq or not self.instruction_fallback:
            return []

        caption = instruction_info.get("instruction")
        if caption is None and episode.instruction:
            caption = episode.instruction
        if caption is None:
            return []
        if isinstance(caption, str):
            normalized = normalize_caption_text(caption)
            if not normalized:
                return []
            if len(normalized.split()) == 1:
                return []

        if length_unknown:
            # unknown length: pass to the full chain; under the sentinel
            # range(0,0)=[] against min_required would wrongly kill episodes
            # that pass (the caption text check already ran above, both
            # phases share it)
            filtered = None
        else:
            filtered = (
                list(nsf)
                if nsf is not None
                else list(range(episode.st_frame, episode.ed_frame))
            )
            if len(filtered) < self.min_required:
                return []

        return [
            replace(
                episode,
                no_static_frames=filtered,
                num_frames=(len(filtered) if filtered is not None else
                            max(0, episode.ed_frame - episode.st_frame)),
                iter_st=0,
                iter_ed=None,
                event_bounds=[episode.st_frame, episode.ed_frame],
                event_caption_source="instruction",
            )
        ]

    def slice_data(self, episode: Episode) -> List[Episode]:
        """Phase-B method: scene-change re-check (v1 remove_scene_changes
        semantics).

        Scene frames are computed by StaticFrameFilter (phase B, reads
        per-frame actions) and stamped on the episode; an event range
        [start, end) containing any scene frame drops that sub-episode.  An
        instruction-fallback sub-episode has event_bounds = [st_frame,
        ed_frame), so the same containment rule equals the pre-split "reject
        whole"."""
        scene_change = sorted(set(episode.scene_change_frames or []))
        if not scene_change or not episode.event_bounds:
            return [episode]
        start_idx, end_idx = episode.event_bounds
        lo = bisect.bisect_left(scene_change, int(start_idx))
        if lo < len(scene_change) and scene_change[lo] < int(end_idx):
            return []
        return [episode]

    # --------------------------------------------------------------------- #
    # Core interface
    # --------------------------------------------------------------------- #

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Return frame indices that fall within annotated events.

        Pre-split sub-episodes (``event_bounds`` set by :meth:`slice`) take a
        fast path: the incoming frames (or the sub-episode's own
        ``no_static_frames``) are restricted to the recorded bounds, so
        phase 2 of ``slice_and_apply`` cannot widen a sub-episode back to the
        union of all events.

        For unsliced episodes this is the legacy union mode: all frames
        covered by any event from the selected sources.
        """
        # ---- Fast path: pre-split sub-episode ----
        if episode.event_bounds is not None:
            lo, hi = int(episode.event_bounds[0]), int(episode.event_bounds[1])
            if frame_indices is not None:
                base = frame_indices
            elif episode.no_static_frames is not None:
                base = episode.no_static_frames
            else:
                base = list(range(episode.st_frame, episode.ed_frame))
            return [f for f in base if lo <= f < hi]

        hq, no_subtask = self._effective_flags(episode)
        instruction_info = self._load_instruction_info(episode, hq)
        if instruction_info is None:
            return []

        valid_set: Optional[set] = None
        if frame_indices is not None:
            valid_set = set(frame_indices)

        event_sources = self._select_event_sources(
            instruction_info, hq, no_subtask
        )

        event_frames: List[int] = []
        for _source_key, events, _is_hq in event_sources:
            for event_index, _caption in events.items():
                frames = self._frames_from_event(episode, event_index, valid_set)
                event_frames.extend(frames)

        if not event_sources:
            # Fallback: plain instruction -> keep all frames (pass-through).
            if hq:
                return []
            instruction_text = instruction_info.get("instruction", "")
            if not instruction_text and episode.instruction:
                instruction_text = episode.instruction

            if instruction_text:
                all_frames = list(range(episode.st_frame, episode.ed_frame))
                if valid_set is not None:
                    all_frames = [f for f in all_frames if f in valid_set]
                if len(all_frames) < self.min_required:
                    return []
                return all_frames

            return []

        result = sorted(set(event_frames))
        if valid_set is not None:
            result = [f for f in result if f in valid_set]
        return result

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _select_event_sources(
        self,
        instruction_info: Dict[str, Any],
        hq_caption: bool,
        no_subtask_generation: bool,
    ) -> List[Tuple[str, Dict[str, Any], bool]]:
        """Return ``[(source_key, events_dict, is_hq), ...]``.

        When ``caption_sources`` is configured, the tier is picked by
        *hq_caption* and its entry list is read in one of two shapes:

        * **Flat** (``[field, ...]``, every entry a ``str``): first-win --
          the FIRST non-empty field is returned as the single source.
        * **Grouped** (any entry is a ``list``): every top-level entry is a
          group; each group contributes its FIRST non-empty field, and ALL
          groups are emitted independently (a bare ``str`` entry is a
          one-field group). ``[[action_caption_aug, action_caption], ...]``
          therefore means "use every annotation kind, preferring the
          paraphrase list over the plain string within a kind".

        An empty result means "no source in this tier" -- callers then
        consider the instruction fallback.

        Legacy (``caption_sources`` is None) preserves v1 exactly --
        HQ mode: every non-empty HQ source (independently);
        LQ mode: ``distribute`` if non-empty, else ``subtask_generation``.
        """
        sources: List[Tuple[str, Dict[str, Any], bool]] = []

        if self.caption_sources is not None:
            tier = "hq" if hq_caption else "lq"
            entries = list(self.caption_sources.get(tier, []) or [])
            grouped = any(isinstance(e, (list, tuple)) for e in entries)
            for entry in entries:
                group = list(entry) if isinstance(entry, (list, tuple)) else [entry]
                for field in group:
                    events = instruction_info.get(field)
                    if events and isinstance(events, dict):
                        sources.append((str(field), events, hq_caption))
                        break
                if sources and not grouped:
                    break
            return sources

        if hq_caption:
            for hq_key in HQ_CAPTION_KEYS:
                events = instruction_info.get(hq_key)
                if events and isinstance(events, dict):
                    sources.append((hq_key, events, True))
            return sources

        events = instruction_info.get("distribute")
        if events and isinstance(events, dict):
            sources.append(("distribute", events, False))
            return sources
        if not no_subtask_generation:
            events = instruction_info.get("subtask_generation")
            if events and isinstance(events, dict):
                sources.append(("subtask_generation", events, False))
        return sources

    @staticmethod
    def _parse_event_index(event_index: str) -> Optional[Tuple[int, int]]:
        """Parse a ``"start end"`` event key; ``None`` when malformed."""
        try:
            parts = str(event_index).strip().split()
            return int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            logger.warning(
                "EventClipFilter: cannot parse event index %r", event_index
            )
            return None

    def _load_instruction_info(
        self, episode: Episode, hq_caption: bool
    ) -> Optional[dict]:
        """Load instruction annotations (shared with VGTextProcessor).

        ``hq_caption`` selects the v1 template partition (HQ topics read only
        the first template; LQ topics read the rest).
        """
        return load_event_instruction_info(
            episode,
            instruction_path=self.instruction_path,
            hq_caption=hq_caption,
        )

    def _frames_from_event(
        self,
        episode: Episode,
        event_index: str,
        valid_set: Optional[set],
    ) -> List[int]:
        """Return frame indices for a single annotated event (union mode)."""
        bounds = self._parse_event_index(event_index)
        if bounds is None:
            return []
        start_idx, end_idx = bounds

        if end_idx - start_idx < self.min_required:
            return []

        frames = list(
            range(
                max(start_idx, episode.st_frame),
                min(end_idx, episode.ed_frame),
            )
        )

        if valid_set is not None:
            frames = [f for f in frames if f in valid_set]
            if len(frames) < self.min_required:
                return []

        return frames
