"""Filter base class and FilterChain for composable frame filtering."""

from __future__ import annotations

import logging
from abc import ABC
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..common.av_sync import video_to_action_indices
from ..common.constants import _MULTIMODAL_DATASET_NAMES
from ..common.episode import Episode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Filter priority -- enforced execution order inside FilterChain
# ---------------------------------------------------------------------------

FILTER_PRIORITY = {
    "static_window": 1,
    "reject": 0,
    "report": 0,  # legacy alias of "reject" (pre-rename filter_type)
    "static_frame": 1,
    "takeover": 2,
    "event_clip": 3,
    "angle_outlier": 4,
    "window_margin": 5,
}
"""Execution priority for each filter type (lower = earlier).

No matter what order the user passes filters in, :class:`FilterChain` always
sorts them by this priority before execution.  Rationale:

1. **RejectFilter** (0) -- cheapest check, can discard entire episodes early.
   (Formerly ``ReportFilter``; the ``"report"`` entry covers subclasses that
   still carry the pre-rename filter_type.)
2. **StaticFrameFilter** (1) -- narrows the frame set before expensive ops.
3. **TakeoverFilter** (2) -- segment-level slicing (creates sub-episodes).
4. **EventClipFilter** (3) -- segment-level slicing (creates sub-episodes).
5. **AngleOutlierFilter** (4) -- per-frame statistical outlier removal.
   Runs after slicing so statistics are computed per coherent segment.
6. **WindowMarginFilter** (5) -- exclude action boundary frames with insufficient
   history/future.  Must be last.
"""

# Type alias for the result of :meth:`BaseFilter.apply`.
# All filters return strictly increasing, duplicate-free absolute frame indices.
FilterResult = List[int]


# ---------------------------------------------------------------------------
# Filter type registry -- populated automatically by BaseFilter subclasses
# ---------------------------------------------------------------------------

_FILTER_TYPE_REGISTRY: Dict[str, type] = {}


def filter_class_for_type(filter_type: Optional[str]) -> Optional[type]:
    """Return the :class:`BaseFilter` subclass registered for *filter_type*.

    Used by the cache layer to ask each filter class which of its params
    define cache identity (:meth:`BaseFilter.cache_key_params`) without
    hardcoding per-filter knowledge outside the filter itself.
    """
    if not filter_type:
        return None
    if filter_type not in _FILTER_TYPE_REGISTRY:
        # Built-in filters register on import; trigger it for callers that
        # import only this module (e.g. the cache layer).
        import x2robot_dataset_v2.filters  # noqa: F401
    return _FILTER_TYPE_REGISTRY.get(filter_type)


def register_filter_type_alias(alias: str, cls: type) -> None:
    """Map an additional type string to *cls* (e.g. a pre-rename name)."""
    _FILTER_TYPE_REGISTRY.setdefault(alias, cls)


# ---------------------------------------------------------------------------
# BaseFilter
# ---------------------------------------------------------------------------


class BaseFilter(ABC):
    """Abstract base class for all frame / episode filters.

    Subclasses **must** define ``filter_type`` (a key in
    :data:`FILTER_PRIORITY`) and override ``apply_meta`` / ``apply_data``
    (slicing filters also ``slice_meta`` / ``slice_data``); ``apply`` and
    ``slice`` are the fixed A∘B combinators.

    The ``apply`` contract:

    * ``episode`` is an :class:`Episode` dataclass (immutable metadata).
    * ``frame_indices`` is either ``None`` (meaning "all frames in the
      episode") or a list of previously-selected frame indices.
    * Returns a (possibly shorter) list of frame/sample indices.  For
      multimodal JSONL chunks, the "frame" index is the sample index within
      the chunk.
    * Non-empty results must be strictly increasing, duplicate-free absolute
      frame indices in ``[episode.st_frame, episode.ed_frame)``.
    * Returning an empty list signals that the entire episode/chunk should be
      skipped.
    * Filter inputs and outputs always use video coordinates. Filters that
      read action rows or action-coordinate annotations must convert indices
      with ``action_indices_for_video()`` or ``video_indices_for_action()``.
    """

    filter_type: str = ""  # Subclass must override
    DEFAULT_INCLUDE_SOURCE_TYPES: Optional[Sequence[str]] = None
    guarantees_sorted_unique_output: bool = False
    """Whether this filter preserves the FilterResult ordering contract.

    Filters should set this to ``True`` only when ``apply()`` always returns
    strictly increasing, duplicate-free absolute frame indices whenever its
    input is also sorted and unique. Built-in filters declare this after local
    tests cover the guarantee. Custom filters default to ``False`` so the
    frame-index builder can validate their output at the boundary when needed.
    """

    CACHE_KEY_FIELDS: Tuple[str, ...] = ()
    """Names of ``to_config()`` params that define this filter's cache identity.

    The episode cache stores **post-slice** episode lists, so every param
    that changes what ``slice()``/``apply()`` bakes into the cached payload
    must be listed here (changing it must miss old caches).  Params NOT
    listed are deliberately excluded so unrelated config edits keep hitting
    existing caches.  Empty tuple = this filter does not contribute to cache
    identity at all.

    Override :meth:`cache_key_params` instead when inclusion is conditional
    (e.g. "only when non-default", to keep historical keys stable).
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        ftype = cls.__dict__.get("filter_type", "")
        if ftype:
            _FILTER_TYPE_REGISTRY.setdefault(ftype, cls)

    @classmethod
    def cache_key_params(
        cls, params: Mapping[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Project a ``to_config()`` params dict onto the cache-identity fields.

        Returns ``None`` when the filter does not participate in cache
        identity (``CACHE_KEY_FIELDS`` empty), else the sub-dict of *params*
        limited to those fields.  The cache layer calls this via
        :func:`filter_class_for_type`; it never inspects filter params
        directly.
        """
        if not cls.CACHE_KEY_FIELDS:
            return None
        return {f: params[f] for f in cls.CACHE_KEY_FIELDS if f in params}

    # Optional scope restrictions.  Set via ``set_scope()`` after construction.
    # When set, the filter only applies to matching episodes.
    _include_episode_types: Optional[frozenset] = None
    _include_task_names: Optional[frozenset] = None
    _include_source_types: Optional[frozenset] = None

    def set_scope(
        self,
        include_episode_types: Optional[Sequence[str]] = None,
        include_task_names: Optional[Sequence[str]] = None,
        include_source_types: Optional[Sequence[str]] = None,
    ) -> None:
        """Restrict this filter to episodes matching certain criteria.

        Parameters
        ----------
        include_episode_types:
            If provided, only episodes whose ``episode_type`` is in this set
            will be filtered (for example a multimodal dataset name).
        include_task_names:
            If provided, only episodes whose ``task_name`` is in this set
            will be filtered.
        include_source_types:
            If provided, only episodes whose ``source_type`` is in this set
            will be filtered (e.g. ``["action"]`` to skip multimodal).
        """
        if include_episode_types is not None:
            self._include_episode_types = _as_frozenset(include_episode_types)
        if include_task_names is not None:
            self._include_task_names = _as_frozenset(include_task_names)
        if include_source_types is not None:
            self._include_source_types = _as_frozenset(include_source_types)

    def _in_scope(self, episode: "Episode") -> bool:
        """Return True if this episode should be filtered."""
        include_source_types = self._effective_include_source_types()
        if include_source_types is not None:
            if _episode_source_type(episode) not in include_source_types:
                return False
        if self._include_episode_types is not None:
            if episode.episode_type not in self._include_episode_types:
                return False
        if self._include_task_names is not None:
            if episode.task_name not in self._include_task_names:
                return False
        return True

    def action_indices_for_video(
        self,
        episode: Episode,
        video_indices: Sequence[int],
    ) -> List[int]:
        """Convert canonical video-frame indices to action-row indices."""
        return video_to_action_indices(
            video_indices,
            int(episode.av_sync_lag),
        )

    def video_indices_for_action(
        self,
        episode: Episode,
        action_indices: Sequence[int],
    ) -> List[int]:
        """Convert action-row indices to canonical video-frame coordinates."""
        lag = int(episode.av_sync_lag)
        return [int(index) - lag for index in action_indices]

    # ------------------------------------------------------------------
    # Two-phase methods: A = checks that need only KB-sized metadata
    # (blacklists, captions, file existence); B = checks that must read
    # per-frame actions / video (frame counts, static frames, frame-list
    # processing).  The indexed entry points are still apply()/slice(),
    # running A then B internally, equivalent to before the split; the
    # streaming path runs only A via FilterChain.screen() before ingest
    # (unfit = not downloaded) and the full chain after — A runs twice
    # (KB-sized and cached), B takes the same path as indexed, so
    # equivalence needs no argument.
    # ------------------------------------------------------------------

    def apply_meta(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> Optional[FilterResult]:
        """Phase-A method: metadata-level check.  Default: nothing to say,
        pass through.

        Constraint: may read only KB-sized metadata (blacklist / caption /
        stat / container header), never per-frame actions or decoded video;
        a reject (returning ``[]``) must agree with the full chain — rather
        miss a reject and leave it to B than reject wrongly."""
        return frame_indices

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Phase-B method: data-level check / frame-list processing.  Default: pass through."""
        return frame_indices

    def slice_meta(self, episode: Episode) -> List[Episode]:
        """Phase-A method (slicing side): split sub-episodes by metadata
        (caption annotations etc.).  Default: no split."""
        return [episode]

    def slice_data(self, episode: Episode) -> List[Episode]:
        """Phase-B method (slicing side): slicing / re-checks that depend on
        data products (e.g. scene-change frames).  Default: untouched."""
        return [episode]

    def apply(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Filter *frame_indices* for *episode* (the A∘B composite entry).

        ``None`` means "all frames [st_frame, ed_frame)".  An empty list =
        reject the whole episode.  Subclasses no longer override this
        method; they override apply_meta / apply_data.  The composition
        order matches the pre-split check order (cheap first), behaviour
        equivalent."""
        out = self.apply_meta(episode, frame_indices)
        if out is not None and not out:
            return out                       # rejected in phase A
        return self.apply_data(episode, out)

    def slice(self, episode: Episode) -> List[Episode]:
        """Split one episode into sub-episodes (the A∘B composite entry).

        Each sub-episode:
        - Keeps the same path, st_frame, ed_frame (full video access)
        - Gets its own no_static_frames (filtered to segment range)
        - Gets iter_st=0, iter_ed=len(filtered_frames)
        """
        out: List[Episode] = []
        for sub in self.slice_meta(episode):
            out.extend(self.slice_data(sub))
        return out

    def to_config(self) -> dict:
        """Serialise filter params for diagnostics and cache-key selection.

        Returns a plain JSON-safe dict::

            {"type": "static_frame",
             "params": {"mode": "strict", "threshold": 0.004, ...},
             "scope_types": [...],   # only when set_scope() was called
             "scope_tasks": [...]}

        The default implementation introspects ``self.__dict__``, converting
        ``frozenset`` / ``set`` → sorted ``list`` and ``tuple`` → ``list``
        so the result is always JSON-serialisable and deterministic.

        Subclasses may override if they have non-trivial state.
        """
        params: dict = {}
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            if isinstance(v, (frozenset, set)):
                v = sorted(v)
            elif isinstance(v, tuple):
                v = list(v)
            params[k] = v

        result: dict = {"type": self.filter_type}
        if params:
            result["params"] = params

        # Scope fields are private but affect filtering results.
        include_source_types = self._effective_include_source_types()
        if include_source_types is not None:
            result["scope_source_types"] = sorted(include_source_types)
        if self._include_episode_types is not None:
            result["scope_types"] = sorted(self._include_episode_types)
        if self._include_task_names is not None:
            result["scope_tasks"] = sorted(self._include_task_names)

        return result

    def _effective_include_source_types(self) -> Optional[frozenset]:
        if self._include_source_types is not None:
            return self._include_source_types
        default = self.DEFAULT_INCLUDE_SOURCE_TYPES
        if default is None:
            return None
        return _as_frozenset(default)

    def __repr__(self) -> str:
        params = ", ".join(
            f"{k}={v!r}"
            for k, v in self.__dict__.items()
            if not k.startswith("_")
        )
        return f"{self.__class__.__name__}({params})"


# ---------------------------------------------------------------------------
# FilterChain
# ---------------------------------------------------------------------------


class FilterChain:
    """Ordered composition of multiple :class:`BaseFilter` instances.

    Regardless of the order filters are passed in, they are **always** sorted
    by :data:`FILTER_PRIORITY` before execution.  Filters with unknown
    ``filter_type`` are appended at the end (priority 999).

    Execution short-circuits as soon as any filter returns an empty result.

    Example::

        chain = FilterChain([
            EventClipFilter(min_length=5, max_length=61),
            RejectFilter(),
            StaticFrameFilter(threshold=0.004),
        ])
        # Actual execution order: Reject -> StaticFrame -> EventClip
        result = chain.apply(episode)
    """

    def __init__(self, filters: Sequence[BaseFilter]) -> None:
        self.filters: List[BaseFilter] = sorted(
            filters,
            key=lambda f: FILTER_PRIORITY.get(f.filter_type, 999),
        )
        self._validate_cross_filter_dependencies()

    def _validate_cross_filter_dependencies(self) -> None:
        """Surface implicit producer/consumer links between chain members.

        ``scene_change_frames`` is produced by StaticFrameFilter.slice_data()
        (when ``scene_change_dims`` is set) and consumed only by
        EventClipFilter.slice_data(). The link is carried by an Episode field, so
        an incomplete pairing never errors on its own -- it silently computes
        unused data. Warn at assembly time, where the misconfiguration is
        cheapest to see.
        """
        scene_producers = [
            f for f in self.filters
            if getattr(f, "scene_change_dims", None)
        ]
        has_event_consumer = any(
            f.filter_type == "event_clip" for f in self.filters
        )
        if scene_producers and not has_event_consumer:
            logger.warning(
                "FilterChain: scene_change_dims is configured on %s but the "
                "chain has no event_clip filter -- scene_change_frames will "
                "be computed and never consumed. Add an event_clip filter "
                "or drop scene_change_dims.",
                ", ".join(type(f).__name__ for f in scene_producers),
            )

    @property
    def guarantees_sorted_unique_output(self) -> bool:
        """True when every filter in the chain declares the output contract."""
        return all(
            bool(getattr(f, "guarantees_sorted_unique_output", False))
            for f in self.filters
        )

    def apply(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        """Run every filter in priority order.

        Parameters
        ----------
        episode:
            Episode metadata.
        frame_indices:
            Initial frame indices (``None`` = all frames in the episode).

        Returns
        -------
        FilterResult
            The final filtered result.  May be an empty list if any filter
            rejects the episode entirely.
        """
        result = frame_indices
        for f in self.filters:
            if not f._in_scope(episode):
                continue
            result = f.apply(episode, result)
            if not result:
                logger.debug(
                    "FilterChain: %s rejected episode %s",
                    f.__class__.__name__,
                    episode.path,
                )
                return result
        if result is None:
            return list(range(episode.st_frame, episode.ed_frame))
        return result

    def screen(self, episode: Episode) -> Optional[str]:
        """Phase-A reject reason, or ``None`` to pass (see :meth:`phase_a`)."""
        return self.phase_a(episode)[0]

    def phase_a(self, episode: Episode) -> Tuple[Optional[str], List[Episode]]:
        """Phase-A entry: metadata screening before streaming ingest.

        Runs only each filter's A method in chain order (apply_meta's reject
        decision + slice_meta's "no sub-episode at all = reject") without
        reading the episode's bulk data — the streaming scheduler calls it
        **before** downloading, and an unfit candidate is simply not
        ingested.

        Returns ``(None, subs)`` = pass (left to the full chain after
        ingest) with the sub-episodes phase A slices — in event mode one per
        event, the count the inventory pass extrapolates — or
        ``(reason, [])`` = reject.  Constraint (the same as apply_meta's):
        whatever is rejected here the full chain rejects too — A methods are
        a subset of the full checks; rather miss a reject than reject wrongly.

        The indexed path never calls this; its behaviour is unchanged.
        """
        for f in self.filters:
            if not f._in_scope(episode):
                continue
            out = f.apply_meta(episode, None)
            if out is not None and not out:
                return f"{f.__class__.__name__}.apply_meta", []
        subs: List[Episode] = [episode]
        for f in self.filters:
            nxt: List[Episode] = []
            for sub in subs:
                if not f._in_scope(sub):
                    nxt.append(sub)
                    continue
                nxt.extend(f.slice_meta(sub))
            subs = nxt
            if not subs:
                return f"{f.__class__.__name__}.slice_meta", []
        return None, subs

    def slice_and_apply(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> List[Tuple[Episode, FilterResult]]:
        """Two-phase processing: slice then filter.

        Phase 1 (slice): Run each filter's slice() in priority order.
                  Each filter may expand one episode into multiple sub-episodes.
        Phase 2 (apply): Run each filter's apply() on each sub-episode.

        Returns list of (sub_episode, filtered_frame_indices) pairs.
        Empty list if all sub-episodes are rejected.
        """
        # Phase 1: slice
        episodes: List[Episode] = [episode]
        for f in self.filters:
            next_episodes: List[Episode] = []
            for ep in episodes:
                if not f._in_scope(ep):
                    next_episodes.append(ep)
                    continue
                next_episodes.extend(f.slice(ep))
            episodes = next_episodes
            if not episodes:
                return []

        # Phase 2: apply filters to each sub-episode
        results: List[Tuple[Episode, FilterResult]] = []
        for ep in episodes:
            result = frame_indices
            for f in self.filters:
                if not f._in_scope(ep):
                    continue
                result = f.apply(ep, result)
                if not result:
                    logger.debug(
                        "FilterChain.slice_and_apply: %s rejected sub-episode %s",
                        f.__class__.__name__,
                        ep.path,
                    )
                    break
            if result is None:
                result = list(range(ep.st_frame, ep.ed_frame))
            if result:
                results.append((ep, result))

        return results

    def to_config(self) -> list:
        """Serialise all filters for diagnostics and cache-key selection.

        Returns a list of per-filter dicts (see :meth:`BaseFilter.to_config`)
        sorted by ``filter_type`` name for stable, order-independent output.
        """
        return sorted(
            [f.to_config() for f in self.filters],
            key=lambda d: d["type"],
        )

    def __repr__(self) -> str:
        names = [f.__class__.__name__ for f in self.filters]
        return f"FilterChain({' -> '.join(names)})"

    def __len__(self) -> int:
        return len(self.filters)


def _as_frozenset(values: Sequence[str]) -> frozenset:
    if isinstance(values, str):
        return frozenset([values])
    return frozenset(values)


def _episode_source_type(episode: Episode) -> str:
    source_type = getattr(episode, "source_type", None)
    if source_type:
        return str(source_type)
    if episode.episode_type in _MULTIMODAL_DATASET_NAMES:
        return "multimodal"
    return "action"
