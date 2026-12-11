"""WindowStrategy -- pluggable frame-index computation for multi-frame output.

Different training scenarios need different frame-index patterns relative to
a given anchor frame:

- **FixedWindow**: deterministic history + future window (VLA / VG).
- **ActionChunk**: history length equals action chunk size.
- **RTC**: random sampling within the previous action chunk range.

All strategies share a common post-processing step (e.g. 4n+1 alignment)
implemented in the base class.

Usage
-----
Instantiate via the registry + factory::

    cfg = {"type": "fixed_window", "params": {"history_length": 2, "future_length": 8}}
    strategy = WindowStrategy.from_config(cfg)
    indices = strategy.compute(episode, frame_idx=58)

Custom strategies can be registered with ``@register_strategy("name")``.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from bisect import bisect_left
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np

from x2robot_dataset_v2.common.episode import Episode

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

STRATEGY_REGISTRY: Dict[str, Type["WindowStrategy"]] = {}


def register_strategy(name: str):
    """Class decorator that registers a strategy under *name*.

    Example::

        @register_strategy("my_strategy")
        class MyStrategy(WindowStrategy):
            ...
    """

    def decorator(cls: Type["WindowStrategy"]) -> Type["WindowStrategy"]:
        if name in STRATEGY_REGISTRY:
            raise ValueError(
                f"Strategy '{name}' is already registered by {STRATEGY_REGISTRY[name].__name__}"
            )
        STRATEGY_REGISTRY[name] = cls
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class WindowStrategy(ABC):
    """Abstract base for frame-index computation strategies.

    Subclasses implement :meth:`_compute_raw` which returns raw frame indices.
    The public :meth:`compute` method wraps it with optional post-processing
    (e.g. 4n+1 alignment for vision-encoder grid constraints).

    Parameters
    ----------
    params:
        Strategy-specific hyper-parameters (from ``cfg["params"]``).
    post_process:
        Post-processing options.  Currently supported keys:

        - ``frame_align_to`` (int): Pad the index list so that its length
          equals ``k * frame_align_to + 1`` for some integer *k*.  Set to 0
          (default) to disable.
    """

    single_anchor: bool = False
    """When True, frame-index construction keeps exactly ONE trainable anchor
    per (sub-)episode instead of one per valid frame.  Used by strategies whose
    window covers the whole episode (e.g. ``event_window``), where per-frame
    anchors would yield near-duplicate samples."""

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        post_process: Optional[Dict[str, Any]] = None,
        *,
        action_horizon: int = 0,
        action_horizon_ar: int = 0,
        obs_horizon: int = 1,
        left_padding: bool = True,
        right_padding: bool = True,
    ) -> None:
        self.params = params or {}
        self.frame_align_to: int = (post_process or {}).get("frame_align_to", 0)

        # Action / observation window params — read by ActionProcessor & Epilogue
        self.action_horizon = action_horizon
        self.action_horizon_ar = action_horizon_ar
        self.obs_horizon = obs_horizon

        # Padding policy — read by ActionProcessor instead of its own params
        self.left_padding = left_padding
        self.right_padding = right_padding

    # ------------------------------------------------------------------
    # Margin API (used by frame-index construction to trim trainable anchors)
    # ------------------------------------------------------------------

    @property
    def left_margin(self) -> int:
        """Frames needed before the anchor for this strategy.

        Subclasses override to return the correct value based on their
        ``params``.  Default is 0 (no history required).
        """
        return 0

    @property
    def right_margin(self) -> int:
        """Frames needed after the anchor for this strategy.

        Default covers at least ``action_horizon`` future steps.
        Subclasses override when they also require visual future frames.
        """
        return self.action_horizon

    @property
    def required_margins(self) -> tuple:
        """Return ``(left_margin, right_margin)`` accounting for padding policy.

        A side where padding is *allowed* contributes 0 — boundary frames
        will be padded rather than filtered.  A side where padding is
        *disabled* returns the full margin so that
            frame-index construction can remove those anchor positions while
            preserving the full filtered context list.

        Used by frame-index construction to trim trainable anchors when needed.
        """
        lm = self.left_margin if not self.left_padding else 0
        rm = self.right_margin if not self.right_padding else 0
        return lm, rm

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _compute_raw(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        """Return raw frame indices ``[history..., current, future...]``.

        Implementations must handle boundary clamping (anchor near the start
        or end of the episode) by clamping to ``episode.st_frame`` /
        ``episode.ed_frame - 1``.

        ``rng`` is the per-sample deterministic RNG (``data["_rng"]``);
        stochastic strategies must draw from it (falling back to the module
        ``random`` when ``None``) so that samples stay reproducible.

        NOTE: accepting ``rng`` is part of the required signature. Custom
        strategies written against the pre-rng interface must add the
        parameter (``rng: Optional[random.Random] = None``).
        """
        ...

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute frame indices for the given anchor, with post-processing.

        Parameters
        ----------
        rng:
            Per-sample deterministic RNG forwarded to stochastic strategies.

        Returns
        -------
        dict
            ``"all_indices"``
                1-D int array of all frame indices to decode, in temporal order.
            ``"history_indices"``
                1-D int array of history frame indices (before the anchor).
            ``"current_index"``
                Scalar int -- the anchor frame index.
            ``"future_indices"``
                1-D int array of future frame indices (after the anchor).
        """
        raw = self._compute_raw(episode, frame_idx, rng=rng)
        anchor_pos = self._anchor_position(episode, frame_idx, raw)

        # Post-process: 4n+1 alignment (pad with last frame)
        # Target length is the smallest value >= len(raw) of the form k*n+1.
        if self.frame_align_to > 0 and len(raw) > 0:
            n = self.frame_align_to
            remainder = (len(raw) - 1) % n
            if remainder != 0:
                target_len = len(raw) + (n - remainder)
                raw.extend([raw[-1]] * (target_len - len(raw)))

        return self._split_indices(raw, frame_idx, anchor_pos=anchor_pos)

    def compute_flat(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        """Convenience: return a flat list of all frame indices (temporal order).

        This is the simplest interface for callers that do not need the
        history/current/future split.
        """
        result = self.compute(episode, frame_idx, rng=rng)
        return result["all_indices"].tolist()

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @staticmethod
    def from_config(
        cfg: Dict[str, Any],
        window_config: Optional[Any] = None,
    ) -> "WindowStrategy":
        """Construct a strategy instance from a YAML-style config dict.

        Parameters
        ----------
        cfg:
            Strategy-specific config with ``type``, ``params``,
            ``post_process`` keys.
        window_config:
            Optional :class:`~x2robot_dataset_v2.common.window_config.WindowConfig`.
            When provided, ``action_horizon``, ``action_horizon_ar``, and
            ``obs_horizon`` are read from it and attached to the strategy
            so downstream processors (ActionProcessor, Epilogue) can
            access them.
        """
        strategy_type = cfg.get("type", "fixed_window")
        if strategy_type not in STRATEGY_REGISTRY:
            raise KeyError(
                f"Unknown strategy type '{strategy_type}'. "
                f"Available: {list(STRATEGY_REGISTRY.keys())}"
            )
        # Extract action/obs/padding params from window_config if available
        action_kw: Dict[str, Any] = {}
        if window_config is not None:
            action_kw["action_horizon"] = getattr(window_config, "action_horizon", 0)
            action_kw["action_horizon_ar"] = getattr(
                window_config, "action_horizon_ar", 0
            )
            action_kw["obs_horizon"] = getattr(window_config, "obs_horizon", 1)
            action_kw["left_padding"] = getattr(window_config, "left_padding", True)
            action_kw["right_padding"] = getattr(window_config, "right_padding", True)

        cls_obj = STRATEGY_REGISTRY[strategy_type]
        return cls_obj(
            params=cfg.get("params", {}),
            post_process=cfg.get("post_process", {}),
            **action_kw,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _anchor_position(
        self,
        episode: Episode,
        frame_idx: int,
        indices: List[int],
    ) -> int:
        """Return the current-frame position in ``indices``.

        Subclasses that clamp/pad history should override this.  The fallback
        preserves legacy behavior for custom strategies.
        """
        arr = np.array(indices, dtype=np.int64)
        anchor_positions = np.where(arr == frame_idx)[0]
        if len(anchor_positions) == 0:
            candidates = np.where(arr >= frame_idx)[0]
            return int(candidates[0]) if len(candidates) > 0 else 0
        return int(anchor_positions[0])

    @staticmethod
    def _split_indices(
        indices: List[int],
        anchor: int,
        *,
        anchor_pos: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Split a flat index list into history / current / future arrays."""
        arr = np.array(indices, dtype=np.int64)

        if anchor_pos is None:
            # Legacy fallback for callers/custom strategies that do not
            # provide the inserted current-frame position.
            anchor_positions = np.where(arr == anchor)[0]
            if len(anchor_positions) == 0:
                candidates = np.where(arr >= anchor)[0]
                anchor_pos = int(candidates[0]) if len(candidates) > 0 else 0
            else:
                anchor_pos = int(anchor_positions[0])
        if len(arr) == 0:
            raise ValueError("Cannot split an empty frame index window")
        anchor_pos = max(0, min(int(anchor_pos), len(arr) - 1))

        return {
            "all_indices": arr,
            "history_indices": arr[:anchor_pos],
            "current_index": arr[anchor_pos],
            "future_indices": arr[anchor_pos + 1 :],
        }

    @staticmethod
    def _filtered_anchor_position(
        episode: Episode,
        frame_idx: int,
    ) -> Optional[tuple]:
        """Return ``(valid_frames, position)`` when anchor is in no_static_frames."""
        valid_frames = getattr(episode, "no_static_frames", None)
        if valid_frames is None or len(valid_frames) == 0:
            return None

        pos = bisect_left(valid_frames, frame_idx)
        if pos >= len(valid_frames) or valid_frames[pos] != frame_idx:
            return None
        return valid_frames, pos

    @staticmethod
    def _sequence_frame(valid_frames: List[int], pos: int) -> int:
        """Clamp a position into a filtered frame sequence and return the frame."""
        pos = max(0, min(int(pos), len(valid_frames) - 1))
        return int(valid_frames[pos])


# ======================================================================
# Concrete strategies
# ======================================================================


@register_strategy("fixed_window")
class FixedWindowStrategy(WindowStrategy):
    """Fixed-size window: ``history_length`` past + current + ``future_length`` ahead.

    This is the most common pattern:

    - **VLA typical**: ``history_length=2, history_interval=3, future_length=1``
      produces ``[t-6, t-3, t, t+1]``.
    - **VG typical**: ``history_length=0, future_length=15``
      produces ``[t, t+1, ..., t+15]``.

    Parameters (via ``params`` dict)
    --------------------------------
    history_length : int
        Number of history frames (default 0).
    history_interval : int
        Interval between history frames (default 1).
    future_length : int
        Number of future frames (default 0).
    future_interval : int
        Interval between future frames (default 1).
    """

    @property
    def left_margin(self) -> int:
        return self.params.get("history_length", 0) * self.params.get(
            "history_interval", 1
        )

    @property
    def right_margin(self) -> int:
        fut = self.params.get("future_length", 0) * self.params.get(
            "future_interval", 1
        )
        return max(fut, self.action_horizon)

    def _anchor_position(
        self,
        episode: Episode,
        frame_idx: int,
        indices: List[int],
    ) -> int:
        return int(self.params.get("history_length", 0))

    def _compute_raw(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        return (
            self._history_indices(episode, frame_idx)
            + [frame_idx]
            + self._future_indices(episode, frame_idx)
        )

    def _history_indices(self, episode: Episode, frame_idx: int) -> List[int]:
        """``history_length`` frames before the anchor (oldest first),
        clamped to the episode / filtered-sequence start."""
        p = self.params
        hist_len: int = p.get("history_length", 0)
        hist_interval: int = p.get("history_interval", 1)
        filtered_anchor = self._filtered_anchor_position(episode, frame_idx)
        if filtered_anchor is not None:
            valid_frames, anchor_pos = filtered_anchor
            return [
                self._sequence_frame(valid_frames, anchor_pos - i * hist_interval)
                for i in range(hist_len, 0, -1)
            ]
        return [
            max(frame_idx - i * hist_interval, episode.st_frame)
            for i in range(hist_len, 0, -1)
        ]

    def _future_indices(self, episode: Episode, frame_idx: int) -> List[int]:
        """``future_length`` frames after the anchor, clamped to the episode
        / filtered-sequence end."""
        p = self.params
        fut_len: int = p.get("future_length", 0)
        fut_interval: int = p.get("future_interval", 1)
        filtered_anchor = self._filtered_anchor_position(episode, frame_idx)
        if filtered_anchor is not None:
            valid_frames, anchor_pos = filtered_anchor
            return [
                self._sequence_frame(valid_frames, anchor_pos + i * fut_interval)
                for i in range(1, 1 + fut_len)
            ]
        return [
            min(frame_idx + i * fut_interval, episode.ed_frame - 1)
            for i in range(1, 1 + fut_len)
        ]


@register_strategy("sparse_history_window")
class SparseHistoryWindowStrategy(FixedWindowStrategy):
    """``fixed_window`` whose history is a *sparse, fixed-count* lattice with
    an explicit validity mask -- the frame-index rule behind a far-past
    video-history prefix (MoT chunk-AR's video-tower K/V history).

    ``history_length`` slots sit at ``history_interval`` steps before the
    anchor (oldest first). A slot that would fall before the episode start
    is NOT clamped-and-kept (``fixed_window`` semantics); it is padding:
    its index is clamped to the first frame so the decoder has something to
    fetch, and :meth:`compute` reports it as ``False`` in
    ``history_valid_mask``. Real slots are therefore right-aligned, exactly
    the layout a left-padded history tensor wants. Current and future frames
    keep ``fixed_window``'s own rules (filtered-sequence aware).

    Parameters (via ``params``; ``history_length`` / ``history_interval`` /
    ``future_length`` / ``future_interval`` arrive from the ``window:`` block
    like ``fixed_window``'s):

    history_units : ``"raw"`` (default) | ``"filtered"``
        ``"raw"``: the lattice is ``anchor - k * history_interval`` in raw
        video frame numbers, regardless of static-frame filtering (the
        history is context, not a training target, so filtered frames are
        fair game). ``"filtered"``: the lattice walks the episode's filtered
        frame sequence instead, so history spacing is measured in the same
        units as the future window. Only matters when a static-frame filter
        is configured.
    pin_episode_first_frame : bool (default ``True``)
        Force the episode's first frame into the oldest real slot: inserted
        (taking one padding slot) when the lattice left room, overwriting
        the oldest lattice sample when it did not. No-op when the anchor IS
        the first frame or the lattice already contains it.

    ``compute()`` adds ``history_valid_mask`` (``[history_length]`` bool) to
    the standard result dict; ``history_indices`` always has exactly
    ``history_length`` entries.
    """

    HISTORY_UNITS = ("raw", "filtered")

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        post_process: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, post_process, **kwargs)
        p = self.params
        self.history_length = int(p.get("history_length", 0))
        self.history_interval = int(p.get("history_interval", 1))
        self.pin_episode_first_frame = bool(p.get("pin_episode_first_frame", True))
        self.history_units = str(p.get("history_units", "raw"))
        self.takeover_recovery = None
        if p.get("takeover_recovery"):
            from ..common.takeover_recovery import TakeoverRecoveryWindow

            self.takeover_recovery = TakeoverRecoveryWindow(
                p["takeover_recovery"], action_horizon=self.action_horizon
            )
        if self.history_length < 1:
            raise ValueError(
                "sparse_history_window: history_length must be >= 1 "
                f"(use fixed_window for no history), got {self.history_length}"
            )
        if self.history_interval < 1:
            raise ValueError(
                "sparse_history_window: history_interval must be >= 1, "
                f"got {self.history_interval}"
            )
        if self.history_units not in self.HISTORY_UNITS:
            raise ValueError(
                f"sparse_history_window: history_units must be one of "
                f"{self.HISTORY_UNITS}, got {self.history_units!r}"
            )

    def _history_slots(
        self, episode: Episode, frame_idx: int
    ) -> Tuple[List[int], List[bool]]:
        """``(indices, valid)`` for the ``history_length`` slots, oldest first."""
        n, stride = self.history_length, self.history_interval
        filtered = (
            self._filtered_anchor_position(episode, frame_idx)
            if self.history_units == "filtered"
            else None
        )
        if filtered is not None:
            valid_frames, anchor_pos = filtered
            first_frame = int(valid_frames[0])
            real = [
                int(valid_frames[pos])
                for pos in (anchor_pos - k * stride for k in range(n, 0, -1))
                if pos >= 0
            ]
        else:
            # A takeover sub-episode may look back past its own st_frame into
            # the parent's preceding frames (Episode.context_st_frame).
            context_st = getattr(episode, "context_st_frame", None)
            first_frame = (
                int(context_st) if context_st is not None else int(episode.st_frame)
            )
            real = [
                idx
                for idx in (frame_idx - k * stride for k in range(n, 0, -1))
                if idx >= first_frame
            ]
        if (
            self.pin_episode_first_frame
            and frame_idx > first_frame
            and first_frame not in real
        ):
            if len(real) < n:
                real.insert(0, first_frame)
            else:
                real[0] = first_frame
        pad = n - len(real)
        return [first_frame] * pad + real, [False] * pad + [True] * len(real)

    def prepare_sample(self, data):
        if self.takeover_recovery is not None:
            return self.takeover_recovery.prepare(data)
        return data

    def _history_indices(self, episode: Episode, frame_idx: int) -> List[int]:
        return self._history_slots(episode, frame_idx)[0]

    def compute(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, np.ndarray]:
        result = super().compute(episode, frame_idx, rng=rng)
        _, valid = self._history_slots(episode, frame_idx)
        result["history_valid_mask"] = np.array(valid, dtype=bool)
        return result


@register_strategy("action_chunk")
class ActionChunkStrategy(WindowStrategy):
    """History length equals action chunk size, with unit interval.

    Suitable for training scenarios where the observation window must align
    with the action chunk boundary.

    Parameters (via ``params`` dict)
    --------------------------------
    action_chunk_size : int
        Number of history frames = chunk size (default 10).
    future_length : int
        Number of future frames (default 0).
    future_interval : int
        Interval between future frames (default 1).
    overlap : int
        Number of overlapping frames with the previous chunk (default 0).
        When overlap > 0, the history window extends further back by
        ``overlap`` frames, providing context continuity across chunks.
    """

    @property
    def left_margin(self) -> int:
        chunk_size = self.params.get("action_chunk_size", 10)
        overlap = self.params.get("overlap", 0)
        return chunk_size + overlap

    @property
    def right_margin(self) -> int:
        fut = self.params.get("future_length", 0) * self.params.get(
            "future_interval", 1
        )
        return max(fut, self.action_horizon)

    def _anchor_position(
        self,
        episode: Episode,
        frame_idx: int,
        indices: List[int],
    ) -> int:
        chunk_size = self.params.get("action_chunk_size", 10)
        overlap = self.params.get("overlap", 0)
        return int(chunk_size + overlap)

    def _compute_raw(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        p = self.params
        chunk_size: int = p.get("action_chunk_size", 10)
        fut_len: int = p.get("future_length", 0)
        fut_interval: int = p.get("future_interval", 1)
        overlap: int = p.get("overlap", 0)

        total_history = chunk_size + overlap
        filtered_anchor = self._filtered_anchor_position(episode, frame_idx)
        if filtered_anchor is not None:
            valid_frames, anchor_pos = filtered_anchor
            indices: List[int] = []
            for i in range(total_history, 0, -1):
                indices.append(self._sequence_frame(valid_frames, anchor_pos - i))
            indices.append(frame_idx)
            for i in range(1, 1 + fut_len):
                indices.append(
                    self._sequence_frame(valid_frames, anchor_pos + i * fut_interval)
                )
            return indices

        indices: List[int] = []

        # History frames: chunk_size frames before anchor (+ overlap)
        for i in range(total_history, 0, -1):
            idx = max(frame_idx - i, episode.st_frame)
            indices.append(idx)

        # Current frame
        indices.append(frame_idx)

        # Future frames
        for i in range(1, 1 + fut_len):
            idx = min(frame_idx + i * fut_interval, episode.ed_frame - 1)
            indices.append(idx)

        return indices


@register_strategy("rtc")
class RTCStrategy(WindowStrategy):
    """RTC training: randomly sample history frames from the previous chunk range.

    Within ``[frame_idx - sample_range, frame_idx)``, randomly pick
    ``history_sample_count`` frames.  This introduces stochasticity in the
    observation window, which is beneficial for RTC-style training.

    Parameters (via ``params`` dict)
    --------------------------------
    sample_range : int
        Range (in frames) before the anchor to sample from (default 10).
        Equivalent to the action chunk size in typical RTC setups.
    history_sample_count : int
        Number of history frames to randomly sample (default 3).
    future_length : int
        Number of future frames (default 0).
    future_interval : int
        Interval between future frames (default 1).
    """

    @property
    def left_margin(self) -> int:
        return self.params.get("sample_range", 10)

    @property
    def right_margin(self) -> int:
        fut = self.params.get("future_length", 0) * self.params.get(
            "future_interval", 1
        )
        return max(fut, self.action_horizon)

    def _anchor_position(
        self,
        episode: Episode,
        frame_idx: int,
        indices: List[int],
    ) -> int:
        if self._filtered_anchor_position(episode, frame_idx) is not None:
            return super()._anchor_position(episode, frame_idx, indices)

        sample_range: int = self.params.get("sample_range", 10)
        sample_count: int = self.params.get("history_sample_count", 3)
        hist_start = max(frame_idx - sample_range, episode.st_frame)
        pool_size = max(0, frame_idx - hist_start)
        return int(min(sample_count, pool_size))

    def _compute_raw(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        p = self.params
        sample_range: int = p.get("sample_range", 10)
        sample_count: int = p.get("history_sample_count", 3)
        fut_len: int = p.get("future_length", 0)
        fut_interval: int = p.get("future_interval", 1)

        filtered_anchor = self._filtered_anchor_position(episode, frame_idx)
        if filtered_anchor is not None:
            valid_frames, anchor_pos = filtered_anchor
            pool_start = max(anchor_pos - sample_range, 0)
            pool = list(valid_frames[pool_start:anchor_pos])

            k = min(sample_count, len(pool))
            sampled = sorted(random.sample(pool, k)) if k > 0 else []

            indices = sampled + [frame_idx]
            for i in range(1, 1 + fut_len):
                indices.append(
                    self._sequence_frame(valid_frames, anchor_pos + i * fut_interval)
                )
            return indices

        # Build the candidate pool for history sampling
        hist_start = max(frame_idx - sample_range, episode.st_frame)
        pool = list(range(hist_start, frame_idx))

        chooser = rng if rng is not None else random
        k = min(sample_count, len(pool))
        sampled = sorted(chooser.sample(pool, k)) if k > 0 else []

        indices = sampled + [frame_idx]

        # Future frames
        for i in range(1, 1 + fut_len):
            idx = min(frame_idx + i * fut_interval, episode.ed_frame - 1)
            indices.append(idx)

        return indices


@register_strategy("event_window")
class EventWindowStrategy(WindowStrategy):
    """Variable-length whole-event window for event-level video generation.

    Pairs with ``EventClipFilter`` (slice mode): the filter turns each
    annotated event into its own sub-episode whose ``no_static_frames`` holds
    the event's valid frames; this strategy turns that sub-episode into a
    single variable-length clip.  v1 reference:
    ``vg_processor.get_frame_event_level`` (non-bucket path).

    Behavior (matching v1):

    - The event frame list is subsampled by ``skip_interval``.
    - If the event exceeds ``max_clip_length`` sampled frames, a random
      contiguous span of ``(max_clip_length - 1) * skip_interval + 1`` raw
      frames is taken (random start drawn from the per-sample ``rng``).
    - Events shorter than ``(min_clip_length - 1) * skip_interval + 1`` raw
      frames raise ``ValueError`` (surfaced as a bad sample; normally already
      excluded by ``EventClipFilter``).
    - The index list is padded to ``k * frame_align_to + 1`` by repeating the
      last index (``frame_align_to`` defaults to 4, i.e. v1's 4n+1 rule).

    The anchor is the first frame of the clip: ``current_index`` is the
    conditioning frame (v1 ``obs``) and ``future_indices`` are the generation
    targets (v1 ``next_obs``).

    ``single_anchor = True``: each event sub-episode contributes exactly one
    trainable sample per epoch (anchored at its first valid frame).

    Parameters (via ``params`` dict)
    --------------------------------
    min_clip_length : int
        Minimum sampled clip length (default 5).
    max_clip_length : int
        Maximum sampled clip length (default 61).
    skip_interval : int
        Raw-frame interval between sampled frames (default 2).
    """

    single_anchor = True

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        post_process: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        post_process = dict(post_process or {})
        # v1 pads every event clip to 4n+1 frames; keep that as the default.
        post_process.setdefault("frame_align_to", 4)
        super().__init__(params, post_process, **kwargs)

    @property
    def left_margin(self) -> int:
        return 0

    @property
    def right_margin(self) -> int:
        # The action window derives from the sampled video span (see the VGA
        # epilogue), not from a fixed action_horizon after the anchor.
        return 0

    def _anchor_position(
        self,
        episode: Episode,
        frame_idx: int,
        indices: List[int],
    ) -> int:
        return 0

    def _compute_raw(
        self,
        episode: Episode,
        frame_idx: int,
        rng: Optional[random.Random] = None,
    ) -> List[int]:
        p = self.params
        skip: int = int(p.get("skip_interval", 2))
        min_clip: int = int(p.get("min_clip_length", 5))
        max_clip: int = int(p.get("max_clip_length", 61))
        if skip < 1:
            raise ValueError(f"skip_interval must be >= 1, got {skip}")

        if episode.no_static_frames is not None:
            frames: List[int] = list(episode.no_static_frames)
        else:
            frames = list(range(episode.st_frame, episode.ed_frame))

        n = len(frames)
        min_required = (min_clip - 1) * skip + 1
        if n < min_required:
            raise ValueError(
                f"EventWindowStrategy: event has {n} valid frames, "
                f"needs >= {min_required} "
                f"(min_clip_length={min_clip}, skip_interval={skip}): "
                f"{episode.path}"
            )

        max_for_one_clip = (max_clip - 1) * skip + 1
        if n <= max_for_one_clip:
            return frames[::skip]

        chooser = rng if rng is not None else random
        start = chooser.randrange(0, n - max_for_one_clip + 1)
        return frames[start : start + max_for_one_clip : skip]


def strategy_from_window_cfg(
    window_cfg_dict: Dict[str, Any],
    window_config: Optional[Any] = None,
) -> WindowStrategy:
    """Build the strategy for a YAML ``window:`` section -- the ONLY assembly.

    Shared by dataset construction (the live strategy processors use) and
    frame-index anchor policy (a throwaway instance queried for
    ``required_margins`` / ``single_anchor``). A single assembly point
    guarantees anchor placement and window computation always see identical
    strategy params; two drifting copies would admit anchors where windows
    cannot actually be built.

    Parameters
    ----------
    window_cfg_dict:
        The raw ``window:`` mapping from YAML.
    window_config:
        Optional pre-parsed :class:`~x2robot_dataset_v2.common.window_config.
        WindowConfig` (avoids re-parsing when the caller already has one).
    """
    from x2robot_dataset_v2.common.window_config import WindowConfig

    if window_config is None:
        window_config = WindowConfig.from_config(window_cfg_dict)
    strategy_cfg = {
        "type": window_config.strategy_type,
        "params": {
            "history_length": window_config.history_length,
            "history_interval": window_config.history_interval,
            "future_length": window_config.future_length,
            "future_interval": window_config.future_interval,
            # Strategy-specific params (e.g. event_window's
            # min/max_clip_length, skip_interval) pass through verbatim.
            **(window_cfg_dict.get("params", {}) or {}),
        },
        "post_process": window_cfg_dict.get("post_process", {}),
    }
    return WindowStrategy.from_config(strategy_cfg, window_config=window_config)
