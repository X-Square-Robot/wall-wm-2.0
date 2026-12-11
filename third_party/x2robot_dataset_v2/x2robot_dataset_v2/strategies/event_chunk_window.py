"""``event_chunk_window`` -- a chunk-aligned ``sparse_history_window`` over
ONE annotated event.

The MoT chunk-AR recipes train on a fixed window: ``action_horizon`` dense
steps after the anchor, one video latent per action chunk, a sparse video
history before the anchor. This strategy keeps that fixed geometry and
puts the window INSIDE an event:

* The filter chain has already sliced every episode into per-event
  sub-episodes (``EventClipFilter``: ``no_static_frames`` = the event's
  own frames, ``event_bounds`` set, the event's caption resolvable by the
  text processor). Each sub-episode is ONE sample per epoch / one
  scheduler lease (``single_anchor``), like ``event_window``.
* The trainable anchor is drawn at sample time (:meth:`prepare_sample`,
  from the sample's own deterministic RNG) uniformly among the chunk-grid
  positions ``k * chunk_size`` of the event that still leave a full chunk
  of real steps inside it (``right_margin == chunk_size``). Every chunk
  boundary of a long event is therefore a possible window start, and the
  window starting there covers what REMAINS of the event, capped at
  ``max_chunks`` chunks -- the serving-time picture of "re-plan at a chunk
  boundary in the middle of an event".
* Nothing else is new. Video frames past the event end are the last real
  frame repeated (``fixed_window``'s clamp on the filtered sequence) and
  the action processor cuts its dense future window at the sub-episode's
  last frame, so ``action_valid_mask`` / ``observation_valid_mask`` mark
  the same steps as padding; the model sees a window of
  ``n = ceil(remaining / chunk_size)`` real chunks (``1 <= n <= max_chunks``)
  and treats the rest as ``action_is_pad`` / ``image_is_pad``.

Parameters (``window.params``, on top of ``sparse_history_window``'s):

chunk_size : int (default 16)
    Env steps per action chunk (== the action processor's
    ``chunk_relative_targets.chunk_size`` and the model's
    ``mot_action_chunk_size``).
max_chunks : int (default 4)
    The longest window in chunks; ``window.action_horizon`` must equal
    ``chunk_size * max_chunks``.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional

from ..common.episode import Episode
from .window_strategy import SparseHistoryWindowStrategy, register_strategy


@register_strategy("event_chunk_window")
class EventChunkWindowStrategy(SparseHistoryWindowStrategy):
    single_anchor = True

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        post_process: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(params, post_process, **kwargs)
        p = self.params
        self.chunk_size = int(p.get("chunk_size", 16))
        self.max_chunks = int(p.get("max_chunks", 4))
        if self.chunk_size < 1 or self.max_chunks < 1:
            raise ValueError(
                "event_chunk_window: chunk_size and max_chunks must be >= 1, got "
                f"chunk_size={self.chunk_size} max_chunks={self.max_chunks}"
            )
        if self.action_horizon != self.chunk_size * self.max_chunks:
            raise ValueError(
                "event_chunk_window: window.action_horizon must equal "
                f"chunk_size * max_chunks = {self.chunk_size} * {self.max_chunks} = "
                f"{self.chunk_size * self.max_chunks}, got {self.action_horizon}"
            )
        fut = int(p.get("future_length", 0)) * int(p.get("future_interval", 1))
        if fut != self.action_horizon:
            raise ValueError(
                "event_chunk_window: future_length * future_interval must span the "
                f"action_horizon ({self.action_horizon}), got {fut}"
            )
        if self.frame_align_to:
            raise ValueError(
                "event_chunk_window: post_process.frame_align_to is not applicable "
                "(the window is already a fixed 1 + future_length frames)"
            )

    # ------------------------------------------------------------------
    # Anchor policy
    # ------------------------------------------------------------------

    @property
    def left_margin(self) -> int:
        return 0

    @property
    def right_margin(self) -> int:
        return self.chunk_size

    @property
    def required_margins(self) -> tuple:
        # Independent of the padding flags: an anchor must leave a full chunk
        # of REAL steps inside the event (the rest of the window may pad).
        return 0, self.chunk_size

    @property
    def min_episode_frames(self) -> int:
        """Shortest raw episode that can hold one window: the anchor frame plus a
        full chunk (``required_margins``, the event_clip ``chunk_size + 1``).
        Episode discovery (the streaming probe) gates on this instead of
        ``action_horizon``: the window pads past the event end, so an episode
        shorter than the horizon still carries whole-chunk events."""
        return self.chunk_size + 1

    def num_grid_anchors(self, episode: Episode) -> int:
        """How many chunk-grid positions of this event sub-episode can start
        a window: ``k * chunk_size`` with a full chunk of frames after it."""
        frames = episode.no_static_frames
        length = (
            len(frames)
            if frames is not None
            else max(0, int(episode.ed_frame) - int(episode.st_frame))
        )
        if length - 1 < self.chunk_size:
            return 0
        return (length - 1) // self.chunk_size

    def num_real_chunks(self, episode: Episode, local_idx: int) -> int:
        """Chunks of the window at ``local_idx`` that hold at least one real
        step (``1 .. max_chunks``); the model's ``action_is_pad`` marks the
        rest."""
        frames = episode.no_static_frames
        length = (
            len(frames)
            if frames is not None
            else max(0, int(episode.ed_frame) - int(episode.st_frame))
        )
        remaining = max(0, length - 1 - int(local_idx))
        return max(1, min(self.max_chunks, -(-remaining // self.chunk_size)))

    def prepare_sample(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Draw this sample's window start on the event's chunk grid.

        Runs before every processor (``X2RobotDataset._materialize``), on
        both the indexed and the streaming path, so vision / text / action
        all see the same anchor. The draw comes from the sample's own
        deterministic RNG (tagged index x epoch), so it re-rolls every
        epoch / generation and stays reproducible.
        """
        data = super().prepare_sample(data)
        episode: Episode = data["_episode"]
        iter_st = int(getattr(episode, "iter_st", 0) or 0)
        if iter_st != 0:
            raise ValueError(
                "event_chunk_window expects a sub-episode whose anchors start at "
                f"its first frame (iter_st == 0), got iter_st={iter_st} for "
                f"{episode.path!r}"
            )
        n_grid = self.num_grid_anchors(episode)
        if n_grid < 1:
            raise ValueError(
                f"event_chunk_window: event {episode.path!r} "
                f"{list(episode.event_bounds or [])} has fewer than "
                f"{self.chunk_size + 1} frames -- the event_clip filter's "
                "min_clip_length must be at least chunk_size + 1"
            )
        rng = data.get("_rng")
        draw = rng.randrange(n_grid) if rng is not None else random.randrange(n_grid)
        data["_frame_local_idx"] = int(draw) * self.chunk_size
        return data


__all__ = ["EventChunkWindowStrategy"]
