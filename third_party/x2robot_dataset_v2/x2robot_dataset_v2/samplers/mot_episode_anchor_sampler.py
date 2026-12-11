"""MoT episode-anchor sampler: n random window starts per episode per epoch.

Rationale. ``pretrain_streaming`` treats every frame of every episode
as a window start, so an epoch is the number of frames (billions of samples
on a large corpus) and an episode's weight is its length (a 3000-frame
episode counts three times a 1000-frame one).
MoT windows are long (64-frame horizon plus 96 frames of history) and
adjacent starts overlap almost completely, so the per-frame epoch carries no
meaning and the length weighting is not what we want.

This sampler gives every episode

    n_e = clip(ceil(len_e / anchor_stride), 1, max_anchors_per_episode)

anchors per epoch -- about one per non-overlapping horizon, capped -- and
re-draws the anchor positions every epoch. Placement is stratified: anchor k
of an episode falls uniformly inside the k-th of n_e equal strata, so one
epoch covers the episode evenly and the next epoch jitters every anchor to a
different frame (seeded by ``seed``, ``epoch``, the episode and k).

Everything else is inherited from :class:`StreamingPretrainSampler`: the
task-balance strategy (``power_law`` ...) now counts anchors instead of
frames (its budget is the total anchor count), the per-task Feistel
permutation, rank sharding, resume via ``consumed`` and the task-balance
report (whose ``*_frames`` columns then hold anchor counts).

Config::

    sampler:
      type: mot_episode_anchor
      batch_size: 16
      anchor_stride: 64             # the MoT window horizon in raw frames
      max_anchors_per_episode: 32
      task_balance: {type: power_law, params: {alpha: 0.3}}
"""

from __future__ import annotations

from typing import Any

import numpy as np

from x2robot_dataset_v2.log import logger
from x2robot_dataset_v2.samplers.frame_sampler import (
    StreamingPretrainSampler,
    _resolve_task_balance_report_path,
    _TaskPlan,
    _TaskRange,
    combine_seed,
    register_sampler,
)


def _unit_uniform(seed: int) -> float:
    """Map a mixed 64-bit seed to a float in [0, 1) (top 53 bits)."""
    return (int(seed) >> 11) / float(1 << 53)


@register_sampler("mot_episode_anchor")
class MotEpisodeAnchorSampler(StreamingPretrainSampler):
    """``pretrain_streaming`` over per-episode anchors instead of frames."""

    def __init__(
        self,
        sources: list,
        batch_size: int = 1,
        task_balance: Any = None,
        seed: int = 42,
        epoch: int = 0,
        consumed: int = 0,
        num_replicas: int | None = None,
        rank: int | None = None,
        task_balance_report_path: str | None = None,
        sample_episode_prefix_ratio: float = 1.0,
        locality_block_size: int = 1,
        shuffle_buffer_size: int = 0,
        anchor_stride: int = 64,
        max_anchors_per_episode: int = 32,
    ) -> None:
        self._anchor_stride = int(anchor_stride)
        self._max_anchors = int(max_anchors_per_episode)
        if self._anchor_stride < 1:
            raise ValueError(f"anchor_stride must be >= 1, got {anchor_stride}")
        if self._max_anchors < 1:
            raise ValueError(
                f"max_anchors_per_episode must be >= 1, got {max_anchors_per_episode}"
            )
        # per task: the real (prefix-limited) frame count of every episode,
        # parallel to the task range's ``starts`` / ``lengths`` (anchor counts)
        self._real_lengths: dict[str, np.ndarray] = {}
        super().__init__(
            sources=sources,
            batch_size=batch_size,
            task_balance=task_balance,
            seed=seed,
            epoch=epoch,
            consumed=consumed,
            num_replicas=num_replicas,
            rank=rank,
            task_balance_report_path=task_balance_report_path,
            sample_episode_prefix_ratio=sample_episode_prefix_ratio,
            locality_block_size=locality_block_size,
            shuffle_buffer_size=shuffle_buffer_size,
        )

    @classmethod
    def from_config(cls, sources: list, cfg: dict) -> MotEpisodeAnchorSampler:
        from x2robot_dataset_v2.samplers.task_balance import TaskBalanceStrategy

        task_balance = None
        if "task_balance" in cfg:
            task_balance = TaskBalanceStrategy.from_config(cfg["task_balance"])
        return cls(
            sources=sources,
            batch_size=cfg.get("batch_size", 1),
            task_balance=task_balance,
            seed=cfg.get("seed", 42),
            num_replicas=cfg.get("num_replicas"),
            rank=cfg.get("rank"),
            task_balance_report_path=_resolve_task_balance_report_path(cfg),
            sample_episode_prefix_ratio=cfg.get("sample_episode_prefix_ratio", 1.0),
            locality_block_size=cfg.get("locality_block_size", 1),
            shuffle_buffer_size=cfg.get("shuffle_buffer_size", 0),
            anchor_stride=cfg.get("anchor_stride", 64),
            max_anchors_per_episode=cfg.get("max_anchors_per_episode", 32),
        )

    # ------------------------------------------------------------------ ranges
    @property
    def anchor_stride(self) -> int:
        return self._anchor_stride

    @property
    def max_anchors_per_episode(self) -> int:
        return self._max_anchors

    @property
    def total_anchors(self) -> int:
        return int(sum(tr.total_frames for tr in self._task_ranges))

    def anchors_per_episode(self, num_frames: int) -> int:
        """n_e for an episode of ``num_frames`` frames (the formula above)."""
        n = -(-int(num_frames) // self._anchor_stride)  # ceil
        return int(min(max(n, 1), self._max_anchors))

    def _build_task_ranges(self) -> None:
        # The parent builds per-task (starts, lengths) in frames. Re-express
        # every task range in anchors: ``lengths`` becomes n_e, ``total_frames``
        # the task's anchor count, so targets / permutations / sharding all
        # operate on anchors. The real lengths are kept for anchor placement.
        super()._build_task_ranges()
        converted: list[_TaskRange] = []
        real: dict[str, np.ndarray] = {}
        total_anchors = 0
        total_episodes = 0
        for tr in self._task_ranges:
            real_len = np.asarray(tr.lengths, dtype=np.int64)
            anchors = np.clip(
                -(-real_len // self._anchor_stride), 1, self._max_anchors
            ).astype(np.int64)
            cum = np.cumsum(anchors, dtype=np.int64)
            converted.append(
                _TaskRange(
                    task=tr.task,
                    starts=tr.starts,
                    lengths=anchors,
                    cum_lengths=cum,
                    total_frames=int(cum[-1]),
                    num_episodes=tr.num_episodes,
                )
            )
            real[tr.task] = real_len
            total_anchors += int(cum[-1])
            total_episodes += int(tr.num_episodes)
        self._task_ranges = converted
        self._task_ranges_by_name = {tr.task: tr for tr in converted}
        self._real_lengths = real
        logger.info(
            "MoT episode-anchor sampler: tasks=%d episodes=%d anchors=%d "
            "(anchor_stride=%d max_anchors_per_episode=%d; an epoch is the "
            "anchor count, every anchor is re-drawn each epoch)",
            len(converted),
            total_episodes,
            total_anchors,
            self._anchor_stride,
            self._max_anchors,
        )

    # ---------------------------------------------------------------- mapping
    def _anchor_to_frame(self, tr: _TaskRange, ordinal: int) -> int:
        """Anchor ``ordinal`` of task range ``tr`` -> global frame id.

        ``ordinal`` indexes the task's anchors in episode order; anchor k of an
        episode is placed uniformly in stratum k of n_e, jittered per epoch.
        """
        if ordinal < 0 or ordinal >= tr.total_frames:
            raise IndexError(
                f"anchor ordinal {ordinal} out of range [0, {tr.total_frames})"
            )
        ep_idx = int(np.searchsorted(tr.cum_lengths, ordinal, side="right"))
        prev = int(tr.cum_lengths[ep_idx - 1]) if ep_idx > 0 else 0
        k = int(ordinal - prev)
        n_e = int(tr.lengths[ep_idx])
        real_len = int(self._real_lengths[tr.task][ep_idx])
        start = int(tr.starts[ep_idx])
        u = _unit_uniform(combine_seed(self._seed, self.epoch, "mot-anchor", start, k))
        offset = int((k + u) * real_len / n_e)
        return start + min(max(offset, 0), real_len - 1)

    def _resolve_global_slot(
        self,
        slot: int,
        plans: list[_TaskPlan],
        prefix_ends: np.ndarray,
    ) -> int:
        task_idx = int(np.searchsorted(prefix_ends, slot, side="right"))
        plan = plans[task_idx]
        local_slot = slot - plan.prefix_start
        tr = plan.task_range
        ordinal = self._map_task_slot_to_frame_ordinal(
            local_slot,
            plan.target_frames,
            tr.total_frames,
            plan.seed,
            self._locality_block_size,
        )
        return self._anchor_to_frame(tr, ordinal)


__all__ = ["MotEpisodeAnchorSampler"]
