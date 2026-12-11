"""X2RobotSampler -- two-phase distributed Sampler with global task balance.

Outputs a flat ordered sequence of indices
suitable for use with DataLoader(sampler=..., batch_size=N).

Two-phase algorithm
-------------------
Phase 1: Global stratified sampling (rank-independent)
  - task_balance controls how many frames/episodes/events each task contributes
  - Without task_balance: use all frames from all sources
  - All sources' indices are merged into one global pool
  - Downsampling (target ≤ available): sample without replacement
  - Targets above the available frame count are capped at available frames,
    so a frame is sampled at most once per epoch before distributed padding.

Phase 2: Rank sharding (strictly non-overlapping)
  - shuffle(global_indices, seed + epoch)
  - Pad to world_size multiple (DistributedSampler style)
  - rank_indices = global_indices[rank::world_size]

After sharding, indices are shuffled globally.
Mixing ratio between sources is fully controlled by TaskBalance in Phase 1.
"""

from __future__ import annotations

import json
import os
import time
import hashlib
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.utils.data

from x2robot_dataset_v2.common.constants import canonical_view_names
from x2robot_dataset_v2.log import logger


def _format_seconds(seconds: float) -> str:
    seconds_i = max(0, int(seconds))
    hours, rem = divmod(seconds_i, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def _progress_log_step(total: int) -> int:
    if total <= 0:
        return 1
    return max(1, total // 20)


def _resolve_task_balance_report_path(cfg: dict) -> Optional[str]:
    path = cfg.get("task_balance_report_path")
    task_balance_cfg = cfg.get("task_balance")
    if path is None and isinstance(task_balance_cfg, dict):
        path = task_balance_cfg.get("report_path")
    if path is None:
        return None
    return os.fspath(path)


def _write_json_report(path: str, payload: Dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp_path, path)


def _validate_sample_episode_prefix_ratio(value: float) -> float:
    ratio = float(value)
    if ratio <= 0.0 or ratio > 1.0:
        raise ValueError(
            "sample_episode_prefix_ratio must be in (0, 1], "
            f"got {value!r}"
        )
    return ratio


def _episode_prefix_frame_count(num_frames: int, ratio: float) -> int:
    n_frames = max(0, int(num_frames))
    if n_frames <= 0:
        return 0
    if ratio >= 1.0:
        return n_frames
    return max(1, int(n_frames * ratio))


# ======================================================================
# SamplerContext
# ======================================================================


class SamplerContext:
    """Contextual information passed to resolution utilities.

    Provides methods to resolve indices back to episodes,
    query source membership, count frames per task, and partition indices.

    This object is created by ``X2RobotSampler`` and shared internally.
    """

    def __init__(
        self,
        sources: list,
        offsets: List[int],
    ) -> None:
        """
        Parameters
        ----------
        sources:
            List of ``DataSource`` instances.
        offsets:
            Cumulative frame-count boundaries for tagged-index routing.
            ``offsets[i]`` is the start of source ``i`` in the global space.
        """
        self._sources = sources
        self._offsets = offsets

        # Pre-build source name lookup for efficiency
        self._source_names: List[str] = [s.name for s in sources]

    def get_source_index(self, tagged_idx: int) -> int:
        """Return the source index for a given tagged global index."""
        for i in range(len(self._sources)):
            if tagged_idx < self._offsets[i + 1]:
                return i
        raise IndexError(
            f"tagged_idx {tagged_idx} out of range [0, {self._offsets[-1]})"
        )

    def get_source_name(self, tagged_idx: int) -> str:
        """Return the source name for a given tagged global index."""
        return self._source_names[self.get_source_index(tagged_idx)]

    def get_source(self, tagged_idx: int) -> Any:
        """Return the ``DataSource`` owning *tagged_idx*."""
        return self._sources[self.get_source_index(tagged_idx)]

    def resolve_episode(self, tagged_idx: int) -> Tuple[Any, int]:
        """Resolve a tagged index to ``(Episode, local_frame_idx)``."""
        src_idx = self.get_source_index(tagged_idx)
        local_idx = tagged_idx - self._offsets[src_idx]
        return self._sources[src_idx].frame_index.resolve(local_idx)

    def get_task_name(self, tagged_idx: int) -> str:
        """Return the task name for the episode containing *tagged_idx*."""
        episode, _ = self.resolve_episode(tagged_idx)
        return episode.task_name

    def count_frames_by_task(
        self, indices: List[int], source_name: Optional[str] = None
    ) -> Dict[str, int]:
        """Count how many indices belong to each task.

        Parameters
        ----------
        indices:
            A list of tagged global frame indices.
        source_name:
            If given, only count indices belonging to this data source.

        Returns
        -------
        Dict mapping task_name -> frame count.
        """
        counts: Dict[str, int] = {}
        for idx in indices:
            if source_name is not None and self.get_source_name(idx) != source_name:
                continue
            task = self.get_task_name(idx)
            counts[task] = counts.get(task, 0) + 1
        return counts

    def partition_by_task(
        self, indices: List[int], source_name: Optional[str] = None
    ) -> Dict[str, List[int]]:
        """Partition indices into per-task groups.

        Parameters
        ----------
        indices:
            A list of tagged global frame indices.
        source_name:
            If given, only partition indices belonging to this data source.
        """
        groups: Dict[str, List[int]] = {}
        for idx in indices:
            if source_name is not None and self.get_source_name(idx) != source_name:
                continue
            task = self.get_task_name(idx)
            groups.setdefault(task, []).append(idx)
        return groups


# Registry for YAML-driven sampler construction
SAMPLER_REGISTRY: Dict[str, type] = {}

_U64_MASK = (1 << 64) - 1
_MIX_CONST = 0x9E3779B97F4A7C15


def _mix64(x: int) -> int:
    """SplitMix64 finalizer used for deterministic sampler permutations."""
    x = (x + _MIX_CONST) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


def _stable_u64(value: Any) -> int:
    if isinstance(value, str):
        return int.from_bytes(
            hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(),
            "little",
        )
    return int(value) & _U64_MASK


def combine_seed(*values: Any) -> int:
    """Deterministically fold *values* into a 64-bit seed.

    Public primitive: also used by X2RobotDataset's bad-sample retry path.
    """
    seed = 0xD1B54A32D192ED03
    for value in values:
        seed = _mix64(seed ^ _stable_u64(value))
    return seed & _U64_MASK


def _feistel_power2(x: int, total_bits: int, seed: int) -> int:
    """Permute ``[0, 2**total_bits)`` with a small Feistel network."""
    half_bits = total_bits // 2
    mask = (1 << half_bits) - 1
    left = x >> half_bits
    right = x & mask
    for round_idx in range(4):
        round_seed = combine_seed(seed, round_idx)
        f = _mix64(right ^ round_seed) & mask
        left, right = right, (left ^ f) & mask
    return (left << half_bits) | right


def permute_index(index: int, size: int, seed: int) -> int:
    """Stateless pseudo-random permutation over ``[0, size)``.

    The implementation uses a power-of-two Feistel permutation plus cycle
    walking, so it does not allocate an ``np.random.permutation(size)`` array.
    Public primitive: also used by X2RobotDataset's bad-sample retry path.
    This is the core primitive that lets the streaming sampler keep global
    shuffle semantics without materializing billions of frame ids.
    """
    if size <= 0:
        raise ValueError(f"cannot permute empty range: size={size}")
    if size == 1:
        return 0
    if index < 0 or index >= size:
        raise IndexError(f"index {index} out of range [0, {size})")

    total_bits = (size - 1).bit_length()
    if total_bits % 2:
        total_bits += 1
    total_bits = max(2, total_bits)

    x = index
    while True:
        y = _feistel_power2(x, total_bits, seed)
        if y < size:
            return y
        x = y


@dataclass(frozen=True)
class _TaskRange:
    task: str
    starts: np.ndarray
    lengths: np.ndarray
    cum_lengths: np.ndarray
    total_frames: int
    num_episodes: int

    def resolve_frame_ordinal(self, ordinal: int) -> int:
        if ordinal < 0 or ordinal >= self.total_frames:
            raise IndexError(
                f"frame ordinal {ordinal} out of range [0, {self.total_frames})"
            )
        ep_idx = int(np.searchsorted(self.cum_lengths, ordinal, side="right"))
        prev = int(self.cum_lengths[ep_idx - 1]) if ep_idx > 0 else 0
        return int(self.starts[ep_idx] + (ordinal - prev))


@dataclass(frozen=True)
class _TaskPlan:
    task_range: _TaskRange
    target_frames: int
    prefix_start: int
    prefix_end: int
    seed: int


def register_sampler(name: str):
    """Decorator to register a sampler subclass under *name*."""

    def decorator(cls):
        SAMPLER_REGISTRY[name] = cls
        return cls

    return decorator


class BaseSampler(torch.utils.data.Sampler, ABC):
    """Abstract base class for all samplers.

    Subclasses must implement ``__iter__``, ``__len__``, ``set_epoch``,
    and the ``batch_size`` property.  Register with ``@register_sampler``
    to make the sampler available via YAML config.

    Example custom sampler::

        @register_sampler("my_sampler")
        class MySampler(BaseSampler):
            def __init__(self, sources, batch_size=1, seed=42, **kwargs):
                ...

            @classmethod
            def from_config(cls, sources, cfg):
                return cls(sources=sources, batch_size=cfg.get("batch_size", 1), ...)
    """

    @abstractmethod
    def __iter__(self) -> Iterator[int]:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def set_epoch(self, epoch: int) -> None:
        ...

    @property
    @abstractmethod
    def batch_size(self) -> int:
        ...

    def state_dict(self) -> dict:
        """Return serializable state for checkpoint/resume."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        """Restore from a checkpoint state dict."""
        pass

    @classmethod
    def from_config(cls, sources: list, cfg: dict) -> "BaseSampler":
        """Factory: build a sampler from YAML config.

        Parameters
        ----------
        sources :
            List of DataSource instances.
        cfg :
            Sampler config dict. Must contain ``type`` (str) to select
            the registered sampler class. All other keys are passed to
            the selected class's ``from_config()``.

        Example config::

            sampler:
              type: default
              batch_size: 8
              seed: 42
              task_balance:
                type: power_law
                params: {alpha: 0.3}
        """
        sampler_type = cfg.get("type", "default")
        sampler_cls = SAMPLER_REGISTRY.get(sampler_type)
        if sampler_cls is None:
            raise ValueError(
                f"Unknown sampler type: {sampler_type!r}. "
                f"Available: {list(SAMPLER_REGISTRY.keys())}"
            )
        # Delegate to the concrete class's from_config
        if cls is BaseSampler or cls is not sampler_cls:
            return sampler_cls.from_config(sources, cfg)
        # If called on the concrete class directly, subclass must override
        raise NotImplementedError(
            f"{cls.__name__} must implement from_config()"
        )


@register_sampler("default")
class X2RobotSampler(BaseSampler):
    """Distributed sampler with global task balance.

    Produces a flat sequence of tagged frame indices. When used with
    DataLoader(sampler=self, batch_size=N), indices are shuffled per epoch.

    Parameters
    ----------
    sources : list
        List of DataSource instances. Each must have ``total_frames``
        and ``frame_index`` attributes.
    batch_size : int
        Batch size. Must match the batch_size passed to DataLoader.
    task_balance : TaskBalanceStrategy, optional
        Global task-balance strategy. Controls per-task sampling counts
        across ALL sources. If None, all frames are used (natural proportion).
    seed : int
        Random seed for reproducibility.
    epoch : int
        Initial epoch number.
    num_replicas : int, optional
        Number of distributed ranks. Auto-detected if None.
    rank : int, optional
        This rank's index. Auto-detected if None.
    """

    def __init__(
        self,
        sources: list,  # List[DataSource]
        batch_size: int = 1,
        task_balance: Any = None,  # Optional[TaskBalanceStrategy]
        seed: int = 42,
        epoch: int = 0,
        consumed: int = 0,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        task_balance_report_path: Optional[str] = None,
        sample_episode_prefix_ratio: float = 1.0,
    ) -> None:
        self.sources = sources
        self._batch_size = batch_size
        self._task_balance = task_balance
        self._task_balance_report_path = task_balance_report_path
        self._last_task_balance_report_epoch: Optional[int] = None
        self._sample_episode_prefix_ratio = _validate_sample_episode_prefix_ratio(
            sample_episode_prefix_ratio
        )
        self._seed = seed
        self.epoch = epoch
        # Number of per-rank samples already trained on in the current epoch.
        # Resume will skip the first `_consumed` indices in __iter__.
        self._consumed = consumed

        # Auto-detect distributed settings
        if num_replicas is None:
            if torch.distributed.is_initialized():
                num_replicas = torch.distributed.get_world_size()
            else:
                num_replicas = 1
        if rank is None:
            if torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
            else:
                rank = 0
        self._world_size = num_replicas
        self._rank = rank

        # Pre-compute source offsets for tagged-index routing
        self._offsets = self._compute_offsets()

        # Build SamplerContext for episode resolution
        self._context = SamplerContext(sources=sources, offsets=self._offsets)

        # Pre-compute per-task frame indices (global across all sources).
        # This intentionally materializes large index arrays to preserve the
        # high-quality numpy shuffle semantics used by the sampler.
        self._task_frame_indices: Dict[str, List[int]] = {}
        self._task_episode_indices: Dict[str, List[Tuple[int, int]]] = {}
        self._saw_event_bounds = False
        self._build_task_indices()

        if (
            getattr(self._task_balance, "unit", "frames") == "events"
            and not self._saw_event_bounds
        ):
            n_episodes = sum(int(getattr(s, "num_episodes", 0) or 0) for s in sources)
            # train_test_split: 1.0 (and catalog export of that val split)
            # legitimately yields zero episodes.  An empty index cannot be
            # event-sliced; only a non-empty index without event_bounds is a
            # misconfiguration.
            if n_episodes:
                raise ValueError(
                    "task_balance unit='events' requires event-sliced data, but "
                    "no episode carries event_bounds. Add an 'event_clip' filter "
                    "(or otherwise produce event sub-episodes), or use "
                    "unit='frames'/'episodes'."
                )

        # Lazy cache for indices
        self._cached_indices: Optional[List[int]] = None
        self._cached_length: Optional[int] = None

    @classmethod
    def from_config(cls, sources: list, cfg: dict) -> "X2RobotSampler":
        """Build from a sampler config dict.

        Expected keys in *cfg*:
        - ``batch_size`` (int, default 1)
        - ``seed`` (int, default 42)
        - ``task_balance`` (dict, optional) -- passed to TaskBalanceStrategy.from_config()
        - ``sample_episode_prefix_ratio`` (float, default 1.0) -- keep only
          the first ratio of frames from each episode for sampler pools.
        - ``num_replicas`` (int, optional)
        - ``rank`` (int, optional)
        """
        from x2robot_dataset_v2.samplers.task_balance import TaskBalanceStrategy

        batch_size = cfg.get("batch_size", 1)
        seed = cfg.get("seed", 42)

        # Task balance
        task_balance = None
        if "task_balance" in cfg:
            task_balance = TaskBalanceStrategy.from_config(cfg["task_balance"])

        return cls(
            sources=sources,
            batch_size=batch_size,
            task_balance=task_balance,
            seed=seed,
            num_replicas=cfg.get("num_replicas"),
            rank=cfg.get("rank"),
            task_balance_report_path=_resolve_task_balance_report_path(cfg),
            sample_episode_prefix_ratio=cfg.get("sample_episode_prefix_ratio", 1.0),
        )

    def _compute_offsets(self) -> List[int]:
        """Compute cumulative frame-count boundaries for tagged-index routing."""
        offsets = [0]
        for src in self.sources:
            offsets.append(offsets[-1] + src.total_frames)
        return offsets

    @staticmethod
    def _build_range_list_with_progress(total: int, label: str) -> List[int]:
        """Build ``list(range(total))`` with observable progress logs."""
        indices: List[int] = []
        if total <= 0:
            return indices

        step = _progress_log_step(total)
        next_log = step
        last_log = time.monotonic()
        t0 = last_log
        chunk_size = int(
            os.environ.get("X2ROBOT_SAMPLER_INDEX_CHUNK_FRAMES", "1000000")
        )
        chunk_size = max(1, chunk_size)
        logger.info("Sampler %s build start: total_frames=%d", label, total)

        built = 0
        for chunk_start in range(0, total, chunk_size):
            chunk_end = min(chunk_start + chunk_size, total)
            indices.extend(range(chunk_start, chunk_end))
            built = chunk_end
            now = time.monotonic()
            if built >= next_log or built == total or now - last_log >= 60:
                elapsed = max(now - t0, 1e-9)
                rate = built / elapsed
                eta = (total - built) / rate if rate > 0 else 0.0
                logger.info(
                    "Sampler %s build progress: %d/%d (%.1f%%) "
                    "rate=%.0f frames/s elapsed=%s eta=%s",
                    label, built, total, built / total * 100.0,
                    rate, _format_seconds(elapsed), _format_seconds(eta),
                )
                last_log = now
                while next_log <= built:
                    next_log += step
        return indices

    def _build_task_indices(self) -> None:
        """Pre-compute per-task frame indices and episode info across all sources.

        Populates ``_task_frame_indices`` (task -> [global_frame_idx]) and
        ``_task_episode_indices`` (task -> [(episode_start_global_idx, num_frames)]).
        Progress logs make large materialized index builds observable.
        """
        total_episodes = sum(src.num_episodes for src in self.sources)
        total_frames = sum(
            _episode_prefix_frame_count(
                int(ep.num_frames), self._sample_episode_prefix_ratio
            )
            for src in self.sources
            for ep in src.frame_index.iter_episodes()
        )
        if total_episodes:
            logger.info(
                "Sampler task index build start: sources=%d episodes=%d "
                "frames=%d",
                len(self.sources), total_episodes, total_frames,
            )

        step = _progress_log_step(total_frames)
        next_log = step
        built_frames = 0
        built_episodes = 0
        last_log = time.monotonic()
        t0 = last_log
        chunk_size = int(
            os.environ.get("X2ROBOT_SAMPLER_INDEX_CHUNK_FRAMES", "1000000")
        )
        chunk_size = max(1, chunk_size)

        for s_idx, src in enumerate(self.sources):
            offset = self._offsets[s_idx]
            ep_start = 0
            for ep in src.frame_index.iter_episodes():
                task = getattr(ep, "task_name", "unknown")
                n_frames = int(ep.num_frames)
                if getattr(ep, "event_bounds", None) is not None:
                    self._saw_event_bounds = True
                sample_frames = _episode_prefix_frame_count(
                    n_frames, self._sample_episode_prefix_ratio
                )
                if sample_frames > 0:
                    task_indices = self._task_frame_indices.setdefault(task, [])
                    frame_start = offset + ep_start
                    frame_stop = frame_start + sample_frames
                    for chunk_start in range(frame_start, frame_stop, chunk_size):
                        chunk_stop = min(chunk_start + chunk_size, frame_stop)
                        task_indices.extend(range(chunk_start, chunk_stop))
                        built_frames += chunk_stop - chunk_start

                        now = time.monotonic()
                        if built_frames >= next_log or now - last_log >= 60:
                            elapsed = max(now - t0, 1e-9)
                            rate = built_frames / elapsed
                            eta = (
                                (total_frames - built_frames) / rate
                                if rate > 0 else 0.0
                            )
                            pct = (
                                built_frames / total_frames * 100.0
                                if total_frames else 100.0
                            )
                            logger.info(
                                "Sampler task index build progress: "
                                "episodes=%d/%d frames=%d/%d (%.1f%%) "
                                "tasks=%d current_task=%s "
                                "rate=%.0f frames/s elapsed=%s eta=%s",
                                built_episodes, total_episodes,
                                built_frames, total_frames, pct,
                                len(self._task_frame_indices), task, rate,
                                _format_seconds(elapsed), _format_seconds(eta),
                            )
                            last_log = now
                            while next_log <= built_frames:
                                next_log += step
                    self._task_episode_indices.setdefault(task, []).append(
                        (offset + ep_start, sample_frames)
                    )
                ep_start += ep.num_frames
                built_episodes += 1

                now = time.monotonic()
                if (
                    built_frames >= next_log
                    or built_episodes == total_episodes
                    or now - last_log >= 60
                ):
                    elapsed = max(now - t0, 1e-9)
                    rate = built_frames / elapsed
                    eta = (
                        (total_frames - built_frames) / rate
                        if rate > 0 else 0.0
                    )
                    pct = (
                        built_frames / total_frames * 100.0
                        if total_frames else 100.0
                    )
                    logger.info(
                        "Sampler task index build progress: episodes=%d/%d "
                        "frames=%d/%d (%.1f%%) tasks=%d "
                        "rate=%.0f frames/s elapsed=%s eta=%s",
                        built_episodes, total_episodes,
                        built_frames, total_frames, pct,
                        len(self._task_frame_indices), rate,
                        _format_seconds(elapsed), _format_seconds(eta),
                    )
                    last_log = now
                    while next_log <= built_frames:
                        next_log += step

    # ------------------------------------------------------------------ #
    # Phase 1: Global stratified sampling                                  #
    # ------------------------------------------------------------------ #

    def _phase1_global_sample(self, rng: np.random.RandomState) -> List[int]:
        """Sample frames globally based on task_balance strategy.

        If task_balance is None, return all eligible frames (natural proportion).
        If task_balance is provided, use it to compute per-task target counts.
        """
        if self._task_balance is None:
            if self._sample_episode_prefix_ratio < 1.0:
                return [
                    idx
                    for task in sorted(self._task_frame_indices)
                    for idx in self._task_frame_indices[task]
                ]
            # No task balance and full-episode sampling: use all frames.
            total = self._offsets[-1]
            return self._build_range_list_with_progress(total, "global-index")

        # Check if strategy supports episode-level control
        unit = getattr(self._task_balance, "unit", "frames")

        if unit == "events":
            return self._sample_by_events(rng)
        if unit == "episodes":
            return self._sample_by_episodes(rng)
        else:
            return self._sample_by_frames(rng)

    def _sample_by_frames(self, rng: np.random.RandomState) -> List[int]:
        """Sample at frame level using task_balance counts.

        **Downsampling** (n_sample ≤ n_available): sample without replacement.

        **Target capping** (n_sample > n_available): sample all available
        frames once, without replacement. This avoids repeated frame samples
        within an epoch when task_balance asks for more frames than exist.
        """
        task_counts = {t: len(idxs) for t, idxs in self._task_frame_indices.items()}
        task_ep_counts = {t: len(eps) for t, eps in self._task_episode_indices.items()}
        targets = self._task_balance.compute_counts(
            task_counts,
            epoch=self.epoch,
            task_episode_counts=task_ep_counts,
        )
        self._maybe_write_task_balance_report(
            unit="frames",
            task_available_counts=task_counts,
            task_episode_counts=task_ep_counts,
            targets=targets,
        )

        all_indices: List[int] = []
        effective_targets = {
            task: min(int(n), len(self._task_frame_indices[task]))
            for task, n in targets.items()
            if int(n) > 0 and task in self._task_frame_indices
        }
        total_target = sum(effective_targets.values())
        logger.info(
            "Sampler frame sampling start: epoch=%d tasks=%d target_frames=%d",
            self.epoch, len(effective_targets), total_target,
        )
        done = 0
        step = _progress_log_step(total_target)
        next_log = step
        last_log = time.monotonic()
        t0 = last_log

        for task, n_sample in effective_targets.items():
            if n_sample <= 0 or task not in self._task_frame_indices:
                continue
            available = self._task_frame_indices[task]
            n_available = len(available)

            # Downsampling or capped target: simple no-replace draw.
            chosen = rng.choice(n_available, size=n_sample, replace=False)
            all_indices.extend(available[i] for i in chosen)

            done += int(n_sample)
            now = time.monotonic()
            if done >= next_log or done >= total_target or now - last_log >= 60:
                elapsed = max(now - t0, 1e-9)
                rate = done / elapsed
                eta = (total_target - done) / rate if rate > 0 else 0.0
                logger.info(
                    "Sampler frame sampling progress: %d/%d (%.1f%%) "
                    "current_task=%s rate=%.0f frames/s elapsed=%s eta=%s",
                    done, total_target,
                    done / total_target * 100.0 if total_target else 100.0,
                    task, rate,
                    _format_seconds(elapsed), _format_seconds(eta),
                )
                last_log = now
                while next_log <= done:
                    next_log += step

        return all_indices

    def _sample_by_episodes(self, rng: np.random.RandomState) -> List[int]:
        """Sample at episode level: select N episodes per task, include all their frames."""
        task_ep_counts = {t: len(eps) for t, eps in self._task_episode_indices.items()}
        targets = self._task_balance.compute_counts(
            task_ep_counts,
            epoch=self.epoch,
            task_episode_counts=task_ep_counts,
        )
        task_frame_counts = {
            t: len(idxs) for t, idxs in self._task_frame_indices.items()
        }
        self._maybe_write_task_balance_report(
            unit="episodes",
            task_available_counts=task_frame_counts,
            task_episode_counts=task_ep_counts,
            targets=targets,
        )

        all_indices: List[int] = []
        for task, n_sample in targets.items():
            if n_sample <= 0 or task not in self._task_episode_indices:
                continue
            episodes = self._task_episode_indices[task]
            n_sample = min(n_sample, len(episodes))
            chosen_ep_idxs = rng.choice(len(episodes), size=n_sample, replace=False)
            for ep_idx in chosen_ep_idxs:
                start, n_frames = episodes[ep_idx]
                all_indices.extend(range(start, start + n_frames))

        return all_indices

    def _sample_by_events(self, rng: np.random.RandomState) -> List[int]:
        """Sample at event level: select N event sub-episodes per task and emit
        one anchor index per selected event.

        Unlike ``_sample_by_episodes`` (which expands every frame of a chosen
        episode), each selected event contributes exactly one index -- its
        sub-episode start.  Event-level processors (``event_window`` / VGA
        packing) reconstruct the whole clip from that anchor, so the per-task
        quota is measured in events, not frames, and long events are not
        favored by their frame count.
        """
        task_ep_counts = {t: len(eps) for t, eps in self._task_episode_indices.items()}
        targets = self._task_balance.compute_counts(
            task_ep_counts,
            epoch=self.epoch,
            task_episode_counts=task_ep_counts,
        )
        task_frame_counts = {
            t: len(idxs) for t, idxs in self._task_frame_indices.items()
        }
        self._maybe_write_task_balance_report(
            unit="events",
            task_available_counts=task_frame_counts,
            task_episode_counts=task_ep_counts,
            targets=targets,
        )

        all_indices: List[int] = []
        for task, n_sample in targets.items():
            if n_sample <= 0 or task not in self._task_episode_indices:
                continue
            episodes = self._task_episode_indices[task]
            n_sample = min(n_sample, len(episodes))
            chosen_ep_idxs = rng.choice(len(episodes), size=n_sample, replace=False)
            for ep_idx in chosen_ep_idxs:
                start, _n_frames = episodes[ep_idx]
                all_indices.append(start)

        return all_indices

    def _maybe_write_task_balance_report(
        self,
        *,
        unit: str,
        task_available_counts: Dict[str, int],
        task_episode_counts: Dict[str, int],
        targets: Dict[str, int],
    ) -> None:
        if not self._task_balance_report_path:
            return
        if self._rank != 0:
            return
        if self._last_task_balance_report_epoch == self.epoch:
            return

        tasks = sorted(
            set(task_available_counts)
            | set(task_episode_counts)
            | set(targets)
        )
        rows = []
        for task in tasks:
            target = max(0, int(targets.get(task, 0)))
            available_frames = int(task_available_counts.get(task, 0))
            available_episodes = int(task_episode_counts.get(task, 0))
            actual_count = (
                min(target, available_frames)
                if unit == "frames"
                else min(target, available_episodes)
            )
            task_exists = (
                task in self._task_frame_indices
                or task in self._task_episode_indices
            )
            if not task_exists:
                actual_count = 0
            rows.append(
                {
                    "task": task,
                    "available_frames": available_frames,
                    "available_episodes": available_episodes,
                    "target_unit": unit,
                    "target_count": target,
                    "actual_sampled_count": actual_count,
                    "oversampled": False,
                    "capped_by_available": target > available_frames
                    if unit == "frames"
                    else target > available_episodes,
                }
            )

        payload = {
            "sampler_type": "default",
            "epoch": self.epoch,
            "rank": self._rank,
            "world_size": self._world_size,
            "seed": self._seed,
            "task_balance": repr(self._task_balance),
            "sample_episode_prefix_ratio": self._sample_episode_prefix_ratio,
            "unit": unit,
            "total_available_frames": int(sum(task_available_counts.values())),
            "total_available_episodes": int(sum(task_episode_counts.values())),
            "total_target_count": int(sum(row["target_count"] for row in rows)),
            "tasks": rows,
        }
        _write_json_report(self._task_balance_report_path, payload)
        self._last_task_balance_report_epoch = self.epoch

    # ------------------------------------------------------------------ #
    # Phase 2: Rank sharding                                               #
    # ------------------------------------------------------------------ #

    def _phase2_rank_shard(
        self, global_indices: List[int], rng: np.random.RandomState
    ) -> List[int]:
        """Shuffle and stride-shard to this rank. Strictly non-overlapping."""
        if not global_indices:
            return []

        t0 = time.monotonic()
        logger.info(
            "Sampler rank sharding start: global_indices=%d world_size=%d rank=%d",
            len(global_indices), self._world_size, self._rank,
        )

        arr = np.array(global_indices, dtype=np.int64)
        logger.info(
            "Sampler rank sharding: numpy array materialized in %s",
            _format_seconds(time.monotonic() - t0),
        )

        shuffle_t0 = time.monotonic()
        rng.shuffle(arr)
        logger.info(
            "Sampler rank sharding: global shuffle done in %s",
            _format_seconds(time.monotonic() - shuffle_t0),
        )

        # Pad to world_size multiple (DistributedSampler convention)
        total = len(arr)
        remainder = total % self._world_size
        if remainder != 0:
            pad_size = self._world_size - remainder
            arr = np.concatenate([arr, arr[:pad_size]])

        # Stride shard
        rank_arr = arr[self._rank :: self._world_size]
        logger.info(
            "Sampler rank sharding done: rank_samples=%d elapsed=%s",
            len(rank_arr), _format_seconds(time.monotonic() - t0),
        )
        return rank_arr.tolist()

    # ------------------------------------------------------------------ #
    # Sampler interface                                                    #
    # ------------------------------------------------------------------ #

    def _compute_indices(self) -> List[int]:
        """Full two-phase computation for one epoch."""
        t0 = time.monotonic()
        rng = np.random.RandomState(self._seed + self.epoch)

        global_indices = self._phase1_global_sample(rng)
        rank_indices = self._phase2_rank_shard(global_indices, rng)

        # Simple shuffle — mixing ratio is controlled by TaskBalance in phase 1
        arr = np.array(rank_indices, dtype=np.int64)
        final_shuffle_t0 = time.monotonic()
        rng.shuffle(arr)
        indices = arr.tolist()
        logger.info(
            "Sampler epoch index build done: epoch=%d rank=%d samples=%d "
            "final_shuffle=%s total_elapsed=%s",
            self.epoch, self._rank, len(indices),
            _format_seconds(time.monotonic() - final_shuffle_t0),
            _format_seconds(time.monotonic() - t0),
        )
        return indices

    def _ensure_indices(self) -> None:
        """Lazily compute and cache indices for the current epoch."""
        if self._cached_indices is not None:
            return
        self._cached_indices = self._compute_indices()
        self._cached_length = len(self._cached_indices)

    def _validate_flat_iteration(self) -> None:
        """Reject subclasses whose logical sampling unit is not one index."""

    def __iter__(self) -> Iterator[int]:
        # Dynamic dispatch is intentional: even an explicit
        # X2RobotSampler.__iter__(subclass_instance) call must not bypass a
        # subclass's sampling-unit contract.
        self._validate_flat_iteration()
        self._ensure_indices()
        indices = self._cached_indices[self._consumed:]
        self._cached_indices = None  # free memory, will recompute next epoch
        return iter(indices)

    def __len__(self) -> int:
        """Number of samples remaining for the current rank in this epoch.

        Decreases as ``advance`` is called; resets when ``set_epoch`` is invoked.
        """
        self._ensure_indices()
        return max(self._cached_length - self._consumed, 0)

    def set_epoch(self, epoch: int) -> None:
        """Re-shuffle for a new epoch and reset the consumed counter.

        Idempotent: calling ``set_epoch(same_epoch)`` is a no-op and preserves
        ``consumed``. This matters on resume — the training loop typically calls
        ``set_epoch(start_epoch)`` on the first iteration, and naively resetting
        ``consumed`` here would clobber the value just restored by
        ``load_state_dict``.
        """
        if epoch == self.epoch:
            return
        self.epoch = epoch
        self._consumed = 0
        self._cached_indices = None
        self._cached_length = None

    def advance(self, n: int) -> None:
        """Mark ``n`` per-rank samples as fully trained on.

        Call this after each successful train step (typically with
        ``n == batch_size_per_rank``). The trainer is responsible for
        calling this *after* the ckpt for the same step is durably written,
        so the persisted ``consumed`` reflects "samples the model has
        already learned from".
        """
        if n < 0:
            raise ValueError(f"advance(n) requires n >= 0, got {n}")
        self._consumed += n

    @property
    def consumed(self) -> int:
        """Per-rank samples consumed so far in the current epoch."""
        return self._consumed

    def state_dict(self) -> dict:
        """Return serializable state for checkpoint/resume."""
        return {
            "epoch": self.epoch,
            "seed": self._seed,
            "consumed": self._consumed,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore from a checkpoint state dict.

        Older checkpoints without ``consumed`` resume from the start of the
        epoch (consumed = 0) — backwards compatible with epoch-boundary ckpts.
        """
        self._seed = state["seed"]
        self.epoch = state["epoch"]
        self._consumed = state.get("consumed", 0)
        self._cached_indices = None
        self._cached_length = None

    @property
    def batch_size(self) -> int:
        """Expose batch_size for DataLoader convenience."""
        return self._batch_size


@register_sampler("vga_packing")
class VGAPackingSampler(X2RobotSampler):
    """Camera-compatible fixed-K or frame-budget VGA event packing.

    VGA event packing concatenates all samples in one DataLoader batch into a
    single temporal pack.  Every event in that pack must therefore expose the
    same ordered logical camera layout: wall-x carries one ``camera_names`` row
    for the packed sample and uses it to construct physical view ids.

    This sampler preserves :class:`X2RobotSampler`'s task balancing and epoch
    shuffle, but forms complete packs *before* distributed rank sharding.  A
    pack can therefore never be split across ranks.  ``as_batch_sampler()``
    exposes the variable-size packs to PyTorch's ``DataLoader``.

    Ragged event lengths are intentionally *not* part of the compatibility
    key; :class:`VGAEpiloguePackingProcessor` supports different temporal
    lengths inside one pack.

    Config keys
    -----------
    packing_drop_last : bool
        Drop the incomplete tail of every camera-signature partition (default
        ``True``).  In fixed-K mode, ``False`` keeps a shorter final pack.
    segment_pack_budget_frames : int
        Maximum sum of sampled, aligned event frames in one pack.  ``0`` keeps
        fixed-K behavior.  An individual event is never split; a single event
        may exceed the budget and then forms a one-event pack, matching wall-x.
    max_segments_per_sample : int
        Hard event-count cap in budget mode.  Defaults to ``batch_size``.
    consecutive_event_sampling : bool
        Group same-episode events in temporal order instead of throughput
        packing unrelated camera-compatible events.
    consecutive_stride : int, optional
        Event stride between consecutive pack anchors.  The default is
        non-overlapping packs.
    consecutive_anchor_balanced : bool
        Budget mode only: build one greedy candidate starting at every event,
        then uniformly draw the normal non-overlapping epoch quota.  This
        balances the first (memory-anchor) segment without growing the epoch.
    distributed_pack_sharding : str
        ``"round_robin"`` preserves the original shuffled stride sharding.
        ``"length_balanced"`` groups similarly sized packs into synchronized
        distributed steps and assigns the longer pack in each step to the rank
        with the lowest accumulated frame cost.
    """

    def __init__(
        self,
        *args,
        packing_drop_last: bool = True,
        segment_pack_budget_frames: int = 0,
        max_segments_per_sample: Optional[int] = None,
        consecutive_event_sampling: bool = False,
        consecutive_stride: Optional[int] = None,
        consecutive_anchor_balanced: bool = False,
        distributed_pack_sharding: str = "round_robin",
        window_strategy: Any = None,
        action_num_views: int = 3,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.action_num_views = int(action_num_views)
        self.packing_drop_last = bool(packing_drop_last)
        self.segment_pack_budget_frames = int(segment_pack_budget_frames or 0)
        if self.segment_pack_budget_frames < 0:
            raise ValueError(
                "segment_pack_budget_frames must be >= 0, got "
                f"{self.segment_pack_budget_frames}"
            )
        self.max_segments_per_sample = int(
            max_segments_per_sample
            if max_segments_per_sample is not None
            else self._batch_size
        )
        if self.max_segments_per_sample < 1:
            raise ValueError(
                "max_segments_per_sample must be >= 1, got "
                f"{self.max_segments_per_sample}"
            )
        self.consecutive_event_sampling = bool(consecutive_event_sampling)
        self.consecutive_stride = (
            int(consecutive_stride) if consecutive_stride is not None else None
        )
        if self.consecutive_stride is not None and self.consecutive_stride < 1:
            raise ValueError(
                "consecutive_stride must be >= 1, got "
                f"{self.consecutive_stride}"
            )
        self.consecutive_anchor_balanced = bool(consecutive_anchor_balanced)
        if self.consecutive_anchor_balanced and not (
            self.consecutive_event_sampling
            and self.segment_pack_budget_frames > 0
        ):
            raise ValueError(
                "consecutive_anchor_balanced requires "
                "consecutive_event_sampling=true and "
                "segment_pack_budget_frames>0"
            )
        self.distributed_pack_sharding = str(
            distributed_pack_sharding
        ).strip().lower()
        if self.distributed_pack_sharding not in {
            "round_robin",
            "length_balanced",
        }:
            raise ValueError(
                "distributed_pack_sharding must be 'round_robin' or "
                f"'length_balanced', got {distributed_pack_sharding!r}"
            )
        self._packing_window_strategy = window_strategy
        if self.segment_pack_budget_frames > 0 and window_strategy is None:
            raise ValueError(
                "frame-budget VGA packing requires a window strategy so the "
                "sampler can account for the exact decoded event length"
            )
        if (
            self.distributed_pack_sharding == "length_balanced"
            and window_strategy is None
        ):
            raise ValueError(
                "length-balanced VGA pack sharding requires a window strategy "
                "so the sampler can compare exact decoded pack lengths"
            )
        self._cached_packs: Optional[List[List[int]]] = None
        self._cached_pack_count: Optional[int] = None
        self._event_frame_cost_cache: Dict[int, int] = {}

    @classmethod
    def from_config(cls, sources: list, cfg: dict) -> "VGAPackingSampler":
        from x2robot_dataset_v2.samplers.task_balance import TaskBalanceStrategy

        task_balance = None
        if "task_balance" in cfg:
            task_balance = TaskBalanceStrategy.from_config(cfg["task_balance"])
        return cls(
            sources=sources,
            batch_size=int(cfg.get("batch_size", 1)),
            task_balance=task_balance,
            seed=int(cfg.get("seed", 42)),
            num_replicas=cfg.get("num_replicas"),
            rank=cfg.get("rank"),
            task_balance_report_path=_resolve_task_balance_report_path(cfg),
            sample_episode_prefix_ratio=cfg.get(
                "sample_episode_prefix_ratio", 1.0
            ),
            packing_drop_last=cfg.get("packing_drop_last", True),
            segment_pack_budget_frames=cfg.get(
                "segment_pack_budget_frames", 0
            ),
            max_segments_per_sample=cfg.get("max_segments_per_sample"),
            consecutive_event_sampling=cfg.get(
                "consecutive_event_sampling", False
            ),
            consecutive_stride=cfg.get("consecutive_stride"),
            consecutive_anchor_balanced=cfg.get(
                "consecutive_anchor_balanced", False
            ),
            distributed_pack_sharding=cfg.get(
                "distributed_pack_sharding", "round_robin"
            ),
            window_strategy=cfg.get("_window_strategy"),
            action_num_views=int(cfg.get("action_num_views", 3)),
        )

    def _compute_indices(self) -> List[int]:
        return [index for pack in self._compute_packs() for index in pack]

    def _compute_packs(self) -> List[List[int]]:
        """Build global packs, shuffle them, then shard whole packs by rank."""
        rng = np.random.RandomState(self._seed + self.epoch)
        global_indices = self._phase1_global_sample(rng)
        rng.shuffle(global_indices)

        if self.consecutive_event_sampling:
            packs = self._build_consecutive_packs(global_indices)
        else:
            packs = self._build_throughput_packs(global_indices)

        chooser = random.Random(
            combine_seed(self._seed, self.epoch, "vga_packing_packs")
        )
        chooser.shuffle(packs)
        global_pack_count = len(packs)

        # Split packs into action / video-only classes BEFORE sharding so the
        # sharder can align video-only packs to the same train-step slot on
        # every rank. Camera-signature grouping makes each pack homogeneous:
        # episodes failing the vga_event ``action_num_views`` gate produce
        # video-only samples, and a step where only SOME ranks skip the
        # action branch desyncs FSDP collectives (grad-less rank hangs DP).
        action_packs: List[List[int]] = []
        video_packs: List[List[int]] = []
        for pack in packs:
            (action_packs if self._pack_is_action(pack) else video_packs).append(pack)
        if video_packs:
            logger.info(
                "VGA packing sampler: %d video-only packs (of %d) will be "
                "scheduled on rank-aligned steps (action_num_views=%d)",
                len(video_packs), len(packs), self.action_num_views,
            )

        rank_packs, padded_packs, rank_frame_costs = (
            self._shard_complete_packs(action_packs, video_packs, chooser)
        )
        logger.info(
            "VGA packing sampler built packs: epoch=%d consecutive=%s "
            "budget_frames=%d max_segments=%d global_packs=%d "
            "distributed_sharding=%s distributed_pad=%d rank=%d/%d "
            "rank_packs=%d rank_frame_cost=%s all_rank_frame_costs=%s",
            self.epoch,
            self.consecutive_event_sampling,
            self.segment_pack_budget_frames,
            self.max_segments_per_sample,
            global_pack_count,
            self.distributed_pack_sharding,
            padded_packs,
            self._rank,
            self._world_size,
            len(rank_packs),
            (
                rank_frame_costs[self._rank]
                if rank_frame_costs
                else "not_computed"
            ),
            rank_frame_costs,
        )
        return rank_packs

    def _shard_complete_packs(
        self,
        action_packs: List[List[int]],
        video_packs: List[List[int]],
        chooser: random.Random,
    ) -> Tuple[List[List[int]], int, List[int]]:
        """Pad and shard complete packs without splitting a temporal sequence.

        ``length_balanced`` optimizes the quantity that matters to synchronous
        DDP: the pack cost seen by every rank at the same train step.  Packs are
        sorted by exact sampled/aligned frame count, divided into world-size
        groups, and assigned within each group against accumulated rank load.
        Shuffling the finished groups retains random step order without
        destroying the cross-rank length matching.

        Action and video-only packs are padded and grouped into steps
        SEPARATELY so every step is class-uniform across ranks: on a
        video-only step all ranks skip the action branch together, keeping
        FSDP/DDP collectives aligned (a lone grad-less rank would hang DP).
        The final shuffle mixes both classes into a random step order.
        """
        if not action_packs and not video_packs:
            return [], 0, [0] * self._world_size

        if self.distributed_pack_sharding == "round_robin":
            steps: List[List[List[int]]] = []
            padded_packs = 0
            for class_packs in (action_packs, video_packs):
                if not class_packs:
                    continue
                class_input = list(class_packs)
                remainder = len(class_input) % self._world_size
                class_pad = self._world_size - remainder if remainder else 0
                if class_pad:
                    class_input.extend(
                        class_input[i % len(class_input)]
                        for i in range(class_pad)
                    )
                padded_packs += class_pad
                steps.extend(
                    class_input[start : start + self._world_size]
                    for start in range(0, len(class_input), self._world_size)
                )
            chooser.shuffle(steps)
            rank_packs = [step[self._rank] for step in steps]
            # Preserve the legacy path's cost: it does not need to resolve
            # every event window merely for diagnostics.
            return rank_packs, padded_packs, []

        rank_frame_costs = [0] * self._world_size
        distributed_steps: List[List[List[int]]] = []
        padded_packs = 0
        for class_packs in (action_packs, video_packs):
            if not class_packs:
                continue
            remainder = len(class_packs) % self._world_size
            class_pad = self._world_size - remainder if remainder else 0
            padded_packs += class_pad

            weighted_packs = [
                (self._pack_frame_cost(pack), order, pack)
                for order, pack in enumerate(class_packs)
            ]
            if class_pad:
                # Repeating the cheapest packs minimizes both distributed
                # padding work and the imbalance of the final short-cost step.
                cheapest = sorted(
                    weighted_packs,
                    key=lambda item: (item[0], item[1]),
                )
                for pad_idx in range(class_pad):
                    cost, _, pack = cheapest[pad_idx % len(cheapest)]
                    weighted_packs.append((cost, len(weighted_packs), pack))

            weighted_packs.sort(key=lambda item: (-item[0], item[1]))
            for start in range(0, len(weighted_packs), self._world_size):
                step_items = weighted_packs[start : start + self._world_size]
                # Largest pack goes to the currently lightest rank.  The
                # secondary rank key makes the plan deterministic on equal
                # accumulated load.
                available_ranks = sorted(
                    range(self._world_size),
                    key=lambda rank: (rank_frame_costs[rank], rank),
                )
                step: List[Optional[List[int]]] = [None] * self._world_size
                for (cost, _, pack), rank in zip(step_items, available_ranks):
                    step[rank] = pack
                    rank_frame_costs[rank] += cost
                distributed_steps.append(
                    [pack for pack in step if pack is not None]
                )

        chooser.shuffle(distributed_steps)
        rank_packs = [step[self._rank] for step in distributed_steps]
        return rank_packs, padded_packs, rank_frame_costs

    def _event_is_action(self, tagged_idx: int, episode: Any = None) -> bool:
        """Whether the sample at *tagged_idx* will carry action tensors.

        *episode* may be passed by callers that already resolved it, to avoid
        a second catalog lookup per event during grouping.

        Two independent gates decide this, mirroring the dataset pipeline:

        * the owning source anti-defines ``processors.action`` (``null``) --
          the action processor never runs, so the sample is video-only no
          matter how many cameras it has;
        * the vga_event processor's ``action_num_views`` gate -- episodes
          whose camera count differs emit video-only samples. ``0`` disables
          this gate (matching the processor).
        """
        get_source = getattr(self._context, "get_source", None)
        source = get_source(tagged_idx) if get_source is not None else None
        if (
            source is not None
            and hasattr(source, "processor_disabled")
            and source.processor_disabled("action")
        ):
            return False
        action_num_views = int(getattr(self, "action_num_views", 3))
        if action_num_views <= 0:
            return True
        if episode is None:
            episode, _ = self._context.resolve_episode(tagged_idx)
        return len(getattr(episode, "cam_mapping", None) or {}) == action_num_views

    def _pack_is_action(self, pack: List[int]) -> bool:
        """Pack-level has-action class.

        ``_camera_compatibility_key`` folds ``_event_is_action`` into the
        grouping key, so every pack is homogeneous and any member is
        representative.
        """
        if not pack:
            return True
        return self._event_is_action(pack[0])

    def _pack_frame_cost(self, pack: List[int]) -> int:
        """Exact sampled/aligned frame count used as the pack compute proxy."""
        return sum(self._event_frame_cost(tagged_idx) for tagged_idx in pack)

    def _build_throughput_packs(
        self,
        indices: List[int],
    ) -> List[List[int]]:
        groups: Dict[Tuple[Any, ...], List[int]] = {}
        for tagged_idx in indices:
            groups.setdefault(
                self._camera_compatibility_key(tagged_idx), []
            ).append(tagged_idx)

        packs: List[List[int]] = []
        dropped = 0
        for group_indices in groups.values():
            group_packs, group_dropped = self._pack_ordered_indices(
                group_indices,
                keep_fixed_tail=not self.packing_drop_last,
            )
            packs.extend(group_packs)
            dropped += group_dropped
        logger.info(
            "VGA throughput packing grouped indices: groups=%d packs=%d "
            "input=%d dropped=%d",
            len(groups), len(packs), len(indices), dropped,
        )
        return packs

    def _build_consecutive_packs(
        self,
        indices: List[int],
    ) -> List[List[int]]:
        # ``event_caption_source`` is part of the identity key below.  HQ data
        # can expose two independent annotations (for example
        # human_segment_caption and action_caption) for the same physical
        # episode; merging those into one temporal stream creates duplicate or
        # interleaved starts and is not a valid consecutive sequence.
        by_episode: Dict[Tuple[Any, ...], List[int]] = {}
        for tagged_idx in indices:
            by_episode.setdefault(
                self._episode_identity_key(tagged_idx), []
            ).append(tagged_idx)

        packs: List[List[int]] = []
        anchor_candidates: List[List[int]] = []
        anchor_epoch_quota = 0
        dropped = 0
        timeline_count = 0
        duplicate_start_lanes = 0
        for episode_indices in by_episode.values():
            ordered = sorted(episode_indices, key=self._event_order_key)
            timelines = self._split_strict_event_timelines(ordered)
            timeline_count += len(timelines)
            duplicate_start_lanes += max(0, len(timelines) - 1)
            for timeline in timelines:
                if self.segment_pack_budget_frames > 0:
                    if self.consecutive_anchor_balanced:
                        for anchor in range(len(timeline)):
                            pack, _ = self._greedy_budget_pack(timeline, anchor)
                            anchor_candidates.append(pack)
                        # Match wall-x's fixed epoch-length behavior: the full
                        # one-candidate-per-anchor pool is sampled uniformly,
                        # but only as many packs are consumed as non-overlapping
                        # greedy packing would have produced.
                        cursor = 0
                        while cursor < len(timeline):
                            _, cursor = self._greedy_budget_pack(timeline, cursor)
                            anchor_epoch_quota += 1
                    else:
                        start = 0
                        while start < len(timeline):
                            pack, next_start = self._greedy_budget_pack(
                                timeline, start
                            )
                            packs.append(pack)
                            start = (
                                start + self.consecutive_stride
                                if self.consecutive_stride is not None
                                else next_start
                            )
                    continue

                pack_size = int(self._batch_size)
                stride = self.consecutive_stride or pack_size
                start = 0
                while start < len(timeline):
                    pack = timeline[start : start + pack_size]
                    if len(pack) < pack_size and self.packing_drop_last:
                        dropped += len(pack)
                        break
                    if pack:
                        packs.append(pack)
                    start += stride
        if anchor_candidates:
            chooser = random.Random(
                combine_seed(
                    self._seed,
                    self.epoch,
                    "vga_packing_anchor_balanced",
                )
            )
            chooser.shuffle(anchor_candidates)
            packs.extend(anchor_candidates[:anchor_epoch_quota])
        logger.info(
            "VGA consecutive packing grouped indices: episode_streams=%d "
            "timelines=%d duplicate_start_lanes=%d packs=%d input=%d "
            "dropped=%d anchor_candidates=%d anchor_quota=%d",
            len(by_episode), timeline_count, duplicate_start_lanes,
            len(packs), len(indices), dropped,
            len(anchor_candidates), anchor_epoch_quota,
        )
        return packs

    def _split_strict_event_timelines(
        self,
        ordered: List[int],
    ) -> List[List[int]]:
        """Partition one annotation stream into strictly increasing lanes.

        Some annotation files contain two events from the same caption source
        with the same start but different ends.  Keeping both is useful, but
        putting both in one consecutive pack violates the temporal contract.
        Greedily assigning each event to a compatible lane preserves every
        sample while making every resulting lane safe for the epilogue.
        """
        timelines: List[List[int]] = []
        last_starts: List[int] = []
        for tagged_idx in ordered:
            start = int(self._event_order_key(tagged_idx)[0])
            compatible = [
                lane_idx
                for lane_idx, last_start in enumerate(last_starts)
                if last_start < start
            ]
            if compatible:
                # Continue the temporally closest lane.  This keeps the main
                # stream dense while duplicate annotations branch only when
                # strict monotonicity requires it.
                lane_idx = max(compatible, key=lambda idx: last_starts[idx])
                timelines[lane_idx].append(tagged_idx)
                last_starts[lane_idx] = start
            else:
                timelines.append([tagged_idx])
                last_starts.append(start)
        return timelines

    def _pack_ordered_indices(
        self,
        indices: List[int],
        *,
        keep_fixed_tail: bool,
    ) -> Tuple[List[List[int]], int]:
        if self.segment_pack_budget_frames > 0:
            packs: List[List[int]] = []
            start = 0
            while start < len(indices):
                pack, start = self._greedy_budget_pack(indices, start)
                packs.append(pack)
            return packs, 0

        pack_size = int(self._batch_size)
        packs = [
            indices[start : start + pack_size]
            for start in range(0, len(indices), pack_size)
        ]
        dropped = 0
        if packs and len(packs[-1]) < pack_size and not keep_fixed_tail:
            dropped = len(packs.pop())
        return packs, dropped

    def _greedy_budget_pack(
        self,
        ordered: List[int],
        start: int,
    ) -> Tuple[List[int], int]:
        budget = self.segment_pack_budget_frames
        pack: List[int] = []
        total_frames = 0
        cursor = start
        while cursor < len(ordered):
            tagged_idx = ordered[cursor]
            event_frames = self._event_frame_cost(tagged_idx)
            if pack and (
                total_frames + event_frames > budget
                or len(pack) >= self.max_segments_per_sample
            ):
                break
            pack.append(tagged_idx)
            total_frames += event_frames
            cursor += 1
        # The first event is always accepted, even if it alone exceeds budget.
        return pack, cursor

    def _event_frame_cost(self, tagged_idx: int) -> int:
        cache = getattr(self, "_event_frame_cost_cache", None)
        if cache is None:
            cache = {}
            self._event_frame_cost_cache = cache
        if tagged_idx in cache:
            return cache[tagged_idx]
        episode, frame_local_idx = self._context.resolve_episode(tagged_idx)
        if getattr(episode, "no_static_frames", None) is not None:
            frame_idx = episode.no_static_frames[
                int(getattr(episode, "iter_st", 0)) + frame_local_idx
            ]
        else:
            frame_idx = (
                int(getattr(episode, "st_frame", 0))
                + int(getattr(episode, "iter_st", 0))
                + frame_local_idx
            )
        indices = self._packing_window_strategy.compute_flat(
            episode,
            frame_idx,
            rng=random.Random(tagged_idx),
        )
        cost = len(indices)
        cache[tagged_idx] = cost
        return cost

    def _episode_identity_key(self, tagged_idx: int) -> Tuple[Any, ...]:
        episode, _ = self._context.resolve_episode(tagged_idx)
        return (
            self._context.get_source_name(tagged_idx),
            str(getattr(episode, "path", "")),
            str(getattr(episode, "event_caption_source", "") or ""),
        )

    def _event_order_key(self, tagged_idx: int) -> Tuple[int, int]:
        episode, frame_local_idx = self._context.resolve_episode(tagged_idx)
        bounds = getattr(episode, "event_bounds", None)
        if bounds:
            return int(bounds[0]), int(tagged_idx)
        frames = getattr(episode, "no_static_frames", None)
        if frames:
            position = int(getattr(episode, "iter_st", 0)) + frame_local_idx
            return int(frames[position]), int(tagged_idx)
        return (
            int(getattr(episode, "st_frame", 0)) + frame_local_idx,
            int(tagged_idx),
        )

    def as_batch_sampler(self):
        """Return a PyTorch-compatible batch sampler yielding complete packs."""
        return _VGAPackingBatchSampler(self)

    def _ensure_packs(self) -> None:
        if self._cached_packs is not None:
            return
        self._cached_packs = self._compute_packs()
        self._cached_pack_count = len(self._cached_packs)

    def iter_batches(self) -> Iterator[List[int]]:
        self._ensure_packs()
        assert self._cached_packs is not None
        # For packing, one sampler unit is one model-facing pack (outer batch
        # size 1), so checkpoint ``consumed`` counts packs rather than the
        # variable number of raw events inside them.
        packs = self._cached_packs[self._consumed :]
        self._cached_packs = None
        self._cached_pack_count = None
        return iter(packs)

    @property
    def num_batches(self) -> int:
        self._ensure_packs()
        assert self._cached_pack_count is not None
        return max(self._cached_pack_count - self._consumed, 0)

    def _validate_flat_iteration(self) -> None:
        raise RuntimeError(
            "VGAPackingSampler yields complete variable-size event packs, not "
            "a flat index stream. Pass sampler.as_batch_sampler() as "
            "DataLoader(batch_sampler=...) instead of using sampler= and "
            "batch_size=. Flattening would lose pack boundaries and interpret "
            "the checkpoint consumed count with the wrong unit."
        )

    def __iter__(self) -> Iterator[int]:
        self._validate_flat_iteration()
        raise AssertionError("unreachable")

    def __len__(self) -> int:
        self._ensure_packs()
        assert self._cached_packs is not None
        return sum(len(pack) for pack in self._cached_packs[self._consumed :])

    def set_epoch(self, epoch: int) -> None:
        if epoch == self.epoch:
            return
        super().set_epoch(epoch)
        self._cached_packs = None
        self._cached_pack_count = None

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self._cached_packs = None
        self._cached_pack_count = None

    def _group_camera_compatible_packs(
        self,
        indices: List[int],
    ) -> List[int]:
        """Backward-compatible test helper for fixed-K throughput grouping."""
        packs = self._build_throughput_packs(indices)
        return [tagged_idx for pack in packs for tagged_idx in pack]

    def _camera_compatibility_key(self, tagged_idx: int) -> Tuple[Any, ...]:
        episode, _ = self._context.resolve_episode(tagged_idx)
        cam_mapping = getattr(episode, "cam_mapping", None) or {}
        # VGAEpiloguePackingProcessor refuses packs mixing action and
        # video-only events, so the has-action class must be part of the
        # grouping key: a video-only source (``processors.action: null``) can
        # share the exact camera layout of action data.
        action_tag = (
            "action" if self._event_is_action(tagged_idx, episode) else "video",
        )
        if cam_mapping:
            # VGAEpilogueProcessor assigns view slots in CANONICAL_VIEW_ORDER
            # of the logical names, so the same helper defines compatibility:
            # topics differing only in raw camera names share a partition.
            return ("mapped",) + action_tag + canonical_view_names(cam_mapping)

        # Without declared camera metadata the final decode-time layout is not
        # knowable from the index alone.  Keep grouping conservative: only mix
        # events from the same source/task instead of treating every unmapped
        # dataset as camera-compatible.
        return (
            "unmapped",
            self._context.get_source_name(tagged_idx),
            str(getattr(episode, "task_name", "unknown")),
        ) + action_tag


class _VGAPackingBatchSampler:
    """Thin adapter because DataLoader's ``batch_sampler`` expects batches."""

    def __init__(self, sampler: VGAPackingSampler) -> None:
        self.sampler = sampler

    def __iter__(self) -> Iterator[List[int]]:
        return self.sampler.iter_batches()

    def __len__(self) -> int:
        return self.sampler.num_batches


@register_sampler("pretrain_streaming")
class StreamingPretrainSampler(BaseSampler):
    """Rank-local streaming sampler for large pretraining mixtures.

    This sampler is intended for billion-frame pretraining configs where the
    legacy ``default`` sampler's per-frame task lists and full epoch index list
    are too large to materialize. It preserves frame-level task balance by
    storing per-task episode ranges, then uses stateless pseudo-random
    permutations to map each rank-local position directly to one frame id.

    Supported task-balance granularity is ``unit == "frames"``. This includes
    ``episode_scaled`` because it computes an episode-derived frame budget.
    Episode-unit balancing still belongs to the legacy sampler until a
    streaming whole-episode implementation is added.
    """

    def __init__(
        self,
        sources: list,
        batch_size: int = 1,
        task_balance: Any = None,
        seed: int = 42,
        epoch: int = 0,
        consumed: int = 0,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        task_balance_report_path: Optional[str] = None,
        sample_episode_prefix_ratio: float = 1.0,
        locality_block_size: int = 1,
        shuffle_buffer_size: int = 0,
    ) -> None:
        self.sources = sources
        self._batch_size = int(batch_size)
        self._task_balance = task_balance
        self._task_balance_report_path = task_balance_report_path
        self._last_task_balance_report_epoch: Optional[int] = None
        self._sample_episode_prefix_ratio = _validate_sample_episode_prefix_ratio(
            sample_episode_prefix_ratio
        )
        self._seed = int(seed)
        self.epoch = int(epoch)
        self._consumed = int(consumed)
        self._locality_block_size = max(1, int(locality_block_size))
        self._shuffle_buffer_size = max(0, int(shuffle_buffer_size))

        if num_replicas is None:
            if torch.distributed.is_initialized():
                num_replicas = torch.distributed.get_world_size()
            else:
                num_replicas = 1
        if rank is None:
            if torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
            else:
                rank = 0
        self._world_size = int(num_replicas)
        self._rank = int(rank)
        if self._world_size < 1:
            raise ValueError(f"num_replicas must be >= 1, got {self._world_size}")
        if self._rank < 0 or self._rank >= self._world_size:
            raise ValueError(
                f"rank must be in [0, {self._world_size}), got {self._rank}"
            )

        self._offsets = self._compute_offsets()
        self._context = SamplerContext(sources=sources, offsets=self._offsets)
        self._task_ranges: List[_TaskRange] = []
        self._task_ranges_by_name: Dict[str, _TaskRange] = {}
        self._epoch_plan_cache: Optional[
            Tuple[int, List[_TaskPlan], np.ndarray, int, int]
        ] = None
        self._build_task_ranges()

    @classmethod
    def from_config(cls, sources: list, cfg: dict) -> "StreamingPretrainSampler":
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
        )

    def _compute_offsets(self) -> List[int]:
        offsets = [0]
        for src in self.sources:
            offsets.append(offsets[-1] + src.total_frames)
        return offsets

    def _build_task_ranges(self) -> None:
        builders: Dict[str, Tuple[List[int], List[int]]] = {}
        total_episodes = sum(src.num_episodes for src in self.sources)
        total_frames = sum(
            _episode_prefix_frame_count(
                int(ep.num_frames), self._sample_episode_prefix_ratio
            )
            for src in self.sources
            for ep in src.frame_index.iter_episodes()
        )
        logger.info(
            "Streaming pretrain sampler task range build start: "
            "sources=%d episodes=%d frames=%d",
            len(self.sources),
            total_episodes,
            total_frames,
        )

        step = _progress_log_step(total_frames)
        next_log = step
        built_frames = 0
        built_episodes = 0
        last_log = time.monotonic()
        t0 = last_log

        for source_idx, src in enumerate(self.sources):
            offset = self._offsets[source_idx]
            ep_start = 0
            for ep in src.frame_index.iter_episodes():
                n_frames = max(0, int(ep.num_frames))
                sample_frames = _episode_prefix_frame_count(
                    n_frames, self._sample_episode_prefix_ratio
                )
                if sample_frames > 0:
                    task = getattr(ep, "task_name", "unknown")
                    starts, lengths = builders.setdefault(task, ([], []))
                    starts.append(offset + ep_start)
                    lengths.append(sample_frames)
                    built_frames += sample_frames

                ep_start += n_frames
                built_episodes += 1

                now = time.monotonic()
                if (
                    built_frames >= next_log
                    or built_episodes == total_episodes
                    or now - last_log >= 60
                ):
                    elapsed = max(now - t0, 1e-9)
                    rate = built_frames / elapsed
                    eta = (total_frames - built_frames) / rate if rate > 0 else 0.0
                    pct = built_frames / total_frames * 100.0 if total_frames else 100.0
                    logger.info(
                        "Streaming pretrain sampler task range build progress: "
                        "episodes=%d/%d frames=%d/%d (%.1f%%) tasks=%d "
                        "rate=%.0f frames/s elapsed=%s eta=%s",
                        built_episodes,
                        total_episodes,
                        built_frames,
                        total_frames,
                        pct,
                        len(builders),
                        rate,
                        _format_seconds(elapsed),
                        _format_seconds(eta),
                    )
                    last_log = now
                    while next_log <= built_frames:
                        next_log += step

        task_ranges: List[_TaskRange] = []
        for task, (starts_list, lengths_list) in builders.items():
            starts = np.asarray(starts_list, dtype=np.int64)
            lengths = np.asarray(lengths_list, dtype=np.int64)
            cum_lengths = np.cumsum(lengths, dtype=np.int64)
            total = int(cum_lengths[-1]) if len(cum_lengths) else 0
            if total <= 0:
                continue
            task_ranges.append(
                _TaskRange(
                    task=task,
                    starts=starts,
                    lengths=lengths,
                    cum_lengths=cum_lengths,
                    total_frames=total,
                    num_episodes=int(len(lengths)),
                )
            )

        self._task_ranges = task_ranges
        self._task_ranges_by_name = {tr.task: tr for tr in task_ranges}
        logger.info(
            "Streaming pretrain sampler task range build done: tasks=%d "
            "episodes=%d frames=%d",
            len(self._task_ranges),
            total_episodes,
            total_frames,
        )

    def _compute_targets(self) -> Dict[str, int]:
        task_frame_counts = {tr.task: tr.total_frames for tr in self._task_ranges}
        if self._task_balance is None:
            return task_frame_counts

        unit = getattr(self._task_balance, "unit", "frames")
        if unit != "frames":
            raise ValueError(
                "sampler type 'pretrain_streaming' currently supports only "
                "frame-level task_balance (unit='frames'), including "
                "'episode_scaled'. Use sampler type 'default' for "
                "unit='episodes' or unit='events'."
            )

        task_episode_counts = {tr.task: tr.num_episodes for tr in self._task_ranges}
        targets = self._task_balance.compute_counts(
            task_frame_counts,
            epoch=self.epoch,
            task_episode_counts=task_episode_counts,
        )
        filtered_targets = {
            task: max(0, int(count))
            for task, count in targets.items()
            if task in self._task_ranges_by_name
        }
        self._maybe_write_task_balance_report(
            task_available_counts=task_frame_counts,
            task_episode_counts=task_episode_counts,
            targets=filtered_targets,
        )
        return {
            task: min(count, self._task_ranges_by_name[task].total_frames)
            for task, count in filtered_targets.items()
        }

    def _maybe_write_task_balance_report(
        self,
        *,
        task_available_counts: Dict[str, int],
        task_episode_counts: Dict[str, int],
        targets: Dict[str, int],
    ) -> None:
        if not self._task_balance_report_path:
            return
        if self._rank != 0:
            return
        if self._last_task_balance_report_epoch == self.epoch:
            return

        tasks = sorted(
            set(task_available_counts)
            | set(task_episode_counts)
            | set(targets)
        )
        rows = []
        for task in tasks:
            target = max(0, int(targets.get(task, 0)))
            available_frames = int(task_available_counts.get(task, 0))
            rows.append(
                {
                    "task": task,
                    "available_frames": available_frames,
                    "available_episodes": int(task_episode_counts.get(task, 0)),
                    "target_unit": "frames",
                    "target_count": target,
                    "actual_sampled_count": min(target, available_frames)
                    if target > 0 and task in self._task_ranges_by_name
                    else 0,
                    "oversampled": False,
                    "capped_by_available": target > available_frames,
                }
            )

        payload = {
            "sampler_type": "pretrain_streaming",
            "epoch": self.epoch,
            "rank": self._rank,
            "world_size": self._world_size,
            "seed": self._seed,
            "task_balance": repr(self._task_balance),
            "sample_episode_prefix_ratio": self._sample_episode_prefix_ratio,
            "unit": "frames",
            "total_available_frames": int(sum(task_available_counts.values())),
            "total_available_episodes": int(sum(task_episode_counts.values())),
            "total_target_count": int(sum(row["target_count"] for row in rows)),
            "tasks": rows,
        }
        _write_json_report(self._task_balance_report_path, payload)
        self._last_task_balance_report_epoch = self.epoch

    def _get_epoch_plan(self) -> Tuple[List[_TaskPlan], np.ndarray, int, int]:
        cached = self._epoch_plan_cache
        if cached is not None and cached[0] == self.epoch:
            _, plans, prefix_ends, total_target, rank_samples = cached
            return plans, prefix_ends, total_target, rank_samples

        targets = self._compute_targets()
        plans: List[_TaskPlan] = []
        prefix_ends: List[int] = []
        prefix = 0
        for tr in self._task_ranges:
            target = int(targets.get(tr.task, 0))
            if target <= 0:
                continue
            start = prefix
            prefix += target
            plans.append(
                _TaskPlan(
                    task_range=tr,
                    target_frames=target,
                    prefix_start=start,
                    prefix_end=prefix,
                    seed=combine_seed(self._seed, self.epoch, "task-plan", tr.task),
                )
            )
            prefix_ends.append(prefix)

        total_target = prefix
        if (
            total_target > 0
            and self._world_size > 1
            and self._locality_block_size > 1
        ):
            alignment = self._world_size * self._locality_block_size
            if total_target % alignment != 0:
                raise ValueError(
                    "sampler type 'pretrain_streaming' with "
                    "locality_block_size > 1 and num_replicas > 1 currently "
                    "requires the epoch target frame count to be divisible by "
                    "num_replicas * locality_block_size. Otherwise the current "
                    "block-level DDP partition can duplicate some blocks and "
                    "miss others. Got target_frames="
                    f"{total_target}, num_replicas={self._world_size}, "
                    f"locality_block_size={self._locality_block_size}. Disable "
                    "locality_block_size or use an aligned target until the "
                    "tail-block path is implemented."
                )
        rank_samples = (
            (total_target + self._world_size - 1) // self._world_size
            if total_target > 0
            else 0
        )
        prefix_array = np.asarray(prefix_ends, dtype=np.int64)
        self._epoch_plan_cache = (
            self.epoch,
            plans,
            prefix_array,
            total_target,
            rank_samples,
        )
        logger.info(
            "Streaming pretrain sampler epoch plan: epoch=%d tasks=%d "
            "target_frames=%d world_size=%d rank=%d rank_samples=%d",
            self.epoch,
            len(plans),
            total_target,
            self._world_size,
            self._rank,
            rank_samples,
        )
        return plans, prefix_array, total_target, rank_samples

    @staticmethod
    def _map_task_slot_to_frame_ordinal(
        local_slot: int,
        target_frames: int,
        available_frames: int,
        seed: int,
        locality_block_size: int = 1,
    ) -> int:
        if available_frames <= 0:
            raise ValueError("cannot sample from an empty task")
        if local_slot < 0 or local_slot >= target_frames:
            raise IndexError(
                f"local slot {local_slot} out of range [0, {target_frames})"
            )

        locality_block_size = max(1, int(locality_block_size))
        if locality_block_size > 1:
            block_size = min(locality_block_size, available_frames)
            local_block = local_slot // block_size
            within_block = local_slot % block_size
            target_blocks = (target_frames + block_size - 1) // block_size
            available_blocks = (available_frames + block_size - 1) // block_size

            if target_blocks <= available_blocks:
                mapped_block = permute_index(local_block, available_blocks, seed)
            else:
                full_rounds = target_blocks // available_blocks
                round_idx = local_block // available_blocks
                if round_idx < full_rounds:
                    block_offset = local_block % available_blocks
                    mapped_block = permute_index(
                        block_offset,
                        available_blocks,
                        combine_seed(seed, round_idx),
                    )
                else:
                    tail_offset = local_block - full_rounds * available_blocks
                    mapped_block = permute_index(
                        tail_offset,
                        available_blocks,
                        combine_seed(seed, full_rounds),
                    )

            block_start = mapped_block * block_size
            if block_start + within_block >= available_frames:
                # The final source block can be shorter than block_size. Clamp
                # within the task rather than crossing into another task range.
                block_start = max(0, available_frames - block_size)
            return min(block_start + within_block, available_frames - 1)

        if target_frames <= available_frames:
            return permute_index(local_slot, available_frames, seed)

        full_rounds = target_frames // available_frames
        round_idx = local_slot // available_frames
        if round_idx < full_rounds:
            offset = local_slot % available_frames
            return permute_index(
                offset, available_frames, combine_seed(seed, round_idx)
            )

        tail_offset = local_slot - full_rounds * available_frames
        return permute_index(
            tail_offset, available_frames, combine_seed(seed, full_rounds)
        )

    def _resolve_global_slot(
        self,
        slot: int,
        plans: List[_TaskPlan],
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
        return tr.resolve_frame_ordinal(ordinal)

    def __iter__(self) -> Iterator[int]:
        plans, prefix_ends, total_target, rank_samples = self._get_epoch_plan()
        if total_target <= 0 or self._consumed >= rank_samples:
            return iter(())

        global_seed = combine_seed(self._seed, self.epoch, "global")
        local_seed = combine_seed(
            self._seed, self.epoch, "rank", self._rank, self._world_size
        )
        world_size = self._world_size
        rank = self._rank
        consumed = self._consumed
        locality_block_size = self._locality_block_size

        if self._shuffle_buffer_size > 0:
            return self._buffered_iterator(
                plans=plans,
                prefix_ends=prefix_ends,
                total_target=total_target,
                rank_samples=rank_samples,
                consumed=consumed,
                block_size=locality_block_size,
                global_seed=global_seed,
                local_seed=local_seed,
            )

        if locality_block_size > 1:
            block_size = locality_block_size
            total_blocks = (total_target + block_size - 1) // block_size
            rank_blocks = (total_blocks + world_size - 1) // world_size

            def _block_iterator() -> Iterator[int]:
                for local_pos in range(consumed, rank_samples):
                    local_block_pos = local_pos // block_size
                    within_block = local_pos % block_size
                    ordered_block = (
                        permute_index(local_block_pos, rank_blocks, local_seed)
                        if rank_blocks > 1
                        else 0
                    )
                    global_block = rank + ordered_block * world_size
                    padded_block = global_block % total_blocks
                    shuffled_block = (
                        permute_index(padded_block, total_blocks, global_seed)
                        if total_blocks > 1
                        else 0
                    )
                    slot = shuffled_block * block_size + within_block
                    if slot >= total_target:
                        slot = slot % total_target
                    yield self._resolve_global_slot(slot, plans, prefix_ends)

            return _block_iterator()

        def _iterator() -> Iterator[int]:
            for local_pos in range(consumed, rank_samples):
                ordered_pos = (
                    permute_index(local_pos, rank_samples, local_seed)
                    if rank_samples > 1
                    else 0
                )
                global_pos = rank + ordered_pos * world_size
                padded_pos = global_pos % total_target
                shuffled_slot = permute_index(padded_pos, total_target, global_seed)
                yield self._resolve_global_slot(shuffled_slot, plans, prefix_ends)

        return _iterator()

    def _iter_rank_slot_blocks(
        self,
        *,
        total_target: int,
        rank_samples: int,
        block_size: int,
        global_seed: int,
        local_seed: int,
    ) -> Iterator[List[int]]:
        block_size = max(1, int(block_size))
        total_blocks = (total_target + block_size - 1) // block_size
        rank_blocks = (total_blocks + self._world_size - 1) // self._world_size
        produced = 0

        for local_block_pos in range(rank_blocks):
            take = min(block_size, rank_samples - produced)
            if take <= 0:
                break
            ordered_block = (
                permute_index(local_block_pos, rank_blocks, local_seed)
                if rank_blocks > 1
                else 0
            )
            global_block = self._rank + ordered_block * self._world_size
            padded_block = global_block % total_blocks
            shuffled_block = (
                permute_index(padded_block, total_blocks, global_seed)
                if total_blocks > 1
                else 0
            )

            slot_start = shuffled_block * block_size
            block: List[int] = []
            for within_block in range(take):
                slot = slot_start + within_block
                if slot >= total_target:
                    slot = slot % total_target
                block.append(slot)
            produced += take
            yield block

    def _buffered_iterator(
        self,
        *,
        plans: List[_TaskPlan],
        prefix_ends: np.ndarray,
        total_target: int,
        rank_samples: int,
        consumed: int,
        block_size: int,
        global_seed: int,
        local_seed: int,
    ) -> Iterator[int]:
        buffer_threshold = max(1, self._shuffle_buffer_size)
        emit_batch_size = max(1, self._batch_size)
        rng = random.Random(
            combine_seed(
                self._seed,
                self.epoch,
                "shuffle-buffer",
                self._rank,
                self._world_size,
                buffer_threshold,
                block_size,
            )
        )
        slot_blocks = self._iter_rank_slot_blocks(
            total_target=total_target,
            rank_samples=rank_samples,
            block_size=block_size,
            global_seed=global_seed,
            local_seed=local_seed,
        )
        buffer: List[int] = []
        input_exhausted = False
        output_pos = 0

        def fill_to_threshold() -> None:
            nonlocal input_exhausted
            while len(buffer) < buffer_threshold and not input_exhausted:
                try:
                    slot_block = next(slot_blocks)
                except StopIteration:
                    input_exhausted = True
                    break
                buffer.extend(
                    self._resolve_global_slot(slot, plans, prefix_ends)
                    for slot in slot_block
                )

        while output_pos < rank_samples:
            fill_to_threshold()
            if not buffer:
                break

            n_emit = min(emit_batch_size, len(buffer), rank_samples - output_pos)
            for _ in range(n_emit):
                pick = rng.randrange(len(buffer))
                value = buffer[pick]
                buffer[pick] = buffer[-1]
                buffer.pop()
                if output_pos >= consumed:
                    yield value
                output_pos += 1

    def __len__(self) -> int:
        _, _, _, rank_samples = self._get_epoch_plan()
        return max(rank_samples - self._consumed, 0)

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch == self.epoch:
            return
        self.epoch = epoch
        self._consumed = 0
        self._epoch_plan_cache = None

    def advance(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"advance(n) requires n >= 0, got {n}")
        self._consumed += int(n)

    @property
    def consumed(self) -> int:
        return self._consumed

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "seed": self._seed,
            "consumed": self._consumed,
            "locality_block_size": self._locality_block_size,
            "shuffle_buffer_size": self._shuffle_buffer_size,
        }

    def load_state_dict(self, state: dict) -> None:
        self._seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self._consumed = int(state.get("consumed", 0))
        self._locality_block_size = max(
            1, int(state.get("locality_block_size", self._locality_block_size))
        )
        self._shuffle_buffer_size = max(
            0, int(state.get("shuffle_buffer_size", self._shuffle_buffer_size))
        )
        self._epoch_plan_cache = None

    @property
    def batch_size(self) -> int:
        return self._batch_size
