"""Recover the exact validation episode assignment saved by training."""

from __future__ import annotations

import hashlib
import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


@dataclass(frozen=True)
class CheckpointValidationSplit:
    """Exact checkpoint validation multiset plus leakage diagnostics."""

    episodes: tuple[dict[str, Any], ...]
    world_size: int
    train_entries: int
    val_entries: int
    unique_train_paths: int
    unique_val_paths: int
    duplicate_val_entries: int
    train_val_overlap_paths: tuple[str, ...]
    membership_sha256: str

    def summary(self) -> dict[str, Any]:
        return {
            "source": "checkpoint_episode_containers",
            "world_size": self.world_size,
            "train_entries": self.train_entries,
            "val_entries": self.val_entries,
            "unique_train_paths": self.unique_train_paths,
            "unique_val_paths": self.unique_val_paths,
            "duplicate_val_entries": self.duplicate_val_entries,
            "train_val_overlap_count": len(self.train_val_overlap_paths),
            "train_val_overlap_paths": list(self.train_val_overlap_paths),
            "membership_sha256": self.membership_sha256,
        }


def _episode_rows(units: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit_index, unit in enumerate(units):
        data = unit.get("data")
        if not isinstance(data, dict) or not isinstance(data.get(split), list):
            raise ValueError(
                f"checkpoint unit {unit_index} has no list-valued data[{split!r}]"
            )
        for episode in data[split]:
            if not isinstance(episode, dict):
                raise TypeError(
                    f"checkpoint {split} episode must be a dict, got {type(episode)}"
                )
            path = episode.get("path")
            if not isinstance(path, str) or not path:
                raise ValueError(f"checkpoint {split} episode has no path")
            rows.append(episode)
    return rows


def load_checkpoint_validation_split(
    checkpoint_dir: str | Path,
    *,
    require_episode_paths: bool = True,
) -> CheckpointValidationSplit:
    """Load every rank's saved split without repartitioning it.

    The pickle files are trusted artifacts emitted by this training run. They
    must never be accepted from an untrusted source because pickle can execute
    code while loading.
    """

    checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
    world_size_path = checkpoint_dir / "world_size.pth"
    if not world_size_path.is_file():
        raise FileNotFoundError(
            f"strict checkpoint val requires {world_size_path}"
        )
    world_state = torch.load(world_size_path, map_location="cpu", weights_only=True)
    if not isinstance(world_state, dict) or int(world_state.get("world_size", 0)) <= 0:
        raise ValueError(f"invalid world size checkpoint: {world_size_path}")
    world_size = int(world_state["world_size"])

    rank_files = [
        checkpoint_dir / f"episode_containers_rank_{rank}.pkl"
        for rank in range(world_size)
    ]
    missing_rank_files = [str(path) for path in rank_files if not path.is_file()]
    if missing_rank_files:
        raise FileNotFoundError(
            "strict checkpoint val is missing rank state files: "
            + ", ".join(missing_rank_files[:8])
        )

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    membership = hashlib.sha256()
    for rank, path in enumerate(rank_files):
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        container = payload.get("episode_containers")
        if not isinstance(container, dict) or not isinstance(
            container.get("units"), list
        ):
            raise ValueError(f"invalid episode container checkpoint: {path}")
        rank_train = _episode_rows(container["units"], "train")
        rank_val = _episode_rows(container["units"], "val")
        train_rows.extend(rank_train)
        val_rows.extend(rank_val)
        for split, rows in (("train", rank_train), ("val", rank_val)):
            for episode in rows:
                membership.update(
                    f"{rank}\0{split}\0{episode['path']}\n".encode("utf-8")
                )

    train_paths = [str(row["path"]) for row in train_rows]
    val_paths = [str(row["path"]) for row in val_rows]
    if require_episode_paths:
        missing_episodes = sorted({path for path in val_paths if not Path(path).is_dir()})
        if missing_episodes:
            raise FileNotFoundError(
                "checkpoint val episode paths are inaccessible: "
                + ", ".join(missing_episodes[:8])
            )

    train_set = set(train_paths)
    val_set = set(val_paths)
    duplicate_val_entries = sum(count - 1 for count in Counter(val_paths).values())
    return CheckpointValidationSplit(
        episodes=tuple(val_rows),
        world_size=world_size,
        train_entries=len(train_rows),
        val_entries=len(val_rows),
        unique_train_paths=len(train_set),
        unique_val_paths=len(val_set),
        duplicate_val_entries=duplicate_val_entries,
        train_val_overlap_paths=tuple(sorted(train_set & val_set)),
        membership_sha256=membership.hexdigest(),
    )


def select_causal_anchor_frames(
    episode: dict[str, Any],
    *,
    anchor_stride: int,
    image_history_length: int,
    image_history_interval: int,
    future_image_length: int,
    future_image_interval: int,
    action_horizon: int,
) -> tuple[tuple[int, int], ...]:
    """Return ``(loader_frame, actual_frame)`` values used by the AR rollout.

    This is equivalent to scanning every ordered validation frame: start at the
    first usable frame, then consume the first usable frame at or beyond each
    expected anchor. The final usable frame is retained for exact episode-tail
    bookkeeping even when it is not itself an action anchor.
    """

    if anchor_stride <= 0:
        raise ValueError("anchor_stride must be positive")
    st = int(episode["st_frame"])
    ed = int(episode["ed_frame"])
    no_static_frames = episode.get("no_static_frames")
    if no_static_frames is not None:
        actual_frames = [int(value) for value in no_static_frames]
        indexed = [(st + offset, actual) for offset, actual in enumerate(actual_frames)]
    else:
        indexed = [(actual, actual) for actual in range(st, ed)]

    raw_scene_changes = episode.get("scene_change_frames")
    scene_changes = (
        ()
        if raw_scene_changes is None
        else tuple(sorted(int(value) for value in raw_scene_changes))
    )
    history = (int(image_history_length) - 1) * int(image_history_interval)
    future = int(future_image_length) * int(future_image_interval)
    usable = []
    for loader_frame, actual in indexed:
        span_lo = max(0, actual - history)
        span_hi = actual + max(future, int(action_horizon))
        if any(span_lo <= change <= span_hi for change in scene_changes):
            continue
        usable.append((loader_frame, actual))
    if not usable:
        return ()

    selected = [usable[0]]
    cursor = 1
    expected = usable[0][1] + anchor_stride
    while cursor < len(usable):
        while cursor < len(usable) and usable[cursor][1] < expected:
            cursor += 1
        if cursor >= len(usable):
            break
        selected.append(usable[cursor])
        expected = usable[cursor][1] + anchor_stride
        cursor += 1
    if selected[-1] != usable[-1]:
        selected.append(usable[-1])
    return tuple(selected)


def select_checkpoint_validation_episode_shard(
    episodes: Iterable[dict[str, Any]],
    *,
    skip_episodes: int = 0,
    max_episodes: int = 0,
    num_shards: int = 1,
    shard_index: int = 0,
) -> tuple[tuple[int, dict[str, Any]], ...]:
    """Select a deterministic modulo shard with global evaluation indices.

    Skipping and truncation are applied before sharding.  The returned index is
    therefore exactly the episode index used by an equivalent single-process
    evaluation, which keeps diffusion seeds and resume identities invariant
    when the number of evaluation GPUs changes.
    """

    if skip_episodes < 0:
        raise ValueError("skip_episodes must be non-negative")
    if max_episodes < 0:
        raise ValueError("max_episodes must be non-negative")
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    if not 0 <= shard_index < num_shards:
        raise ValueError(
            f"shard_index must be in [0, {num_shards}), got {shard_index}"
        )

    rows = tuple(episodes)[skip_episodes:]
    if max_episodes > 0:
        rows = rows[:max_episodes]
    return tuple(
        (evaluation_index, episode)
        for evaluation_index, episode in enumerate(rows)
        if evaluation_index % num_shards == shard_index
    )


__all__ = [
    "CheckpointValidationSplit",
    "load_checkpoint_validation_split",
    "select_causal_anchor_frames",
    "select_checkpoint_validation_episode_shard",
]
