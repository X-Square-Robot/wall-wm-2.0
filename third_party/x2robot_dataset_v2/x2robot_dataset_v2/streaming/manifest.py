"""Manifest: the immutable index of everything the run may sample.

Built from the algorithm side's deliverable — per-task episode path lists
plus target sampling ratios (no frame counts, no pre-processing;
everything else is discovered lazily at ingest).

Scale note (why not a list of str): at the target scale the manifest
holds ~80M paths.  As Python strings that is ~8 GB of object overhead; here
paths are stored as one UTF-8 blob + int64 offsets (~ len(paths) + 8N
bytes), and task ids as a uint16 array.  ``path(i)`` decodes on demand.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["Manifest"]


@dataclass(frozen=True)
class _TaskInfo:
    name: str
    ratio: float


class Manifest:
    """Immutable ``index -> (path, task)`` mapping plus task metadata."""

    def __init__(self, tasks: Sequence[Tuple[str, float, Sequence[str]]]):
        """``tasks``: iterable of (task_name, ratio, episode_paths).

        Ratios must sum to 1.0 (sample-share semantics — C3: the ratio is the share of
        SAMPLES the task should contribute, not its share of episodes).
        """
        if not tasks:
            raise ValueError("manifest needs at least one task")
        ratios = np.array([r for _, r, _ in tasks], dtype=np.float64)
        if not np.isclose(ratios.sum(), 1.0, atol=1e-6):
            raise ValueError(f"task ratios must sum to 1.0, got {ratios.sum()}")
        if any(r <= 0 for r in ratios):
            raise ValueError("task ratios must be positive")

        self._tasks: List[_TaskInfo] = [
            _TaskInfo(name, float(r)) for name, r, _ in tasks
        ]
        names = [t.name for t in self._tasks]
        if len(set(names)) != len(names):
            raise ValueError("duplicate task names")

        # preallocated flat arrays: at 80M entries a List[int] is a ~2.5GB
        # transient peak of boxed ints; writing np arrays directly avoids it
        n_paths = sum(len(p) for _, _, p in tasks)
        blobs: List[bytes] = []
        offsets = np.empty(n_paths + 1, dtype=np.int64)
        offsets[0] = 0
        task_ids = np.empty(n_paths, dtype=np.uint16)
        h = np.empty(n_paths, dtype=np.int64)
        i = 0
        pos = 0
        for tid, (_, _, paths) in enumerate(tasks):
            if not paths:
                raise ValueError(f"task {names[tid]!r} has no episodes")
            for p in paths:
                b = p.encode("utf-8")
                blobs.append(b)
                pos += len(b)
                offsets[i + 1] = pos
                task_ids[i] = tid
                h[i] = hash(b)
                i += 1
        # Global path dedup: evict/ingest serialisation is argued per
        # episode — with one path under two episodes an in-flight drop
        # races the other's ensure on the same files and bytes are booked
        # twice.  A config error becomes a constructor error.  Hash first
        # (640MB transient at 80M, no set[str] object overhead); only a
        # hash collision or a real duplicate goes to the exact lookup (the
        # error path, allowed to be expensive).
        if np.unique(h).size != h.size:
            seen: Dict[bytes, int] = {}
            for j, b in enumerate(blobs):
                if b in seen:
                    raise ValueError(
                        f"duplicate episode path at indices "
                        f"{seen[b]} and {j}: {b.decode('utf-8')!r}")
                seen[b] = j
        self._blob = b"".join(blobs)
        self._offsets = offsets
        self._task_of = task_ids

    def fingerprint(self) -> str:
        """Manifest identity: sha1 over task-name order + per-task counts +
        full path text.

        Snapshots index episodes by integer — resuming an old snapshot with a
        changed manifest silently binds indices to other episodes (used sets
        and byte accounting all wrong).  The fingerprint is stored with the
        snapshot dir and a mismatch refuses to start.  Ratios are not part of
        it: a ratio change keeps the identity mapping, so it may be tuned.
        """
        hsh = hashlib.sha1()
        for t in self._tasks:
            hsh.update(t.name.encode("utf-8"))
            hsh.update(b"\0")
        hsh.update(np.ascontiguousarray(self._task_of).tobytes())
        hsh.update(self._blob)
        return f"{len(self._tasks)}t-{len(self)}e-{hsh.hexdigest()}"

    # -- episode side --------------------------------------------------

    def __len__(self) -> int:
        return int(self._task_of.size)

    def path(self, idx: int) -> str:
        lo, hi = int(self._offsets[idx]), int(self._offsets[idx + 1])
        return self._blob[lo:hi].decode("utf-8")

    @property
    def task_of(self) -> np.ndarray:
        """uint16[N], aligned with SchedulerState's manifest indices."""
        return self._task_of

    # -- task side -----------------------------------------------------

    @property
    def n_tasks(self) -> int:
        return len(self._tasks)

    def task_name(self, tid: int) -> str:
        return self._tasks[tid].name

    @property
    def ratios(self) -> np.ndarray:
        return np.array([t.ratio for t in self._tasks], dtype=np.float64)
