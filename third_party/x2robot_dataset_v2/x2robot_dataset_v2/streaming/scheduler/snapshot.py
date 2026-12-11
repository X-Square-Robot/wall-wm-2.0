"""Periodic snapshots + rotation + restore discovery.

The scheduler's only persistence channel.  Goal: after a kill -9,
transparent recovery within 5 minutes.  Restore semantics (all carried by
state.save/load; this module only handles cadence and file management):

- **In-flight leases are not persisted**: LEASED -> RESIDENT on restore; the
  clients' old books are ignored by the new scheduler and expire by TTL — a
  client's 5-minute prefetch rides across the whole dead window unnoticed;
- **RNG in the snapshot**: the draw sequence after restoring one snapshot is
  uniquely determined;
- **crash fork window (allowed, bounded)**: anchors issued after the snapshot
  and before the crash are not in the used set and get re-issued after
  restore — repeated training <= interval x issue rate (default 240s x ~125
  anchors/s ≈ 30K samples, ~0.02% of a day's consumption).  A shorter
  interval shrinks the window; a graceful stop() writes a final snapshot,
  window zero.

File layout: ``<dir>/snap-<seq:08d>.npz``, written via
SchedulerState.write_snapshot (tmp + atomic os.replace); keep_n rotation;
seq continues from the largest existing one in the dir, so a restore never
overwrites history.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import List, Optional

__all__ = ["SnapshotManager"]

logger = logging.getLogger(__name__)

_SNAP_RE = re.compile(r"^snap-(\d{8,})\.npz$")   # {8,}: still found once seq exceeds 8 digits


class SnapshotManager:
    """Periodic writes + rotation.  Threading rule: the view must be produced
    while holding the service lock (state.snapshot_view / the implicit view
    of save_now); compressing and writing (save_view) may run outside it.
    Writing is serialised end to end by the internal ``_io_lock`` — the
    control loop's periodic save and stop()'s final save can overlap (savez
    takes minutes at 80M) and without the lock would get the same seq, write
    the same tmp and truncate each other.
    """

    def __init__(self, snapshot_dir: str, *, interval_s: float = 240.0,
                 keep_n: int = 3, now_fn=time.time) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        if keep_n < 1:
            raise ValueError(f"keep_n must be >= 1, got {keep_n}")
        self.dir = str(snapshot_dir)
        os.makedirs(self.dir, exist_ok=True)
        self._interval = float(interval_s)
        self._keep = int(keep_n)
        self._now = now_fn
        self._io_lock = threading.Lock()   # serialises seq allocation + write + rotation
        self._seq = self._max_seq(self.dir) + 1
        # First snapshot only when the first interval is due: saving at
        # startup is pure redundancy for a deployment restored from a
        # snapshot, and holding the lock for seconds blocks the first /lease
        # calls.  lease_id uniqueness does not depend on it (state.load's
        # skip is time-anchored).
        self._last_save_at: Optional[float] = float(now_fn())
        self._last_fail_at: Optional[float] = None
        # observability (piggybacked on /health)
        self.snapshots_taken = 0
        self.last_save_s = 0.0
        self.last_path: Optional[str] = None

    # -- discovery ------------------------------------------------------

    @staticmethod
    def _list(snapshot_dir: str):
        try:
            names = os.listdir(snapshot_dir)
        except OSError:
            return []
        out = []
        for n in names:
            m = _SNAP_RE.match(n)
            if m:
                out.append((int(m.group(1)), os.path.join(snapshot_dir, n)))
        return sorted(out)

    @classmethod
    def _max_seq(cls, snapshot_dir: str) -> int:
        snaps = cls._list(snapshot_dir)
        return snaps[-1][0] if snaps else -1

    @classmethod
    def latest(cls, snapshot_dir: str) -> Optional[str]:
        """Restore entry: path of the newest snapshot in the dir (None if none)."""
        snaps = cls._list(snapshot_dir)
        return snaps[-1][1] if snaps else None

    @classmethod
    def snapshots(cls, snapshot_dir: str) -> List[str]:
        """All snapshot paths, seq ascending.  A restorer should try from the
        end backwards: the newest may be corrupt (even a replaced file can be
        truncated on a full disk), so fall back to the next on load failure."""
        return [p for _, p in cls._list(snapshot_dir)]

    # -- writing --------------------------------------------------------

    def due(self, now: Optional[float] = None) -> bool:
        """Whether a save is due (interval gate + failure backoff).  Two-phase
        hot-path usage: ``due() and state.snapshot_view()`` under the lock,
        ``save_view`` outside it."""
        now = self._now() if now is None else now
        if (self._last_save_at is not None
                and now - self._last_save_at < self._interval):
            return False
        if (self._last_fail_at is not None
                and now - self._last_fail_at < min(self._interval, 30.0)):
            # failure backoff: on a full disk / quota we must not redo the
            # full savez every cycle (seconds of CPU at 80M, amplifying the
            # fault)
            return False
        return True

    def maybe_save(self, state, *, now: Optional[float] = None
                   ) -> Optional[str]:
        """Save only when due (single-phase convenience, caller's lock held throughout; hot path: see due)."""
        now = self._now() if now is None else now
        if not self.due(now):
            return None
        return self.save_now(state, now=now)

    def save_now(self, state, *, now: Optional[float] = None) -> str:
        """Save now (caller's lock held throughout; for the final snapshot on graceful stop)."""
        return self.save_view(state.snapshot_view(), now=now)

    def save_view(self, view, *, now: Optional[float] = None) -> str:
        """Compress and write a view copied out under the lock (outside the
        service lock, two-phase).

        The internal ``_io_lock`` serialises seq allocation -> write ->
        rotation: concurrent callers (periodic save vs stop's final save)
        would otherwise share a seq and a tmp and truncate each other.
        """
        from x2robot_dataset_v2.streaming.scheduler.state import (
            SchedulerState)
        now = self._now() if now is None else now
        with self._io_lock:
            path = os.path.join(self.dir, f"snap-{self._seq:08d}.npz")
            t0 = time.monotonic()
            try:
                SchedulerState.write_snapshot(view, path)
            except Exception:
                self._last_fail_at = now
                tmp = path[:-4] + f".tmp.{os.getpid()}.npz"  # write_snapshot convention
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            self._last_fail_at = None
            self.last_save_s = round(time.monotonic() - t0, 3)
            self._seq += 1
            self._last_save_at = now
            self.snapshots_taken += 1
            self.last_path = path
            self._rotate()
        logger.info("snapshot %s saved in %.2fs", path, self.last_save_s)
        return path

    def _rotate(self) -> None:
        snaps = self._list(self.dir)
        for _, p in snaps[:-self._keep]:
            try:
                os.unlink(p)
            except OSError:
                logger.warning("rotate: failed to unlink %s", p)

    def health(self) -> dict:
        now = self._now()
        return {
            "snapshots_taken": self.snapshots_taken,
            "last_save_s": self.last_save_s,
            "age_s": (round(now - self._last_save_at, 1)
                      if self._last_save_at is not None else None),
            "interval_s": self._interval,
            "dir": self.dir,
        }
