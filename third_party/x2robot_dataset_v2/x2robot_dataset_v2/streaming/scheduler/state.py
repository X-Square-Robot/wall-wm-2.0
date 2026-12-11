"""Scheduler state: the pure-logic core of the streaming dataloader.

This module is deliberately free of IO, HTTP, torch and juicefs — it can be
unit-tested exhaustively and holds every core design decision:

- **Leases pin episodes**: a leased episode is never evicted.  By default a
  lease is exclusive (one node per episode at a time); with
  ``shared_leases`` several nodes may hold leases on one episode (a
  reference count).  Either way no anchor is issued twice: every draw
  excludes the episode's used set and books its own anchors, serialised.
- **Scheduler-drawn anchors**: anchors are sampled here, at lease-creation
  time, from the filter-produced valid ranges *minus* the episode's
  historical used set — so cross-residency collisions are impossible too,
  and no anchor reporting is needed from nodes.
- **Issue-time accounting**: ``used_count`` increments when a lease is
  issued ("issued = used").  If a node dies, its issued-but-unconsumed anchors
  are NOT recycled (coverage loss ~1e-6, protocol halved).  Lease expiry
  only returns the *episode* to the leasable pool.
- **Byte accounting** of the resident set against one global cap (episode
  sizes are long-tailed: p99 ≈ 9× mean, so slots are counted in bytes, not
  episodes); which task gets the room is the due-point order's call.
- **Usage-rate bucketing** (256 levels) with lazy deletion for O(1)
  "least-used first" ingest candidate selection.

All randomness flows through one ``numpy`` Generator whose state is included
in snapshots, so the entire scheduling sequence is reproducible and resumes
exactly.  All timestamps are passed in by the caller (``now``) — this module
never reads the clock.

Concurrency: NOT thread-safe by design.  The scheduler service serialises
every call (HTTP handlers and the ingest control loop) under one lock.
"""
from __future__ import annotations

import json
import os
import time as _time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional

import numpy as np

__all__ = ["EpStatus", "Lease", "SchedulerState"]


class EpStatus(IntEnum):
    UNSEEN = 0      # never ingested
    INGESTING = 1   # ensure() issued, filter not finished
    RESIDENT = 2    # in buffer, leasable
    LEASED = 3      # leased: never evicted (exclusive unless shared_leases)
    EVICTED = 4     # was resident before; may be re-ingested later
    REJECTED = 5    # filter rejected; never a candidate again


@dataclass(frozen=True)
class Lease:
    """One sampling grant: one episode, an explicit anchor list.

    ``anchors`` is the full decision — the node executes it verbatim and
    never chooses anchors itself (tier 3 is the node-side pre-deal).
    """

    lease_id: int
    node_id: str
    ep_idx: int
    anchors: np.ndarray  # int32, sorted
    issued_at: float
    deadline: float


class SnapshotFormatError(ValueError):
    """A snapshot lacks fields the current scheduler writes: an older
    scheduler wrote it.  Streaming snapshots are not kept backward
    compatible; resuming needs an emptied snapshot_dir (a fresh start)."""


# what snapshot_view writes (ep_meta_json via write_snapshot); load refuses
# a snapshot missing any of them instead of filling defaults
_SNAPSHOT_ARRAYS = (
    "task_of", "status", "total_anchors", "used_count", "generation",
    "size_bytes", "resident_since", "task_ratio", "occupied_bytes",
    "reserved_bytes", "delivered_anchors", "rejected_count",
    "oversized_count", "probed_a_events", "probed_b_events",
    "unseen_order", "unseen_cursor", "unseen_start", "unseen_end",
    "ua_eps", "ua_ptr", "ua_dat", "ar_eps", "ar_ptr", "ar_dat",
    "meta_json", "ep_meta_json")
_SNAPSHOT_META = ("rng_state", "lease_seq", "rng_seed", "buffer_bytes",
                  "lease_ttl_s", "est_ep_bytes", "n_buckets",
                  "generations_advanced")


class SchedulerState:
    """Index-based scheduler state for N episodes across T tasks.

    Paths/metadata live in the caller's manifest; this class only ever sees
    integer episode indices, so a 5M-episode state fits in a few hundred MB
    of flat numpy arrays.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        task_of: np.ndarray,
        task_ratio: np.ndarray,
        buffer_bytes: int,
        *,
        rng_seed: int = 0,
        lease_ttl_s: float = 900.0,
        est_ep_bytes: int = 100_000_000,
        n_buckets: int = 256,
    ) -> None:
        task_wide = np.asarray(task_of, dtype=np.int64)
        ratios = np.asarray(task_ratio, dtype=np.float64)
        if ratios.ndim != 1 or ratios.size == 0:
            raise ValueError("task_ratio must be a non-empty 1-D array")
        if ratios.size > np.iinfo(np.uint16).max + 1:
            raise ValueError("more tasks than uint16 can index")
        # validate on the wide dtype BEFORE narrowing: a uint16 cast would
        # silently wrap ids >= 65536 and alias two different tasks
        if task_wide.size:
            lo, hi = int(task_wide.min()), int(task_wide.max())
            if lo < 0 or hi >= ratios.size:
                raise ValueError(
                    f"task_of out of range [0, {ratios.size}): min={lo} max={hi}")
        task_of = task_wide.astype(np.uint16)
        if not np.isclose(ratios.sum(), 1.0, atol=1e-6):
            raise ValueError(f"task ratios must sum to 1.0, got {ratios.sum()}")

        self.n_eps = int(task_of.size)
        self.n_tasks = int(ratios.size)
        self.n_buckets = int(n_buckets)
        self.buffer_bytes = int(buffer_bytes)
        self.lease_ttl_s = float(lease_ttl_s)
        self.est_ep_bytes = int(est_ep_bytes)

        # --- flat per-episode arrays (manifest-index aligned) ---
        self.task_of = task_of
        self.status = np.full(self.n_eps, EpStatus.UNSEEN, dtype=np.uint8)
        self.total_anchors = np.zeros(self.n_eps, dtype=np.uint32)  # 0 = unknown
        self.used_count = np.zeros(self.n_eps, dtype=np.uint32)
        # Generation (oversampling support): an episode whose anchors
        # are all used clears its used set and bumps the generation when it
        # returns to the candidate buckets, re-entering rotation as a brand
        # new episode — so a task with F_i > inventory never starves.  No
        # repeats within a generation (used set); repeats across generations
        # are what oversampling means.  Nodes mix the generation into the
        # sample seed: the same (ep, anchor) draws a different augmentation.
        self.generation = np.zeros(self.n_eps, dtype=np.uint16)
        self.generations_advanced = 0   # scalar: no sum() over 80M in /health
        self.size_bytes = np.zeros(self.n_eps, dtype=np.int64)      # 0 = unknown
        self.resident_since = np.zeros(self.n_eps, dtype=np.float64)

        # --- per-task accounting ---
        # the manifest ratios: the target share until the service sets one
        # (snapshotted, so a restore starts from the same ratios)
        self.task_ratio = ratios.copy()
        self.occupied_bytes = np.zeros(self.n_tasks, dtype=np.int64)   # RESIDENT+LEASED
        self.reserved_bytes = np.zeros(self.n_tasks, dtype=np.int64)   # INGESTING est.
        self.delivered_anchors = np.zeros(self.n_tasks, dtype=np.int64)  # issue-time
        # Monitoring counters (not contract state, not snapshotted: reset on
        # restart; the trainer differences windows, so a one-off jump on
        # resume is fine).  delivered is "issued = used" (module docstring):
        # expired leases and dropped packs count too; consumed is what nodes
        # report as actually consumed — their ratio reads delivery loss.
        self.consumed_anchors = np.zeros(self.n_tasks, dtype=np.int64)
        self._lease_consumed: Dict[int, int] = {}   # lease_id -> cumulative already booked
        # Freshness: at issue time, first generation (generation==0) or a repeat
        self.delivered_fresh_anchors = 0
        self.delivered_repeat_anchors = 0
        self.rejected_count = np.zeros(self.n_tasks, dtype=np.int64)
        # Oversized episodes signal a config issue (oversize floor / alpha too
        # small), not bad data; counted apart so they cannot pose as the
        # "coverage bug" behind /health.balance.tasks_never_delivered
        self.oversized_count = np.zeros(self.n_tasks, dtype=np.int64)
        # Survival of phase-A events through the full chain: the inventory
        # pass counts phase A only, and the full chain after ingest drops a
        # task-dependent share (static frames, scene changes, bad data).
        # Booked once per episode, on its first probe; snapshotted.
        self.probed_a_events = np.zeros(self.n_tasks, dtype=np.int64)
        self.probed_b_events = np.zeros(self.n_tasks, dtype=np.int64)
        # The target share every consumer chases: the manifest ratios until
        # the service sets its own (not snapshotted -- the service re-sets it
        # at start).  Its integral over deliveries is each task's expected
        # delivered count, the baseline of every due point and of the
        # batch-mode clients' wants.
        self.target_share: Optional[np.ndarray] = None
        self._target_cum: Optional[np.ndarray] = None
        self._target_n = 0.0
        self.set_target(ratios)
        # Stock: un-drawn anchors of resident episodes per task -- all of
        # them (RESIDENT + LEASED) and the part a lease can draw right now
        # (RESIDENT only).  Kept incrementally at every transition, rebuilt
        # by load (the tests check the two agree).  Due-point admission
        # asks when each task's stock runs out.
        self.stock = np.zeros(self.n_tasks, dtype=np.int64)
        self.free_stock = np.zeros(self.n_tasks, dtype=np.int64)
        # Shared leases (set_shared_leases): an episode may be leased to
        # several nodes at once, LEASED then means "at least one lease";
        # anchors stay unique through the used set.  Exclusive leases pin a
        # whole episode per in-flight anchor: with 16 ranks x 8 packs dealt
        # ahead that is ~8000 episodes, most of the resident set.
        self.shared_leases = False
        self._lease_refs: Dict[int, int] = {}
        # Lanes: the level between the pack group and the task that due
        # points aggregate over (set by the service; not snapshotted).
        # Default: one lane per task.
        self.set_lanes(np.arange(self.n_tasks))

        # --- variable-size side state (only touched episodes have entries) ---
        self._anchor_ranges: Dict[int, np.ndarray] = {}   # ep -> (M,2) int32, resident only
        self._used_anchors: Dict[int, np.ndarray] = {}    # ep -> sorted int32, persists forever
        # ep -> episode metadata found by the probe (piggybacked on /lease).
        # Kept only while resident: dropped on evict/reject, re-written by the
        # probe on re-ingest — otherwise it grows with the whole-corpus
        # rotation (~56GB at 80M) and so does the snapshot; now bounded by
        # the resident set.
        self._ep_meta: Dict[int, dict] = {}
        self._leases: Dict[int, Lease] = {}
        self._lease_seq = 0
        self.reports_ignored = 0  # unknown lease id / node mismatch (transient metric)

        # --- RNG: single source of randomness, snapshotted ---
        self._rng = np.random.Generator(np.random.PCG64(rng_seed))
        self._rng_seed = int(rng_seed)

        # --- UNSEEN queues: one global permutation, per-task contiguous blocks ---
        # lexsort by (task, random) => each task's episodes shuffled within its block
        if self.n_eps:
            if self.n_eps >= 2 ** 31:
                raise ValueError("n_eps must fit int32")
            order = np.lexsort((self._rng.random(self.n_eps), task_of))
            self._unseen_order = order.astype(np.int32)
            sorted_tasks = task_of[order]
            self._unseen_start = np.searchsorted(
                sorted_tasks, np.arange(self.n_tasks)
            ).astype(np.int64)
            self._unseen_end = np.searchsorted(
                sorted_tasks, np.arange(self.n_tasks), side="right"
            ).astype(np.int64)
        else:
            self._unseen_order = np.zeros(0, dtype=np.int32)
            self._unseen_start = np.zeros(self.n_tasks, dtype=np.int64)
            self._unseen_end = np.zeros(self.n_tasks, dtype=np.int64)
        self._unseen_cursor = self._unseen_start.copy()

        # --- EVICTED re-ingest buckets: [task][bucket] -> list of ep ---
        # Entries validated lazily on pop (decision: buckets + lazy deletion, never sort).
        self._buckets: Dict[int, Dict[int, List[int]]] = {}
        self._bucket_of = np.zeros(self.n_eps, dtype=np.int16)  # valid when EVICTED
        # Resident-side usage buckets (mirror of the candidate _buckets;
        # eviction pops from the top level down), same lazy deletion — an
        # eviction decision is O(victims), independent of corpus size N.
        self._res_buckets: Dict[int, Dict[int, List[tuple]]] = {}
        self._res_bucket_of = np.zeros(self.n_eps, dtype=np.int16)  # valid when RESIDENT
        # Push stamp: _release_lease re-pushes on every release and most
        # releases stay in the same level, so one ep has several entries per
        # level; validating only (status, bucket) cannot tell old from new
        # and the same ep would be popped twice for eviction.  Exact stamp
        # matching makes stale entries fail for sure.
        self._res_stamp = np.zeros(self.n_eps, dtype=np.int64)
        # TTL queue: resident_since is monotonic in on_ingested order, so a
        # plain FIFO does, no heap.  Entries (resident_since, ep), lazily
        # invalidated by exact since match (a re-residency re-enqueues with a
        # new since).  Not persisted; rebuilt by load.
        self._ttl_fifo: deque = deque()

        # --- per-task leasable pools: RESIDENT & un-leased, lazy-validated ---
        self._leasable: Dict[int, deque] = {t: deque() for t in range(self.n_tasks)}

    # ------------------------------------------------------------------
    # Ingest side (called by the ingest pipeline)
    # ------------------------------------------------------------------

    def leasable_by_task(self) -> List[int]:
        """Per-task count of leasable-pool entries (RESIDENT & un-leased).

        O(n_tasks).  Lazy deletion means the count can only be too high
        (entries are validated when create_leases pops them) — the client
        uses it only as a "which tasks have stock" mask so wants are not
        bet on empty tasks forever; an overcount costs one empty round and
        heals itself."""
        return [len(self._leasable[t]) for t in range(self.n_tasks)]

    def _check_task(self, task: int) -> int:
        t = int(task)
        if not 0 <= t < self.n_tasks:
            raise ValueError(f"task {task} out of range [0, {self.n_tasks})")
        return t

    def next_ingest_candidate(self, task: int) -> Optional[int]:
        """Least-used candidate for ``task``: UNSEEN first (usage=0), then
        EVICTED episodes from the lowest non-empty bucket.  Marks the episode
        INGESTING and reserves estimated bytes.  Returns None if exhausted."""
        task = self._check_task(task)
        ep = self._pop_unseen(task)
        if ep is None:
            ep = self._pop_bucket(task)
        if ep is None:
            return None
        self.status[ep] = EpStatus.INGESTING
        self.reserved_bytes[task] += self.est_ep_bytes
        return int(ep)

    def on_ingested(
        self,
        ep: int,
        *,
        anchor_ranges: np.ndarray,
        size_bytes: int,
        now: float,
        meta: Optional[dict] = None,
        phase_a_events: int = 0,
    ) -> bool:
        """Filter passed: episode becomes RESIDENT and leasable.

        ``anchor_ranges``: (M, 2) int32 half-open [start, end) valid-anchor
        intervals produced by the filter chain.  Overlapping/adjacent
        intervals are merged so ``total_anchors`` always equals the number of
        UNIQUE anchors — the draw path deduplicates, and a total larger than
        the unique count would make ``_exhausted`` and the theta-eviction
        unreachable.  ``total_anchors`` must not shrink on re-ingest (used
        anchors index into this space).

        Returns False (and applies rejection semantics) when the filter
        produced no valid anchors: such an episode can never serve a lease
        and would otherwise loop UNSEEN->INGEST->TTL-evict->requeue forever.
        The caller should drop() it from the buffer."""
        self._expect(ep, EpStatus.INGESTING, "on_ingested")
        t = int(self.task_of[ep])
        ranges = np.asarray(anchor_ranges, dtype=np.int32).reshape(-1, 2)
        if ranges.size and np.any(ranges[:, 1] <= ranges[:, 0]):
            raise ValueError(f"empty/negative anchor range for ep {ep}")
        ranges = self._merge_ranges(ranges)
        total = int((ranges[:, 1] - ranges[:, 0]).sum()) if ranges.size else 0
        if total == 0:
            self.on_rejected(ep, phase_a_events=phase_a_events)
            return False
        self._book_survival(ep, t, phase_a_events, total)
        self._anchor_ranges[ep] = ranges
        self.total_anchors[ep] = max(int(self.total_anchors[ep]), total)
        self.size_bytes[ep] = int(size_bytes)
        self.reserved_bytes[t] -= self.est_ep_bytes
        self.occupied_bytes[t] += int(size_bytes)
        self.resident_since[ep] = float(now)
        self.status[ep] = EpStatus.RESIDENT
        rem = self._rem(ep)
        self.stock[t] += rem
        self.free_stock[t] += rem
        self._leasable[t].append(int(ep))
        self._res_push(ep)
        self._ttl_fifo.append((float(now), int(ep)))
        if meta is not None:
            self._ep_meta[ep] = meta
        return True

    def ep_meta(self, ep: int) -> Optional[dict]:
        """Episode metadata found by the probe (piggybacked to workers on /lease)."""
        return self._ep_meta.get(int(ep))

    def on_ingest_aborted(self, ep: int, *, requeue: bool = True) -> None:
        """Transient ingest failure (stat error / ensure partial fill / probe
        infra exception): release the reservation and return the
        episode to the candidate pool so a later cycle retries it.

        Retry budgeting lives in the ingest pipeline (>=N failures should
        call ``on_rejected`` instead) — this method is deliberately
        memory-less.  The episode re-enters via the EVICTED buckets: for a
        never-resident episode that is a slight stretch of the label, but
        EVICTED precisely means "not resident, previously touched"."""
        self._expect(ep, EpStatus.INGESTING, "on_ingest_aborted")
        t = int(self.task_of[ep])
        self.reserved_bytes[t] -= self.est_ep_bytes
        self.status[ep] = EpStatus.EVICTED
        if requeue and not self._exhausted(ep):
            self._push_bucket(ep)

    def on_rejected(self, ep: int, *, phase_a_events: int = 0) -> None:
        """Filter rejected: never a candidate again; caller should drop() it."""
        t = self._retire(ep, "on_rejected")
        self.rejected_count[t] += 1
        self._book_survival(ep, t, phase_a_events, 0)

    def on_oversized(self, ep: int, *, phase_a_events: int = 0) -> None:
        """Skipped for size: same terminal state, counted apart from rejects."""
        t = self._retire(ep, "on_oversized")
        self.oversized_count[t] += 1
        self._book_survival(ep, t, phase_a_events, 0)

    # -- target and normalized lag ------------------------------------------

    def set_target(self, share) -> None:
        """Adopt a new target share; deliveries so far stay booked at the
        shares in force when they happened (the integral, not r x total)."""
        s = np.asarray(share, dtype=np.float64)
        s = s / s.sum()
        n = float(self.delivered_anchors.sum())
        if self.target_share is None:
            self._target_cum = s * n
        else:
            self._target_cum = (self._target_cum
                                + self.target_share * (n - self._target_n))
        self._target_n = n
        self.target_share = s

    def expected_anchors(self) -> np.ndarray:
        """Per task, the deliveries its target share accounts for so far."""
        n = float(self.delivered_anchors.sum())
        return self._target_cum + self.target_share * (n - self._target_n)

    def due(self, ahead=0.0) -> np.ndarray:
        """Per task, the global delivered count D at which its target
        integral reaches ``delivered + ahead + 1``: ``ahead=0`` is when its
        next anchor falls due (the finish time of WFQ), ``ahead=stock`` when
        its stock runs out.  +inf for a zero share; needs a target."""
        share = self.target_share
        need = self.delivered_anchors + np.asarray(ahead, dtype=np.float64) + 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(share > 0,
                            self._target_n + (need - self._target_cum) / share,
                            np.inf)

    def due_of(self, tasks, ahead=0.0) -> np.ndarray:
        """``due`` for a subset of tasks (``ahead`` aligned with them)."""
        idx = np.asarray(tasks, dtype=np.int64)
        share = self.target_share[idx]
        need = (self.delivered_anchors[idx]
                + np.asarray(ahead, dtype=np.float64) + 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(share > 0,
                            self._target_n
                            + (need - self._target_cum[idx]) / share,
                            np.inf)

    def due_set(self, tasks, owed: float) -> float:
        """For a set of tasks taken together: the global delivered count at
        which their target integral reaches their deliveries + ``owed``
        (a pack group owed one pack, a class one step).  +inf for a zero
        share."""
        idx = np.asarray(tasks)
        r = float(self.target_share[idx].sum())
        if r <= 0:
            return float("inf")
        return self._target_n + (float(self.delivered_anchors[idx].sum())
                                 + float(owed)
                                 - float(self._target_cum[idx].sum())) / r

    def set_lanes(self, lane_of) -> None:
        """Scheduling lanes (the service uses pack group x episode type):
        admission and allocation pick the lane whose aggregate due point
        comes first, then the task within it -- a lane gets its share at any
        scale, its tasks theirs over the long run.  Without lanes, 8114
        tasks mostly below one anchor of share leave a third of the target
        mass not yet due at 5k anchors and the big tasks absorb it."""
        lane_of = np.asarray(lane_of, dtype=np.int64)
        if lane_of.shape != (self.n_tasks,) or (lane_of.size and lane_of.min() < 0):
            raise ValueError("lane_of must map every task to a lane id >= 0")
        self.lane_of = lane_of
        self.n_lanes = int(lane_of.max()) + 1 if lane_of.size else 0
        order = np.argsort(lane_of, kind="stable")
        bounds = np.searchsorted(lane_of[order], np.arange(self.n_lanes + 1))
        self._lane_tasks = [order[bounds[i]:bounds[i + 1]]
                            for i in range(self.n_lanes)]

    def set_shared_leases(self, shared: bool) -> None:
        """Switch lease sharing; free stock then counts leased episodes too
        (they stay leasable), recounted here."""
        self.shared_leases = bool(shared)
        self.stock, self.free_stock = self.count_stock()

    def lane_tasks(self, lane: int) -> np.ndarray:
        return self._lane_tasks[int(lane)]

    def lane_sum(self, x) -> np.ndarray:
        """Per-lane sum of a per-task quantity."""
        return np.bincount(self.lane_of, weights=np.asarray(x, dtype=np.float64),
                           minlength=self.n_lanes)

    def lane_due_fn(self):
        """A function (lanes, lane_ahead) -> due points of those lanes
        (the aggregates are taken once, at the call)."""
        share = self.lane_sum(self.target_share)
        base = self.lane_sum(self.delivered_anchors) + 1.0 - self.lane_sum(
            self._target_cum)
        n0 = self._target_n

        def due(lanes, ahead):
            lanes = np.asarray(lanes, dtype=np.int64)
            sh = share[lanes]
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(sh > 0, n0 + (base[lanes] + ahead) / sh,
                                np.inf)
        return due

    def rem(self, ep: int) -> int:
        """Anchors an episode can still issue in this generation."""
        return self._rem(int(ep))

    def _rem(self, ep: int) -> int:
        return max(0, int(self.total_anchors[ep]) - int(self.used_count[ep]))

    def _book_survival(self, ep: int, t: int, a: int, b: int) -> None:
        """Book (phase-A events, events kept) on the episode's first probe
        only (``total_anchors`` still 0), so re-ingests do not reweight it."""
        if a > 0 and self.total_anchors[ep] == 0:
            self.probed_a_events[t] += int(a)
            self.probed_b_events[t] += int(b)

    def _retire(self, ep: int, op: str) -> int:
        """INGESTING -> REJECTED: release the reservation, forget the meta.
        Returns the task so the caller can bump its own counter."""
        self._expect(ep, EpStatus.INGESTING, op)
        t = int(self.task_of[ep])
        self.reserved_bytes[t] -= self.est_ep_bytes
        self._ep_meta.pop(ep, None)
        self.status[ep] = EpStatus.REJECTED
        return t

    def eviction_candidates(
        self, *, theta: float, now: float, ttl_s: float
    ) -> List[int]:
        """RESIDENT (not LEASED) episodes with usage >= theta or resident
        longer than ``ttl_s`` (TTL backstop).

        Amortised O(hits); the old O(N) full scan is infeasible at 80M:
        - TTL: pop from the FIFO head (resident_since is monotonic); expired
          entries that are leased go back to the head in order (not evictable
          now, re-judged next round after release); stale entries are lazily
          invalidated by exact since match.
        - θ: only resident buckets >= floor(theta*n_buckets) are visited;
          valid entries in the boundary bucket that miss the exact threshold
          are pushed back (only the boundary bucket churns a little per
          cycle, bounded).

        Contract: returned episodes are already removed from the resident
        buckets / TTL queue; the caller must evict them."""
        out: List[int] = []
        # One ep can hit both TTL and θ; dedupe or the caller evicts it twice and trips the status assert
        seen: set = set()
        # -- TTL --------------------------------------------------------
        deferred: List = []
        while self._ttl_fifo:
            since, ep = self._ttl_fifo[0]
            if now - since < ttl_s:
                break
            self._ttl_fifo.popleft()
            if self.resident_since[ep] != since:
                continue                      # evicted or re-resident: stale entry
            if self.status[ep] == EpStatus.LEASED:
                deferred.append((since, ep))  # leased, not evictable: reinsert in order
            elif self.status[ep] == EpStatus.RESIDENT:
                out.append(int(ep))
                seen.add(int(ep))
        if deferred:
            self._ttl_fifo.extendleft(reversed(deferred))
        # -- θ / exhausted ----------------------------------------------
        min_level = min(self.n_buckets - 1, int(theta * self.n_buckets))
        for t, buckets in self._res_buckets.items():
            for b in [lv for lv in buckets if lv >= min_level]:
                lst = buckets[b]
                keep: List[tuple] = []
                while lst:
                    ep, stamp = lst.pop()
                    if (self.status[ep] != EpStatus.RESIDENT
                            or self._res_bucket_of[ep] != b
                            or self._res_stamp[ep] != stamp):
                        continue              # lazy deletion (exact stamp match)
                    if ep in seen:
                        continue              # already picked by TTL: entry removed all the same
                    total = int(self.total_anchors[ep])
                    if total > 0 and int(self.used_count[ep]) >= theta * total:
                        out.append(int(ep))
                        seen.add(int(ep))     # guard against any leftover duplicate in this call
                    else:
                        keep.append((int(ep), int(stamp)))  # boundary bucket: push back
                lst.extend(keep)
        return out

    def peek_candidate_level(self, task: int) -> Optional[int]:
        """Usage level (0..n_buckets-1) of the best waiting ingest candidate,
        or None if the task has none.  UNSEEN -> 0.  Non-destructive (stale
        bucket entries are cleaned as encountered)."""
        task = self._check_task(task)
        cur, end = int(self._unseen_cursor[task]), int(self._unseen_end[task])
        while cur < end:
            if self.status[int(self._unseen_order[cur])] == EpStatus.UNSEEN:
                self._unseen_cursor[task] = cur
                return 0
            cur += 1
        self._unseen_cursor[task] = cur
        buckets = self._buckets.get(task)
        if not buckets:
            return None
        for b in sorted(buckets.keys()):
            lst = buckets[b]
            while lst:
                ep = lst[-1]
                if (self.status[ep] == EpStatus.EVICTED
                        and self._bucket_of[ep] == b):
                    return b
                lst.pop()                     # stale: clean up
            del buckets[b]
        return None

    def peek_victim(self, task: int) -> Optional[int]:
        """The swap victim of ``task``: its highest-usage un-leased RESIDENT
        episode, never-sampled ones included (lowest level last), or None.
        Non-destructive; stale bucket entries are dropped on the way (a
        leased episode is re-pushed when its lease is released)."""
        buckets = self._res_buckets.get(self._check_task(task))
        if not buckets:
            return None
        for b in sorted(buckets, reverse=True):
            lst = buckets[b]
            while lst:
                ep, stamp = lst[-1]
                if (self.status[ep] == EpStatus.RESIDENT
                        and self._res_bucket_of[ep] == b
                        and self._res_stamp[ep] == stamp):
                    return int(ep)
                lst.pop()
            del buckets[b]
        return None

    def _advance_generation(self, ep: int) -> None:
        """Advance the generation (oversampling support): all anchors used ->
        clear the used set, generation += 1.

        The only trigger is an exhausted episode returning to the candidate
        buckets (see _requeue_or_advance).  Without it an exhausted episode
        never re-enters a bucket and a task with F_i > inventory starves
        after one pass.  delivered_anchors is not rolled back: the epoch axis
        (ΣF) is cumulative."""
        self._used_anchors.pop(ep, None)
        self.used_count[ep] = 0
        self.generation[ep] += 1
        self.generations_advanced += 1

    def _requeue_or_advance(self, ep: int) -> None:
        """Put an EVICTED episode into the candidate buckets; an exhausted one
        advances its generation first and lands at the tail level (the one
        branch shared by load and runtime)."""
        if self._exhausted(ep):
            self._advance_generation(ep)
            self._push_bucket(ep, level=self.n_buckets)
        else:
            self._push_bucket(ep)

    def requeue_evicted(self, ep: int) -> None:
        """Return an EVICTED episode to the candidate buckets once the drop
        RPC has landed.

        Eviction must be two-phase: ``on_evicted(requeue=False)`` books it
        out first, and only after the backend drop really completes may it
        become an ingest candidate again — otherwise an in-flight drop and a
        re-ingest ensure of the same path land out of order, and state says
        RESIDENT while the cache holds nothing.  Idempotent: buckets only
        while still EVICTED."""
        ep = int(ep)
        if self.status[ep] == EpStatus.EVICTED:
            self._requeue_or_advance(ep)

    def on_evicted(self, ep: int, *, requeue: bool = True) -> None:
        """Buffer bytes freed; episode re-enters the candidate buckets keyed
        by its usage rate.  ``used_anchors`` persists (the cross-residency
        dedup basis, until the generation advances); ``anchor_ranges`` is
        dropped and re-supplied on next
        ingest."""
        self._expect(ep, EpStatus.RESIDENT, "on_evicted")
        t = int(self.task_of[ep])
        rem = self._rem(ep)
        self.stock[t] -= rem
        self.free_stock[t] -= rem
        self.occupied_bytes[t] -= int(self.size_bytes[ep])
        self._anchor_ranges.pop(ep, None)
        self._ep_meta.pop(ep, None)     # resident-only (see __init__)
        self.status[ep] = EpStatus.EVICTED
        if requeue:
            self._requeue_or_advance(ep)

    # ------------------------------------------------------------------
    # Lease side (called by the HTTP service)
    # ------------------------------------------------------------------

    def create_leases(
        self,
        node_id: str,
        wants: Dict[int, int],
        *,
        now: float,
        max_anchors_per_lease: int = 64,
    ) -> List[Lease]:
        """Grant sampling work: for each task, pull RESIDENT episodes and draw
        anchors until ``wants[task]`` anchors are granted or the pool runs dry.

        Anchors are drawn HERE: uniformly without replacement from
        ``anchor_ranges - used_anchors``; ``used_count`` and the per-task
        delivered counter advance at issue time."""
        if int(max_anchors_per_lease) < 1:
            # drawing 0 anchors would treat every polled episode as exhausted and drop it from rotation
            raise ValueError("max_anchors_per_lease must be >= 1, "
                             f"got {max_anchors_per_lease}")
        out: List[Lease] = []
        for task, want in wants.items():
            task = self._check_task(task)
            remaining = int(want)
            pool = self._leasable[task]
            attempts = len(pool)  # one full cycle max; stale entries shrink it
            while remaining > 0 and attempts > 0 and pool:
                attempts -= 1
                ep = pool.popleft()
                st_ep = self.status[ep]
                if not (st_ep == EpStatus.RESIDENT or (
                        self.shared_leases and st_ep == EpStatus.LEASED)):
                    continue  # lazy deletion: leased/evicted since queued
                rem0 = self._rem(ep)
                anchors = self._draw_anchors(
                    ep, min(remaining, max_anchors_per_lease)
                )
                if anchors.size == 0:
                    # anchor space exhausted -> leave un-queued; eviction will
                    # collect it (usage == 1.0 => over theta).
                    continue
                drawn = rem0 - self._rem(ep)
                self.stock[task] -= drawn
                if self.shared_leases:
                    # still leasable by others: back to the rotation's tail
                    self.free_stock[task] -= drawn
                    if self._rem(ep) > 0:
                        pool.append(ep)
                else:
                    self.free_stock[task] -= rem0
                self._lease_refs[int(ep)] = self._lease_refs.get(int(ep), 0) + 1
                self._lease_seq += 1
                lease = Lease(
                    lease_id=self._lease_seq,
                    node_id=node_id,
                    ep_idx=int(ep),
                    anchors=anchors,
                    issued_at=float(now),
                    deadline=float(now) + self.lease_ttl_s,
                )
                self.status[ep] = EpStatus.LEASED
                self._leases[lease.lease_id] = lease
                self.delivered_anchors[int(task)] += int(anchors.size)
                if int(self.generation[ep]) == 0:
                    self.delivered_fresh_anchors += int(anchors.size)
                else:
                    self.delivered_repeat_anchors += int(anchors.size)
                remaining -= int(anchors.size)
                out.append(lease)
        return out

    def on_report(
        self,
        node_id: str,
        consumed_cum: Dict[int, int],
        *,
        now: float,
    ) -> None:
        """Cumulative consumption report (idempotent: totals, not deltas — the three iron rules).

        A lease whose cumulative consumption reaches its anchor count is
        released: episode back to RESIDENT and leasable.  Unknown lease ids
        are ignored (they expired or predate a scheduler restart)."""
        for lease_id, consumed in consumed_cum.items():
            lease = self._leases.get(int(lease_id))
            if lease is None or lease.node_id != node_id:
                # idempotent-by-design (expired / pre-restart ids), but count
                # it: a surge after a node restart flags inconsistency early
                self.reports_ignored += 1
                continue
            # cumulative -> delta: repeated reports for one lease only book
            # the new part (idempotent, iron rules); clamped to [0, anchors]
            # so a bad report cannot pollute the counters
            n_anchors = int(lease.anchors.size)
            seen = int(self._lease_consumed.get(int(lease_id), 0))
            cur = max(0, min(int(consumed), n_anchors))
            if cur > seen:
                self.consumed_anchors[
                    int(self.task_of[lease.ep_idx])] += cur - seen
                self._lease_consumed[int(lease_id)] = cur
            if int(consumed) >= n_anchors:
                self._release_lease(lease)

    def expire_leases(self, *, now: float) -> List[int]:
        """Release leases past their deadline (node died / stuck).  The
        episode becomes leasable again; issued anchors are NOT recycled."""
        expired = [l for l in self._leases.values() if l.deadline <= now]
        for lease in expired:
            self._release_lease(lease)
        return [l.lease_id for l in expired]

    # ------------------------------------------------------------------
    # Snapshot (called by snapshot.py)
    # ------------------------------------------------------------------

    @staticmethod
    def _norm_snapshot_path(path: str) -> str:
        p = str(path)
        return p if p.endswith(".npz") else p + ".npz"

    def snapshot_view(self) -> Dict[str, np.ndarray]:
        """Copy out a consistent view under the lock (memcpy-level,
        sub-second); compression and writing happen in ``write_snapshot``
        outside the lock — savez_compressed takes seconds at 80M and must
        not hold the service lock.

        Leases are transient and NOT persisted: on restore every LEASED
        episode reverts to RESIDENT (their anchors were already counted
        at issue time, consistent with "issued = used")."""
        ua_eps = np.fromiter(self._used_anchors.keys(), dtype=np.int64,
                             count=len(self._used_anchors))
        ua_ptr = np.zeros(ua_eps.size + 1, dtype=np.int64)
        for i, e in enumerate(ua_eps):
            ua_ptr[i + 1] = ua_ptr[i] + self._used_anchors[int(e)].size
        ua_dat = (np.concatenate([self._used_anchors[int(e)] for e in ua_eps])
                  if ua_eps.size else np.zeros(0, dtype=np.int32))

        ar_eps = np.fromiter(self._anchor_ranges.keys(), dtype=np.int64,
                             count=len(self._anchor_ranges))
        ar_ptr = np.zeros(ar_eps.size + 1, dtype=np.int64)
        for i, e in enumerate(ar_eps):
            ar_ptr[i + 1] = ar_ptr[i] + self._anchor_ranges[int(e)].size
        ar_dat = (np.concatenate(
            [self._anchor_ranges[int(e)].ravel() for e in ar_eps])
            if ar_eps.size else np.zeros(0, dtype=np.int32))

        meta = {
            "rng_state": self._rng.bit_generator.state,
            "lease_seq": self._lease_seq,
            "rng_seed": self._rng_seed,
            "buffer_bytes": self.buffer_bytes,
            "lease_ttl_s": self.lease_ttl_s,
            "est_ep_bytes": self.est_ep_bytes,
            "n_buckets": self.n_buckets,
            "generations_advanced": self.generations_advanced,
        }
        return dict(
            task_of=self.task_of.copy(), status=self.status.copy(),
            total_anchors=self.total_anchors.copy(),
            used_count=self.used_count.copy(),
            generation=self.generation.copy(),
            size_bytes=self.size_bytes.copy(),
            resident_since=self.resident_since.copy(),
            task_ratio=self.task_ratio.copy(),
            occupied_bytes=self.occupied_bytes.copy(),
            reserved_bytes=self.reserved_bytes.copy(),
            delivered_anchors=self.delivered_anchors.copy(),
            rejected_count=self.rejected_count.copy(),
            oversized_count=self.oversized_count.copy(),
            probed_a_events=self.probed_a_events.copy(),
            probed_b_events=self.probed_b_events.copy(),
            unseen_order=self._unseen_order.copy(),
            unseen_cursor=self._unseen_cursor.copy(),
            unseen_start=self._unseen_start.copy(),
            unseen_end=self._unseen_end.copy(),
            ua_eps=ua_eps, ua_ptr=ua_ptr, ua_dat=ua_dat,
            ar_eps=ar_eps, ar_ptr=ar_ptr, ar_dat=ar_dat,
            meta_json=np.frombuffer(
                json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            # /lease must still carry metadata after a resume (no re-probe).
            # Only a shallow copy under the lock; json.dumps moves to
            # write_snapshot outside it (400K residents x ~6KB dumped under
            # the lock is a 10s+ stall); value dicts are never mutated in
            # place after write, so a shallow copy is consistent
            ep_meta_obj=dict(self._ep_meta),
        )

    @staticmethod
    def write_snapshot(view: Dict[str, np.ndarray], path: str,
                       *, training_checkpoint: bool = False) -> None:
        """Compress and write outside the lock: tmp name carries the pid (two
        schedulers misconfigured onto one dir cannot truncate the same tmp)
        + atomic os.replace, so a crash mid-write leaves the last snapshot
        intact."""
        path = SchedulerState._norm_snapshot_path(path)
        view = dict(view)
        if training_checkpoint:
            meta = json.loads(bytes(view["meta_json"]).decode("utf-8"))
            meta["training_checkpoint"] = True
            view["meta_json"] = np.frombuffer(
                json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        obj = view.pop("ep_meta_obj", None)
        if obj is not None:            # serialised outside the lock (see snapshot_view)
            view["ep_meta_json"] = np.frombuffer(
                json.dumps(obj).encode("utf-8"), dtype=np.uint8)
        tmp = path[:-4] + f".tmp.{os.getpid()}.npz"
        np.savez_compressed(tmp, **view)
        os.replace(tmp, path)

    def save(self, path: str) -> None:
        """(Compatibility entry) snapshot_view + write_snapshot under the
        caller's lock throughout.  The hot path (control loop) should use the
        two-phase form and hold the lock only for the view."""
        self.write_snapshot(self.snapshot_view(), path)

    @classmethod
    def load(cls, path: str, *, now: Optional[float] = None
             ) -> "SchedulerState":
        """Restore from a snapshot.  ``now``: restore time, used to reset
        resident_since.

        Contract: TTL / expiry judgements all use the caller-injected clock —
        **deployments with an injected clock (tests / simulator) must pass
        now explicitly**, otherwise resident_since lands on the wall clock,
        misaligned with the injected axis of later expire/eviction calls,
        and the first TTL scan is unpredictable.  Production (time.time) may
        omit it."""
        z = np.load(cls._norm_snapshot_path(path))
        missing = [k for k in _SNAPSHOT_ARRAYS if k not in z]
        meta = (json.loads(bytes(z["meta_json"]).decode("utf-8"))
                if "meta_json" in z else {})
        missing += [f"meta.{k}" for k in _SNAPSHOT_META if k not in meta]
        if missing:
            raise SnapshotFormatError(
                f"snapshot {path} lacks {missing}: an older scheduler wrote "
                "it, and streaming snapshots are not backward compatible -- "
                "empty the snapshot_dir to start fresh")
        st = cls(
            z["task_of"], z["task_ratio"].astype(np.float64),
            int(meta["buffer_bytes"]),
            rng_seed=int(meta["rng_seed"]),
            lease_ttl_s=float(meta["lease_ttl_s"]),
            est_ep_bytes=int(meta["est_ep_bytes"]),
            n_buckets=int(meta["n_buckets"]),
        )
        for name in ("status", "total_anchors", "used_count", "generation",
                     "size_bytes", "resident_since", "occupied_bytes",
                     "reserved_bytes", "delivered_anchors", "rejected_count",
                     "oversized_count", "probed_a_events", "probed_b_events"):
            getattr(st, name)[:] = z[name]
        st.generations_advanced = int(meta["generations_advanced"])
        st._unseen_order[:] = z["unseen_order"]
        st._unseen_cursor[:] = z["unseen_cursor"]
        st._unseen_start[:] = z["unseen_start"]
        st._unseen_end[:] = z["unseen_end"]
        ua_eps, ua_ptr, ua_dat = z["ua_eps"], z["ua_ptr"], z["ua_dat"]
        st._used_anchors = {
            int(e): ua_dat[ua_ptr[i]:ua_ptr[i + 1]].astype(np.int32)
            for i, e in enumerate(ua_eps)
        }
        ar_eps, ar_ptr, ar_dat = z["ar_eps"], z["ar_ptr"], z["ar_dat"]
        st._anchor_ranges = {
            int(e): ar_dat[ar_ptr[i]:ar_ptr[i + 1]]
            .astype(np.int32).reshape(-1, 2)
            for i, e in enumerate(ar_eps)
        }
        # a resident without meta is legal (pure-scheduling deployments);
        # the client rejects such leases
        st._ep_meta = {
            int(k): v for k, v in json.loads(
                bytes(z["ep_meta_json"]).decode("utf-8")).items()}
        st._rng.bit_generator.state = meta["rng_state"]
        st.training_checkpoint_pending = bool(meta.get("training_checkpoint", False))
        # Time-anchored skip: rolling back to a snapshot rolls lease_seq back
        # too, so lease_ids issued before the crash would be re-issued and
        # trip the client's collision guard.  Baseline = max(snapshot value,
        # wall-clock ms): issue rate is far below one per ms, so any boot
        # sequence (even repeated restores of one snapshot) stays monotonic.
        # The id is only a unique token; it carries no ordering.
        st._lease_seq = max(int(meta["lease_seq"]),
                            int(_time.time() * 1000)) + 1_000_000
        # Transient state rebuilt, not persisted:
        # 1) leases dropped -> LEASED reverts to RESIDENT (docstring of save).
        # A separately marked training checkpoint instead supplies the leases
        # and exact scheduling queues immediately after this base restore.
        if not st.training_checkpoint_pending:
            leased = np.nonzero(st.status == EpStatus.LEASED)[0]
            st.status[leased] = EpStatus.RESIDENT
            # 2) leasable pools and stock from status scan
            for e in np.nonzero(st.status == EpStatus.RESIDENT)[0]:
                st._leasable[int(st.task_of[e])].append(int(e))
            st.stock, st.free_stock = st.count_stock()
        # 3) INGESTING at snapshot time is lost work -> back to candidates.
        #    Status/bytes only; bucketing is step 4's job.  Pushing here too
        #    left two entries per episode, and an exhausted one landed at
        #    level 0 the second time, defeating the end-of-queue rule
        ingesting = np.nonzero(st.status == EpStatus.INGESTING)[0]
        for e in ingesting:
            st.reserved_bytes[int(st.task_of[e])] -= st.est_ep_bytes
            st.status[e] = (EpStatus.EVICTED if int(e) in st._used_anchors
                            or st.total_anchors[e] else EpStatus.UNSEEN)
        # 4) eviction/re-ingest buckets from status scan (exact order is not
        #    part of the contract).  Exhausted entries keep the runtime
        #    semantics: advance the generation, then the tail level —
        #    otherwise the batch being evicted at crash time is dead forever
        for e in np.nonzero(st.status == EpStatus.EVICTED)[0]:
            st._requeue_or_advance(int(e))
        # 5) resident_since reset to the restore time: otherwise a restore
        #    after a dead window longer than resident_ttl_s makes the first
        #    scan judge the whole buffer old and evict + refill it at once.
        #    Residency age becomes "as seen by this process"; the TTL
        #    backstop is intact.
        restore_now = float(_time.time() if now is None else now)
        if not st.training_checkpoint_pending:
            st.resident_since[st.status == EpStatus.RESIDENT] = restore_now
        # 6) rebuild resident buckets + TTL queue (not persisted; must follow
        #    the resident_since reset, queue entries are lazily invalidated
        #    by exact since match)
        for e in np.nonzero(st.status == EpStatus.RESIDENT)[0]:
            st._res_push(int(e))
            st._ttl_fifo.append((restore_now, int(e)))
        return st

    # ------------------------------------------------------------------
    # Monitoring
    # ------------------------------------------------------------------

    def count_stock(self):
        """(stock, free_stock) recounted from scratch -- O(N); load uses
        it, tests compare it with the incremental arrays."""
        res = np.flatnonzero((self.status == EpStatus.RESIDENT)
                             | (self.status == EpStatus.LEASED))
        rem = np.maximum(0, self.total_anchors[res].astype(np.int64)
                         - self.used_count[res].astype(np.int64))
        t = self.task_of[res].astype(np.int64)
        free = ((self.status[res] == EpStatus.RESIDENT)
                | self.shared_leases)
        return (np.bincount(t, weights=rem, minlength=self.n_tasks)
                .astype(np.int64),
                np.bincount(t[free], weights=rem[free],
                            minlength=self.n_tasks).astype(np.int64))

    def stats(self, *, now: Optional[float] = None) -> Dict[str, object]:
        """Monitoring snapshot.  Resident ages only with ``now`` (this module never reads the clock)."""
        counts = np.bincount(self.status, minlength=len(EpStatus))
        total = self.total_anchors.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            usage = np.where(total > 0, self.used_count / total, 0.0)
        resident = self.status == EpStatus.RESIDENT
        return {
            "eps_by_status": {s.name: int(counts[s]) for s in EpStatus},
            "occupied_bytes": self.occupied_bytes.sum().item(),
            "occupied_bytes_by_task": self.occupied_bytes.tolist(),
            "buffer_fill": (self.occupied_bytes.sum() / self.buffer_bytes
                            if self.buffer_bytes else 0.0),
            "delivered_anchors_by_task": self.delivered_anchors.tolist(),
            # anchors nodes actually consumed (delivered includes expired/dropped, see __init__)
            "consumed_anchors_by_task": self.consumed_anchors.tolist(),
            "rejected_by_task": self.rejected_count.tolist(),
            "oversized_by_task": self.oversized_count.tolist(),
            "freshness": self._freshness(resident, usage, now=now),
            "active_leases": len(self._leases),
            "reports_ignored": self.reports_ignored,
            "mean_resident_usage": float(usage[resident].mean())
            if resident.any() else 0.0,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _freshness(
        self, resident: np.ndarray, usage: np.ndarray, *,
        now: Optional[float],
    ) -> Dict[str, object]:
        """Turnover and repetition of the resident pool (O(residents);
        residents are thousands, not the corpus).

        Eviction is driven by ``usage >= theta`` (theta defaults to 1.0 =
        anchors exhausted) and ``resident_ttl_s`` defaults to inf — so "long
        resident" is not "stale" by itself; the real signals are the
        **repeat ratio** (fresh vs repeat) and **coverage**, age and usage
        quantiles only corroborate.  Oversampled tasks have repeat>0 by
        nature (a ratio above the natural share must repeat), so read it per
        task/type, not as one global number.
        """
        res = np.flatnonzero(resident)
        out: Dict[str, object] = {
            "resident": int(res.size),
            "delivered_fresh_anchors": int(self.delivered_fresh_anchors),
            "delivered_repeat_anchors": int(self.delivered_repeat_anchors),
            "generations_advanced": int(self.generations_advanced),
        }
        if res.size:
            u = usage[res]
            out["resident_usage_p50"] = float(np.percentile(u, 50))
            out["resident_usage_p90"] = float(np.percentile(u, 90))
            tot = self.total_anchors[res]
            out["exhausted_resident_frac"] = float(
                ((tot > 0) & (self.used_count[res] >= tot)).mean())
            # keys must be stable (a wandb curve cannot come and go): 0.0 when unused
            uc = self.used_count[res].astype(np.float64)
            uc_sum = uc.sum()
            k = max(1, int(round(res.size * 0.01)))
            out["top1pct_usage_share"] = float(
                np.sort(uc)[-k:].sum() / uc_sum) if uc_sum > 0 else 0.0
            # residents never sampled: sitting in the buffer ahead of need
            out["unsampled_resident_frac"] = float(
                (self.used_count[res] == 0).mean())
            if now is not None:
                age = float(now) - self.resident_since[res]
                age = age[np.isfinite(age)]
                if age.size:
                    out["resident_age_s_p50"] = float(np.percentile(age, 50))
                    out["resident_age_s_p90"] = float(np.percentile(age, 90))
                    out["resident_age_s_max"] = float(age.max())
        # Corpus coverage: per-task UNSEEN cursor progress = share of episodes
        # touched at least once.  Complements epoch_float — coverage answers
        # "how much was touched", epoch "how many passes": one epoch with low
        # coverage = spinning on a handful of residents.
        span = (self._unseen_end - self._unseen_start).astype(np.float64)
        adv = (self._unseen_cursor - self._unseen_start).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["coverage_by_task"] = np.where(
                span > 0, adv / span, 0.0).tolist()
        out["coverage"] = (float(adv.sum() / span.sum())
                           if span.sum() > 0 else 0.0)
        return out

    def _expect(self, ep: int, want: EpStatus, op: str) -> None:
        got = EpStatus(int(self.status[ep]))
        if got != want:
            raise ValueError(f"{op}(ep={ep}): expected {want.name}, got {got.name}")

    def _exhausted(self, ep: int) -> bool:
        total = int(self.total_anchors[ep])
        return total > 0 and int(self.used_count[ep]) >= total

    def _pop_unseen(self, task: int) -> Optional[int]:
        cur, end = int(self._unseen_cursor[task]), int(self._unseen_end[task])
        order = self._unseen_order
        while cur < end:
            ep = int(order[cur])
            cur += 1
            if self.status[ep] == EpStatus.UNSEEN:
                self._unseen_cursor[task] = cur
                return ep
        self._unseen_cursor[task] = cur
        return None

    def _bucket_index(self, ep: int) -> int:
        total = int(self.total_anchors[ep])
        if total <= 0:
            return 0
        return min(self.n_buckets - 1,
                   int(self.used_count[ep]) * self.n_buckets // total)

    def _res_push(self, ep: int) -> None:
        """Push an episode entering/returning to RESIDENT into the resident bucket of its usage level."""
        t = int(self.task_of[ep])
        b = self._bucket_index(ep)
        self._res_bucket_of[ep] = b
        self._res_stamp[ep] += 1
        self._res_buckets.setdefault(t, {}).setdefault(b, []).append(
            (int(ep), int(self._res_stamp[ep])))

    def _push_bucket(self, ep: int, level: Optional[int] = None) -> None:
        """``level``: explicit level override.  Generation-advanced entries
        pass ``n_buckets`` (the tail level, above every usage level):
        _pop_bucket takes levels in ascending order, so unfinished entries of
        the old generation structurally precede the new one — "one full pass
        before the second" is guaranteed by the data structure; pushed at
        level 0 as used=0, new-generation entries would crowd out the old
        generation's tail instead.  Afterwards they take normal levels."""
        t = int(self.task_of[ep])
        b = self._bucket_index(ep) if level is None else int(level)
        self._bucket_of[ep] = b
        self._buckets.setdefault(t, {}).setdefault(b, []).append(int(ep))

    def _pop_bucket(self, task: int) -> Optional[int]:
        buckets = self._buckets.get(int(task))
        if not buckets:
            return None
        for b in sorted(buckets.keys()):
            lst = buckets[b]
            while lst:
                ep = lst.pop()  # tail pop, O(1); lazy deletion needs no FIFO
                # lazy deletion: entry valid only if still EVICTED and its
                # bucket assignment is current
                if (self.status[ep] == EpStatus.EVICTED
                        and self._bucket_of[ep] == b):
                    if not lst:
                        del buckets[b]
                    return int(ep)
            del buckets[b]
        return None

    def _draw_anchors(self, ep: int, n: int) -> np.ndarray:
        """Uniform, without replacement, excluding the historical used set.
        Deterministic given the RNG state.  Updates used bookkeeping.

        TODO(perf): each draw materializes the full anchor universe and runs
        setdiff1d — O(U log U) per lease.  Acceptable at our measured data
        shape (U max ~28k, p99 ~19k anchors -> ~1ms/draw vs a global lease
        rate of tens/second); revisit with an incremental available-set if
        episodes ever grow to 1e5+ anchors."""
        ranges = self._anchor_ranges.get(ep)
        if ranges is None or n <= 0:
            return np.zeros(0, dtype=np.int32)
        universe = np.concatenate(
            [np.arange(s, e, dtype=np.int32) for s, e in ranges]
        ) if ranges.size else np.zeros(0, dtype=np.int32)
        used = self._used_anchors.get(ep)
        avail = (np.setdiff1d(universe, used) if used is not None and used.size
                 else universe)
        if avail.size == 0:
            return np.zeros(0, dtype=np.int32)
        k = min(int(n), int(avail.size))
        picked = np.sort(self._rng.choice(avail, size=k, replace=False)
                         .astype(np.int32))
        self._used_anchors[ep] = (np.union1d(used, picked).astype(np.int32)
                                  if used is not None and used.size else picked)
        self.used_count[ep] += k
        return picked

    @staticmethod
    def _merge_ranges(ranges: np.ndarray) -> np.ndarray:
        """Sort by start and merge overlapping/adjacent [start, end) spans."""
        if ranges.size == 0:
            return ranges.reshape(0, 2)
        r = ranges[np.argsort(ranges[:, 0], kind="stable")]
        merged = [list(r[0])]
        for s_, e_ in r[1:]:
            if s_ <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], int(e_))
            else:
                merged.append([int(s_), int(e_)])
        return np.asarray(merged, dtype=np.int32).reshape(-1, 2)

    def _release_lease(self, lease: Lease) -> None:
        self._leases.pop(lease.lease_id, None)
        self._lease_consumed.pop(lease.lease_id, None)
        ep = lease.ep_idx
        refs = self._lease_refs.get(ep, 1) - 1
        if refs > 0:
            self._lease_refs[ep] = refs
            return                        # other leases still pin it
        self._lease_refs.pop(ep, None)
        if self.status[ep] == EpStatus.LEASED:
            self.status[ep] = EpStatus.RESIDENT
            if self.shared_leases:
                # already in the rotation (re-queued at issue while it had
                # anchors left); only the resident bucket moves
                self._res_push(ep)
                return
            self.free_stock[int(self.task_of[ep])] += self._rem(ep)
            self._leasable[int(self.task_of[ep])].append(ep)
            # used_count grew during the lease (issued = used): re-push into
            # the resident bucket of the new level (the old-level entry is
            # cleaned up lazily); the TTL queue entry stays — resident_since
            # is unchanged, so it still matches exactly
            self._res_push(ep)
