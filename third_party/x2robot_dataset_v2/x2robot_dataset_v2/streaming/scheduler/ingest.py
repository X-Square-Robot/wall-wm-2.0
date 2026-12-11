"""Ingest pipeline: keeps the managed buffer filled.

Per episode the pipeline runs:

    candidate next_ingest_candidate(task)        [state, O(1)]
    →    probe_pre (phase-A metadata screening, optional) [screened: zero stat/ensure]
    →    pre-flight stat_bytes                   [exact reserve]
    →    size > oversize threshold -> skip         [oversized counter]
    →    backend.ensure                          [warmup, judged by response]
    →    probe (filter chain, lazy)              [anchor ranges | rejected]
    →    state.on_ingested / on_rejected / on_ingest_aborted

Design notes baked in:

- **Due-point admission** — with room under the global byte cap, admit the
  lane, then the task, whose stock runs out first; when full, swap from the
  lane that lasts longest (due-point scheduling for mix and residency).
- **Transient vs permanent failures**: stat/ensure/probe infra errors abort
  and requeue with a retry ledger (>= ``max_retries`` -> rejected);
  filter rejection, oversized and missing/empty paths are permanent.
- **Probe is injectable**: ``probe(ep_idx, path) -> ProbeResult``.  The
  production probe wraps the existing FilterChain; tests use
  fakes.  Probes are metadata-driven and IO-bound, so worker
  threads are the right tool.
- **Thread discipline**: worker threads do IO ONLY —
  no SchedulerState access, no metrics mutation; everything they need
  (the task's byte share, which the oversize threshold scales) travels in
  the work item, everything they produce is a typed
  ``_WorkDone`` applied by the single control thread in ``step()``.  Each
  state transition in the drain loop is individually guarded: a malformed
  probe result (or any bug in a transition) must never leak an INGESTING
  episode or its byte reservation.
- ``drop`` is fire-and-forget on a small worker pool: it is a real RPC on
  the JuiceFS backend and must not run under the service lock; a failed drop
  only delays an eviction.
"""
from __future__ import annotations

import heapq
import json
import logging
import os
import queue
import threading
import time
from collections import deque
from concurrent.futures import TimeoutError as _FUT_TIMEOUT
from concurrent.futures.process import BrokenProcessPool as _BROKEN_POOL
from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from x2robot_dataset_v2.streaming.backend import BufferBackend
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

logger = logging.getLogger(__name__)

__all__ = ["ProbeResult", "IngestConfig", "IngestPipeline"]


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of running the filter chain on an ensured episode."""

    anchor_ranges: Optional[np.ndarray] = None   # (M,2) int32; None if rejected
    rejected: bool = False
    reason: str = ""
    # episode metadata (cam_mapping / num_frames etc., must be JSON
    # serialisable): stored in state and piggybacked on /lease, so the
    # worker materialises with zero extra metadata IO
    meta: Optional[Dict] = None


ProbeFn = Callable[[int, str], ProbeResult]


@dataclass(frozen=True)
class IngestConfig:
    # skip an episode larger than alpha x its task's byte share of the
    # buffer (target share x buffer bytes)
    oversize_alpha: float = 0.25
    # oversized floor observed at deployment scale: with a tight per-task
    # byte share, most shares are below one episode, so the alpha x share
    # threshold alone rejected ordinary episodes as "oversized".  Threshold =
    # max(alpha x share, oversize_min_bytes): nothing under the floor is ever
    # rejected for a too-small share.  0 = off. Deployment: a few times
    # est_ep_bytes.
    oversize_min_bytes: int = 0
    # Admission is by due point: with room under the global byte cap, the
    # lane then the task whose stock runs out first (runout = the global
    # delivered count at which its target integral passes delivered + stock
    # + pending ingests); when full, swap -- evict the highest-usage
    # resident of the task whose stock lasts longest, never-sampled ones
    # included, only if it still lasts >= M anchors past the waiting one
    # (hysteresis, M = delivery rate x swap_hysteresis_s).
    swap_hysteresis_s: float = 600.0   # M in seconds of delivery
    max_swaps_per_step: int = 64       # swap evictions per control step
    max_retries: int = 3           # transient failures before permanent reject
    max_inflight: int = 8          # concurrent stat+ensure+probe workers
    # eviction (turnover driver): usage >= theta or resident longer than TTL
    evict_theta: float = 1.0       # 1.0 = evict only when anchors exhausted
    resident_ttl_s: float = float("inf")
    evict_scan_every_n_steps: int = 1
    drop_workers: int = 4          # drop RPC has no timeout; parallel lanes shrink the head-of-line blast radius
    # probe process pool: heavy filters (e.g. strict static frames) are pure
    # Python holding the GIL; one process sustains ~12/s, short of the
    # ingest bandwidth.  N children = N cores pinned, so the pool size is
    # the CPU budget knob: default 4 (rank0 shares the box with decode
    # workers), 16 on a dedicated scheduler machine; >16 on one machine
    # thrash each other and halve throughput, hence the cap of 32; 0 =
    # in-thread.
    probe_workers: int = 4
    # when a child hangs (JuiceFS IO hang etc.) the future never completes;
    # without a timeout one inflight slot + one pool seat evaporate for
    # good.  60s ≈ 70x the probe p99, catching only real hangs
    probe_timeout_s: float = 60.0
    # I/O flake: after max_retries, cooldown-requeue instead of lifelong reject.
    io_retry_cooldown_s: float = 30.0

    def __post_init__(self) -> None:
        if not 0 <= int(self.probe_workers) <= 32:
            raise ValueError(
                f"probe_workers must be in [0, 32], got {self.probe_workers} "
                "(pool processes = cores pinned; >16 on one machine thrash each other and halve throughput)")
        if float(self.probe_timeout_s) <= 0:
            raise ValueError(
                f"probe_timeout_s must be > 0, got {self.probe_timeout_s}")
        if float(self.io_retry_cooldown_s) <= 0:
            raise ValueError(
                f"io_retry_cooldown_s must be > 0, got "
                f"{self.io_retry_cooldown_s}")
        if float(self.swap_hysteresis_s) < 0:
            raise ValueError("swap_hysteresis_s must be >= 0")
        if int(self.oversize_min_bytes) < 0:
            raise ValueError("oversize_min_bytes must be >= 0")


@dataclass
class IngestMetrics:
    ingested: int = 0
    rejected_by_filter: int = 0
    rejected_permanent: int = 0    # missing/empty/zero-byte or retries exhausted
    oversized_skipped: int = 0     # config signal: oversize floor too small
    transient_aborted: int = 0
    io_exhausted_requeued: int = 0
    evicted: int = 0               # turnover: spent episodes dropped
    swapped: int = 0               # evicted for a more urgent task
    swap_blocked: int = 0          # full, one waiting, hysteresis held
    internal_errors: int = 0       # guarded drain-transition failures
    # probe timing (GIL / pool budget monitoring; >30ms mean = one process cannot fill the bandwidth)
    probe_count: int = 0
    probe_ms_total: float = 0.0
    probe_ms_max: float = 0.0
    probe_timeouts: int = 0        # pool probe timeouts (hung children, F4)
    screened_out: int = 0          # phase-A screening rejects (zero ensure)
    # per-stage timing (whole-chain bottleneck finding): cumulative
    # wall clock of stat/ensure, same basis as probe_ms_total — avg = unit
    # cost of the stage; the three sums against inflight/throughput show
    # who is dragging
    stat_ms_total: float = 0.0
    stat_count: int = 0
    ensure_ms_total: float = 0.0
    ensure_count: int = 0

    def as_dict(self) -> Dict[str, object]:
        d = dict(self.__dict__)
        d["probe_ms_avg"] = (round(self.probe_ms_total / self.probe_count, 1)
                             if self.probe_count else None)
        d["stat_ms_avg"] = (round(self.stat_ms_total / self.stat_count, 1)
                            if self.stat_count else None)
        d["ensure_ms_avg"] = (round(self.ensure_ms_total / self.ensure_count,
                                    1) if self.ensure_count else None)
        return d


@dataclass(frozen=True)
class _WorkItem:
    ep: int
    task: int
    path: str
    byte_share: int                # snapshot at submit; workers never read state


def _pool_init_from_file(path: str) -> None:
    """Probe pool initializer shell: reads (init_fn, init_args) from a file,
    then calls it.  Importable at module level (spawn requirement); keeps
    the large initargs out of the spawn pipe, see the comment in
    IngestPipeline.__init__."""
    import pickle
    with open(path, "rb") as f:
        init_fn, init_args = pickle.load(f)
    init_fn(*init_args)


# _WorkDone.kind values — structured, no substring matching
_OK = "ok"
_FILTER = "filter_rejected"
_OVERSIZED = "oversized"
_PERMANENT = "permanent"
_TRANSIENT = "transient"
_SCREENED = "screened"         # phase-A screening reject: never ensured, no drop
_DROP_DONE = "drop_done"       # the eviction's drop RPC landed; may return to the candidate buckets

_IO_TRANSIENT_MARKERS = (
    "stat failed",
    "ensure:",
    "partial fill",
    "failbytes",
    "probe timeout",
    "probe error:",
    "worker crash",
)


def _is_io_transient(reason: str) -> bool:
    """FailBytes / FUSE flake / probe hang stay retryable after cooldown."""
    r = (reason or "").lower()
    if "malformed" in r or "non-json" in r:
        return False
    return any(m in r for m in _IO_TRANSIENT_MARKERS)


@dataclass(frozen=True)
class _WorkDone:
    item: _WorkItem
    kind: str
    reason: str = ""
    anchor_ranges: Optional[np.ndarray] = None
    size_bytes: int = 0
    meta: Optional[Dict] = None
    probe_ms: float = 0.0          # probe time (pool budget monitoring, booked by the control thread)
    stat_ms: float = 0.0
    ensure_ms: float = 0.0
    phase_a_events: int = 0        # events phase A found (survival accounting)


class IngestPipeline:
    """Drives ingestion.  Call ``step(now)`` from ONE control thread, in a
    loop (the scheduler service's ingest loop)."""

    def __init__(
        self,
        state: SchedulerState,
        backend: BufferBackend,
        manifest: Manifest,
        probe: ProbeFn,
        config: Optional[IngestConfig] = None,
        probe_pool_init: Optional[tuple] = None,
    ) -> None:
        """``probe_pool_init``: a (task_fn, initializer, initargs) triple;
        together with config.probe_workers>0 it enables the probe process
        pool (the GIL escape hatch for heavy filters; see the pool
        section of streaming/probe.py).  ``probe`` always remains the
        in-thread fallback (degrade when the pool breaks)."""
        self._state = state
        self._backend = backend
        self._manifest = manifest
        self._probe = probe
        self._cfg = config or IngestConfig()
        self._probe_pool = None
        self._pool_task_fn = None
        self._pool_init_path: Optional[str] = None
        if self._cfg.probe_workers > 0 and probe_pool_init is not None:
            import concurrent.futures as _cf
            import multiprocessing as _mp
            import pickle as _pickle
            import tempfile as _tempfile
            task_fn, init_fn, init_args = probe_pool_init
            self._pool_task_fn = task_fn
            # spawn: the scheduler process has many threads, a forked child
            # risks inherited locks.
            # 1) initargs go through a file, not the pipe: pickled >64KB,
            #    Popen's pipe write blocks until the child has imported the
            #    training __main__ (~50s) and starts reading, and p.start()
            #    happens while submit holds the lock -> one new worker per
            #    50s.
            # 2) all max_workers workers are started at construction: the
            #    default on-demand spawn never fills the pool at low ingest
            #    throughput, and the first task waits 50s for init.
            fd, init_path = _tempfile.mkstemp(prefix="x2ds_probe_init_",
                                              suffix=".pkl")
            with os.fdopen(fd, "wb") as f:
                _pickle.dump((init_fn, tuple(init_args)), f,
                             protocol=_pickle.HIGHEST_PROTOCOL)
            self._pool_init_path = init_path
            self._probe_pool = _cf.ProcessPoolExecutor(
                max_workers=int(self._cfg.probe_workers),
                mp_context=_mp.get_context("spawn"),
                initializer=_pool_init_from_file, initargs=(init_path,))
            spawn = getattr(self._probe_pool, "_spawn_process", None)
            if spawn is not None:
                try:
                    for _ in range(int(self._cfg.probe_workers)):
                        spawn()
                except Exception:      # fall back to on-demand spawn if the private API changes
                    logger.warning("probe pool eager spawn failed; falling "
                                   "back to on-demand", exc_info=True)
        # three consecutive timeouts abandon the pool: each timeout burns a
        # pool seat (a hung child task cannot be cancelled); without
        # abandoning, probe_workers timeouts leave the pool dead without a
        # log line.  guard serialises the worker threads' count/abandon
        self._pool_guard = threading.Lock()
        self._probe_timeout_strikes = 0
        self.metrics = IngestMetrics()
        self._retries: Dict[int, int] = {}       # ep -> transient failure count
        self._io_cooldown_until: Dict[int, float] = {}
        self._step_count = 0
        self._inflight = 0
        # estimated anchors of in-flight ingests per task (booked
        # at submit, released when the outcome is applied), and the anchors
        # each finished attempt yielded (screened / rejected = 0), shrunk
        # towards a prior (the service's inventory estimate, else global)
        n = state.n_tasks
        self._pending = np.zeros(n, dtype=np.float64)
        self._pending_of: Dict[int, Tuple[int, float]] = {}
        self._yield_sum = np.zeros(n, dtype=np.float64)
        self._yield_n = np.zeros(n, dtype=np.float64)
        self._yield_prior: Optional[np.ndarray] = None
        # (now, delivered total) samples over ~10 min: the delivery rate
        # behind the swap hysteresis
        self._d_ring: deque = deque()
        self._rate_last = 0.0
        # frame cost of the events ingested (probe meta event_costs, kept
        # anchors only): how many events fill a pack, for the scheduler
        self._cost_sum = 0.0
        self._cost_n = 0
        self._done: "queue.Queue[_WorkDone]" = queue.Queue()
        self._drop_q: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._drops_lock = threading.Lock()
        self._drops_pending = 0                  # drops in flight (incl. queued)
        self._backlog_armed = {32: True, 128: True, 512: True}
        self._drop_closed = False
        # small thread pool: drop is a real RPC without timeout (the SDK
        # offers none and a hung thread cannot be interrupted); a single
        # worker would turn one hung peer into a global eviction freeze; K
        # lanes shrink the blast radius to 1/K, with backlog / slow-call
        # alarms to limit the damage.
        # Two drops of the same path are NOT serialised by queue order
        # (multiple workers); the only guarantee is the _DROP_DONE state
        # gate: requeue happens only after the previous drop landed.  Never
        # move requeue back into on_evicted.
        self._drop_workers = [
            threading.Thread(target=self._drop_loop, daemon=True,
                             name=f"ingest-drop-{i}")
            for i in range(max(1, self._cfg.drop_workers))]
        for t in self._drop_workers:
            t.start()

    # ------------------------------------------------------------------

    def step(self, now: float, *, submit: bool = True) -> IngestMetrics:
        """One control cycle: apply finished work, evict spent episodes
        (turnover — without this the buffer fills once and freezes) and
        swap, then optionally admit new work while there is room.  Returns
        cumulative metrics.  ``submit=False`` lets a checkpoint quiesce
        drain already-admitted work without starting new ingestion."""
        self._drain_done(now)
        self._sample_rate(now)
        self._evict_step(now)
        if submit:
            self._submit_due()
        return self.metrics

    def _evict_step(self, now: float) -> None:
        st = self._state
        self._step_count += 1
        # the throttle covers every eviction path: in steady state the
        # buffer is always full and the swap path runs every step -- the
        # dominant cost at 80M
        if self._step_count % max(1, self._cfg.evict_scan_every_n_steps) != 0:
            return
        for ep in st.eviction_candidates(
                theta=self._cfg.evict_theta, now=now,
                ttl_s=self._cfg.resident_ttl_s):
            self._evict_one(ep)
        self._evict_swap(now)

    def _global_room(self) -> int:
        st = self._state
        return int(st.buffer_bytes - int(st.occupied_bytes.sum())
                   - int(st.reserved_bytes.sum()))

    # -- due-point admission and swap -------------------------------------

    _YIELD_PRIOR_N = 4.0

    def set_yield_prior(self, prior) -> None:
        """Per task, the anchors one ingest attempt is expected to yield
        before any are observed (the service's survival-corrected inventory
        per episode)."""
        self._yield_prior = np.asarray(prior, dtype=np.float64)

    def expected_yield(self) -> np.ndarray:
        """Per task, anchors an ingest attempt adds to stock: observed
        yields shrunk towards the prior (else the global observed mean)."""
        prior = self._yield_prior
        if prior is None:
            n = self._yield_n.sum()
            prior = np.full(self._yield_n.size,
                            self._yield_sum.sum() / n if n else 1.0)
        k = self._YIELD_PRIOR_N
        return (self._yield_sum + k * prior) / (self._yield_n + k)

    def _book_costs(self, d: _WorkDone) -> None:
        costs = (d.meta or {}).get("event_costs")
        if not costs or d.anchor_ranges is None or not d.anchor_ranges.size:
            return
        idx = np.concatenate([np.arange(s, e) for s, e in d.anchor_ranges])
        c = np.asarray(costs, dtype=np.float64)[idx[idx < len(costs)]]
        self._cost_sum += float(c.sum())
        self._cost_n += int(c.size)

    def mean_event_cost(self) -> Optional[float]:
        """Mean frame cost of the events ingested so far (None before any)."""
        return self._cost_sum / self._cost_n if self._cost_n else None

    def _sample_rate(self, now: float) -> None:
        ring = self._d_ring
        ring.append((float(now), float(self._state.delivered_anchors.sum())))
        while len(ring) > 2 and ring[1][0] <= now - self._cfg.swap_hysteresis_s:
            ring.popleft()

    def delivery_rate(self) -> float:
        """Anchors delivered per second over the last ~swap_hysteresis_s
        (since start when younger); a stall keeps the last non-zero rate so
        the hysteresis never collapses to zero."""
        ring = self._d_ring
        if len(ring) >= 2 and ring[-1][0] > ring[0][0]:
            rate = (ring[-1][1] - ring[0][1]) / (ring[-1][0] - ring[0][0])
            if rate > 0:
                self._rate_last = rate
        return self._rate_last

    def hysteresis_anchors(self) -> float:
        return self.delivery_rate() * float(self._cfg.swap_hysteresis_s)

    def pending_by_task(self) -> np.ndarray:
        return self._pending.copy()

    def _byte_share_for(self, task: int) -> int:
        """The task's byte share of the buffer at its current target share:
        what the oversize threshold scales."""
        st = self._state
        return int(float(st.target_share[task]) * st.buffer_bytes)

    def _submit_due(self) -> None:
        """Admit candidates while the global byte cap has room: the lane
        whose stock runs out first, within it the task whose stock runs out
        first (among tasks with a candidate).  An admitted candidate books
        its expected yield as pending stock and both go back into their
        heaps: the next most urgent may be the same lane and task again."""
        cfg, st = self._cfg, self._state
        est = int(st.est_ep_bytes)
        room = self._global_room()
        if room < est or self._inflight >= cfg.max_inflight:
            return
        yld = self.expected_yield()
        ahead = self._available()
        lane_ahead = st.lane_sum(ahead)
        lane_due = st.lane_due_fn()
        lrun = lane_due(np.arange(st.n_lanes), lane_ahead)
        live = np.flatnonzero(np.isfinite(lrun))
        heap = list(zip(lrun[live].tolist(), live.tolist()))
        heapq.heapify(heap)
        task_heaps: Dict[int, list] = {}
        deferred_cool: list = []
        cool_skips: Dict[int, int] = {}
        try:
            while (heap and room >= est
                   and self._inflight < cfg.max_inflight):
                _, lane = heapq.heappop(heap)
                th = task_heaps.get(lane)
                if th is None:
                    th = task_heaps[lane] = self._task_heap(lane, ahead)
                ep = task = None
                while th:
                    task = th[0][1]
                    ep = st.next_ingest_candidate(task)
                    if ep is not None:
                        break
                    heapq.heappop(th)            # nothing left to ingest
                if ep is None:
                    continue                     # the lane is exhausted
                until = self._io_cooldown_until.get(ep, 0.0)
                if until:
                    if time.monotonic() < until:
                        st.on_ingest_aborted(ep, requeue=False)
                        deferred_cool.append(ep)
                        cool_skips[task] = cool_skips.get(task, 0) + 1
                        if cool_skips[task] >= 32:
                            heapq.heappop(th)
                        heapq.heappush(heap, (float(lrun[lane]), lane))
                        continue
                    self._io_cooldown_until.pop(ep, None)
                self._pending[task] += yld[task]
                self._pending_of[ep] = (task, float(yld[task]))
                ahead[task] += yld[task]
                lane_ahead[lane] += yld[task]
                room -= est
                item = _WorkItem(ep=ep, task=task,
                                 path=self._manifest.path(ep),
                                 byte_share=self._byte_share_for(task))
                self._inflight += 1
                self._spawn(item)
                heapq.heapreplace(th, (float(st.due_of(
                    [task], ahead[task])[0]), task))
                lrun[lane] = float(lane_due([lane], lane_ahead[lane])[0])
                heapq.heappush(heap, (float(lrun[lane]), lane))
        finally:
            for ep in deferred_cool:
                st.requeue_evicted(ep)

    def _available(self) -> np.ndarray:
        """Per task, the anchors a lease can still get: free stock (the
        un-leased residents' -- a lease pins its whole episode until its
        anchors are consumed, so with many ranks a large part of the stock
        is out of reach) plus in-flight ingests."""
        return self._state.free_stock + self._pending

    def _task_heap(self, lane: int, ahead: np.ndarray,
                   latest_first: bool = False, only=None) -> list:
        """(runout, task) heap of a lane's tasks with a finite runout
        (negated for latest-first); ``only``: a per-task mask."""
        st = self._state
        tasks = st.lane_tasks(lane)
        if only is not None:
            tasks = tasks[only[tasks]]
        run = st.due_of(tasks, ahead[tasks])
        ok = np.isfinite(run) if not latest_first else np.ones(run.size, bool)
        run = np.where(np.isfinite(run), run, np.inf)
        key = -run[ok] if latest_first else run[ok]
        h = list(zip(key.tolist(), tasks[ok].tolist()))
        heapq.heapify(h)
        return h

    def _evict_swap(self, now: float) -> None:
        """Full buffer: while the most urgent lane with a candidate waits,
        evict from the lane whose stock lasts longest -- its least urgent
        task's highest-usage resident -- as long as that lane still lasts
        >= M anchors past the waiting one.  Frees room for the admissions
        the free in-flight slots can take."""
        cfg, st = self._cfg, self._state
        est = int(st.est_ep_bytes)
        need = (cfg.max_inflight - self._inflight) * est - self._global_room()
        if need <= 0:
            return
        margin = self.hysteresis_anchors()
        yld = self.expected_yield()
        ahead = self._available()
        lane_ahead = st.lane_sum(ahead)
        lane_due = st.lane_due_fn()
        lrun = lane_due(np.arange(st.n_lanes), lane_ahead)
        wait = np.flatnonzero(np.isfinite(lrun))
        a_heap = list(zip(lrun[wait].tolist(), wait.tolist()))
        heapq.heapify(a_heap)
        held = np.flatnonzero(st.lane_sum(st.occupied_bytes) > 0)
        v_heap = list(zip((-lrun[held]).tolist(), held.tolist()))
        heapq.heapify(v_heap)
        has_res = st.occupied_bytes > 0
        cand: Dict[int, Optional[int]] = {}      # lane -> task with a candidate
        victims: Dict[int, list] = {}            # lane -> latest-first task heap
        freed = swaps = 0
        while freed < need and swaps < cfg.max_swaps_per_step:
            while a_heap:
                a = a_heap[0][1]
                if a not in cand:
                    cand[a] = next(
                        (t for _, t in sorted(self._task_heap(a, ahead))
                         if st.peek_candidate_level(t) is not None), None)
                if cand[a] is not None:
                    break
                heapq.heappop(a_heap)
            if not a_heap:
                return
            r_a, a = a_heap[0]
            victim = task = None
            while v_heap:
                lane = v_heap[0][1]
                vh = victims.get(lane)
                if vh is None:
                    vh = victims[lane] = self._task_heap(
                        lane, ahead, latest_first=True, only=has_res)
                while vh:
                    task = vh[0][1]
                    victim = st.peek_victim(task)
                    if victim is not None:
                        break
                    heapq.heappop(vh)
                if victim is not None:
                    break
                heapq.heappop(v_heap)
            if victim is None:
                return
            rem = st.rem(victim)
            r_v = float(lane_due([lane], lane_ahead[lane] - rem)[0])
            if not r_v >= r_a + margin:
                self.metrics.swap_blocked += 1
                return
            size = int(st.size_bytes[victim])
            self._evict_one(victim)
            self.metrics.swapped += 1
            freed += size
            swaps += 1
            ahead[task] -= rem
            lane_ahead[lane] -= rem
            heapq.heapreplace(vh, (-float(st.due_of([task], ahead[task])[0]),
                                   task))
            heapq.heapreplace(v_heap, (-float(lane_due(
                [lane], lane_ahead[lane])[0]), lane))
            # the room goes to a's candidates: book what they should yield
            t_a = cand[a]
            gain = yld[t_a] * max(1.0, size / max(1, est))
            ahead[t_a] += gain
            lane_ahead[a] += gain
            cand.pop(a, None)
            heapq.heapreplace(a_heap, (float(lane_due(
                [a], lane_ahead[a])[0]), a))

    def _evict_one(self, ep: int) -> None:
        # two-phase eviction: book out first without requeueing; requeue via
        # _DROP_DONE after the drop landed — otherwise an in-flight drop and
        # a re-ingest ensure of the same path race, and state says RESIDENT
        # while the cache holds nothing
        self._state.on_evicted(ep, requeue=False)
        self._drop_async(self._manifest.path(ep), ep=ep)
        self.metrics.evicted += 1

    def idle(self) -> bool:
        with self._drops_lock:
            drops = self._drops_pending
        return self._inflight == 0 and drops == 0 and self._done.empty()

    @property
    def inflight(self) -> int:
        return self._inflight

    @property
    def drops_pending(self) -> int:
        """Drops in flight (monitoring; steadily growing = the peer hangs)."""
        with self._drops_lock:
            return self._drops_pending

    # -- control thread: the only place state is touched ----------------

    def _settle(self, ep: int) -> None:
        """An episode reached a final outcome: drop its retry count and any
        I/O cooldown left from an earlier requeue (entries are otherwise
        only dropped when the episode is drawn again after the cooldown)."""
        self._retries.pop(ep, None)
        self._io_cooldown_until.pop(ep, None)

    def _drain_done(self, now: float) -> None:
        while True:
            try:
                d = self._done.get_nowait()
            except queue.Empty:
                return
            if d.kind == _DROP_DONE:           # never held an inflight slot; branch off first
                self._state.requeue_evicted(d.item.ep)
                continue
            self._inflight -= 1
            booked = self._pending_of.pop(d.item.ep, None)
            if booked is not None:
                self._pending[booked[0]] -= booked[1]
            try:
                self._apply(d, now)
                if d.kind != _TRANSIENT:
                    st = self._state
                    t = int(st.task_of[d.item.ep])
                    self._yield_n[t] += 1
                    if st.status[d.item.ep] == EpStatus.RESIDENT:
                        self._yield_sum[t] += st.rem(d.item.ep)
            except Exception:
                # A transition bug must never leak an INGESTING episode or
                # its byte reservation.
                logger.exception("drain transition failed for ep %d (%s)",
                                 d.item.ep, d.kind)
                self.metrics.internal_errors += 1
                if self._state.status[d.item.ep] == EpStatus.INGESTING:
                    self._state.on_ingest_aborted(d.item.ep, requeue=True)

    def _apply(self, d: _WorkDone, now: float) -> None:
        ep, st = d.item.ep, self._state
        if d.kind == _SCREENED:
            # permanent reject like _FILTER, but never _drop_async: a real
            # drop for a never-ensured episode only floods the queue and
            # delays the _DROP_DONE of real evictions
            self.metrics.screened_out += 1
            self.metrics.rejected_by_filter += 1
            st.on_rejected(ep)
            self._retries.pop(ep, None)
            return
        if d.reason.startswith("probe timeout"):
            # booked by the control thread, same discipline as the other metrics
            self.metrics.probe_timeouts += 1
        if d.ensure_ms > 0:
            self.metrics.ensure_ms_total += d.ensure_ms
            self.metrics.ensure_count += 1
        if d.stat_ms > 0:
            self.metrics.stat_ms_total += d.stat_ms
            self.metrics.stat_count += 1
        if d.probe_ms > 0:
            m = self.metrics
            m.probe_count += 1
            m.probe_ms_total += d.probe_ms
            m.probe_ms_max = max(m.probe_ms_max, d.probe_ms)
        if d.kind == _OK:
            if st.on_ingested(ep, anchor_ranges=d.anchor_ranges,
                              size_bytes=d.size_bytes, now=now, meta=d.meta,
                              phase_a_events=d.phase_a_events):
                self._settle(ep)
                self.metrics.ingested += 1
                self._book_costs(d)
            else:
                # empty anchor set: state already applied rejection semantics
                if os.environ.get("X2ROBOT_DEBUG_INGEST") == "1":
                    logger.warning("ep %d probe returned no valid anchors", ep)
                self._drop_async(d.item.path)
                self._settle(ep)
                self.metrics.rejected_by_filter += 1
        elif d.kind == _FILTER:
            if os.environ.get("X2ROBOT_DEBUG_INGEST") == "1":
                logger.warning("ep %d filter rejected: %s", ep, d.reason)
            st.on_rejected(ep, phase_a_events=d.phase_a_events)
            self._drop_async(d.item.path)
            self._settle(ep)
            self.metrics.rejected_by_filter += 1
        elif d.kind == _OVERSIZED:
            st.on_oversized(ep, phase_a_events=d.phase_a_events)
            self._settle(ep)
            self.metrics.oversized_skipped += 1     # config signal, not counted in rejected_permanent
            logger.info("ep %d oversized, skipped: %s", ep, d.reason)
        elif d.kind == _PERMANENT:
            st.on_rejected(ep, phase_a_events=d.phase_a_events)
            self._drop_async(d.item.path)
            self._settle(ep)
            self.metrics.rejected_permanent += 1
            logger.info("ep %d permanently rejected: %s", ep, d.reason)
        elif d.kind == _TRANSIENT:
            n = self._retries.get(ep, 0) + 1
            self._retries[ep] = n
            if n >= self._cfg.max_retries:
                if _is_io_transient(d.reason):
                    st.on_ingest_aborted(ep, requeue=True)
                    self._retries.pop(ep, None)  # cooldown below, not settled
                    cd = float(self._cfg.io_retry_cooldown_s)
                    self._io_cooldown_until[ep] = time.monotonic() + cd
                    self.metrics.io_exhausted_requeued += 1
                    logger.warning(
                        "ep %d I/O flaked %d times, cooldown %.0fs then "
                        "retry (last: %s)", ep, n, cd, d.reason)
                else:
                    st.on_rejected(ep, phase_a_events=d.phase_a_events)
                    self._drop_async(d.item.path)
                    self._settle(ep)
                    self.metrics.rejected_permanent += 1
                    logger.warning("ep %d gave up after %d transient failures"
                                   " (last: %s)", ep, n, d.reason)
            else:
                st.on_ingest_aborted(ep, requeue=True)
                self.metrics.transient_aborted += 1
        else:  # unknown kind: raise; _drain_done's guard aborts + requeues
            raise ValueError(f"unknown _WorkDone.kind {d.kind!r}")

    def _spawn(self, item: _WorkItem) -> None:
        """Run one work item off the control thread (the simulator's
        virtual-clock pipeline overrides this seam)."""
        threading.Thread(target=self._work, args=(item,), daemon=True).start()

    def _drop_async(self, path: str, *, ep: int = -1) -> None:
        """Fire-and-forget from the control thread's perspective: drop is a
        real RPC and must not block under the service lock.  ``ep >= 0``
        marks an eviction drop — its completion is posted back through
        ``_done`` so the episode only re-enters the candidate buckets after
        the drop has landed.

        Known failure mode: the drop path has no timeout; if the peer is
        partitioned the hung call pins a worker for good, and the evicted
        episodes behind it never get _DROP_DONE — they stay EVICTED and
        never return to the candidate buckets (safe, but out of
        circulation).  Multiple workers limit the blast radius; the tiered
        alarms call for manual intervention."""
        if self._drop_closed:
            # shutdown race (an eviction arriving after the control thread's
            # join timed out): the sentinel is already queued, a late entry
            # would never be consumed and pending never reach zero — drop it.
            logger.warning("drop after close() ignored: %s", path)
            return
        with self._drops_lock:
            self._drops_pending += 1
            pending = self._drops_pending
        # tiered alarm with hysteresis: re-arms only after falling below half
        # the tier, so hovering around a threshold doesn't flood the log.
        # Single-threaded caller (control thread)
        for lv in (512, 128, 32):
            if pending >= lv:
                if self._backlog_armed[lv]:
                    self._backlog_armed[lv] = False
                    logger.warning(
                        "drop backlog reached %d — check the JuiceFS peer / network;"
                        "episodes evicted during the backlog stay out of the candidate buckets"
                        "(safe, but turnover narrows)", lv)
                break
        for lv in (512, 128, 32):
            if pending < lv // 2:
                self._backlog_armed[lv] = True
        self._drop_q.put((path, int(ep)))

    _DROP_WARN_S = 10.0

    def _drop_loop(self) -> None:
        while True:
            item = self._drop_q.get()
            if item is None:                     # close() sentinel
                return
            path, ep = item
            t0 = time.monotonic()
            try:
                res = self._backend.drop([path]).get(path)
                if res is not None and not res.ok:
                    logger.warning("drop failed for %s: %s", path, res.detail)
            except Exception:
                # a failure only delays the cache release; the data is still
                # there and a re-ingest ensure hits warm data, correctness
                # unaffected — requeue as usual
                logger.exception("drop raised for %s", path)
            took = time.monotonic() - t0
            if took > self._DROP_WARN_S:
                logger.warning("slow drop %.1fs for %s (one of %d drop workers pinned "
                               "for a long time)", took, path,
                               len(self._drop_workers))
            if ep >= 0:
                self._done.put(_WorkDone(
                    item=_WorkItem(ep=ep, task=-1, path=path, byte_share=0),
                    kind=_DROP_DONE))
            # must decrement after _DROP_DONE is queued: idle() then sees
            # either pending>0 or a non-empty done — there is no "all clear
            # but an event in flight" window
            with self._drops_lock:
                self._drops_pending -= 1

    def close(self, timeout_s: float = 5.0) -> None:
        """Stop the probe pool and the drop workers (sentinel + join;
        ``timeout_s`` is one budget shared by all), idempotent.

        SchedulerService.stop() relies on it to honour "the backend may be
        closed / a snapshot written after return": otherwise the backlog of
        drops keeps calling a closed backend and errors.  The sentinel
        queues behind the existing backlog, so the normal path drains the
        backlog before exiting; a worker pinned by a hung RPC is given up
        after the join timeout (daemon thread, reclaimed at process exit)."""
        if self._drop_closed:
            return
        self._drop_closed = True
        if self._probe_pool is not None:
            self._probe_pool.shutdown(wait=False, cancel_futures=True)
            self._probe_pool = None
        if self._pool_init_path:
            try:
                os.unlink(self._pool_init_path)
            except OSError:
                pass
        for _ in self._drop_workers:
            self._drop_q.put(None)
        deadline = time.monotonic() + float(timeout_s)
        for t in self._drop_workers:
            t.join(timeout=max(0.1, deadline - time.monotonic()))

    # -- worker thread: IO only — no state, no metrics ------------------

    def _work(self, item: _WorkItem) -> None:
        try:
            self._done.put(self._work_inner(item))
        except BaseException as exc:  # never lose an inflight slot
            self._done.put(_WorkDone(item=item, kind=_TRANSIENT,
                                     reason=f"worker crash: {exc!r}"))

    def _work_inner(self, item: _WorkItem) -> _WorkDone:
        # 0) phase-A screening: the filters' metadata-level checks (KB-sized
        #    reads) run before any data is downloaded; a rejected candidate
        #    costs neither stat nor ensure.  Skipped when the probe has no
        #    probe_pre; screening is a subset of the full chain, so what
        #    passes is re-checked by the full chain after ingest.  The events
        #    phase A finds ride along to the state's survival accounting.
        reason, n_events = self._screen(item)
        if reason:
            return _WorkDone(item=item, kind=_SCREENED,
                             reason=f"screened: {reason}")
        done = self._ingest_screened(item)
        return replace(done, phase_a_events=n_events) if n_events else done

    def _screen(self, item: _WorkItem) -> Tuple[Optional[str], int]:
        """(reject reason or None, phase-A event count)."""
        name = self._manifest.task_name(item.task)
        phase_a = getattr(self._probe, "phase_a", None)
        pre = getattr(self._probe, "probe_pre", None)
        try:
            if phase_a is not None:
                reason, subs = phase_a(item.path, name)
                return reason, len(subs)
            return (pre(item.path, name) if pre is not None else None), 0
        except Exception:
            return None, 0             # screening saves money: on error defer to the full chain

    def _ingest_screened(self, item: _WorkItem) -> _WorkDone:
        cfg = self._cfg
        # 1) pre-flight stat: oversize check + exact size
        t_stat = time.monotonic()
        size = self._backend.stat_bytes([item.path]).get(item.path, -1)
        stat_ms = (time.monotonic() - t_stat) * 1000.0
        if size == 0:
            return _WorkDone(item=item, kind=_PERMANENT, stat_ms=stat_ms,
                             reason="no payload bytes (missing/empty)")
        if size < 0:
            return _WorkDone(item=item, kind=_TRANSIENT, stat_ms=stat_ms,
                             reason="stat failed")
        limit = max(cfg.oversize_alpha * item.byte_share,
                    float(cfg.oversize_min_bytes))
        if size > limit:
            return _WorkDone(
                item=item, kind=_OVERSIZED,
                reason=(f"{size}B > max({cfg.oversize_alpha} x byte share "
                        f"{item.byte_share}B, floor {cfg.oversize_min_bytes}B)"))
        # 2) ensure into the buffer (success judged from response)
        t_ensure = time.monotonic()
        res = self._backend.ensure([item.path])[item.path]
        ensure_ms = (time.monotonic() - t_ensure) * 1000.0
        if not res.ok:
            kind = (_PERMANENT if ("missing" in res.detail
                                   or "empty" in res.detail) else _TRANSIENT)
            return _WorkDone(item=item, kind=kind, stat_ms=stat_ms,
                             ensure_ms=ensure_ms,
                             reason=f"ensure: {res.detail}")
        # 3) probe = lazy filter chain (data is hot now)
        t_probe = time.monotonic()
        try:
            pool = self._probe_pool
            if pool is not None:
                task_name = self._manifest.task_name(item.task)
                try:
                    pr = pool.submit(self._pool_task_fn, item.path,
                                     task_name).result(
                                         timeout=self._cfg.probe_timeout_s)
                    with self._pool_guard:
                        self._probe_timeout_strikes = 0
                except _BROKEN_POOL as exc:
                    # a broken pool (child OOM / killed) does not heal:
                    # degrade to the in-thread fallback, otherwise every
                    # probe fails -> the whole corpus exhausts its retries
                    # -> a REJECTED avalanche
                    logger.critical(
                        "probe pool broken (%r) — degrading to in-thread probing; throughput "
                        "limited by the GIL (~12/s), restart the scheduler soon", exc)
                    self._probe_pool = None
                    pr = self._probe(item.ep, item.path)
                except _FUT_TIMEOUT:
                    # hung child: the task is already running, cancel is a
                    # no-op, that pool seat is gone.  Three strikes abandon
                    # the pool and degrade; the hung child is reclaimed at
                    # process exit
                    with self._pool_guard:
                        self._probe_timeout_strikes += 1
                        strikes = self._probe_timeout_strikes
                        if strikes >= 3 and self._probe_pool is not None:
                            logger.critical(
                                "probe pool: %d consecutive timeouts (>%.0fs each, "
                                "%d pool seats gone) — abandoning the pool for in-thread "
                                "probing, restart the scheduler soon", strikes,
                                self._cfg.probe_timeout_s, strikes)
                            self._probe_pool.shutdown(
                                wait=False, cancel_futures=True)
                            self._probe_pool = None
                    return _WorkDone(
                        item=item, kind=_TRANSIENT,
                        reason=(f"probe timeout "
                                f">{self._cfg.probe_timeout_s:.0f}s"))
            else:
                pr = self._probe(item.ep, item.path)
        except Exception as exc:
            return _WorkDone(item=item, kind=_TRANSIENT, stat_ms=stat_ms,
                             ensure_ms=ensure_ms,
                             reason=f"probe error: {exc!r}")
        probe_ms = (time.monotonic() - t_probe) * 1000.0
        if probe_ms > 500.0:
            logger.warning("slow probe %.0fms for %s (p99-sized episode or heavy "
                           "filter)", probe_ms, item.path)
        if pr.rejected:
            return _WorkDone(item=item, kind=_FILTER,
                             reason=f"filter: {pr.reason}",
                             probe_ms=probe_ms, stat_ms=stat_ms,
                             ensure_ms=ensure_ms)
        # validate HERE so the control thread's transition cannot throw
        # (ProbeResult() default-construction is expressible)
        try:
            ranges = np.asarray(pr.anchor_ranges, dtype=np.int32).reshape(-1, 2)
            if ranges.size and np.any(ranges[:, 1] <= ranges[:, 0]):
                raise ValueError("empty/negative anchor range")
        except Exception as exc:
            return _WorkDone(item=item, kind=_TRANSIENT,
                             reason=f"malformed ProbeResult: {exc!r}")
        # meta goes into the /lease JSON response: verify it serialises on
        # the worker side so neither the control thread nor the HTTP
        # endpoint can raise (same discipline as above)
        if pr.meta is not None:
            try:
                json.dumps(pr.meta)
            except (TypeError, ValueError) as exc:
                return _WorkDone(item=item, kind=_TRANSIENT,
                                 reason=f"non-JSON probe meta: {exc!r}")
        return _WorkDone(item=item, kind=_OK, anchor_ranges=ranges,
                         size_bytes=size, meta=pr.meta, probe_ms=probe_ms,
                         stat_ms=stat_ms, ensure_ms=ensure_ms)
