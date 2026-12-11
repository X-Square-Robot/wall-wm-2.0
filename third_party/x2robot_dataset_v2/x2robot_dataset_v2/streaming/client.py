"""Node-side lease client: one per rank; asks the scheduler for work,
deals batches, reports consumption.

The four core behaviours:

- **Packs are allocated by the scheduler**: the client asks for n anchors
  of a class (and of its pinned group, once the scheduler chose one); the
  scheduler picks the group and the tasks by due point.  The client only
  assembles packs, trims them to the congruence, keeps the lease books and
  reports.  A "dry" group deals what it has.
- **Batch mode wants by normalized lag (WFQ)**: a refill hands out its
  anchors one at a time to the task furthest behind its target *in
  proportion* —
  (expected − delivered) / target, expected being the target's integral
  over deliveries — among tasks with leasable stock.  An absolute deficit
  (expected − delivered) ranks by task size instead: at deployment scale
  that fed the largest tasks and starved the rest. The target is the
  scheduler's (``target_by_task`` on
  /lease, versioned), the one its admission orders by too.
- **Lease TTL self-expiry** (0.9x): anchors of an expired lease are never
  dealt — the scheduler considers them re-issuable... and does not re-issue
  them (issued = used), but it has released the episode to another rank's
  exclusive use; keep reading its data and you race the eviction.  Drop on
  expiry, waste rather than race.
- **Batch-descriptor dealing**: a batch = B distinct episodes, 1 anchor each,
  collision-free by construction (tier 3); if B distinct episodes
  cannot be found, wait — **never deal a degraded batch**.  Episodes with the
  fewest remaining anchors are dealt first so they exhaust quickly and their
  leases return to global rotation — otherwise 1-2 anchor tails never get a
  turn and LEASED slowly drains the whole buffer.
- **Cumulative reporting + pruning** (three iron rules: async batching /
  cumulative values / idempotent): a consumed_cum dict that only grows hits
  the server's 1MB body cap after a few hours and the whole chain jams.
  Pruning rule: a lease whose cumulative value reached its final value
  (= anchor count) and whose report got a 200 is removed (re-sending a
  final value is meaningless under idempotent cumulative semantics); expired
  leases are removed after expiry + grace (the server would only ignore them).

**What "consumed" means (evict-during-read semantics + the fate of
failed_cum, settled here)**: the reported consumed count means **the worker
has finished processing the sample** (good or bad), not "dealt".  A lease is
not released and the episode not evictable until all its anchors are
confirmed processed — data being swapped out mid-read is structurally
impossible, which is the answer to evict-during-read: no chaos semantics
needed, lease pinning already covers it.  Bad samples need no failed_cum
protocol field: the anchor was burnt at issue (never re-issued), failure
telemetry goes through the dataset-side _BadSample mechanism, and the
scheduler only cares about "when may the lease be released".

Clock discipline: the server piggybacks its own "now" on the /lease
response; the client turns deadline into a relative TTL mapped onto local
time.monotonic() — immune to wall-clock skew and NTP jumps.

Threading model: this class has no threads of its own and its methods are
not thread-safe; a single owner (the feeder thread, see dataset.py) calls
them serially.  HTTP failures are always swallowed, counted and backed off —
the client never waits synchronously on the scheduler (iron rules); the
scheduler may be dead for 5 minutes.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from x2robot_dataset_v2.common.constants import canonical_view_names

__all__ = ["LeaseClient", "BatchDescriptor", "SampleSpec", "layout_key",
           "group_key"]

logger = logging.getLogger(__name__)


def _nonnegative_int(value, message: str, *, limit: Optional[int] = None) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if number != value or number < 0 or (limit is not None and number > limit):
        raise ValueError(message)
    return number


def _nonnegative_age(value, message: str) -> float:
    age = float(value)
    if not math.isfinite(age) or age < 0:
        raise ValueError(message)
    return age


def layout_key(cam_mapping: Optional[dict], processors_disabled=(),
               action_num_views: int = 3) -> tuple:
    """Pack compatibility key, as the indexed sampler's
    ``_camera_compatibility_key``: action / video class, then the logical
    views in canonical slot order (raw camera file names do not matter).
    Video when the source disables the action processor or its camera count
    is not ``action_num_views`` (0 = no count gate); the epilogue refuses
    packs mixing the two, and all ranks must agree on the class per step."""
    cm = dict(cam_mapping or {})
    video = "action" in (processors_disabled or ()) or (
        action_num_views > 0 and len(cm) != action_num_views)
    return ("video" if video else "action",) + canonical_view_names(cm)


def group_key(layout) -> str:
    """Wire form of a pack layout group (a ``layout_key`` tuple)."""
    return "|".join(str(x) for x in layout)


@dataclass(frozen=True)
class SampleSpec:
    """One sample of a batch descriptor: episode identity + the frame to take; the worker materialises exactly this."""

    ep_idx: int
    path: str
    task: str
    anchor: int
    lease_id: int
    meta: Optional[dict]           # metadata found by the probe (cam_mapping etc.)


@dataclass(frozen=True)
class BatchDescriptor:
    """The complete instruction for one training batch.

    Two shapes:
    - frame-anchor batch (``is_pack=False``): B distinct episodes, 1 anchor
      each; distinct episodes within a batch are part of the anti-collision
      structure;
    - event pack (``is_pack=True``): the full event list within a frame
      budget (vga_packing semantics).  Several events of one episode are
      legal — events are distinct annotated segments, the dedup unit is
      (ep, event index), guaranteed by the scheduler's draw (each
      lease's anchors exclude the episode's used set) + issued = used.
      Bad events are removed from the pack, not substituted (same as
      indexed: substitution would leak across episodes / camera layouts).

    ``deal_until``: the earliest self-expiry among the leases of this batch
    (time.monotonic; Linux CLOCK_MONOTONIC is system-wide, forked workers
    read the same clock).  Checked by the worker before materialising: an
    expired batch is dropped whole — if a descriptor sat in the queue / a
    paused worker longer than the TTL, the lease was already released
    server-side and the data may be gone; "lease pinning" does not hold
    over that window."""

    samples: Tuple[SampleSpec, ...]
    deal_until: float = float("inf")
    is_pack: bool = False

    def __post_init__(self) -> None:
        if self.is_pack:
            return
        eps = [s.ep_idx for s in self.samples]
        if len(set(eps)) != len(eps):     # impossible by construction; defensive
            raise ValueError("batch descriptor with duplicate episodes")


class _LeaseBook:
    """Bookkeeping of one lease: how much dealt, how much confirmed processed, when it expires."""

    __slots__ = ("size", "dealt", "done", "acked", "purged", "deal_until",
                 "hard_expiry", "final_acked")

    def __init__(self, size: int, deal_until: float, hard_expiry: float):
        self.size = size               # anchor count (= the cumulative final value that releases it)
        self.dealt = 0                 # dealt so far
        self.purged = 0                # self-expired before dealing; never credited
        self.done = 0                  # confirmed processed by workers (what gets reported)
        self.acked = 0                 # cumulative value acknowledged by a 200 (report watermark)
        self.deal_until = deal_until   # local monotonic, 0.9xTTL: no dealing after this
        self.hard_expiry = hard_expiry  # local monotonic, 1.0xTTL: pruning reference
        self.final_acked = False       # final value acknowledged by a 200 -> prunable


class LeaseClient:
    """Minimal state machine that asks for work / deals / reports (no threads; the owner calls it serially)."""

    def __init__(
        self,
        base_url: str,                 # http://host:port
        node_id: str,                  # host:rank (exclusivity granularity = rank)
        task_names: Sequence[str],
        target_ratios: Sequence[float],
        *,
        batch_size: int,
        # Pool depth target (anchors) ≈ consumption rate x prefetch seconds.
        # Sizing constraint: must be well above batch_size x the server's
        # lease_max_anchors (a lease holds at most one episode), otherwise
        # one refill cannot yield B distinct episodes and dealing stalls
        prefetch_anchors: int,
        ttl_margin: float = 0.9,
        report_interval_s: float = 2.0,
        expired_prune_grace_s: float = 10.0,
        http_timeout_s: float = 10.0,
        auth_token: str = "",          # X-Stream-Token for the scheduler's POSTs; "" = none
        # Event pack mode (vga_packing semantics): a batch is no
        # longer B x 1 anchor but the full event list within a frame budget.
        # Costs come from the lease meta's event_costs (probe and sampler
        # share one ruler); the client depends on no sampler policy
        deal_mode: str = "batch",      # batch | pack
        pack_budget_frames: int = 0,   # required in pack mode (>0)
        max_segments: int = 100,       # max events per pack (peak-memory valve)
        # Pack event-count congruence: the Wan VAE temporal stride of 4 needs total pack
        # frames ≡ 1 (mod 4); each event is exactly 4k+1 frames, so the event
        # count must be ≡ 1 (mod 4).  Otherwise model-side noise and latents
        # differ by one step (check_resize only rounds num_frames up, it
        # does not pad the tensor).  (modulus, remainder); None = unconstrained
        pack_count_congruence: Optional[Tuple[int, int]] = None,
        action_num_views: int = 3,
        pack_class_sync: bool = False,
        # pack class sync: unable to deal the decided class for this long,
        # deal a pack of the other class for the round (that step trains
        # without the action head on every rank) rather than hold every
        # rank's round open.  0 = never
        pack_fallback_s: float = 600.0,
        # pack mode: anchors are allocated by the scheduler (/lease with
        # class / group / n, picked by due point); the only accepted value,
        # kept so configs naming it still load
        pack_alloc: str = "scheduler",
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not 0.0 < ttl_margin <= 1.0:
            raise ValueError(f"ttl_margin must be in (0,1], got {ttl_margin}")
        if deal_mode not in ("batch", "pack"):
            raise ValueError(f"unknown deal_mode: {deal_mode!r}")
        if deal_mode == "pack" and int(pack_budget_frames) <= 0:
            raise ValueError("deal_mode='pack' needs pack_budget_frames > 0"
                             "(the vga sampler's segment_pack_budget_frames)")
        if int(max_segments) < 1:
            raise ValueError(f"max_segments must be >= 1, got {max_segments}")
        if pack_alloc != "scheduler":
            raise ValueError(
                f"pack_alloc={pack_alloc!r}: client-side pack allocation was "
                "removed, packs are allocated by the scheduler")
        self.deal_mode = deal_mode
        self.scheduler_alloc = deal_mode == "pack"
        self._alloc_group: Optional[str] = None   # the scheduler's pick, until dealt
        self._alloc_dry = False
        self._pack_budget = int(pack_budget_frames)
        self._max_segments = int(max_segments)
        self._pack_congruence = (tuple(int(x) for x in pack_count_congruence)
                                 if pack_count_congruence else None)
        if self._pack_congruence and (
                self._pack_congruence[0] < 2
                or not 0 <= self._pack_congruence[1]
                < self._pack_congruence[0]):
            raise ValueError(
                f"bad pack_count_congruence {pack_count_congruence}")
        # Target integral: under time-varying ratios the lag baseline must be
        # the integral of r(t) over deliveries, not "instantaneous r x
        # cumulative delivered" — otherwise the history is dragged towards
        # the new ratios and tasks being ramped down during warmup are
        # systematically overshot.  With static ratios cum = target x
        # Σdelivered.
        self._target_cum: Optional[np.ndarray] = None
        self._d_total_last = 0.0
        self._target_version = 0       # scheduler's target we hold (0 = the ctor's)
        self._action_num_views = int(action_num_views)
        self._mean_event_cost = 64.0   # running mean of granted event costs
        self.pack_class_sync = bool(pack_class_sync)
        self._pack_ack_round: Optional[int] = None
        self._last_sync_round: Optional[int] = None
        self._pack_fallback_s = max(0.0, float(pack_fallback_s))
        self._want_since: Optional[float] = None   # decided, not dealt yet
        self.pack_fallbacks = 0
        self._url = base_url.rstrip("/")
        # The scheduler is always inside the cluster: bypass the
        # http_proxy/https_proxy env explicitly, otherwise a job that exports
        # an outbound proxy has /lease forwarded to it and failing (502).
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))
        self.node_id = node_id
        self._task_names = list(task_names)
        self._target = np.asarray(target_ratios, dtype=np.float64)
        self._target = self._target / self._target.sum()
        self.B = int(batch_size)
        self._prefetch = int(prefetch_anchors)
        self._ttl_margin = float(ttl_margin)
        self._report_interval = float(report_interval_s)
        self._expired_grace = float(expired_prune_grace_s)
        self._http_timeout = float(http_timeout_s)
        self._post_headers = {"Content-Type": "application/json"}
        if auth_token:
            self._post_headers["X-Stream-Token"] = str(auth_token)

        # ep -> queue to deal; entries (lease_id, anchor), per ep in lease issue order
        self._pool: Dict[int, deque] = {}
        # ep -> (path, task, meta): cached at first lease; constant while the ep is pooled
        self._ep_info: Dict[int, Tuple[str, str, Optional[dict]]] = {}
        self._books: Dict[int, _LeaseBook] = {}       # lease_id -> book
        self._delivered: Optional[np.ndarray] = None  # global counters piggybacked on /lease
        self._leasable: Optional[np.ndarray] = None   # stock counts piggybacked on /lease
        self._last_report = float("-inf")
        # Observable counters (for the dataset-side health output).  stats()
        # may be read by a monitoring thread in the main process: read only
        # atomic scalars (int / dict len), never iterate a mutable container
        # (iterating a dict across threads raises RuntimeError)
        self.http_errors = 0
        self._http_fail_streak = 0     # consecutive failures (log rate limiting)
        self.ever_connected = False    # scheduler ever answered (the feeder's bootstrap-timeout criterion)
        self.protocol_errors = 0       # missing now / missing meta / lease_id collision
        self.expired_purged_anchors = 0
        self.batches_dealt = 0
        self._gauge_anchors = 0        # anchors in the pool (owner thread only)

    # -- HTTP (failures swallowed and counted, never raised to the owner) --

    def _post(self, path: str, payload: dict) -> Optional[dict]:
        req = urllib.request.Request(
            f"{self._url}{path}", json.dumps(payload).encode(),
            self._post_headers)
        try:
            with self._opener.open(req, timeout=self._http_timeout) as r:
                out = json.loads(r.read())
        except Exception as exc:
            self.http_errors += 1
            self._http_fail_streak += 1
            # rate limit (16 ranks x 15 min of enum = 230K lines of
            # "Connection refused"): log the first 5 consecutive failures,
            # then one per 200; one line on recovery
            n = self._http_fail_streak
            if n <= 5 or n % 200 == 0:
                logger.warning("%s failed (%d cum, streak %d): %r%s", path,
                               self.http_errors, n, exc,
                               "" if n <= 5 else " [further failures muted]")
            return None
        self.ever_connected = True
        if path == "/lease":
            # Bound the response locally, before caller-side processing.  It
            # is not sent to the scheduler or accepted from its JSON body.
            out["_received_mono"] = time.monotonic()
        if self._http_fail_streak:
            logger.warning("%s recovered after %d consecutive failures",
                           path, self._http_fail_streak)
            self._http_fail_streak = 0
        return out

    def health(self) -> Optional[dict]:
        """GET /health (direct, bypassing http_proxy — same as ``_post``).

        Monitoring only: returns None on failure, never raises, and does not
        count towards http_errors (that is the lease path's health and must
        not be polluted by monitoring polls).
        """
        req = urllib.request.Request(f"{self._url}/health")
        try:
            with self._opener.open(req, timeout=self._http_timeout) as r:
                return json.loads(r.read())
        except Exception:
            return None

    @property
    def target_ratios(self) -> list:
        """Current target ratios: the scheduler's, adopted from /lease."""
        return self._target.tolist()

    @property
    def task_names(self) -> list:
        return list(self._task_names)

    # -- batch-mode wants: normalized lag (WFQ) ----------------------------

    def _lag(self) -> np.ndarray:
        """Per task, anchors of global progress it is behind its target:
        (expected − delivered) / target, -inf for a zero target."""
        r = self._target
        d = (self._delivered if self._delivered is not None
             else np.zeros_like(r))
        exp = (self._target_cum if self._target_cum is not None
               else r * d.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r > 0, (exp - d) / r, -np.inf)

    def _wants(self, n_total: int) -> Dict[str, int]:
        """WFQ: n_total anchors, each to the task with the largest
        normalized lag among those with leasable stock
        (/lease piggybacks leasable_by_task; asking a task with no residents
        yields nothing).  A grant lowers that task's lag by 1/target, so a
        small task gets one and waits its turn, a big one may get several."""
        if n_total <= 0:
            return {}
        ok = self._target > 0
        if self._leasable is not None:
            ok &= self._leasable > 0
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            return {}
        lag = self._lag()[idx]
        step = 1.0 / self._target[idx]
        got = np.zeros(idx.size, dtype=np.int64)
        for _ in range(int(n_total)):
            j = int(np.argmax(lag))
            got[j] += 1
            lag[j] -= step[j]
        return {self._task_names[int(idx[j])]: int(got[j])
                for j in np.nonzero(got)[0]}

    # -- pool maintenance -------------------------------------------------

    def _distinct_ready(self) -> int:
        # empty queues are removed eagerly (try_deal/purge), so len == eps with anchors to deal
        return len(self._pool)

    def _pool_anchors(self) -> int:
        return self._gauge_anchors

    def _purge_expired(self, now_mono: float) -> None:
        """Self-expiry: anchors of an expired lease are never dealt (the 0.9xTTL is folded into expiry)."""
        dead_eps: List[int] = []
        for ep, q in self._pool.items():
            while q:
                book = self._books.get(q[0][0])
                if book is not None and now_mono < book.deal_until:
                    break                  # queue is in issue order; later entries expire later
                q.popleft()
                if book is not None:
                    book.purged += 1
                self._gauge_anchors -= 1
                self.expired_purged_anchors += 1
            if not q:
                dead_eps.append(ep)
        for ep in dead_eps:
            del self._pool[ep]
            self._ep_info.pop(ep, None)

    def refill(self, want_class: Optional[str] = None) -> int:
        """Ask for one round of work; returns the number of anchors added.
        Called by the owner when the pool runs low (non-blocking: if nothing
        comes, try next round — the client never waits synchronously).
        ``want_class``: the pack class the ranks agreed on for this step."""
        if self.scheduler_alloc:
            return self._refill_alloc(want_class)
        n = max(self.B, self._prefetch - self._pool_anchors())
        req = {"node_id": self.node_id, "wants": self._wants(n),
               "target_version": self._target_version}
        resp = self._post("/lease", req)
        if resp is None:
            return 0
        target = resp.get("target_by_task")
        if target is not None and len(target) != len(self._task_names):
            self.protocol_errors += 1
            logger.error("target_by_task has length %d but local task_names "
                         "has %d; ignoring", len(target), len(self._task_names))
            target = None
        if "delivered_anchors_by_task" in resp:
            delivered = resp["delivered_anchors_by_task"]
            if len(delivered) == len(self._task_names):
                self._delivered = np.asarray(delivered, dtype=np.float64)
                # advance the target integral: this increment counts at the
                # ratios in force while it happened (the old target), THEN
                # adopt the new one — the order must not be reversed
                d_total = float(self._delivered.sum())
                if self._target_cum is None:
                    if target is not None:  # the first baseline is the scheduler's
                        self._adopt_target(target, resp)
                    self._target_cum = self._target * d_total
                else:
                    self._target_cum = (self._target_cum + self._target
                                        * max(0.0, d_total
                                              - self._d_total_last))
                self._d_total_last = d_total
            else:
                # task table mismatch (version/config skew between the two
                # sides): adopting it makes _wants' numpy broadcast raise
                # ValueError, which the feeder swallows -> backoff every
                # round, permanent starvation.  Reject per the discipline.
                self.protocol_errors += 1
                logger.error("delivered_anchors_by_task has length %d but local "
                             "task_names has %d; ignoring (check the task config on both sides)",
                             len(delivered), len(self._task_names))
        leasable = resp.get("leasable_by_task")
        if leasable is not None and len(leasable) == len(self._task_names):
            self._leasable = np.asarray(leasable, dtype=np.int64)
        if target is not None:
            self._adopt_target(target, resp)
        return self._add_leases(resp)

    def _refill_alloc(self, want_class: Optional[str]) -> int:
        """Scheduler allocation: ask for the anchors that fill the pack of
        the pinned group; none pinned -> the scheduler picks the group and
        returns it.  Leftovers (a congruence trim) never pin a group: that
        would take the choice away from the scheduler for good (every pack
        leaves some); they join the next pack of their own group."""
        if want_class is None:
            return 0
        pooled = {group_key(k): eps for k, eps
                  in self._pooled_groups(want_class).items()}
        cost, cnt = self._pending(pooled.get(self._alloc_group, ()))
        per = cost / cnt if cnt else self._mean_event_cost
        n = max(1, min(self._max_segments - cnt,
                       math.ceil(max(0.0, self._pack_budget - cost)
                                 / max(per, 1.0))))
        resp = self._post("/lease", {"node_id": self.node_id,
                                     "class": want_class,
                                     "group": self._alloc_group, "n": n})
        if resp is None:
            return 0
        self._alloc_group = resp.get("group")
        self._alloc_dry = bool(resp.get("dry"))
        return self._add_leases(resp)

    def _add_leases(self, resp: dict) -> int:
        """Pool the leases of a /lease response; returns anchors added."""
        if "now" not in resp:
            # no clock anchor = incompatible protocol (an older scheduler).
            # Cannot accept: a default of 0 yields a ~56-year TTL, disabling
            # both self-expiry and pruning while the server re-leases on
            # expiry as usual — cross-node exclusivity silently broken
            self.protocol_errors += 1
            logger.error("/lease response lacks 'now' (scheduler too old?); rejecting "
                         "%d lease(s)", len(resp.get("leases", [])))
            return 0
        now_mono = time.monotonic()
        server_now = float(resp["now"])
        added = 0
        for l in resp.get("leases", []):
            ep = int(l["ep_idx"])
            anchors = l["anchors"]
            if not anchors:
                continue
            if l.get("meta") is None:
                # no meta, no materialisation (Episode.from_dict({}) blows
                # up): reject; the anchors are burnt server-side and the
                # lease releases by TTL — wasteful but safe
                self.protocol_errors += 1
                logger.warning("lease %s has no meta; rejected (probe not filling "
                               "meta?)", l.get("lease_id"))
                continue
            if (self.deal_mode == "pack"
                    and not l["meta"].get("event_costs")):
                # a frame-anchor lease in pack mode is poison: once pooled,
                # _deal_pack's cost sum raises and the entry never leaves the
                # queue, the feeder blows up at the same spot every round
                # until TTL, then the server re-leases it and spreads it.
                # Reject (typical trigger: a frame-anchor snapshot dir resumed
                # under a vga_packing config; the fingerprint gate is second)
                self.protocol_errors += 1
                logger.error("lease %s meta lacks event_costs (frame-anchor snapshot + "
                             "pack config?); rejected", l.get("lease_id"))
                continue
            if int(l["lease_id"]) in self._books:
                # a bare scheduler restart without snapshot resets lease_seq
                # and collides: accepting would overwrite the old book and
                # pour old credits into the new lease
                self.protocol_errors += 1
                logger.warning("lease_id %s collides (bare scheduler restart?); rejected",
                               l["lease_id"])
                continue
            # Map the server deadline to this monotonic clock without granting
            # a fresh TTL after a delayed HTTP response or caller-side stall.
            received = float(resp.get("_received_mono", now_mono))
            elapsed = max(0.0, now_mono - received)
            ttl_rel = max(0.0, float(l["deadline"]) - server_now - elapsed)
            self._books[int(l["lease_id"])] = _LeaseBook(
                size=len(anchors),
                deal_until=now_mono + self._ttl_margin * ttl_rel,
                hard_expiry=now_mono + ttl_rel)
            q = self._pool.setdefault(ep, deque())
            q.extend((int(l["lease_id"]), int(a)) for a in anchors)
            self._ep_info[ep] = (str(l["path"]), str(l["task"]),
                                 l.get("meta"))
            self._gauge_anchors += len(anchors)
            added += len(anchors)
            costs = l["meta"].get("event_costs")
            if costs:
                c = sum(int(costs[int(a)]) for a in anchors) / len(anchors)
                self._mean_event_cost += 0.05 * (c - self._mean_event_cost)
        return added

    def _adopt_target(self, target, resp: dict) -> None:
        t = np.asarray(target, dtype=np.float64)
        if t.sum() > 0:
            self._target = t / t.sum()
            self._target_version = int(resp.get("target_version", 0))

    # -- dealing ----------------------------------------------------------

    def try_deal(self, want_class: Optional[str] = None) -> Optional[BatchDescriptor]:
        """Form one batch (dispatched by deal_mode; the feeder is unaware).

        batch mode: B distinct episodes, the head anchor of each.  Returns
        None if B cannot be found (never a degraded batch); the owner decides
        the refill/wait cadence.  Episodes with the fewest remaining anchors
        go first so they exhaust and release their leases to global rotation
        quickly."""
        if self.deal_mode == "pack":
            return self._deal_pack(want_class)
        self._purge_expired(time.monotonic())
        ready = [ep for ep, q in self._pool.items() if q]
        if len(ready) < self.B:
            return None
        chosen = sorted(ready, key=lambda e: len(self._pool[e]))[: self.B]
        specs: List[SampleSpec] = []
        deal_until = float("inf")
        for ep in chosen:
            lease_id, anchor = self._pool[ep].popleft()
            self._gauge_anchors -= 1
            book = self._books.get(lease_id)
            if book is None:
                # book pruned but entry still here (should not happen —
                # purge runs before prune): drop the entry, give up this
                # round, retry next; never deal without a book
                logger.warning("stale pool entry for pruned lease %d",
                               lease_id)
                if not self._pool[ep]:
                    del self._pool[ep]
                    self._ep_info.pop(ep, None)
                return None
            path, task, meta = self._ep_info[ep]
            specs.append(SampleSpec(ep_idx=ep, path=path, task=task,
                                    anchor=anchor, lease_id=lease_id,
                                    meta=meta))
            book.dealt += 1
            deal_until = min(deal_until, book.deal_until)
            if not self._pool[ep]:
                del self._pool[ep]
                self._ep_info.pop(ep, None)
        self.batches_dealt += 1
        return BatchDescriptor(samples=tuple(specs), deal_until=deal_until)

    # -- event pack dealing (vga_packing semantics) -----------------

    def _layout_key(self, meta: dict) -> tuple:
        return layout_key(meta.get("cam_mapping"),
                          meta.get("processors_disabled") or (),
                          self._action_num_views)

    def _pooled_groups(self, want_class: Optional[str] = None
                       ) -> Dict[tuple, List[int]]:
        """Pooled episodes by their own layout (optionally one class)."""
        groups: Dict[tuple, List[int]] = {}
        for ep, q in self._pool.items():
            if q:
                key = self._layout_key(self._ep_info[ep][2] or {})
                if want_class is None or key[0] == want_class:
                    groups.setdefault(key, []).append(ep)
        return groups

    def _cost_of(self, ep: int, anchor: int) -> int:
        costs = (self._ep_info[ep][2] or {}).get("event_costs")
        if costs is None:
            raise RuntimeError(
                "pack mode requires event-anchor leases (meta.event_costs missing)"
                "— the config wired vga_packing onto a frame-anchor probe")
        return int(costs[anchor])

    def _pending(self, eps) -> Tuple[int, int]:
        """(event cost, event count) waiting in the pool for these episodes."""
        cost = n = 0
        for ep in eps:
            for _, a in self._pool[ep]:
                cost += self._cost_of(ep, a)
                n += 1
        return cost, n

    def _pack_ready(self, eps) -> bool:
        cost, n = self._pending(eps)
        return cost >= self._pack_budget or n >= self._max_segments

    def available_classes(self) -> set:
        """Pack classes this rank votes for in the cross-rank class sync:
        both -- the scheduler judges supply itself from every rank's
        ``pooled_by_class`` and its stock."""
        return {"action", "video"} if self.scheduler_alloc else set()

    def pooled_by_class(self) -> Dict[str, int]:
        """Events waiting in the pool per pack class."""
        out = {"action": 0, "video": 0}
        for key, eps in self._pooled_groups().items():
            out[key[0]] = out.get(key[0], 0) + sum(len(self._pool[e])
                                                   for e in eps)
        return out

    def sync_pack_class(self, *, can_action: bool, can_video: bool,
                        pooled: Optional[Dict[str, int]] = None
                        ) -> Optional[str]:
        payload = {
            "node_id": self.node_id,
            "can_action": bool(can_action),
            "can_video": bool(can_video),
        }
        if pooled is not None:
            payload["pooled"] = dict(pooled)
        if self._pack_ack_round is not None:
            payload["ack_round"] = int(self._pack_ack_round)
        resp = self._post("/pack_class", payload)
        if not resp or resp.get("wait") or not resp.get("class"):
            return None
        cls = str(resp["class"])
        if cls not in ("action", "video"):
            return None
        rnd = int(resp["round"])
        if rnd != self._last_sync_round or self._want_since is None:
            self._want_since = time.monotonic()
        self._last_sync_round = rnd
        return cls

    def mark_pack_class_used(self) -> None:
        if self._last_sync_round is not None:
            self._pack_ack_round = self._last_sync_round
        self._want_since = None

    def pack_class_overdue(self) -> bool:
        """The decided class has gone undealt for pack_fallback_s."""
        return bool(self._pack_fallback_s and self._want_since is not None
                    and time.monotonic() - self._want_since
                    >= self._pack_fallback_s)

    def fallback_class(self, wanted: str) -> Optional[str]:
        """What to refill once the decided class is overdue: the other
        class, named explicitly (a refill without a class asks for nothing)
        and with a pinned group of the wanted class dropped (a pinned group
        outranks the class)."""
        if self._alloc_group and self._alloc_group.split("|")[0] == wanted:
            self._alloc_group, self._alloc_dry = None, False
        return "video" if wanted == "action" else "action"

    def note_pack_fallback(self, wanted: str, batch: BatchDescriptor) -> None:
        """A pack of another class went out for the round (see feed_once)."""
        self.pack_fallbacks += 1
        meta = batch.samples[0].meta if batch.samples else None
        got = self._layout_key(meta or {})[0]
        logger.warning(
            "pack class round %s: no %s pack after %.0fs; dealt a %s pack "
            "instead so the round completes (this step skips the action "
            "head on every rank)", self._last_sync_round, wanted,
            time.monotonic() - (self._want_since or time.monotonic()), got)

    def _deal_pack(self, want_class: Optional[str] = None) -> Optional[BatchDescriptor]:
        """Greedily pack whole events within the frame budget (every core
        constraint of indexed _greedy_budget_pack kept): events are never
        split; the first event is always taken (one over budget = a
        single-event pack); the sum never exceeds segment_pack_budget_frames;
        at most max_segments events.  Intended difference: indexed advances
        a cursor along the shuffled flat order and stops at the first
        overflow; the client walks per-episode queues — stops at the first
        overflow within a queue but moves on to the next episode to top up
        with smaller events (best-effort fill, same constraints, slightly
        better fill rate).

        Composition: one layout group per pack (one pack must be layout-
        identical, the epilogue asserts it), the group the scheduler
        allocated (``_deal_pack_alloc``); within the group
        fewest-remaining-first (exhaust leases and return them to global
        rotation quickly).  Several events of one episode are legal (see
        BatchDescriptor).  want_class, when set, keeps only that
        action/video class."""
        self._purge_expired(time.monotonic())
        return self._deal_pack_alloc(self._pooled_groups(want_class))

    def _deal_pack_alloc(self, pooled: Dict[tuple, List[int]]
                         ) -> Optional[BatchDescriptor]:
        """Scheduler allocation: a full pack of the pinned group (or of any
        pooled group that fills one); a dry pinned group goes out with
        what it has; nothing pooled and dry -> unpin, the next refill lets
        the scheduler choose again."""
        by_key = {group_key(k): eps for k, eps in pooled.items()}
        pin = self._alloc_group
        ready = [k for k, eps in by_key.items() if self._pack_ready(eps)]
        if pin in ready:
            pick = pin
        elif ready:
            pick = ready[0]
        elif self._alloc_dry and pin in by_key:
            pick = pin
        else:
            if self._alloc_dry:
                self._alloc_group, self._alloc_dry = None, False
            return None
        if pick == pin:
            self._alloc_group, self._alloc_dry = None, False
        return self._assemble_pack(by_key[pick])

    def _assemble_pack(self, best_eps: List[int]) -> Optional[BatchDescriptor]:
        """Whole events of one group within the frame budget,
        fewest-remaining episodes first, trimmed to the count congruence."""
        specs: List[SampleSpec] = []
        deal_until = float("inf")
        total = 0
        for ep in sorted(best_eps, key=lambda e: len(self._pool[e])):
            q = self._pool[ep]
            while q and len(specs) < self._max_segments:
                lease_id, anchor = q[0]
                cost = self._cost_of(ep, anchor)
                if specs and total + cost > self._pack_budget:
                    break
                book = self._books.get(lease_id)
                if book is None:
                    logger.warning("stale pool entry for pruned lease %d",
                                   lease_id)
                    q.popleft()
                    self._gauge_anchors -= 1
                    continue
                q.popleft()
                self._gauge_anchors -= 1
                path, task, meta = self._ep_info[ep]
                specs.append(SampleSpec(ep_idx=ep, path=path, task=task,
                                        anchor=anchor, lease_id=lease_id,
                                        meta=meta))
                book.dealt += 1
                deal_until = min(deal_until, book.deal_until)
                total += cost
            if not q:
                del self._pool[ep]
                self._ep_info.pop(ep, None)
            if len(specs) >= self._max_segments or (
                    specs and total >= self._pack_budget):
                break
        if not specs:
            return None
        if self._pack_congruence:
            # trim to n ≡ r (mod m): returned events roll their bookkeeping
            # back fully (dealt decremented, entry back at the queue head in
            # issue order) and wait for the next pack — no anchor wasted
            m, r = self._pack_congruence
            while specs and len(specs) % m != r:
                sp = specs.pop()
                book = self._books.get(sp.lease_id)
                if book is not None:
                    book.dealt -= 1
                q = self._pool.setdefault(sp.ep_idx, deque())
                q.appendleft((sp.lease_id, sp.anchor))
                if sp.ep_idx not in self._ep_info:
                    self._ep_info[sp.ep_idx] = (sp.path, sp.task, sp.meta)
                self._gauge_anchors += 1
            if not specs:
                return None            # not even one spec fits the congruence: all rolled back
        self.batches_dealt += 1
        return BatchDescriptor(samples=tuple(specs), deal_until=deal_until,
                               is_pack=True)

    # -- consumption credit + reporting -----------------------------------

    @staticmethod
    def _scheduler_capture_leases(scheduler_checkpoint: dict, node_id: str) -> dict:
        return {
            str(int(item["lease_id"])): {
                "ep_idx": int(item["ep_idx"]),
                "anchors": [int(anchor) for anchor in item["anchors"]],
                "deadline_remaining_s": float(item["deadline_remaining_s"]),
            }
            for item in scheduler_checkpoint["state"]["leases"]
            if item["node_id"] == node_id
        }

    def training_checkpoint_state(self, scheduler_checkpoint: dict) -> dict:
        """Serialize state against one already-quiescent scheduler capture.

        Client and scheduler use different clocks.  Their lease expiries must
        therefore come from the same scheduler payload, not two independent
        capture timestamps.  Descriptors and decoded rows are separate.
        """
        if not isinstance(scheduler_checkpoint, dict) \
                or scheduler_checkpoint.get("format") \
                != "x2robot.scheduler.training_checkpoint" \
                or scheduler_checkpoint.get("version") != 1:
            raise ValueError("Client checkpoint requires an exact scheduler capture")
        if self._books and not self.ever_connected:
            raise RuntimeError("Cannot checkpoint unacknowledged scheduler leases")
        scheduler_leases = self._scheduler_capture_leases(
            scheduler_checkpoint, self.node_id)
        books = []
        for lid, book in self._books.items():
            if book.final_acked and book.acked == book.size \
                    and book.dealt + book.purged == book.size:
                # The scheduler releases this lease and its consumption entry
                # on the final report. It has no remaining resumable work.
                continue
            lease = scheduler_leases.get(str(lid))
            if lease is None:
                raise ValueError("Client book is absent from scheduler capture")
            deadline = float(lease["deadline_remaining_s"])
            books.append({
                "lease_id": int(lid), "size": book.size, "dealt": book.dealt,
                "done": book.done, "acked": book.acked, "purged": book.purged,
                "deal_remaining_s": self._ttl_margin * deadline,
                "hard_remaining_s": deadline,
                "final_acked": book.final_acked,
            })
        now = time.monotonic()
        return {
            "format": "x2robot.client.training_checkpoint",
            "version": 2,
            "scheduler_leases": scheduler_leases,

            "node_id": self.node_id,
            "task_names": list(self._task_names),
            "deal_mode": self.deal_mode,
            "alloc_group": self._alloc_group,
            "alloc_dry": self._alloc_dry,
            "pool": {str(ep): [[int(lid), int(anchor)] for lid, anchor in entries]
                     for ep, entries in self._pool.items()},
            "ep_info": {str(ep): copy.deepcopy(info)
                        for ep, info in self._ep_info.items()},
            "books": books,
            "delivered": (None if self._delivered is None
                          else self._delivered.tolist()),
            "leasable": (None if self._leasable is None
                         else self._leasable.tolist()),
            "target": self._target.tolist(),
            "target_cum": (None if self._target_cum is None
                           else self._target_cum.tolist()),
            "d_total_last": self._d_total_last,
            "target_version": self._target_version,
            "mean_event_cost": self._mean_event_cost,
            "pack_ack_round": self._pack_ack_round,
            "last_sync_round": self._last_sync_round,
            "want_age_s": (None if self._want_since is None
                           else max(0.0, now - self._want_since)),
            "pack_fallbacks": self.pack_fallbacks,
            "last_report_age_s": (None if not math.isfinite(self._last_report)
                                  else max(0.0, now - self._last_report)),
            "batches_dealt": self.batches_dealt,
            "expired_purged_anchors": self.expired_purged_anchors,
        }

    def validate_training_checkpoint(self, saved: dict,
                                     scheduler_checkpoint: dict) -> None:
        """Validate an unused client without consuming its restore eligibility."""
        self._validate_training_checkpoint(
            saved, scheduler_checkpoint, unused=True)

    def restore_training_checkpoint(self, saved: dict,
                                    scheduler_checkpoint: dict) -> None:
        """Commit only after every client and scheduler compatibility check."""
        restored = self._validate_training_checkpoint(
            saved, scheduler_checkpoint, unused=True)
        self.__dict__.update(restored)

    def _validate_training_checkpoint(self, saved: dict,
                                      scheduler_checkpoint: dict, *,
                                      unused: bool) -> dict:
        # Build every restored value locally. The caller decides whether to
        # commit; validation itself must leave client state untouched.
        if not isinstance(saved, dict) \
                or saved.get("format") != "x2robot.client.training_checkpoint" \
                or saved.get("version") != 2:
            raise ValueError("Unsupported client training checkpoint")
        if not isinstance(scheduler_checkpoint, dict) \
                or scheduler_checkpoint.get("format") \
                != "x2robot.scheduler.training_checkpoint" \
                or scheduler_checkpoint.get("version") != 1:
            raise ValueError("Client restore requires an exact scheduler checkpoint")
        if unused and (self.batches_dealt or self._pool or self._books
                       or self._pack_ack_round is not None
                       or self._last_sync_round is not None):
            raise RuntimeError("Client checkpoint restore requires an unused client")
        if saved["node_id"] != self.node_id \
                or list(saved["task_names"]) != self._task_names \
                or saved["deal_mode"] != self.deal_mode:
            raise ValueError("Client checkpoint identity does not match")
        state = scheduler_checkpoint["state"]
        capture = self._scheduler_capture_leases(
            scheduler_checkpoint, self.node_id)
        if saved.get("scheduler_leases") != capture:
            raise ValueError("Client and scheduler captures do not match")
        leases = {int(lid): item for lid, item in capture.items()}
        server_consumed = {int(lid): int(n) for lid, n
                           in state["lease_consumed"].items()}
        now = time.monotonic()
        books = {}
        for item in saved["books"]:
            lid = int(item["lease_id"])
            lease = leases.get(lid)
            if lease is None:
                raise ValueError("Client book is absent from the scheduler checkpoint")
            size = len(lease["anchors"])
            values = [_nonnegative_int(item[k], "Client lease counter")
                      for k in ("size", "dealt", "done", "acked", "purged")]
            if values[0] != size or values[1] + values[4] > size \
                    or values[2] != values[3] \
                    or values[2] != server_consumed.get(lid, 0):
                raise ValueError("Client lease counters are inconsistent")
            remaining = float(lease["deadline_remaining_s"])
            if not math.isfinite(remaining) or remaining < 0 \
                    or not math.isclose(float(item["hard_remaining_s"]),
                                        remaining) \
                    or not math.isclose(float(item["deal_remaining_s"]),
                                        self._ttl_margin * remaining):
                raise ValueError("Client lease expiry is inconsistent")
            book = _LeaseBook(
                size=size,
                deal_until=now + self._ttl_margin * remaining,
                hard_expiry=now + remaining)
            book.dealt, book.done, book.acked, book.purged = values[1:]
            book.final_acked = bool(item["final_acked"])
            books[lid] = book
        pool, ep_info = {}, {}
        pooled = {lid: 0 for lid in books}
        gauge = 0
        for ep_text, entries in saved["pool"].items():
            ep = int(ep_text)
            q = deque()
            for lid_text, anchor in entries:
                lid, anchor = int(lid_text), int(anchor)
                if lid not in books or ep != int(leases[lid]["ep_idx"]) \
                        or anchor not in leases[lid]["anchors"]:
                    raise ValueError("Client pool is not a scheduler-issued anchor")
                q.append((lid, anchor))
                pooled[lid] += 1
                gauge += 1
            if q:
                if str(ep) not in saved["ep_info"]:
                    raise ValueError("Client pool lacks episode metadata")
                pool[ep] = q
                ep_info[ep] = copy.deepcopy(saved["ep_info"][str(ep)])
        if set(ep_info) != set(pool):
            raise ValueError("Client episode metadata does not match its pool")
        for lid, book in books.items():
            if book.dealt + book.purged + pooled[lid] != book.size:
                raise ValueError("Client lease pool and dealt counters do not add up")
            # A rebased server lease gets a fresh local deadline.  Purged
            # anchors remain absent from the pool and are never resurrected.

        delivered = self._optional_float_array(saved["delivered"])
        leasable = self._optional_int_array(saved["leasable"])
        target = np.asarray(saved["target"], dtype=np.float64)
        target_cum = self._optional_float_array(saved["target_cum"])
        if target.shape != self._target.shape or np.any(target < 0) \
                or not np.all(np.isfinite(target)) or target.sum() <= 0 \
                or not math.isclose(float(target.sum()), 1.0) \
                or (target_cum is not None and target_cum.shape != target.shape) \
                or (delivered is not None and delivered.shape != target.shape) \
                or (leasable is not None and leasable.shape != target.shape):
            raise ValueError("Client checkpoint array shapes or targets are inconsistent")
        if delivered is not None and (
                np.any(delivered < 0) or not np.all(np.isfinite(delivered))):
            raise ValueError("Client delivered counters are inconsistent")
        if target_cum is not None and (
                np.any(target_cum < 0) or not np.all(np.isfinite(target_cum))):
            raise ValueError("Client target counters are inconsistent")
        if leasable is not None and np.any(leasable < 0):
            raise ValueError("Client leasable counters are inconsistent")
        d_total_last = float(saved["d_total_last"])
        target_version = int(saved["target_version"])
        mean_event_cost = float(saved["mean_event_cost"])
        pack_ack_round = saved["pack_ack_round"]
        last_sync_round = saved["last_sync_round"]
        want_since = (None if saved["want_age_s"] is None
                      else now - _nonnegative_age(saved["want_age_s"],
                                                  "Client want age is inconsistent"))
        pack_fallbacks = _nonnegative_int(
            saved["pack_fallbacks"], "Client pack fallback counter is inconsistent")
        last_report = (float("-inf") if saved["last_report_age_s"] is None
                       else now - _nonnegative_age(
                           saved["last_report_age_s"],
                           "Client report age is inconsistent"))
        batches_dealt = _nonnegative_int(
            saved["batches_dealt"], "Client dealt counter is inconsistent")
        expired_purged_anchors = _nonnegative_int(
            saved["expired_purged_anchors"], "Client purge counter is inconsistent")
        if not all(math.isfinite(value) for value in (
                d_total_last, mean_event_cost)) \
                or d_total_last < 0 or mean_event_cost <= 0 \
                or target_version < 0 or pack_fallbacks < 0 \
                or batches_dealt < 0 or expired_purged_anchors < 0:
            raise ValueError("Client checkpoint counters are inconsistent")

        return {
            "_alloc_group": saved["alloc_group"],
            "_alloc_dry": bool(saved["alloc_dry"]),
            "_pool": pool, "_ep_info": ep_info, "_books": books,
            "_gauge_anchors": gauge,
            "_delivered": delivered,
            "_leasable": leasable,
            "_target": target,
            "_target_cum": target_cum,
            "_d_total_last": d_total_last,
            "_target_version": target_version,
            "_mean_event_cost": mean_event_cost,
            "_pack_ack_round": pack_ack_round,
            "_last_sync_round": last_sync_round,
            "_want_since": want_since,
            "pack_fallbacks": pack_fallbacks,
            "_last_report": last_report,
            "batches_dealt": batches_dealt,
            "expired_purged_anchors": expired_purged_anchors,
            "ever_connected": True,
        }

    @staticmethod
    def _optional_float_array(value):
        return None if value is None else np.asarray(value, dtype=np.float64)

    @staticmethod
    def _optional_int_array(value):
        if value is None:
            return None
        return np.asarray([_nonnegative_int(item, "Client array counter is inconsistent",
                                            limit=np.iinfo(np.int64).max)
                           for item in value], dtype=np.int64)

    def credit(self, lease_id: int, n: int = 1) -> None:
        """A worker finished n samples (good or bad — see the module doc:
        consumed = this episode's data is no longer touched, the lease may
        move towards release)."""
        book = self._books.get(int(lease_id))
        if book is None:
            return                      # already pruned (late credit): harmless
        book.done = min(book.size, book.done + int(n))

    def report(self, *, force: bool = False) -> bool:
        """Async batched report of cumulative values; on 200 advance the ack
        watermark and prune books per the pruning rule.

        Only leases with ``done > acked`` are reported: unchanged values are
        not re-sent (meaningless under idempotent cumulative semantics, and
        body space); a lost 200 leaves the watermark alone and next round
        retries — loss recovery is unaffected.  Returns whether a request
        was sent."""
        now = time.monotonic()
        if not force and now - self._last_report < self._report_interval:
            return False
        payload = {str(lid): book.done
                   for lid, book in self._books.items()
                   if book.done > book.acked}
        self._last_report = now
        if not payload:
            self._prune(now)
            return False
        resp = self._post("/report", {"node_id": self.node_id,
                                      "consumed_cum": payload})
        if resp is not None:            # 200 = the server booked the idempotent cumulative values
            for lid_s, done in payload.items():
                book = self._books.get(int(lid_s))
                if book is None:
                    continue
                book.acked = max(book.acked, int(done))
                if book.acked >= book.size:
                    book.final_acked = True
        self._prune(now)
        return resp is not None

    def _prune(self, now_mono: float) -> None:
        """Pruning contract: final value acknowledged, or hard expiry + grace (the server would only ignore it)."""
        dead = [lid for lid, b in self._books.items()
                if b.final_acked
                or now_mono > b.hard_expiry + self._expired_grace]
        for lid in dead:
            del self._books[lid]

    # -- observability ----------------------------------------------------

    def stats(self) -> dict:
        return {
            "pool_anchors": self._pool_anchors(),
            "pool_distinct_eps": self._distinct_ready(),
            "open_leases": len(self._books),
            "batches_dealt": self.batches_dealt,
            "expired_purged_anchors": self.expired_purged_anchors,
            "http_errors": self.http_errors,
            "protocol_errors": self.protocol_errors,
        }
