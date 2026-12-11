#!/usr/bin/env python3
"""Streaming scheduler simulator: observe the full ingest / evict / lease / sampling mechanism.

Runs the REAL production stack — SchedulerState + IngestPipeline +
SchedulerService over real HTTP — against a synthetic world:

- ``SimBackend``: in-memory buffer whose ``ensure`` costs wall-clock time
  through a global FIFO token bucket (models the measured single-ceiling
  OSS ingest bandwidth, default-scaled so a minute of sim shows many
  turnover cycles).
- Synthetic manifest: N episodes over T tasks; sizes drawn lognormal with
  the MEASURED shape (median 42, mean 98.5 -> sigma=1.305); anchors
  proportional to size (44.3 KB/frame), so resident bytes ≈ anchor supply
  exactly as the design assumes.
- M simulated rank clients speaking the real /lease /report protocol:
  deficit-driven wants blended with a target-ratio floor (the I-term,
  living client-side for now — the floor
  prevents herd starvation on scarce small tasks), DDP-style barrier
  sync (all ranks draw each global step together; the slowest rank
  gates the world), batch dealing (B tuples from B DISTINCT episodes,
  distinct within a batch by construction; exclusive leases => distinct across ranks in a step too), lease TTL
  self-invalidation, cumulative reports.

Outputs per-second timelines + a final report: ingest/evict rates, measured k,
dwell time, buffer fill, per-window task balance vs target, and the two
structural invariants (global anchor uniqueness, batch episode
distinctness) checked over every sample consumed.

Usage:
    run_sim()                                          # 60s default run
    run_sim(duration_s=30, ranks=8, json_out="out.jsonl")
"""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


from x2robot_dataset_v2.streaming.backend import BufferBackend, OpResult
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig, IngestPipeline, ProbeResult)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState


# ----------------------------------------------------------------------
# Synthetic world
# ----------------------------------------------------------------------

MEASURED_SIGMA = 1.305       # lognormal shape of the episode-size distribution
BYTES_PER_ANCHOR = 0.0443    # MB/frame measured -> anchors ~ size/0.0443
# state and the simulated clients share one TTL.  Clients self-expire
# hoarded leases at 0.9x TTL: consumption reports for an expired lease are
# ignored by the scheduler, the anchors are not marked used and may be
# re-issued to another rank — without self-expiry that is real duplicate
# sampling (the production client has the same contract).
LEASE_TTL_S = 30.0


def synth_manifest(rng: np.random.Generator, n_eps: int, ratios: Sequence[float]
                   ) -> Tuple[Manifest, Dict[str, int], Dict[str, np.ndarray]]:
    """Returns (manifest, sizes_mb by path, anchor ranges by path)."""
    tasks, sizes, ranges = [], {}, {}
    per_task = np.maximum(1, (np.array(ratios) * n_eps).astype(int))
    for t, (r, n) in enumerate(zip(ratios, per_task)):
        paths = []
        for i in range(int(n)):
            p = f"/sim/task{t}/ep_{t}_{i}"
            mu = np.log(42.0)  # median 42 MB (measured)
            size = float(rng.lognormal(mu, MEASURED_SIGMA))
            size = min(size, 1362.0)                      # measured max
            sizes[p] = max(1, int(size))
            # anchors ∝ size (ratio kept) but scaled down ~20x so a 60s
            # simulation shows several turnover cycles (dwell 3.6h in
            # production, ~10s here)
            n_anchors = max(20, int(size))
            ranges[p] = np.array([[0, n_anchors]], dtype=np.int32)
            paths.append(p)
        tasks.append((f"task{t}", float(r), paths))
    return Manifest(tasks), sizes, ranges


class SimBackend(BufferBackend):
    """In-memory buffer; ensure() costs size/bandwidth wall-clock seconds
    through a global FIFO token bucket (single shared ingest ceiling)."""

    def __init__(self, sizes_mb: Dict[str, int], bandwidth_mb_s: float):
        self._sizes = sizes_mb
        self._bw = float(bandwidth_mb_s)
        self._resident: set = set()
        self._tb_lock = threading.Lock()
        self._next_free = 0.0

    CHUNK_MB = 16.0
    # chunked bucket = fair-share approximation.  Whole-episode FIFO lets a
    # p99 giant (1362MB ≈ 4.5s) monopolise the pipe, stalling the ingest
    # counter while everything else queues — unlike real concurrent warmup
    # with fair bandwidth sharing (the giant is only slow for itself).

    def _consume_bandwidth(self, mb: float) -> None:
        left = float(mb)
        while left > 0:
            chunk = min(left, self.CHUNK_MB)
            with self._tb_lock:
                start = max(time.monotonic(), self._next_free)
                self._next_free = start + chunk / self._bw
                wait_until = self._next_free
            while (d := wait_until - time.monotonic()) > 0:
                time.sleep(min(d, 0.05))
            left -= chunk

    def ensure(self, paths):
        out = {}
        for p in paths:
            if p not in self._sizes:
                out[p] = OpResult(False, "missing/empty (sim)")
                continue
            if p not in self._resident:
                self._consume_bandwidth(self._sizes[p])
                self._resident.add(p)
            out[p] = OpResult(True)
        return out

    def drop(self, paths):
        for p in paths:
            self._resident.discard(p)
        return {p: OpResult(True) for p in paths}

    def resident(self, paths):
        return {p: 1.0 if p in self._resident else 0.0 for p in paths}

    def stat_bytes(self, paths):
        return {p: self._sizes.get(p, 0) for p in paths}

    def open(self, path):
        return io.BytesIO(b"\0" * 16)


# ----------------------------------------------------------------------
# Simulated rank client (real HTTP protocol)
# ----------------------------------------------------------------------

def _http(port: int, path: str, payload=None):
    url = f"http://127.0.0.1:{port}{path}"
    if payload is None:
        return json.loads(urllib.request.urlopen(url, timeout=10).read())
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


@dataclass
class BatchRecord:
    ts: float
    rank: str
    tasks: List[str]
    eps: List[int]
    step: int = -1          # synchronised global step number (DDP lockstep)


class SimRankClient(threading.Thread):
    """Deficit-driven wants + batch dealing + cumulative reports."""

    def __init__(self, rank_id: str, port: int, task_names: List[str],
                 target: np.ndarray, batch_size: int, samples_per_s: float,
                 prefetch_s: float, stop: threading.Event,
                 sink: "Recorder", *, barrier: threading.Barrier,
                 step_ref: List[int], lease_ttl_s: float = LEASE_TTL_S):
        super().__init__(daemon=True, name=f"rank-{rank_id}")
        self.rank, self.port = rank_id, port
        self.task_names, self.target = task_names, target
        self.B, self.rate = batch_size, samples_per_s
        self.prefetch = prefetch_s
        self.ttl = lease_ttl_s
        self.barrier, self.step_ref = barrier, step_ref
        self.stop_ev, self.sink = stop, sink
        self.pool: Dict[int, deque] = {}   # ep -> deque[(lease_id, anchor)]
        self.ep_task: Dict[int, str] = {}
        self.consumed_cum: Dict[int, int] = defaultdict(int)
        self.lease_sizes: Dict[int, int] = {}
        self.lease_birth: Dict[str, float] = {}
        self._last_report = 0.0

    # -- I-term: wants proportional to global deficit ------------------
    def _wants(self, n_total: int, starving: bool) -> Dict[str, int]:
        h = _http(self.port, "/health")
        delivered = np.array(h["delivered_anchors_by_task"], dtype=float)
        future_total = delivered.sum() + n_total
        deficit = np.maximum(self.target * future_total - delivered, 0.0)
        ds = deficit / deficit.sum() if deficit.sum() > 0 else self.target
        # adaptive blend of deficit (I-term) and target-ratio floor.  Pure
        # deficit driving herds into starvation: a small task's leasable
        # supply is naturally scarce (5% quota ~5 episodes); once its deficit
        # leads, every rank sees the same deficit from the same /health and
        # bets only on the scarce task, leasing nothing from the plentiful
        # ones -> everybody waits for ingest, a long-tail step stall (29.5s
        # measured).  The floor weight adapts: 30% while the pool cannot form
        # B distinct eps (batch formation first), 5% otherwise (near-pure
        # I-term, tighter balance convergence).
        floor_w = 0.3 if starving else 0.05
        alloc = n_total * ((1.0 - floor_w) * ds + floor_w * self.target)
        return {self.task_names[i]: int(round(a))
                for i, a in enumerate(alloc) if int(round(a)) > 0}

    def _refill(self):
        want = int(self.rate * self.prefetch)
        starving = sum(1 for q in self.pool.values() if q) < self.B
        r = _http(self.port, "/lease",
                  {"node_id": self.rank, "wants": self._wants(want, starving)})
        for l in r["leases"]:
            ep = l["ep_idx"]
            q = self.pool.setdefault(ep, deque())
            q.extend((l["lease_id"], a) for a in l["anchors"])
            self.ep_task[ep] = l["task"]
            self.lease_sizes[l["lease_id"]] = len(l["anchors"])
            self.lease_birth[l["lease_id"]] = time.monotonic()

    def _purge_expired(self):
        """Lease self-expiry: anchors of an expired lease are never consumed (else duplicate sampling)."""
        now = time.monotonic()
        dead = [ ]
        for ep, q in self.pool.items():
            # the deque is in lease issue order; clearing from the head suffices
            while q and now - self.lease_birth.get(q[0][0], now) > 0.9 * self.ttl:
                q.popleft()
            if not q:
                dead.append(ep)
        for ep in dead:
            del self.pool[ep]

    def _pool_anchors(self) -> int:
        return sum(len(q) for q in self.pool.values())

    def _deal_batch(self) -> Optional[BatchRecord]:
        """B tuples from B DISTINCT episodes — distinct within a batch by construction."""
        self._purge_expired()
        eps = [e for e, q in self.pool.items() if q]
        if len(eps) < self.B:
            return None
        # fewest remaining first: exhaust and release the lease quickly (the
        # episode returns to the leasable pool), otherwise 1-2 anchor tails
        # never get a turn and LEASED slowly drains the whole buffer
        chosen = sorted(eps, key=lambda e: len(self.pool[e]))[: self.B]
        rec = BatchRecord(time.monotonic(), self.rank, [], [])
        for ep in chosen:
            lease_id, a = self.pool[ep].popleft()
            self.sink.consume(ep, a)                     # global uniqueness ledger
            self.consumed_cum[lease_id] += 1
            rec.tasks.append(self.ep_task[ep])
            rec.eps.append(ep)
            if not self.pool[ep]:
                del self.pool[ep]
        return rec

    def _report(self, force=False):
        now = time.monotonic()
        if not force and now - self._last_report < 2.0:
            return
        self._last_report = now
        if self.consumed_cum:
            _http(self.port, "/report",
                  {"node_id": self.rank,
                   "consumed_cum": {str(k): v
                                    for k, v in self.consumed_cum.items()}})

    def run(self):
        while not self.stop_ev.is_set():
            try:
                rec = None
                while rec is None and not self.stop_ev.is_set():
                    distinct = sum(1 for q in self.pool.values() if q)
                    # hoard target 1.5B: total demand ranks*1.5B must be <<
                    # steady-state residents, otherwise exclusive leases fight
                    # and everyone enters the "count starvation zone" (see the
                    # --buffer-mb comment)
                    if (self._pool_anchors() < self.rate * self.prefetch * 0.5
                            or distinct < int(1.5 * self.B)):
                        self._refill()
                    rec = self._deal_batch()
                    if rec is None:                      # B distinct eps not available: wait
                        time.sleep(0.05)
                if rec is None:
                    break
                # DDP semantics: all ranks enter this step through a barrier; the slowest rank gates the world
                try:
                    self.barrier.wait(timeout=30.0)
                except threading.BrokenBarrierError:
                    # normal on the shutdown path; if it happens mid-run
                    # (e.g. a rank stalled >30s and timed out) the barrier is
                    # broken for good and every rank exits — the reader must
                    # see it, or the zero consumption of the remaining time
                    # dilutes every rate
                    if not self.stop_ev.is_set():
                        self.sink.barrier_broken += 1
                    break
                rec.step = self.step_ref[0]
                self.sink.batch(rec)
                self._report()
                time.sleep(self.B / self.rate)           # this step's compute time
            except Exception:                            # network jitter etc.: back off and retry
                self.sink.client_errors += 1
                time.sleep(0.2)
        self.barrier.abort()                             # release peers still waiting at the barrier
        self._report(force=True)


# ----------------------------------------------------------------------
# Recording + report
# ----------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.batches: List[BatchRecord] = []
        self.seen: set = set()
        self.anchor_dups = 0
        self.batch_dup_eps = 0
        self.globalbatch_dup_eps = 0
        self.client_errors = 0
        self.barrier_broken = 0
        self.health: List[dict] = []
        self._step_eps: Dict[int, set] = {}

    def consume(self, ep: int, anchor: int):
        with self.lock:
            key = (ep, anchor)
            if key in self.seen:
                self.anchor_dups += 1
            self.seen.add(key)

    def batch(self, rec: BatchRecord):
        with self.lock:
            if len(set(rec.eps)) != len(rec.eps):
                self.batch_dup_eps += 1
            if rec.step >= 0:
                # third invariant: exclusive leases => the ranks*B samples of
                # one global step come from distinct episodes across ranks
                # too (structural guarantee, checked every step)
                s = self._step_eps.setdefault(rec.step, set())
                if s & set(rec.eps):
                    self.globalbatch_dup_eps += 1
                s.update(rec.eps)
            self.batches.append(rec)


def run_sim(*, n_eps=2000, ratios=(0.5, 0.3, 0.15, 0.05), buffer_mb=12000,
            bandwidth_mb_s=300.0, ranks=4, samples_per_s=12.0, batch=8,
            duration_s=60.0, seed=0, json_out: Optional[str] = None,
            trace_out: Optional[str] = None, quiet=False) -> dict:
    rng = np.random.default_rng(seed)
    manifest, sizes, ranges = synth_manifest(rng, n_eps, ratios)
    state = SchedulerState(manifest.task_of, manifest.ratios,
                           buffer_mb, rng_seed=seed,
                           est_ep_bytes=100, lease_ttl_s=LEASE_TTL_S)
    backend = SimBackend(sizes, bandwidth_mb_s)
    probe = lambda ep, p: ProbeResult(anchor_ranges=ranges[p])
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0, max_inflight=8))
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.1)
    svc.start()

    rec = Recorder()
    stop = threading.Event()
    names = [manifest.task_name(t) for t in range(manifest.n_tasks)]
    step_ref = [0]
    barrier = threading.Barrier(
        ranks, action=lambda: step_ref.__setitem__(0, step_ref[0] + 1))
    clients = [SimRankClient(f"rank{i}", svc.port, names, manifest.ratios,
                             batch, samples_per_s, 5.0, stop, rec,
                             barrier=barrier, step_ref=step_ref)
               for i in range(ranks)]
    for c in clients:
        c.start()

    from x2robot_dataset_v2.streaming.scheduler.state import EpStatus
    ticks: List[dict] = []
    t0 = time.monotonic()
    try:
        while (el := time.monotonic() - t0) < duration_s:
            h = _http(svc.port, "/health")
            h["t"] = round(el, 1)
            rec.health.append(h)
            if trace_out:
                # per-episode buffer snapshot (same process: read under lock)
                with svc._lock:
                    occ = np.nonzero((state.status == EpStatus.RESIDENT)
                                     | (state.status == EpStatus.LEASED))[0]
                    eps = [[int(e), int(state.task_of[e]),
                            int(state.size_bytes[e]),
                            int(state.used_count[e]),
                            int(state.total_anchors[e]),
                            int(state.status[e])] for e in occ]
                    # the two ends outside the buffer: downloads in flight + remaining candidates per task
                    ing_idx = np.nonzero(state.status == EpStatus.INGESTING)[0]
                    inflight = [[int(e), int(state.task_of[e]),
                                 int(state.size_bytes[e])] for e in ing_idx]
                    uns = np.bincount(
                        state.task_of[state.status == EpStatus.UNSEEN]
                        .astype(np.int64), minlength=len(manifest.ratios))
                ticks.append({"kind": "tick", "t": round(el, 2), "eps": eps,
                              "inf": inflight,
                              "uns": [int(x) for x in uns],
                              "ing": h["ingest"]["ingested"],
                              "ev": h["ingest"]["evicted"],
                              "del": h["delivered_anchors_by_task"],
                              "fill": h["buffer_fill"]})
            time.sleep(0.5 if trace_out else 1.0)
    finally:
        stop.set()
        for c in clients:
            c.join(timeout=5)
        svc.stop()

    out = _report(rec, manifest, duration_s, json_out, quiet)
    if trace_out:
        names = [manifest.task_name(t) for t in range(manifest.n_tasks)]
        with open(trace_out, "w") as f:
            f.write(json.dumps({
                "kind": "meta", "tasks": names,
                "ratios": [float(r) for r in manifest.ratios],
                "buffer_mb": buffer_mb, "duration": duration_s,
                "ranks": ranks, "batch": batch,
                "samples_per_s": samples_per_s,
                "bandwidth_mb_s": bandwidth_mb_s}) + "\n")
            for tk in ticks:
                f.write(json.dumps(tk) + "\n")
            for b in rec.batches:
                f.write(json.dumps({
                    "kind": "batch", "t": round(b.ts - t0, 2),
                    "rank": b.rank, "step": b.step,
                    "tasks": [names.index(x) for x in b.tasks]}) + "\n")
            f.write(json.dumps({"kind": "report", **out}) + "\n")
    return out


def _report(rec: Recorder, manifest: Manifest, duration: float,
            json_out: Optional[str], quiet: bool) -> dict:
    hs = rec.health
    names = [manifest.task_name(t) for t in range(manifest.n_tasks)]
    target = manifest.ratios

    def series(f):
        return [f(h) for h in hs]

    ing = series(lambda h: h["ingest"]["ingested"])
    ev = series(lambda h: h["ingest"]["evicted"])
    # steady state = last 2/3 of the run
    cut = len(hs) // 3
    span = max(1e-9, hs[-1]["t"] - hs[cut]["t"])
    ingest_rate = (ing[-1] - ing[cut]) / span
    evict_rate = (ev[-1] - ev[cut]) / span
    resident = series(lambda h: h["eps_by_status"]["RESIDENT"]
                      + h["eps_by_status"]["LEASED"])   # episodes occupying the buffer
    fill = series(lambda h: h["buffer_fill"])
    delivered = np.array(hs[-1]["delivered_anchors_by_task"], dtype=float)
    k_measured = delivered.sum() / max(1, ev[-1])   # anchors per episode per residency
    dwell = (np.mean(resident[cut:]) / evict_rate) if evict_rate > 0 else None

    # balance: cumulative + per-GLOBAL-batch (a synchronised step = ranks*B samples)
    cum_share = delivered / max(1, delivered.sum())
    by_step: Dict[int, np.ndarray] = defaultdict(lambda: np.zeros(len(names)))
    for b in rec.batches:
        if b.step >= 0:
            for t in b.tasks:
                by_step[b.step][names.index(t)] += 1
    gb_dev = [float(np.abs(c / c.sum() - target).max())
              for c in by_step.values() if c.sum() > 0]
    out = {
        "duration_s": duration,
        "samples": len(rec.seen),
        "batches": len(rec.batches),
        "ingest_rate_eps_s": round(ingest_rate, 2),
        "evict_rate_eps_s": round(evict_rate, 2),
        "k_measured": round(float(k_measured), 1),
        "dwell_s": round(float(dwell), 1) if dwell is not None else None,
        "buffer_fill_steady": round(float(np.mean(fill[cut:])), 3),
        "resident_steady": round(float(np.mean(resident[cut:])), 1),
        "balance_target": [round(float(x), 3) for x in target],
        "balance_cumulative": [round(float(x), 3) for x in cum_share],
        "balance_cum_max_dev": round(float(np.abs(cum_share - target).max()), 4),
        "global_steps": len(by_step),
        "balance_globalbatch_median_dev": (round(float(np.median(gb_dev)), 4)
                                           if gb_dev else None),
        "balance_globalbatch_p95_dev": (round(float(np.percentile(gb_dev, 95)), 4)
                                        if gb_dev else None),
        "balance_globalbatch_worst_dev": (round(float(np.max(gb_dev)), 4)
                                          if gb_dev else None),
        "INVARIANT_anchor_dups": rec.anchor_dups,
        "INVARIANT_batch_dup_eps": rec.batch_dup_eps,
        "INVARIANT_globalbatch_dup_eps": rec.globalbatch_dup_eps,
        "client_errors": rec.client_errors,
        "barrier_broken": rec.barrier_broken,
        "ingest_metrics": hs[-1]["ingest"] if hs else {},
    }
    if json_out:
        with open(json_out, "w") as f:
            for h in hs:
                f.write(json.dumps({"kind": "health", **h}) + "\n")
            f.write(json.dumps({"kind": "report", **out}) + "\n")
    if not quiet:
        print("=" * 64)
        print("streaming scheduler simulation report")
        print("=" * 64)
        for k, v in out.items():
            if k != "ingest_metrics":
                print(f"  {k:32s} {v}")
        print(f"  {'ingest_metrics':32s} {out['ingest_metrics']}")
        ok = (out["INVARIANT_anchor_dups"] == 0
              and out["INVARIANT_batch_dup_eps"] == 0
              and out["INVARIANT_globalbatch_dup_eps"] == 0)
        print(f"\n  invariants (anchors globally unique / distinct within a rank batch / "
              f"distinct across ranks in a global batch): {'PASS' if ok else 'FAIL'}")
    return out
