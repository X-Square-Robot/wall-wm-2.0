"""Scheduler HTTP service: /lease, /report, /health.

Deliberately boring:

- stdlib ``ThreadingHTTPServer`` + JSON — zero new dependencies.  The load
  is ~2-3 req/s globally; msgpack/FastAPI would buy nothing.
- One ``threading.Lock`` serialises every touch of SchedulerState /
  IngestPipeline (the state is deliberately not thread-safe).  The ingest
  control loop runs in a background thread under the same lock.
- Protocol rules live on the CLIENT: never wait synchronously,
  report cumulative values, batch.  This side only has to be idempotent —
  which SchedulerState.on_report already is.

Wire format (JSON):

    POST /lease   {"node_id": str, "wants": {task_name: n_anchors}}
      -> {"now", "delivered_anchors_by_task", "leasable_by_task",
          "epoch_float",
          "leases": [{"lease_id", "ep_idx", "path", "task", "anchors",
                      "deadline", "meta"}]}
         (see _lease for what the piggybacked fields are for)
    POST /lease   {"node_id": str, "class": c, "group": g | null, "n": k}
      -> {"now", "group", "dry", "epoch_float", "leases": [...]}
         (pack mode, scheduler allocation: see _lease_alloc)
    POST /report  {"node_id": str, "consumed_cum": {lease_id(str): int}}
      -> {"ok": true}
    GET  /health  -> state.stats() + ingest metrics + progress/balance/snapshot

The service owns the target share every consumer chases (``_refresh_target``):
ratio mode, events inventory, or cosine_warmup τ(t) over it, each corrected
by the observed survival of phase-A events.  Admission orders by it, and
/lease carries it (``target_by_task``) whenever the request's
``target_version`` is stale, so every rank's wants chase the same target.

Auth: with ``auth_token`` set, POST requires header ``X-Stream-Token``
(403 otherwise); /health is read-only and stays open.  Without a token the
service trusts every caller on the job network — an explicit design
decision, not an oversight.
"""
from __future__ import annotations

import heapq
import hmac
import json
import logging
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional, Sequence

import numpy as np

from x2robot_dataset_v2.streaming.client import group_key
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import IngestPipeline
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

logger = logging.getLogger(__name__)

__all__ = ["SchedulerService"]


class SchedulerService:
    """Owns state + ingest pipeline; serves the three endpoints.

    ``now_fn`` is injectable for tests (state itself never reads the clock).
    """

    def __init__(
        self,
        state: SchedulerState,
        manifest: Manifest,
        ingest: Optional[IngestPipeline] = None,
        *,
        host: str = "0.0.0.0",
        port: int = 0,                 # 0 = ephemeral, read .port after start
        ingest_interval_s: float = 1.0,
        lease_max_anchors: int = 16,   # small leases: an episode's k draws
                                       # spread over leases / moments
        snapshot=None,                 # Optional[SnapshotManager]
        frames_budget_total: Optional[int] = None,  # ΣF: epoch-axis denominator
        events_by_task: Optional[Sequence[float]] = None,  # phase-A events budget, manifest order
        task_types: Optional[Sequence[str]] = None,  # survival pooling groups, manifest order
        balance: Optional[dict] = None,  # cosine_warmup: tau_start/tau_end/warmup_epochs/inventory
        task_classes: Optional[Sequence[str]] = None,  # action / video per task (pack mode)
        task_layouts: Optional[Sequence[Sequence[str]]] = None,  # pack layout group per task
        # events in one pack (the due unit of groups and classes); None =
        # pack_budget_frames over the measured mean event cost, capped by
        # max_segments
        pack_events: Optional[float] = None,
        pack_budget_frames: int = 0,
        max_segments: int = 0,
        queue_depth: int = 8,          # packs each rank deals ahead
        # start gate: no pack class is decided until this many episodes are
        # resident, the buffer is 95% full, or warmup_max_s passed.  0 = off,
        # None = ranks x queue_depth x events per pack (measured)
        warmup_resident_eps: Optional[int] = 0,
        warmup_max_s: float = 3600.0,
        shared_leases: bool = False,   # several nodes may lease one episode
        # pack class sync: a round still short of votes after this long is
        # decided with the votes present; acks missing after this long are
        # reported (never skipped: a skipped rank would deal one pack fewer
        # and pair every later step with the wrong round).  0 = off
        pack_sync_timeout_s: float = 600.0,
        auth_token: str = "",          # shared token for POSTs; "" = trust the network
        world_size: int = 1,
        now_fn=time.time,
    ) -> None:
        self._state = state
        self._manifest = manifest
        self._ingest = ingest
        self._lock = threading.Lock()
        self._now = now_fn
        self._ingest_interval = float(ingest_interval_s)
        if int(lease_max_anchors) < 1:
            # 0 / negative does not fail downstream: create_leases draws 0
            # anchors from every polled episode, treats it as exhausted and
            # drops it from rotation without requeue — one /lease silently
            # empties the whole rotation.  A config error must blow up here.
            raise ValueError(
                f"lease_max_anchors must be >= 1, got {lease_max_anchors}")
        self._lease_max_anchors = int(lease_max_anchors)
        self._snapshot = snapshot
        # Epoch axis: epoch := delivered_total / ΣF, the one global progress
        # measure — time-varying ratios such as cosine_warmup τ(t) take t
        # from it; no per-task alignment (F_i is a soft budget, over- and
        # under-sampling are both legal)
        self._budget_total = (int(frames_budget_total)
                              if frames_budget_total else None)
        # The inventory pass counts phase A only; the full chain after ingest
        # drops a task-dependent share of those events.  Each task's observed
        # survival rescales the events budget (ΣF) and the target weights
        # (_refresh_target).
        def _per_task(x, what):
            if x is None:
                return None
            a = np.asarray(x, dtype=np.float64)
            if a.size != manifest.n_tasks:
                raise ValueError(f"{what} has {a.size} entries, "
                                 f"manifest has {manifest.n_tasks} tasks")
            return a
        self._events = _per_task(events_by_task, "events_by_task")
        self._balance = dict(balance) if balance else None
        self._balance_inv = (_per_task(self._balance["inventory"],
                                       "balance.inventory")
                             if self._balance else None)
        self._ratios = np.asarray(manifest.ratios, dtype=np.float64)
        self._type_names, self._type_idx = np.unique(
            list(task_types) if task_types is not None
            else [""] * manifest.n_tasks, return_inverse=True)
        if task_classes is None and task_layouts is not None:
            task_classes = [str(k[0]) for k in task_layouts]
        self._task_class = (np.asarray(list(task_classes))
                            if task_classes is not None else None)
        # pack layout groups (scheduler allocation): wire key -> tasks
        self._group_tasks: Dict[str, np.ndarray] = {}
        self._group_class: Dict[str, str] = {}
        if task_layouts is not None:
            if len(task_layouts) != manifest.n_tasks:
                raise ValueError(f"task_layouts has {len(task_layouts)} "
                                 f"entries, manifest has {manifest.n_tasks}")
            by: Dict[str, list] = {}
            for t, k in enumerate(task_layouts):
                key = group_key(k)
                by.setdefault(key, []).append(t)
                self._group_class[key] = str(k[0])
            self._group_tasks = {k: np.asarray(v, dtype=np.int64)
                                 for k, v in by.items()}
        # lanes = pack group x episode type: due points aggregate over a
        # lane before its tasks (SchedulerState.set_lanes)
        types = self._type_names[self._type_idx]
        lane_keys = [(group_key(task_layouts[t]) if task_layouts is not None
                      else "", str(types[t])) for t in range(manifest.n_tasks)]
        lane_id = {k: i for i, k in enumerate(sorted(set(lane_keys)))}
        lane_of = np.asarray([lane_id[k] for k in lane_keys], dtype=np.int64)
        state.set_lanes(lane_of)
        self._group_lanes = {g: np.unique(lane_of[tasks])
                             for g, tasks in self._group_tasks.items()}
        self._pack_events = (float(pack_events) if pack_events is not None
                             else None)
        self._pack_budget = int(pack_budget_frames)
        self._max_segments = int(max_segments)
        self._queue_depth = int(queue_depth)
        if shared_leases:
            state.set_shared_leases(True)
        self._n_eps = np.bincount(np.asarray(manifest.task_of, dtype=np.int64),
                                  minlength=manifest.n_tasks)
        # Survival evidence needs the probe's phase-A event count; a probe
        # without phase_a (CatalogEventProbe) books none, so the inventory
        # stays uncorrected — say so instead of reporting survival 1.0
        probe = getattr(ingest, "_probe", None) if ingest is not None else None
        self._survival_available = (probe is None
                                    or hasattr(probe, "phase_a"))
        if not self._survival_available and (
                events_by_task is not None or balance):
            logger.warning(
                "%s has no phase_a: no survival evidence is booked, the "
                "events budget and cosine_warmup weights use the phase-A "
                "inventory uncorrected", type(probe).__name__)
        self._last_delivery = float(now_fn())
        self.dry_count = 0             # allocation found the chosen group empty
        self._budget_eff: Optional[float] = None
        self._tau: Optional[float] = None
        self._target_list: Optional[list] = None
        self._target_version = 0
        self._target_checked_at = float("-inf")
        self._refresh_target(float(now_fn()), force=True)
        self._started_at = float(now_fn())
        # Start gate.  Every event in flight pins its whole episode (an
        # exclusive lease) until consumed, and the ranks keep ~W x queue
        # depth x P events in flight; with fewer resident episodes than
        # that, most of the buffer is leased at any moment, lanes look dry
        # and whatever has free stock is dealt instead (16 ranks: the first
        # ~30 min off balance).  So nothing is dealt until the buffer holds
        # that many episodes; the buffer filling up or warmup_max_s opens
        # it too, so a buffer too small for the threshold cannot stall.
        self._warmup_eps = (None if warmup_resident_eps is None
                            else int(warmup_resident_eps))
        self._warmup_max_s = float(warmup_max_s)
        self._warm_at: Optional[float] = (
            self._started_at if self._warmup_eps == 0 else None)
        # Numerator baseline for k_measured: delivered is a persisted
        # cumulative (keeps growing across restores), evicted is in-process
        # (zeroed on restart) — without the baseline k reads high for hours
        # after a restore, hiding exactly the k collapse one should watch
        self._delivered0 = int(state.delivered_anchors.sum())
        # for dwell/k: the control loop samples (t, evicted) into a ring (~10 min window)
        self._evict_ring: list = []
        self._stop = threading.Event()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._threads: list = []
        self._stopped = False          # stop() idempotence gate (atexit + explicit call)
        self._checkpoint_quiesce = None  # training checkpoint only; not crash recovery
        self._host, self._port = host, int(port)
        self._auth_token = str(auth_token or "")
        self._world_size = max(1, int(world_size))
        self._pack_round = 0
        self._pack_votes: Dict[str, dict] = {}
        self._pack_acks: set = set()
        self._pack_decided: Optional[str] = None
        self._pack_sync_timeout = max(0.0, float(pack_sync_timeout_s))
        self._pack_first_vote_at: Optional[float] = None
        self._pack_decided_at: Optional[float] = None
        self._pack_stall_reported = False
        self.pack_partial_decisions = 0   # rounds decided without every vote
        self.pack_ack_stalls = 0          # rounds whose acks overran the timeout
        if not self._auth_token.isascii():
            raise ValueError("auth_token must be ASCII (it travels in a header)")
        self._task_id_by_name = {
            manifest.task_name(t): t for t in range(manifest.n_tasks)
        }

    # -- lifecycle -----------------------------------------------------

    @property
    def port(self) -> int:
        assert self._httpd is not None, "service not started"
        return self._httpd.server_address[1]

    def start(self) -> None:
        svc = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # quiet; we have logger
                logger.debug("http: " + fmt, *args)

            def _json(self, code: int, obj) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    self._json(200, svc._health())
                else:
                    self._json(404, {"error": "unknown path"})

            MAX_BODY = 1 << 20   # 1 MB, far above any real /lease or /report body

            def do_POST(self):
                # compare as bytes: headers arrive latin-1 decoded and
                # compare_digest rejects non-ASCII str with TypeError
                if svc._auth_token and not hmac.compare_digest(
                        self.headers.get("X-Stream-Token", "").encode(
                            "latin-1", "ignore"),
                        svc._auth_token.encode()):
                    self._json(403, {"error": "bad or missing X-Stream-Token"})
                    return
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    if not 0 <= n <= self.MAX_BODY:
                        # negative would read-to-EOF and pin a thread; huge
                        # would allocate unbounded.  Replying without draining
                        # the body is safe ONLY on HTTP/1.0 (one request per
                        # connection); if protocol_version is ever bumped to
                        # 1.1 for keep-alive, drain or close explicitly
                        self._json(400, {"error": f"bad content-length {n}"})
                        return
                    req = json.loads(self.rfile.read(n) or b"{}")
                except Exception as exc:
                    self._json(400, {"error": f"bad json: {exc!r}"})
                    return
                try:
                    if self.path == "/lease":
                        self._json(200, svc._lease(req))
                    elif self.path == "/report":
                        self._json(200, svc._report(req))
                    elif self.path == "/pack_class":
                        self._json(200, svc._pack_class(req))
                    else:
                        self._json(404, {"error": "unknown path"})
                except (KeyError, ValueError, TypeError) as exc:
                    self._json(400, {"error": repr(exc)})
                except Exception as exc:  # never kill the serving thread
                    logger.exception("internal error on %s", self.path)
                    self._json(500, {"error": repr(exc)})

        class Server(ThreadingHTTPServer):
            # every rank polls /pack_class while it waits for a step: with
            # 16 ranks socketserver's default listen backlog of 5
            # overflows, and each dropped SYN costs the client a 1 s
            # retransmit (short run: /lease p99 1.07 s at 5 ms of work)
            request_queue_size = 256

        self._httpd = Server((self._host, self._port), Handler)
        self._port = self._httpd.server_address[1]
        self._state.training_checkpoint_pending = False
        t = threading.Thread(target=self._httpd.serve_forever, daemon=True,
                             name="scheduler-http")
        t.start()
        self._threads.append(t)
        # lease expiry must run in EVERY configuration: with ingest=None a
        # dead node's leases would otherwise never release and drain the
        # leasable pool silently
        t2 = threading.Thread(target=self._control_loop, daemon=True,
                              name="scheduler-control")
        t2.start()
        self._threads.append(t2)
        logger.info("scheduler service on %s:%d", self._host, self.port)
        if not self._auth_token:
            logger.warning("scheduler HTTP without auth token: /lease and "
                           "/report trust every caller on the network")

    def _pack_class(self, req: Dict) -> Dict:
        """Pick this round's pack class (action or video) once every rank
        has voted; the round advances once every rank acked a pack of it.

        The earliest-due class whose supply (free stock + every rank's
        pooled events) covers a step, else the class with the most supply
        (``_decide_class_due``); no supply at all -> wait.

        Liveness: a round short of votes for ``pack_sync_timeout_s`` is
        decided with the votes present (WARNING) — a rank that never votes
        (it crashed, or fewer ranks build the dataset than world_size says)
        must not freeze the others.  Missing acks are only reported: each
        rank deals exactly one pack per round, and advancing past a rank
        that has not dealt would leave it one pack behind for the rest of
        the run.  A rank that cannot deal the decided class deals another
        one instead (client side, ``pack_fallback_s``), so the round still
        completes.
        """
        nid = str(req["node_id"])
        ws = self._world_size
        with self._lock:
            if self._checkpoint_quiesce is not None:
                raise RuntimeError("Scheduler is quiescent for a training checkpoint")
            if self._warm_at is None:          # start gate (see __init__)
                return {"round": self._pack_round, "class": None,
                        "wait": True}
            now = self._now()
            ack = req.get("ack_round")
            if (self._pack_decided is not None
                    and ack is not None
                    and int(ack) == int(self._pack_round)):
                self._pack_acks.add(nid)
                if len(self._pack_acks) >= ws:
                    self._next_pack_round()
                else:
                    self._report_ack_stall(now)
                    return {"round": self._pack_round,
                            "class": None, "wait": True}
            if self._pack_decided is not None:
                self._report_ack_stall(now)
                return {"round": self._pack_round,
                        "class": self._pack_decided, "wait": False}
            if self._pack_first_vote_at is None:
                self._pack_first_vote_at = now
            self._pack_votes[nid] = {
                "can_action": bool(req.get("can_action")),
                "can_video": bool(req.get("can_video")),
                "pooled": req.get("pooled"),
            }
            waited = now - self._pack_first_vote_at
            partial = len(self._pack_votes) < ws
            if partial and not (self._pack_sync_timeout
                                and waited >= self._pack_sync_timeout):
                return {"round": self._pack_round, "class": None,
                        "wait": True}
            # no task layouts = nothing to choose between (pack mode always
            # declares them)
            decided = (self._decide_class_due()
                       if self._task_class is not None else None)
            if decided is None:
                return {"round": self._pack_round, "class": None, "wait": True}
            if partial:
                logger.warning(
                    "pack class round %d: %d/%d ranks voted in %.0fs; "
                    "decided %s without the rest (a rank is down, or fewer "
                    "ranks build the streaming dataset than world_size=%d)",
                    self._pack_round, len(self._pack_votes), ws, waited,
                    decided, ws)
                self.pack_partial_decisions += 1
            self._pack_decided = decided
            self._pack_decided_at = now
            return {"round": self._pack_round,
                    "class": self._pack_decided, "wait": False}

    def _next_pack_round(self) -> None:
        """Every rank acked: open the next round (caller holds the lock)."""
        self._pack_round += 1
        self._pack_votes.clear()
        self._pack_acks.clear()
        self._pack_decided = None
        self._pack_first_vote_at = None
        self._pack_decided_at = None
        self._pack_stall_reported = False

    def _report_ack_stall(self, now: float) -> None:
        """Once per round: name the ranks that have not acked the decided
        class within pack_sync_timeout_s (caller holds the lock)."""
        if (self._pack_stall_reported or not self._pack_sync_timeout
                or self._pack_decided_at is None
                or now - self._pack_decided_at < self._pack_sync_timeout):
            return
        self._pack_stall_reported = True
        self.pack_ack_stalls += 1
        pending = sorted(set(self._pack_votes) - self._pack_acks)
        logger.warning(
            "pack class round %d (%s): %d/%d ranks acked after %.0fs; "
            "waiting for %s%s", self._pack_round, self._pack_decided,
            len(self._pack_acks), self._world_size,
            now - self._pack_decided_at, pending[:8] or "(none voted)",
            "" if len(self._pack_votes) >= self._world_size else
            f" and {self._world_size - len(self._pack_votes)} that never voted")

    def _pack_sync_health(self, now: float) -> Dict:
        """The cross-rank class sync for /health (caller holds the lock)."""
        since = (self._pack_decided_at if self._pack_decided is not None
                 else self._pack_first_vote_at)
        return {
            "round": self._pack_round,
            "decided": self._pack_decided,
            "votes": len(self._pack_votes),
            "acks": len(self._pack_acks),
            "world_size": self._world_size,
            "round_open_s": (None if since is None
                             else round(now - since, 1)),
            "partial_decisions": self.pack_partial_decisions,
            "ack_stalls": self.pack_ack_stalls,
        }

    def stop(self) -> None:
        # Idempotent: BaseServer.shutdown() blocks forever once serve_forever
        # has returned; with both the atexit hook and the trainer's explicit
        # stop this gate is mandatory
        if self._stopped:
            return
        self._stopped = True
        # one shared shutdown budget (5s per join drags to ~30s when the peer is partitioned)
        deadline = time.monotonic() + 10.0
        self._stop.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        for t in self._threads:
            t.join(timeout=max(0.2, deadline - time.monotonic()))
        if self._ingest is not None:
            # only once the drop workers drained their backlog and exited
            # does "the caller may close the backend / snapshot after
            # return" hold
            self._ingest.close(
                timeout_s=max(1.0, deadline - time.monotonic()))
        if self._snapshot is not None:
            # Graceful stop writes a final snapshot, zeroing the crash fork
            # window — provided the control loop has exited; if it is still
            # in an unlocked savez (minutes at 80M) the final save would
            # block tens of seconds on _io_lock, so skip: the periodic
            # snapshot in flight is as good as final
            if any(t.is_alive() for t in self._threads):
                logger.warning(
                    "stop: control thread still saving — skip final "
                    "snapshot (periodic one in flight is equivalent)")
                return
            try:
                with self._lock:
                    self._snapshot.save_now(self._state)
            except Exception:
                logger.exception("final snapshot failed (non-fatal; restore will "
                                 "fall back to the last periodic snapshot)")

    # -- control loop: expiry always, ingest when configured -----------

    def quiesce_for_checkpoint(self, timeout_s: float = 60.0) -> None:
        """Pause scheduling and settle ingestion without changing RNG/leases.

        This is the scheduler half of a training-checkpoint boundary.  The
        dataset feeder must commit its descriptors before this call, and the
        DataLoader must independently commit its completed batches.
        """
        if self._stopped:
            raise RuntimeError("Cannot quiesce a stopped scheduler")
        if self._checkpoint_quiesce is None:
            self._checkpoint_quiesce = threading.Event()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._lock:
            while self._ingest is not None and not self._ingest.idle():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Scheduler ingestion did not quiesce")
                self._ingest.step(self._now(), submit=False)
                self._lock.release()
                try:
                    time.sleep(0.001)
                finally:
                    self._lock.acquire()

    def capture_training_checkpoint(self) -> Dict:
        from .checkpoint import capture_scheduler_checkpoint
        if self._checkpoint_quiesce is None or self._stopped:
            raise RuntimeError("Scheduler is not quiescent for a training checkpoint")
        with self._lock:
            return capture_scheduler_checkpoint(self._state, self)

    def restore_training_checkpoint(self, checkpoint: Dict) -> None:
        from .checkpoint import restore_scheduler_checkpoint
        with self._lock:
            if not getattr(self._state, "training_checkpoint_pending", False):
                raise ValueError(
                    "Exact scheduler restore requires its marked base snapshot")
            # Eligibility precedes pausing: a rejected repeat restore must not
            # quiesce a scheduler that is already serving a restored client.
            if self._checkpoint_quiesce is None:
                self._checkpoint_quiesce = threading.Event()
            restore_scheduler_checkpoint(self._state, self, checkpoint)
            # The state may be shared by a successor that retries a failed
            # port bind. Consume its marked base only after this service binds.
            if self._httpd is not None:
                self._state.training_checkpoint_pending = False

    def resume_after_checkpoint(self) -> None:
        if self._checkpoint_quiesce is not None:
            self._checkpoint_quiesce = None


    def _control_loop(self) -> None:
        while not self._stop.is_set():
            quiesce = self._checkpoint_quiesce
            if quiesce is not None:
                quiesce.wait(0.1)
                continue
            try:
                now = self._now()
                with self._lock:
                    self._control_step(now)
                    snap_view = None
                    if self._snapshot is not None and self._snapshot.due(now):
                        # two-phase: only array copies under the lock
                        # (sub-second); compress + write outside — savez
                        # takes seconds at 80M, never under the lock
                        snap_view = self._state.snapshot_view()
                if snap_view is not None:
                    try:
                        self._snapshot.save_view(snap_view, now=now)
                    except Exception:
                        # must be distinguishable from ingest failures in the
                        # log: no snapshots = unbounded crash fork window,
                        # needs prompt attention
                        logger.exception(
                            "snapshot save failed; crash-fork window "
                            "unbounded until it recovers — investigate")
            except Exception:
                logger.exception("control step failed; continuing")
            self._stop.wait(self._ingest_interval)

    def _control_step(self, now: float) -> None:
        """One control cycle (caller holds the lock): lease expiry, ingest,
        target refresh, the start gate.  The simulator drives it on a
        virtual clock."""
        expired = self._state.expire_leases(now=now)
        if expired:
            logger.warning("expired %d leases (node dead/stuck?)",
                           len(expired))
        try:
            if self._ingest is not None:
                self._ingest.step(now)
                ring = self._evict_ring
                ring.append((now, self._ingest.metrics.evicted))
                # trim by time window (10 min): trimming by count would
                # scale the window with ingest_interval_s; the count cap is
                # only a memory backstop
                cutoff = now - 600.0
                drop = 0
                while drop < len(ring) - 2 and ring[drop][0] < cutoff:
                    drop += 1
                if drop:
                    del ring[:drop]
                if len(ring) > 10_000:
                    del ring[:5_000]
        except Exception:
            # a persistently failing ingest must never starve the snapshot
            # too: no snapshots = unbounded crash fork window.  Guarded
            # separately; snapshots go on.
            logger.exception("ingest step failed; continuing")
        try:
            self._refresh_target(now)
        except Exception:
            logger.exception("target refresh failed; continuing")
        if self._warm_at is None:
            self._check_warm(now)

    def _pack_n(self) -> Optional[float]:
        """Events in one pack: configured, else the frame budget over the
        mean cost of the events ingested so far, capped by max_segments;
        None before any event is measured."""
        if self._pack_events is not None:
            return self._pack_events
        cost = (self._ingest.mean_event_cost()
                if self._ingest is not None
                and hasattr(self._ingest, "mean_event_cost") else None)
        if not cost or self._pack_budget <= 0:
            return None
        n = max(1.0, self._pack_budget / cost)
        return min(n, float(self._max_segments)) if self._max_segments else n

    def _pack_unit(self) -> float:
        """_pack_n for the due units (1 until measured: nothing is dealt
        before the first events are ingested anyway)."""
        return self._pack_n() or 1.0

    def _warm_threshold(self) -> Optional[int]:
        """Resident episodes that open the start gate: configured, else
        ranks x packs dealt ahead x events per pack -- the events in flight
        at once; None while the pack size is unmeasured."""
        if self._warmup_eps is not None:
            return self._warmup_eps
        n = self._pack_n()
        return (int(self._world_size * self._queue_depth * n)
                if n is not None else None)

    def _check_warm(self, now: float) -> None:
        st = self._state
        counts = np.bincount(st.status, minlength=len(EpStatus))
        resident = int(counts[EpStatus.RESIDENT] + counts[EpStatus.LEASED])
        fill = (float(st.occupied_bytes.sum()) / st.buffer_bytes
                if st.buffer_bytes else 1.0)
        waited = now - self._started_at
        need = self._warm_threshold()
        if need is not None:
            # a corpus smaller than the threshold opens once all of it that
            # passes the filters is in
            need = min(need, st.n_eps - int(counts[EpStatus.REJECTED]))
        if ((need is not None and resident >= need) or fill >= 0.95
                or waited >= self._warmup_max_s):
            self._warm_at = now
            logger.info("start gate open after %.0fs: %d resident episodes "
                        "(threshold %s), buffer %.1f%% full", waited,
                        resident, need, 100.0 * fill)

    # -- the target share (caller holds the lock) ------------------------

    _TARGET_REFRESH_S = 30.0
    # shrinkage prior strengths in phase-A events: a task's own evidence
    # outweighs its episode type after ~20 events, a type's outweighs the
    # global rate after ~200; the global prior is 1.0 (no loss), so before
    # any evidence the inventory is used uncorrected
    _PRIOR_TASK = 20.0
    _PRIOR_TYPE = 200.0

    def _survival(self):
        """(per task, per type, global) share of phase-A events the full
        chain keeps, shrunk task -> episode_type -> global."""
        a = self._state.probed_a_events.astype(np.float64)
        b = self._state.probed_b_events.astype(np.float64)
        s_all = (b.sum() + self._PRIOR_TYPE) / (a.sum() + self._PRIOR_TYPE)
        n = len(self._type_names)
        a_t = np.bincount(self._type_idx, weights=a, minlength=n)
        b_t = np.bincount(self._type_idx, weights=b, minlength=n)
        s_type = (b_t + self._PRIOR_TYPE * s_all) / (a_t + self._PRIOR_TYPE)
        s_task = ((b + self._PRIOR_TASK * s_type[self._type_idx])
                  / (a + self._PRIOR_TASK))
        return s_task, s_type, s_all

    def _refresh_target(self, now: float, *, force: bool = False) -> None:
        """Recompute the target share; republish (state + clients) when any
        task's share moved > 0.2%.

        Weights: cosine_warmup -> inventory^(1/τ(t)) with t = epoch_float
        (formula of indexed CosineWarmupBalance; t is continuous here);
        an events budget -> the events; else the manifest ratios.
        Inventory and events are survival-corrected, and so is ΣF."""
        if not force and now - self._target_checked_at < self._TARGET_REFRESH_S:
            return
        self._target_checked_at = now
        survival = (self._survival()[0]
                    if self._events is not None or self._balance else None)
        if self._events is not None:
            self._budget_eff = float((self._events * survival).sum())
        if self._balance:
            b = self._balance
            budget = self._budget()
            epoch = (float(self._state.delivered_anchors.sum()) / budget
                     if budget else 0.0)
            progress = min(epoch / float(b["warmup_epochs"]), 1.0)
            t0, t1 = float(b.get("tau_start", 1.0)), float(b.get("tau_end", 5.0))
            self._tau = t0 + (t1 - t0) * (1.0 - math.cos(math.pi * progress)) / 2.0
            w = np.power(self._balance_inv * survival, 1.0 / max(self._tau, 1e-9))
        elif self._events is not None:
            w = self._events * survival
        else:
            w = self._ratios
        target = w / w.sum()
        if (self._ingest is not None and self._events is not None
                and hasattr(self._ingest, "set_yield_prior")):
            # anchors one ingest attempt should yield before any is seen:
            # the task's survival-corrected inventory per episode
            self._ingest.set_yield_prior(
                self._events * survival / np.maximum(self._n_eps, 1))
        old = self._state.target_share
        if old is not None and self._target_list is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                moved = np.abs(target - old) / np.where(old > 0, old, 1.0)
            if float(np.max(moved)) < 0.002:
                return
        self._state.set_target(target)
        self._target_list = target.tolist()
        self._target_version += 1

    def _class_due(self, cls: str) -> float:
        """When the class is owed one step (W packs): the global delivered
        count at which its target integral passes delivered + W x P."""
        return self._state.due_set(self._task_class == cls,
                                   self._world_size * self._pack_unit())

    def _decide_class_due(self) -> Optional[str]:
        """Scheduler-allocation class choice (caller holds the lock): among
        the classes whose supply (free stock + every rank's pooled events)
        covers a step of W packs, the earliest due; none does -> the class
        with the most supply, so a thin step beats a stalled one; no supply
        at all -> None (wait for ingest)."""
        supply = {}
        for c in ("action", "video"):
            m = self._task_class == c
            if not m.any():
                continue
            supply[c] = (float(self._state.free_stock[m].sum())
                         + sum(float((v["pooled"] or {}).get(c, 0))
                               for v in self._pack_votes.values()))
        full = [c for c, n in supply.items()
                if n >= self._world_size * self._pack_unit()]
        if full:
            return min(full, key=self._class_due)
        c = max(supply, key=supply.get) if supply else None
        return c if c is not None and supply[c] > 0 else None

    def _pick_group(self, cls: Optional[str]) -> Optional[str]:
        """Earliest-due layout group of the class among those with free
        stock; its due is when it is owed a whole pack (P events), so a
        small group waits until it can fill one."""
        st = self._state
        best, best_due = None, math.inf
        for key, tasks in self._group_tasks.items():
            if cls is not None and self._group_class[key] != cls:
                continue
            live = tasks[st.target_share[tasks] > 0]
            if not (st.free_stock[live] > 0).any():
                continue
            due = st.due_set(tasks, self._pack_unit())
            if due < best_due:
                best, best_due = key, due
        return best

    def _alloc_in_group(self, key: str, n: int) -> Dict[int, int]:
        """n anchors of one group, one at a time: the lane whose next anchor
        is due first (finish time on the global clock), and inside it the
        task furthest below its proportional part of what the lane has
        received (largest remainder on the lane's own clock), within each
        task's free stock.  The lane level holds the lanes' shares at any
        scale; the inner split keeps every task within about one anchor of
        its part -- a lane's surplus or shortfall is shared in proportion,
        not in equal anchors."""
        st = self._state
        free = (st.free_stock > 0) & (st.target_share > 0)
        lane_due = st.lane_due_fn()
        lanes = [L for L in self._group_lanes[key].tolist()
                 if free[st.lane_tasks(L)].any()]
        if not lanes or n <= 0:
            return {}
        exp = st.expected_anchors()
        got_lane = dict.fromkeys(lanes, 0)
        heap = list(zip(lane_due(lanes, 0.0).tolist(), lanes))
        heapq.heapify(heap)
        inner: Dict[int, tuple] = {}
        got: Dict[int, int] = {}
        for _ in range(int(n)):
            j = -1
            while heap:
                lane = heap[0][1]
                if lane not in inner:
                    inner[lane] = self._lane_split(lane, free, exp)
                tasks, frac, base, cap, taken = inner[lane]
                score = base + frac * got_lane[lane] - taken + 1e-12 * frac
                score[taken >= cap] = -np.inf
                j = int(np.argmax(score)) if score.size else -1
                if j >= 0 and np.isfinite(score[j]):
                    break
                heapq.heappop(heap)               # lane ran out of stock
                j = -1
            if j < 0:
                break
            taken[j] += 1
            t = int(tasks[j])
            got[t] = got.get(t, 0) + 1
            got_lane[lane] += 1
            heapq.heapreplace(heap, (float(lane_due(
                [lane], float(got_lane[lane]))[0]), lane))
        return got

    def _lane_split(self, lane: int, free: np.ndarray, exp: np.ndarray):
        """A lane's stocked tasks with their part of the lane (expected
        share, or target share before any), the anchors they are owed of
        what the lane has received, their free stock, and a grant count."""
        st = self._state
        all_t = st.lane_tasks(lane)
        e = exp[all_t]
        frac = (e / e.sum() if e.sum() > 0 else
                st.target_share[all_t] / st.target_share[all_t].sum())
        d_lane = float(st.delivered_anchors[all_t].sum())
        m = free[all_t]
        tasks = all_t[m]
        return (tasks, frac[m], frac[m] * d_lane
                - st.delivered_anchors[tasks].astype(np.float64),
                st.free_stock[tasks].astype(np.int64),
                np.zeros(tasks.size, dtype=np.int64))

    def _lease_alloc(self, req: Dict) -> Dict:
        """Pack mode with scheduler allocation: {"class", "group", "n"}.
        No group -> the earliest-due group of the class with free stock,
        returned in "group" (the client keeps it until its pack is dealt).
        "dry": the group has no free stock left after this grant (deal the
        pack under-filled, or ask again without a group)."""
        node_id = str(req["node_id"])
        cls = req.get("class")
        group = req.get("group")
        n = int(req.get("n", 0))
        with self._lock:
            if self._checkpoint_quiesce is not None:
                raise RuntimeError("Scheduler is quiescent for a training checkpoint")
            now = self._now()
            st = self._state
            if group is not None and group not in self._group_tasks:
                group = None
            if group is None and st.target_share is not None:
                group = self._pick_group(cls)
            leases = []
            if group is not None:
                wants = self._alloc_in_group(group, n)
                if wants:
                    leases = st.create_leases(
                        node_id, wants, now=now,
                        max_anchors_per_lease=self._lease_max_anchors)
            dry = bool(group is None or not (
                st.free_stock[self._group_tasks[group]] > 0).any())
            if dry:
                self.dry_count += 1
            if leases:
                self._last_delivery = now
            out = self._lease_payload(leases)
            budget = self._budget()
            delivered_total = int(st.delivered_anchors.sum())
        return {"now": now, "group": group, "dry": dry,
                "epoch_float": (round(delivered_total / budget, 6)
                                if budget else None),
                "leases": out}

    def _lease_payload(self, leases) -> list:
        """Lease entries of a /lease response (caller holds the lock).
        Meta is shallow-copied before adding the generation: _ep_meta is
        the state's dict and in-place injection would pollute the snapshot;
        missing meta (None) passes as is — the client's guard against
        meta-less leases must not be fooled by {"generation": 0}."""
        out = []
        for l in leases:
            base = self._state.ep_meta(l.ep_idx)
            meta = None
            if base is not None:
                meta = dict(base)
                meta["generation"] = int(self._state.generation[l.ep_idx])
            out.append({
                "lease_id": l.lease_id,
                "ep_idx": l.ep_idx,
                "path": self._manifest.path(l.ep_idx),
                "task": self._manifest.task_name(int(
                    self._manifest.task_of[l.ep_idx])),
                "anchors": l.anchors.tolist(),
                "deadline": l.deadline,
                "meta": meta,
            })
        return out

    def _budget(self) -> Optional[float]:
        """ΣF for the epoch axis: survival-corrected once published."""
        # 0.0 is a legal corrected budget (no task keeps any event)
        return (self._budget_eff if self._budget_eff is not None
                else self._budget_total)

    # -- endpoints (locked) --------------------------------------------

    def _lease(self, req: Dict) -> Dict:
        if "class" in req and self._group_tasks:
            return self._lease_alloc(req)
        node_id = str(req["node_id"])
        wants = {
            self._task_id_by_name[name]: int(n)
            for name, n in dict(req["wants"]).items()
        }
        with self._lock:
            if self._checkpoint_quiesce is not None:
                raise RuntimeError("Scheduler is quiescent for a training checkpoint")
            now = self._now()
            leases = self._state.create_leases(
                node_id, wants, now=now,
                max_anchors_per_lease=self._lease_max_anchors)
            delivered = [int(x) for x in self._state.delivered_anchors]
            leasable = self._state.leasable_by_task()
            if leases:
                self._last_delivery = now
            payload = self._lease_payload(leases)
            budget = self._budget()
            target_version, target = self._target_version, self._target_list
        # Piggybacked so clients never poll /health (stats() is O(N) under
        # the lock):
        # - "now": server clock anchor; the client turns deadline into a
        #   relative TTL on its local monotonic clock, immune to clock skew
        # - "delivered_anchors_by_task": input of the batch-mode wants
        # - "epoch_float": t for the time-varying ratio τ(t)
        # - "leasable_by_task": stock mask so wants are not bet on empty tasks
        # - per-lease "meta": episode metadata + generation, so the worker
        #   materialises with zero extra IO
        # - "target_by_task": the share to chase, only when the client's
        #   copy is stale
        epoch_float = (round(sum(delivered) / budget, 6) if budget else None)
        resp = {"now": now, "delivered_anchors_by_task": delivered,
                "leasable_by_task": leasable,
                "epoch_float": epoch_float,
                "leases": payload}
        if ("target_version" in req
                and int(req["target_version"]) != target_version):
            resp["target_version"] = target_version
            resp["target_by_task"] = target
        return resp

    def _report(self, req: Dict) -> Dict:
        node_id = str(req["node_id"])
        consumed = {int(k): int(v)
                    for k, v in dict(req["consumed_cum"]).items()}
        with self._lock:
            if self._checkpoint_quiesce is not None:
                raise RuntimeError("Scheduler is quiescent for a training checkpoint")
            self._state.on_report(node_id, consumed, now=self._now())
        return {"ok": True}

    def _health(self) -> Dict:
        with self._lock:
            out = self._state.stats(now=self._now())
            out["task_names"] = [self._manifest.task_name(t)
                                 for t in range(self._manifest.n_tasks)]
            out["uptime_s"] = round(self._now() - self._started_at, 1)
            # epoch axis: epoch = delivered_total / ΣF (see __init__)
            dv_total = int(self._state.delivered_anchors.sum())
            budget = self._budget()
            out["progress"] = {
                "delivered_total": dv_total,
                "budget_total": self._budget_total,
                "epoch_float": (round(dv_total / budget, 4)
                                if budget else None),
                "generations_advanced": self._state.generations_advanced,
                "target_version": self._target_version,
                "tau": self._tau,
                # watchdog: a stalled job shows here within minutes
                "since_last_delivery_s": round(
                    self._now() - self._last_delivery, 1),
                # start gate: seconds from start to open, None while closed
                "warm_after_s": (None if self._warm_at is None else
                                 round(self._warm_at - self._started_at, 1)),
                "warm_threshold_eps": self._warm_threshold(),
                "pack_events": (round(self._pack_n(), 1)
                                if self._pack_n() is not None else None),
            }
            if self._events is not None or self._balance:
                _, s_type, s_all = self._survival()
                out["progress"]["budget_effective"] = budget
                out["progress"]["survival_global"] = round(float(s_all), 4)
                out["survival"] = {
                    # False: the probe counts no phase-A events, the values
                    # below are the prior (1.0), not evidence
                    "available": bool(self._survival_available),
                    "phase_a_events_probed": int(
                        self._state.probed_a_events.sum()),
                    "global": round(float(s_all), 4),
                    "by_type": {str(k): round(float(v), 4)
                                for k, v in zip(self._type_names, s_type)},
                }
            if self._ingest is not None:
                out["ingest"] = self._ingest.metrics.as_dict()
                out["ingest"]["inflight"] = self._ingest.inflight
                out["ingest"]["drops_pending"] = self._ingest.drops_pending
                # the monitoring trio: k / fill (already in stats) / dwell.
                # delivered is this process's increment, same basis as the
                # in-process evicted count
                delivered = dv_total - self._delivered0
                evicted = int(self._ingest.metrics.evicted)
                out["k_measured"] = (round(delivered / evicted, 2)
                                     if evicted else None)
                ring = self._evict_ring
                if len(ring) >= 2 and ring[-1][0] > ring[0][0]:
                    rate = ((ring[-1][1] - ring[0][1])
                            / (ring[-1][0] - ring[0][0]))
                    resident = int(out["eps_by_status"]["RESIDENT"]
                                   + out["eps_by_status"]["LEASED"])
                    out["evict_rate_eps_s"] = round(rate, 3)
                    out["dwell_s"] = (round(resident / rate, 1)
                                      if rate > 0 else None)
            # task_balance conformance (scalars; per-task arrays are the
            # top-level *_by_task, not duplicated here — at large task counts the
            # payload would double)
            dv = self._state.delivered_anchors
            out["balance"] = {
                "tasks_total": int(self._manifest.n_tasks),
                "tasks_with_delivery": int((dv > 0).sum()),
                # nothing issued yet rejections recorded: the shape of a
                # coverage bug, not a ratio issue
                "tasks_never_delivered": int(
                    ((dv == 0) & (self._state.rejected_count > 0)).sum()),
                "delivered_total": int(dv.sum()),
                "consumed_total": int(self._state.consumed_anchors.sum()),
            }
            if self._state.target_share is not None:
                # the scheduler's current target: under scheduler allocation
                # the clients never receive it, the stream panel reads it here
                out["target_share_by_task"] = [
                    float(x) for x in self._state.target_share]
                out["due"] = self._due_health()
            out["pack_sync"] = self._pack_sync_health(self._now())
            if self._snapshot is not None:
                out["snapshot"] = self._snapshot.health()
        return out

    def _due_health(self) -> Dict:
        """Due-point view (caller holds the lock): slack = due - D per
        task, by type; overdue = slack below -M; consumed / expected for
        tasks expecting >= 10; stock by type; swap / dry counters."""
        st = self._state
        d_total = float(st.delivered_anchors.sum())
        slack = st.due() - d_total
        margin = (self._ingest.hysteresis_anchors()
                  if self._ingest is not None
                  and hasattr(self._ingest, "hysteresis_anchors") else 0.0)
        live = np.isfinite(slack)
        out: Dict[str, object] = {
            "overdue_tasks": int((slack[live] < -margin).sum()),
            "hysteresis_anchors": round(float(margin), 1),
            "dry_count": int(self.dry_count),
        }
        cons = st.consumed_anchors.astype(np.float64)
        exp = st.expected_anchors() * (cons.sum() / d_total if d_total else 0.0)
        m = exp >= 10
        if m.any():
            r = cons[m] / exp[m]
            for q in (10, 50, 90):
                out[f"cons_over_exp_p{q}"] = round(float(np.percentile(r, q)), 4)
        by_type: Dict[str, dict] = {}
        for i, name in enumerate(self._type_names):
            sel = (self._type_idx == i) & live
            row = {"stock": int(st.stock[self._type_idx == i].sum())}
            if sel.any():
                row["slack_p10"] = round(float(np.percentile(slack[sel], 10)), 1)
                row["slack_p50"] = round(float(np.percentile(slack[sel], 50)), 1)
            by_type[str(name)] = row
        out["by_type"] = by_type
        if self._ingest is not None:
            met = self._ingest.metrics
            out["swapped"] = int(getattr(met, "swapped", 0))
            out["swap_blocked"] = int(getattr(met, "swap_blocked", 0))
        return out
