"""X2RobotStreamingDataset: a streaming dataset driven by scheduler
leases.

Shares the materialisation path with the indexed dataset (``_materialize``):
processors / window_strategy / decoder / epilogue / generators /
collate are untouched — protocol consistency is guaranteed by "the same
method", not by convention.

Usage (per rank):

    ds = X2RobotStreamingDataset(
        scheduler_url="http://rank0:8788", node_id=f"{host}:{rank}",
        task_names=[...], target_ratios=[...], batch_size=8,
        decoder=..., processors=..., window_strategy=..., config=...)
    ds.start()                                   # feeder starts in the main process
    loader = torch.utils.data.DataLoader(
        ds, batch_size=None, num_workers=4)      # whole-batch materialisation: batch_size=None
    for batch in loader: ...
    ds.shutdown()

Topology and backpressure: see the diagram in sampler_loop.py.  Constraints:

- **batch_size must be None**: batch composition is the scheduler's
  decision (a descriptor of B distinct episodes); the DataLoader is only a
  conveyor — letting it batch again breaks the distinct-episodes structure.
- **Requires the fork start method** (Linux default): the mp.Queues are
  inherited into workers by fork; spawn would need picklable queue passing,
  which v1 explicitly does not support (checked in the constructor).
- **Fork safety (lock pairing analysis for forking a multi-threaded
  parent)**: the feeder thread only puts on desc_q / gets from credit_q
  (holding desc._wlock / credit._rlock); worker children only get from
  desc_q / put on credit_q (needing desc._rlock / credit._wlock) — the two
  lock sets are disjoint, so a lock held by a parent thread at fork time
  can never be one the child needs; the classic fork-inherited-lock
  deadlock cannot be built in this topology.  Redo this analysis before
  changing a queue's direction.
- ``__getitem__``/``__len__`` keep the indexed semantics (usable when
  ``sources`` is passed; a spot-debugging entry); the streaming path only
  uses ``__iter__``.
- Infinite stream: ``__iter__`` never raises StopIteration (data keeps
  growing, no epoch boundary); the trainer converges by step
  count, `set_epoch` is still usable for RNG mixing.
"""
from __future__ import annotations

import logging
import multiprocessing
import os
import queue as _queue
import threading
from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch.utils.data

from x2robot_dataset_v2.datasets.x2robot_dataset import (
    ALL_BAD_BATCH_KEY,
    X2RobotDataset,
)
from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.sampler_loop import (
    feeder_loop,
    materialize_batch,
)

__all__ = ["X2RobotStreamingDataset"]

logger = logging.getLogger(__name__)


# packs (batches) the feeder deals ahead per rank; the scheduler's start
# gate sizes the resident set from it (config.bootstrap_scheduler)
DESCRIPTOR_QUEUE_DEPTH = 8


class X2RobotStreamingDataset(X2RobotDataset, torch.utils.data.IterableDataset):
    """Lease-driven infinite-stream dataset; materialisation byte-identical to X2RobotDataset."""

    def __init__(
        self,
        *,
        # -- streaming side ------------------------------------------------
        scheduler_url: str,
        node_id: str,
        task_names: Sequence[str],
        target_ratios: Sequence[float],
        # Monitoring: task -> episode_type.  Per-task ratios are unreadable
        # when many tasks have widely varying shares; only the per-source
        # roll-up shows "one data type squeezed to zero"
        task_types: Optional[Sequence[str]] = None,
        batch_size: int,
        prefetch_anchors: Optional[int] = None,   # default batch x 16 x 4
        run_seed: int = 0,
        descriptor_queue_depth: int = DESCRIPTOR_QUEUE_DEPTH,
        client_kwargs: Optional[Dict[str, Any]] = None,
        # -- materialisation side, identical to X2RobotDataset ---------------
        sources: Optional[List[Any]] = None,      # spot debugging only; may be empty
        decoder: Any = None,
        processors: Optional[Dict[str, Any]] = None,
        window_strategy: Any = None,
        config: Any = None,
        is_train: bool = True,
        pipeline: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        if multiprocessing.get_start_method(allow_none=True) not in (
                None, "fork"):
            raise ValueError(
                "X2RobotStreamingDataset requires the fork start method (mp.Queues are"
                " inherited into DataLoader workers by fork); current method is "
                f"{multiprocessing.get_start_method()!r}")
        X2RobotDataset.__init__(
            self, sources or [], decoder, processors=processors,
            window_strategy=window_strategy, config=config,
            is_train=is_train, pipeline=pipeline, **kwargs)
        self._task_types = list(task_types) if task_types else None
        # a key in client_kwargs (e.g. prefetch_anchors from the config's
        # client section) beats the ctor default; pop before ** expansion or
        # it collides with the explicit kwarg (TypeError)
        ckw = dict(client_kwargs or {})
        # the feeder's bootstrap timeout (not a LeaseClient parameter): no
        # scheduler answer for this many seconds -> this rank hard-exits (a
        # dead rank0 fails the job instead of idling); 0 = off
        self._bootstrap_timeout_s = float(ckw.pop("bootstrap_timeout_s", 5400.0))
        if prefetch_anchors is None:
            prefetch_anchors = ckw.pop("prefetch_anchors",
                                       batch_size * 16 * 4)
        else:
            ckw.pop("prefetch_anchors", None)
        self._client_args = dict(
            base_url=scheduler_url, node_id=node_id,
            task_names=list(task_names),
            target_ratios=list(target_ratios),
            batch_size=int(batch_size),
            prefetch_anchors=int(prefetch_anchors),
            **ckw)
        self._run_seed = int(run_seed)
        self._stream_worker_states = {}
        self._stream_worker_rngs = {}
        self._stream_worker_last_items = {}
        self._conveyor = None
        self._descriptor_queue_depth = int(descriptor_queue_depth)
        ctx = multiprocessing.get_context("fork")
        self._desc_q = ctx.Queue(maxsize=int(descriptor_queue_depth))
        self._credit_q = ctx.Queue()
        # don't wait for desc_q to flush its pipe at exit: once the workers
        # (readers) are gone the pipe fills and multiprocessing's atexit
        # finaliser waits forever for the feeder's buffer to drain (shutdown
        # once hung for hours).  Descriptors mean nothing after exit; drop them.
        self._desc_q.cancel_join_thread()
        self._stop = threading.Event()
        self._checkpoint_pause = threading.Event()
        self._checkpoint_paused = threading.Event()
        self._feeder: Optional[threading.Thread] = None
        self._checkpoint_ack_owner: Optional[threading.Thread] = None
        self._checkpoint_lifecycle_lock = threading.RLock()
        self._checkpoint_report_paused = threading.Event()
        self._checkpoint_report_gate = (
            self._checkpoint_lifecycle_lock, self._checkpoint_report_paused)
        self._checkpoint_credit_flushed = threading.Event()
        self._checkpoint_credit_workers = set()
        self._checkpoint_epoch = ctx.Value("q", 0, lock=False)
        self._client: Optional[LeaseClient] = None
        self._exit_hook_registered = False
        self._exit_hook_pid = os.getpid()
        # expired-batch drop counter (each worker holds its own copy, like _bad_sample_*)
        self._stale_batches_dropped = 0

    # -- lifecycle (main process) ---------------------------------------

    def start(self, *, conveyor=None, paused=False) -> "X2RobotStreamingDataset":
        """Start the feeder thread (the client's sole owner).  Idempotent;
        must be called in the main process before building the DataLoader /
        iterating.  A conveyor starts paused so exact restore precedes deals."""
        wait_for_pause = bool(paused)
        with self._checkpoint_lifecycle_lock:
            if self._feeder is not None and self._feeder.is_alive() \
                    and not self._stop.is_set():
                wait_for_pause = bool(paused)
                if wait_for_pause:
                    self._checkpoint_pause.set()
            else:
                if self._feeder is not None:
                    raise RuntimeError(
                        "Previous streaming feeder is still running; restart is unsafe")
                self._stop.clear()
                self._checkpoint_pause.clear()
                self._checkpoint_paused.clear()
                self._checkpoint_ack_owner = None
                self._checkpoint_report_paused.clear()
                self._checkpoint_credit_flushed.clear()
                self._checkpoint_credit_workers = (
                    set() if conveyor is None else set(range(conveyor.num_workers)))
                self._client = LeaseClient(**self._client_args)
                if conveyor is not None:
                    conveyor.attach(self)
                if paused:
                    self._checkpoint_pause.set()
                self._feeder = threading.Thread(
                    target=feeder_loop,
                    args=(self._client, self._desc_q, self._credit_q, self._stop),
                    kwargs={
                        "bootstrap_timeout_s": self._bootstrap_timeout_s,
                        "checkpoint_pause": self._checkpoint_pause,
                        "checkpoint_paused": self._checkpoint_paused,
                        "checkpoint_ack_owner": self,
                        "checkpoint_report_paused": self._checkpoint_report_gate,
                        "checkpoint_credit_flushed": self._checkpoint_credit_flushed,
                        "checkpoint_credit_workers": self._checkpoint_credit_workers,
                        "checkpoint_epoch": self._checkpoint_epoch,
                    },
                    daemon=True, name="streaming-feeder")
                self._feeder.start()
        if wait_for_pause and not self._checkpoint_paused.wait(timeout=60.0):
            raise TimeoutError("Streaming feeder did not enter its restore pause")
        if not self._exit_hook_registered:
            self._exit_hook_pid = os.getpid()
            # the trainer may never call shutdown()/scheduler_service.stop().
            # At interpreter exit concurrent.futures shuts its executors
            # down while the scheduler daemon thread still runs -> every
            # submit logs an error.  Stop feeder + scheduler in the thread
            # shutdown phase (threading._register_atexit, the same hook table
            # concurrent.futures uses); fall back to atexit without that
            # private API.  Both paths are idempotent.
            self._exit_hook_registered = True
            hook = getattr(threading, "_register_atexit", None)
            try:
                if hook is not None:
                    hook(self._exit_shutdown)
                else:
                    raise AttributeError
            except Exception:
                import atexit
                atexit.register(self._exit_shutdown)
        return self

    def _exit_shutdown(self) -> None:
        # threading atexit callbacks survive fork. A child owns neither the
        # feeder nor the scheduler server thread; stopping that inherited
        # server waits forever in HTTPServer.shutdown() at child exit.
        if os.getpid() != self._exit_hook_pid:
            return
        try:
            self.shutdown(timeout_s=3.0)
        except Exception:
            logger.exception("streaming dataset shutdown at exit failed")
        svc = getattr(self, "scheduler_service", None)
        if svc is not None:
            try:
                svc.stop()
            except Exception:
                logger.exception("scheduler stop at exit failed")

    def pause_feeder_for_checkpoint(self, timeout_s: float = 60.0) -> None:
        """Stop new leases/deals after committing the feeder's held descriptor.

        This is only the feeder frontier: descriptor-queue contents, worker
        results and DataLoader prefetch still need an ordered conveyor.  A
        live feeder must acknowledge within the bound; a stopped feeder or
        timeout fails closed instead of pretending a checkpoint boundary.
        """
        with self._checkpoint_lifecycle_lock:
            if self._feeder is None or not self._feeder.is_alive():
                raise RuntimeError("Streaming feeder is not running")
            # A newly constructed conveyor deliberately starts its feeder paused.
            # Repeating that request must not clear its live acknowledgement and
            # then wait for a transition which can never occur.
            if self.feeder_checkpoint_ready():
                return
            self._checkpoint_pause.set()
        if not self._checkpoint_paused.wait(timeout=timeout_s):
            raise TimeoutError(
                "Streaming feeder did not commit its held descriptor")
        with self._checkpoint_lifecycle_lock:
            if not self.feeder_checkpoint_ready():
                raise RuntimeError("Streaming feeder stopped before checkpoint readiness")

    def begin_checkpoint_capture(self) -> None:
        """Arm a fresh credit epoch before asking workers for its markers.

        Workers may pause before a feeder with a full queue commits its held
        descriptor. The final report still requires feeder_checkpoint_ready().
        """
        with self._checkpoint_lifecycle_lock:
            if self._feeder is None or not self._feeder.is_alive():
                raise RuntimeError("Feeder stopped before freezing scheduler reports")
            self._checkpoint_epoch.value += 1
            self._checkpoint_credit_flushed.clear()
            self._checkpoint_report_paused.set()

    def pause_checkpoint_reports(self, timeout_s: float = 60.0) -> None:
        if not self.feeder_checkpoint_ready():
            raise RuntimeError("Feeder must pause before freezing scheduler reports")
        with self._checkpoint_lifecycle_lock:
            if not self.feeder_checkpoint_ready():
                raise RuntimeError("Feeder stopped before freezing scheduler reports")
            self._checkpoint_report_paused.set()
        self._client.report(force=True)
        if not self._checkpoint_credit_flushed.wait(timeout=timeout_s):
            raise TimeoutError("Streaming workers did not flush consumption credits")
        self._client.report(force=True)

    def resume_feeder_after_checkpoint(self) -> None:
        """Allow new deals only after the checkpoint owner resumes the stream."""
        with self._checkpoint_lifecycle_lock:
            self._checkpoint_credit_flushed.clear()
            self._checkpoint_report_paused.clear()
            self._checkpoint_paused.clear()
            self._checkpoint_pause.clear()
            self._checkpoint_ack_owner = None

    def feeder_checkpoint_ready(self) -> bool:
        """Whether this feeder's own acknowledgement is current and live."""
        with self._checkpoint_lifecycle_lock:
            return (self._checkpoint_pause.is_set()
                    and self._checkpoint_paused.is_set()
                    and self._checkpoint_ack_owner is self._feeder
                    and self._feeder is not None and self._feeder.is_alive())

    def shutdown(self, timeout_s: float = 5.0) -> None:
        """Stop the feeder (it reports and prunes on a best-effort basis).
        Idempotent.

        Ordering: discard / drain the DataLoader first, then shutdown — the
        worker's _stop is a fork copy and never sees the flag; next(loader)
        after shutdown blocks forever on an empty desc_q."""
        # A credit feeder may still be blocked on a full pipe after the
        # consumers are gone; never let interpreter exit join that thread.
        self._credit_q.cancel_join_thread()
        with self._checkpoint_lifecycle_lock:
            self._stop.set()
            feeder = self._feeder
        if feeder is not None:
            # The feeder's final acknowledgement/report needs this lock.
            # Never hold it while waiting for that thread to finish.
            feeder.join(timeout=timeout_s)
        with self._checkpoint_lifecycle_lock:
            if self._feeder is not feeder:
                return
            if feeder is not None and feeder.is_alive():
                return
            self._feeder = None
            self._checkpoint_credit_flushed.clear()
            self._checkpoint_ack_owner = None
            self._checkpoint_paused.clear()
            self._checkpoint_pause.clear()

    def client_stats(self) -> Optional[dict]:
        """Observability of the feeder-owned client (monitoring/tests; read from the main process)."""
        return self._client.stats() if self._client is not None else None

    # -- monitoring exports (rank0's trainer: /health + current target ratios) --

    def scheduler_health(self) -> Optional[Dict[str, Any]]:
        """Scheduler /health snapshot; None before start() or when unreachable."""
        return self._client.health() if self._client is not None else None

    def target_ratios(self) -> Optional[list]:
        """The client's current target ratios (vary with epoch_float under cosine_warmup)."""
        return (self._client.target_ratios
                if self._client is not None else None)

    def task_names(self) -> Optional[list]:
        return self._client.task_names if self._client is not None else None

    def task_types(self) -> Optional[list]:
        """episode_type per task (same length as task_names); None if not given."""
        return list(self._task_types) if self._task_types else None

    # -- iteration (worker process, or the main process with num_workers=0) --

    def _process_stream_descriptor(self, desc, state):
        from x2robot_dataset_v2.streaming.conveyor import (
            StreamOutcome, copy_stream_state)

        consecutive_bad_batches = state["consecutive_bad_batches"]
        pending = state["pending"]
        refill_attempts = state["refill_attempts"]
        batches = []
        refill = getattr(self, '_bad_sample_partial_batch_policy', 'substitute') == 'refill'
        target_batch = self._client_args['batch_size'] if refill else 0
        max_bad_retries = max(0, int(getattr(self, '_bad_sample_max_retries', 16)))
        samples = materialize_batch(self, desc, self._credit_q,
                                    run_seed=self._run_seed)
        if samples is None:
            consecutive_bad_batches += 1
            if self._bad_sample_all_bad_batch_policy == "raise":
                raise RuntimeError(
                    "streaming batch entirely bad "
                    f"(consecutive={consecutive_bad_batches}, retry_limit={max_bad_retries}, "
                    f"eps={[s.ep_idx for s in desc.samples]})")
            if consecutive_bad_batches > max_bad_retries:
                logger.warning(
                    "streaming retry budget exhausted; emitting synchronized "
                    "skip: consecutive=%d retry_limit=%d eps=%s",
                    consecutive_bad_batches, max_bad_retries,
                    [s.ep_idx for s in desc.samples])
                batches.append({
                    ALL_BAD_BATCH_KEY: True,
                    "_requested_batch_size": len(desc.samples),
                    "_bad_sample_count": len(desc.samples),
                    "_bad_sample_episode_paths": sorted({
                        str(s.meta["path"]) for s in desc.samples
                        if getattr(s, "meta", None) and s.meta.get("path")
                    }),
                    "_streaming_bad_batches": consecutive_bad_batches,
                })
                consecutive_bad_batches = 0
        elif samples:
            consecutive_bad_batches = 0
            if refill and not desc.is_pack:
                pending.extend(samples)
                refill_attempts += 1
                if len(pending) < target_batch:
                    if refill_attempts > max_bad_retries:
                        raise RuntimeError('Unable to refill a valid streaming batch')
                else:
                    while len(pending) >= target_batch:
                        rows, pending = pending[:target_batch], pending[target_batch:]
                        batches.append(self.collate_fn(rows))
                    refill_attempts = 0
            else:
                batches.append(self.collate_fn(samples))
        state.update(consecutive_bad_batches=consecutive_bad_batches,
                     pending=pending, refill_attempts=refill_attempts)
        return StreamOutcome(-1, -1, batches, copy_stream_state(state), {})

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if getattr(self, "_conveyor", None) is not None:
            yield from self._conveyor.iter_dataset(self)
            return

        in_worker = torch.utils.data.get_worker_info() is not None
        if in_worker and self._feeder is None:
            # _feeder is None in the fork copy = the parent never called
            # start(): desc_q stays empty forever and next() hangs without an
            # error — fail loudly instead
            raise RuntimeError(
                "X2RobotStreamingDataset: DataLoader built before the main process "
                "called start(). Order: ds.start() -> DataLoader(...) -> iterate "
                "-> discard the loader -> ds.shutdown()")
        if not in_worker and (self._feeder is None
                              or not self._feeder.is_alive()):
            # num_workers=0 convenience path: lazy self-start
            self.start()
        consecutive_bad_batches = 0
        refill = getattr(self, '_bad_sample_partial_batch_policy', 'substitute') == 'refill'
        pending = []
        refill_attempts = 0
        target_batch = self._client_args['batch_size'] if refill else 0
        max_bad_retries = max(0, int(getattr(self, '_bad_sample_max_retries', 16)))
        while not self._stop.is_set():
            try:
                desc = self._desc_q.get(timeout=0.5)
            except _queue.Empty:
                continue                         # infinite stream: wait for work, never end
            samples = materialize_batch(self, desc, self._credit_q,
                                        run_seed=self._run_seed)
            if samples is None:                  # whole batch bad
                consecutive_bad_batches += 1
                if self._bad_sample_all_bad_batch_policy == "raise":
                    raise RuntimeError(
                        "streaming batch entirely bad "
                        f"(consecutive={consecutive_bad_batches}, retry_limit={max_bad_retries}, "
                        f"eps={[s.ep_idx for s in desc.samples]})")
                if consecutive_bad_batches > max_bad_retries:
                    # The retry budget bounds local work, not the lifetime of
                    # the job. Honor synchronized_skip just like indexed
                    # collate: the trainer votes before any model collective.
                    # All descriptors were credited by materialize_batch; no
                    # invalid sample or replacement target enters training.
                    logger.warning(
                        "streaming retry budget exhausted; emitting synchronized "
                        "skip: consecutive=%d retry_limit=%d eps=%s",
                        consecutive_bad_batches, max_bad_retries,
                        [s.ep_idx for s in desc.samples])
                    marker = {
                        ALL_BAD_BATCH_KEY: True,
                        "_requested_batch_size": len(desc.samples),
                        "_bad_sample_count": len(desc.samples),
                        "_bad_sample_episode_paths": sorted({
                            str(s.meta["path"]) for s in desc.samples
                            if getattr(s, "meta", None) and s.meta.get("path")
                        }),
                        "_streaming_bad_batches": consecutive_bad_batches,
                    }
                    consecutive_bad_batches = 0
                    yield marker
                    continue
                # No training batch/step is emitted. materialize_batch already
                # credited every descriptor; fetch a fresh scheduler batch.
                logger.warning("all-bad streaming batch skipped: consecutive=%d retry_limit=%d eps=%s",
                               consecutive_bad_batches, max_bad_retries,
                               [s.ep_idx for s in desc.samples])
                continue
            if not samples:                      # expired batch: skip silently
                continue
            consecutive_bad_batches = 0
            if refill and not desc.is_pack:
                # Only scheduler-issued samples are used. Credits were already
                # returned by materialize_batch; retain decoded rows, not leases.
                pending.extend(samples)
                refill_attempts += 1
                if len(pending) < target_batch:
                    if refill_attempts > max_bad_retries:
                        raise RuntimeError('Unable to refill a valid streaming batch')
                    continue
                while len(pending) >= target_batch:
                    rows, pending = pending[:target_batch], pending[target_batch:]
                    yield self.collate_fn(rows)
                refill_attempts = 0
                continue
            yield self.collate_fn(samples)

    # an infinite stream has no length; the indexed __len__ only makes sense with sources
    def __len__(self) -> int:  # pragma: no cover - contract declaration
        if self.sources:
            return super().__len__()
        raise TypeError("X2RobotStreamingDataset is an infinite stream; "
                        "it has no __len__ (train by step count)")
