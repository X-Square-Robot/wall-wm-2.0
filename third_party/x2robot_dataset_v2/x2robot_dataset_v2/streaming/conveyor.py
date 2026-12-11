"""Ordered checkpoint transport for scheduler-made streaming descriptors.

The scheduler alone chooses data order.  This module transports descriptors
and decoded outcomes; it never chooses replacement samples.  Each descriptor
has one ordered DataLoader result containing zero or more training batches,
including the worker-local state needed to continue a refill.  Replay of a
decoded result performs no materialization and sends no consumption credit.

No DataLoader private queue or ``_task_info`` state is inspected.  The public
frontier consists of committed feeder descriptors, per-worker acknowledgements,
public descriptor/result queues, and ordinary ordered DataLoader results.
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import hashlib
import json
import math
import multiprocessing
import queue as _queue
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch.utils.data

from .client import BatchDescriptor
from .sampler_loop import CreditFlush

CHECKPOINT_FORMAT = "x2robot.streaming.conveyor_checkpoint"
CHECKPOINT_VERSION = 1
_FLUSH = "x2robot.streaming.conveyor.flush"
_RETIRED = "x2robot.streaming.conveyor.retired"


@dataclass
class StreamOutcome:
    sequence: int
    worker_id: int
    batches: list
    state: dict
    rng: dict


@dataclass
class WorkerPause:
    worker_id: int
    state: dict
    rng: dict
    pending_item: Optional[tuple] = None


def _nonnegative_remaining(value) -> float:
    remaining = float(value)
    if not math.isfinite(remaining) or remaining < 0:
        raise ValueError("Conveyor descriptor expiry is inconsistent")
    return remaining


def _nonnegative_sequence(value, message: str) -> int:
    if isinstance(value, bool):
        raise ValueError(message)
    number = int(value)
    if number != value or number < 0:
        raise ValueError(message)
    return number


class DescriptorFrontier:
    """Serialize sequence assignment with committing the descriptor."""

    def __init__(self, first_sequence: int = 0):
        self._next_sequence = _nonnegative_sequence(
            first_sequence, "Conveyor sequence is invalid")
        self._lock = threading.Lock()

    @property
    def next_sequence(self) -> int:
        with self._lock:
            return self._next_sequence

    def put(self, router: "DescriptorRouter", descriptor: BatchDescriptor,
            timeout: float, *, capture_only: bool = False) -> None:
        with self._lock:
            sequence = self._next_sequence
            router.put((sequence, descriptor), timeout=timeout,
                       capture_only=capture_only)
            self._next_sequence += 1


class DescriptorRouter:
    """Public per-worker queues with fixed descriptor-to-worker assignment."""

    def __init__(self, num_workers: int, depth: int):
        self.num_workers = int(num_workers)
        if self.num_workers < 1 or depth < self.num_workers:
            raise ValueError("Conveyor needs a positive queue slot for every worker")
        ctx = multiprocessing.get_context("fork")
        self.queues = [ctx.Queue(maxsize=max(1, int(depth) // self.num_workers))
                       for _ in range(self.num_workers)]
        # Only the feeder uses this queue, and only for the one descriptor it
        # already owns when a checkpoint pause arrives.  It is never a source
        # of worker work and therefore cannot bypass ordered assignment.
        self.held = [ctx.Queue() for _ in range(self.num_workers)]

    def worker_queue(self, worker_id: int):
        return self.queues[worker_id]

    def put_held_for_checkpoint(self, descriptor: BatchDescriptor) -> None:
        self.frontier.put(self, descriptor, timeout=0, capture_only=True)

    def put_restored(self, item, timeout: float) -> None:
        self.held[item[0] % self.num_workers].put(item, timeout=timeout)

    def put(self, item, timeout: float, *, capture_only: bool = False) -> None:
        if isinstance(item, BatchDescriptor):
            if capture_only:
                raise ValueError("A capture-only descriptor must have a sequence")
            self.frontier.put(self, item, timeout)
            return
        if capture_only:
            self.held[item[0] % self.num_workers].put(item)
            return
        self.worker_queue(item[0] % self.num_workers).put(item, timeout=timeout)

    def drain(self, timeout_s: float):
        """Drain dealt descriptors; sentinels prove each producer flushed."""
        queued = []
        deadline = time.monotonic() + timeout_s

        def remaining():
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Streaming descriptor queues did not flush")
            return left

        for worker, q in enumerate(self.queues):
            held = self.held[worker]
            held.put(_FLUSH)
            while True:
                item = held.get(timeout=remaining())
                if isinstance(item, str) and item == _FLUSH:
                    break
                queued.append(item)
            while True:
                try:
                    q.put(_FLUSH, timeout=min(0.05, remaining()))
                    break
                except _queue.Full:
                    queued.append(q.get(timeout=remaining()))
            while True:
                item = q.get(timeout=remaining())
                if isinstance(item, str) and item == _FLUSH:
                    break
                queued.append(item)
        queued.sort(key=lambda item: item[0])
        return queued

    def restore(self, items) -> None:
        for item in items:
            self.put_restored(item, timeout=30.0)

    def discard(self) -> None:
        for q in [*self.queues, *self.held]:
            q.cancel_join_thread()


def capture_rng() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def copy_stream_state(state: dict) -> dict:
    return {
        "consecutive_bad_batches": int(state["consecutive_bad_batches"]),
        "pending": list(state["pending"]),
        "refill_attempts": int(state["refill_attempts"]),
    }


def _scheduler_digest(checkpoint: dict) -> str:
    if not isinstance(checkpoint, dict) \
            or checkpoint.get("format") != "x2robot.scheduler.training_checkpoint" \
            or checkpoint.get("version") != 1:
        raise ValueError("Conveyor requires an exact scheduler checkpoint")
    encoded = json.dumps(checkpoint, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StreamingConveyor:
    def __init__(self, dataset, *, num_workers: int, queue_depth: int):
        self.dataset = dataset
        self.num_workers = int(num_workers)
        self.frontier = DescriptorFrontier()
        self.router = DescriptorRouter(num_workers, queue_depth)
        ctx = multiprocessing.get_context("fork")
        self.pause = ctx.Event()
        self.resume_event = ctx.Event()
        # A forked worker must never read descriptors published for its
        # replacement. PyTorch may let an old fetch finish before its stop
        # signal, so process shutdown alone is not a routing barrier.
        self.routing_generation = ctx.Value("q", 0, lock=False)
        self.resume_event.set()
        self.pause_events = ctx.Queue()
        self.worker_ready = ctx.Queue()
        self.results = ctx.Queue()
        self._ready = deque()
        self._active: Optional[StreamOutcome] = None
        self._active_batches = deque()
        self._raw = []
        self._pending_raw = []
        self._restored_counts = [0] * self.num_workers
        self._feeder_resumed = False
        self._iterator = None
        self._started = False
        self._received_sequence = 0
        self._worker_offset = 0
        self._workers = {}
        self._capturing = False
        self._captured = False
        self._broken_checkpoint = None
        # The scheduler is quiesced by a caller-owned callback. Remember that
        # ownership so a late capture failure can release both sides together.
        self._checkpoint_service = None
        self._capture_complete = False

    def attach(self, dataset) -> None:
        if dataset is not self.dataset:
            raise ValueError("Conveyor attached to a different dataset")
        dataset._desc_q = self.router
        self.router.frontier = self.frontier
        dataset._conveyor = self

    def _validate_training_checkpoint(self, saved: dict,
                                      scheduler_checkpoint: dict):
        if self._iterator is not None or self._ready or self._received_sequence:
            raise RuntimeError("Conveyor restore requires a new loader")
        if not isinstance(saved, dict) or saved.get("format") != CHECKPOINT_FORMAT \
                or saved.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported or incompatible conveyor checkpoint")
        expected_workers = max(1, int(self.loader.num_workers))
        if saved.get("num_workers") != expected_workers:
            raise ValueError("Conveyor checkpoint worker count is incompatible")
        if saved.get("scheduler_sha256") != _scheduler_digest(scheduler_checkpoint):
            raise ValueError("Conveyor and scheduler checkpoints do not match")
        events = deque(saved["events"])
        descriptors = list(saved["descriptors"])
        received = _nonnegative_sequence(
            saved["received_sequence"], "Conveyor received sequence is invalid")
        following = _nonnegative_sequence(
            saved["next_sequence"], "Conveyor next sequence is invalid")
        if following < received \
                or [item[0] for item in descriptors] != list(range(received, following)):
            raise ValueError("Conveyor descriptor frontier is inconsistent")
        if any(not isinstance(event, StreamOutcome)
               or not 0 <= event.worker_id < self.num_workers
               or event.worker_id != event.sequence % self.num_workers
               or not 0 <= event.sequence < received for event in events):
            raise ValueError("Conveyor replay outcomes are inconsistent")
        event_sequences = [event.sequence for event in events]
        if event_sequences and event_sequences != list(range(
                event_sequences[0], received)):
            raise ValueError("Conveyor replay outcomes are not an ordered suffix")
        rebound = []
        for item in descriptors:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ValueError("Conveyor raw descriptor is invalid")
            sequence, descriptor, remaining = item
            if not isinstance(descriptor, BatchDescriptor):
                raise ValueError("Conveyor raw descriptor is invalid")
            rebound.append((sequence, BatchDescriptor(
                samples=descriptor.samples,
                deal_until=time.monotonic() + _nonnegative_remaining(remaining),
                is_pack=descriptor.is_pack)))
        workers = {int(worker): copy.deepcopy(value)
                   for worker, value in saved["workers"].items()}
        if set(workers) != set(range(self.num_workers)):
            raise ValueError("Conveyor worker states are incomplete")
        for value in workers.values():
            copy_stream_state(value["state"])
        # Trainer preflight includes client identity and lease compatibility;
        # restore performs the same checks before committing any client state.
        self.dataset._client.validate_training_checkpoint(
            saved["client"], scheduler_checkpoint)
        # Compatibility checks have no client, scheduler, feeder or RNG side
        # effects. Commit only after the checkpoint owner's preflight succeeds.
        return events, rebound, workers, received, following

    def validate_training_checkpoint(self, saved: dict,
                                     scheduler_checkpoint: dict) -> None:
        self._validate_training_checkpoint(saved, scheduler_checkpoint)

    def restore(self, saved: dict, scheduler_checkpoint: dict) -> None:
        events, rebound, workers, received, following = \
            self._validate_training_checkpoint(saved, scheduler_checkpoint)
        self.dataset._client.restore_training_checkpoint(
            saved["client"], scheduler_checkpoint)
        self.frontier = DescriptorFrontier(following)
        self.router.frontier = self.frontier
        self._received_sequence = received
        self._worker_offset = received % self.num_workers
        self._ready = events
        self._workers = workers
        self._raw = []
        self._pending_raw = rebound
        self._restored_counts = [0] * self.num_workers
        self.dataset._stream_worker_states = {
            worker: copy.deepcopy(value["state"])
            for worker, value in workers.items()}

    def _logical_worker(self, physical_worker: int) -> int:
        return (physical_worker + self._worker_offset) % self.num_workers

    def _pause_payload(self, worker_id: int, state: dict,
                       pending_item) -> WorkerPause:
        return WorkerPause(worker_id, copy_stream_state(state), capture_rng(),
                           pending_item=pending_item)

    def _worker_source(self, worker_id: int, routing_epoch: int):
        if self.routing_generation.value != routing_epoch:
            return _RETIRED
        # A multiprocessing queue can make an item visible just after get_nowait
        # reports Empty. Wait for every restored descriptor instead of allowing
        # newer feeder descriptors to overtake that backlog.
        if self._restored_counts[worker_id]:
            self._restored_counts[worker_id] -= 1
            return self.router.held[worker_id].get()
        try:
            return self.router.held[worker_id].get_nowait()
        except _queue.Empty:
            pass
        q = self.router.worker_queue(worker_id)
        while True:
            try:
                return q.get(timeout=0.05)
            except _queue.Empty:
                if self.routing_generation.value != routing_epoch:
                    return _RETIRED
                if self.pause.is_set():
                    return None

    def iter_dataset(self, dataset):
        info = torch.utils.data.get_worker_info()
        physical_id = 0 if info is None else int(info.id)
        worker_id = self._logical_worker(physical_id)
        if info is None and self.num_workers != 1:
            raise RuntimeError("A multi-worker conveyor must run inside its DataLoader")
        state = dataset._stream_worker_states.setdefault(worker_id, {
            "consecutive_bad_batches": 0, "pending": [], "refill_attempts": 0})
        if info is None:
            dataset._stream_worker_rngs.setdefault(worker_id, capture_rng())
        else:
            self.worker_ready.put(
                (worker_id, self._restored_counts[worker_id]))
        pending_item = None
        routing_epoch = self.routing_generation.value
        while not dataset._stop.is_set():
            if self.pause.is_set() and \
                    self.routing_generation.value == routing_epoch:
                payload = self._pause_payload(worker_id, state, pending_item)
                # A yielded outcome has completed materialization and credit.
                # Advancing the DataLoader after this acknowledgement transfers
                # that outcome to ordered decoded replay; it is never raw again.
                dataset._credit_q.put(CreditFlush(
                    dataset._checkpoint_epoch.value, worker_id))
                if info is None:
                    self._workers[worker_id] = {
                        "state": payload.state, "rng": payload.rng}
                    # The old single-process iterator is discarded at capture.
                    # Returning releases the generator suspended at its last
                    # result instead of waiting for resume inside next().
                    return
                self.pause_events.put(payload)
                while self.pause.is_set() and not dataset._stop.is_set():
                    self.resume_event.wait(0.05)
                # Capture drained this item into the raw frontier and resume
                # requeued it; do not also keep a worker-local copy.
                pending_item = None
                continue
            if pending_item is not None:
                if self.routing_generation.value != routing_epoch:
                    raise RuntimeError(
                        "Retired worker still owns an undrained descriptor")
                item, pending_item = pending_item, None
            else:
                item = self._worker_source(worker_id, routing_epoch)
            if item == _RETIRED:
                return
            if item is None or (isinstance(item, str) and item == _FLUSH):
                continue
            if self.pause.is_set():
                pending_item = item
                continue
            last_item = item
            if info is None:
                dataset._stream_worker_last_items[worker_id] = item
            sequence, descriptor = item
            outcome = dataset._process_stream_descriptor(descriptor, state)
            outcome.sequence = sequence
            outcome.worker_id = worker_id
            outcome.rng = capture_rng()
            if info is None:
                dataset._stream_worker_rngs[worker_id] = copy.deepcopy(outcome.rng)
            # Ordinary DataLoader result delivery preserves (idx, data)
            # ordering with in_order=True.  A separate result queue would
            # bypass that contract and leave the iterator starving.
            yield outcome

    def _receive(self, outcome: StreamOutcome) -> None:
        if not isinstance(outcome, StreamOutcome):
            raise RuntimeError("Conveyor received a non-outcome object")
        if outcome.sequence != self._received_sequence:
            raise RuntimeError(
                f"Ordered conveyor expected descriptor {self._received_sequence}, "
                f"received {outcome.sequence}")
        self._ready.append(outcome)
        self._received_sequence += 1

    def _prepare_worker_restore(self, workers) -> None:
        if not workers:
            return
        if self.num_workers == 1 and self.loader.num_workers == 0:
            return
        original = self._base_worker_init_fn

        def initialize(physical_id):
            if original is not None:
                original(physical_id)
            logical_id = self._logical_worker(physical_id)
            worker = workers.get(logical_id)
            if worker is not None:
                restore_rng(worker["rng"])

        self.loader.worker_init_fn = initialize

    def _await_new_workers(self) -> None:
        """Do not publish restored descriptors to retiring DataLoader workers.

        The public iterator returns before multiprocessing workers necessarily
        finish initialization. The feeder stays paused through this bounded
        rendezvous, then the parent queues the restored backlog.
        """
        count = int(self.loader.num_workers)
        if count == 0:
            return
        ready = {}
        deadline = time.monotonic() + self.loader._checkpoint_timeout_s
        while len(ready) < count:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Replacement streaming workers did not start")
            marker = self.worker_ready.get(timeout=left)
            if not isinstance(marker, tuple) or len(marker) != 2:
                raise RuntimeError("Invalid replacement-worker readiness marker")
            worker, restored = marker
            if not isinstance(worker, int) or isinstance(worker, bool) \
                    or not 0 <= worker < count or worker in ready \
                    or not isinstance(restored, int) or isinstance(restored, bool) \
                    or restored < 0:
                raise RuntimeError("Invalid replacement-worker readiness marker")
            ready[worker] = restored
        expected = [0] * count
        for item in self._pending_raw:
            expected[item[0] % count] += 1
        if [ready.get(worker) for worker in range(count)] != expected:
            raise RuntimeError(
                "Replacement workers did not inherit the restored backlog")

    def _ensure_iterator(self):
        if self._iterator is None:
            workers, self._workers = self._workers, {}
            self._prepare_worker_restore(workers)
            # Fork copies this accounting into each replacement worker. Updating
            # it after DataLoader construction only changes the parent's copy.
            for item in self._pending_raw:
                self._restored_counts[item[0] % self.num_workers] += 1
            self._iterator = super(StreamingConveyorLoader, self.loader).__iter__()
            self._await_new_workers()
            raw, self._pending_raw = self._pending_raw, []
            self.router.restore(raw)
            if self.num_workers == 1 and self.loader.num_workers == 0 and workers:
                restore_rng(workers[0]["rng"])
            if not self._captured:
                self.pause.clear()
                self.resume_event.set()
                self.dataset.resume_feeder_after_checkpoint()
                self._feeder_resumed = True
            # Capture constructs its initial iterator while already paused. Do
            # not briefly resume and immediately pause the same feeder again.
            self._captured = False
        return self._iterator

    def iter_consumer(self):
        self._ensure_iterator()
        while True:
            if self._captured:
                raise RuntimeError("A captured conveyor must resume before training iteration")
            if self._ready:
                self._active = self._ready.popleft()
                self._active_batches = deque(self._active.batches)
            while self._active_batches:
                yield self._active_batches.popleft()
            if self._active is not None:
                self._active = None
                continue
            self._receive(next(self._ensure_iterator()))

    def _freeze_active(self) -> None:
        if self._active is not None and self._active_batches:
            # Only this outcome's unconsumed batches belong in its replay.
            # Other decoded outcomes remain independent and retain their
            # descriptor order, including empty outcomes skipped by the reader.
            remainder = dataclasses.replace(
                self._active, batches=list(self._active_batches))
            position = len(self._ready)
            while position and self._ready[position - 1].sequence > remainder.sequence:
                position -= 1
            self._ready.insert(position, remainder)
        self._active = None
        self._active_batches = deque()

    def _acknowledge_workers(self, timeout_s: float, following: int,
                             queued=None):
        if queued is None:
            queued = self.router.drain(timeout_s)
        seen = set()
        pending = []
        raw_count = len(queued)
        deadline = time.monotonic() + timeout_s
        waiting_pause = None

        def record(paused):
            nonlocal raw_count
            if not isinstance(paused, WorkerPause) \
                    or paused.worker_id in seen \
                    or not 0 <= paused.worker_id < self.num_workers:
                raise RuntimeError("Invalid worker checkpoint acknowledgement")
            seen.add(paused.worker_id)
            self._workers[paused.worker_id] = {
                "state": paused.state, "rng": paused.rng}
            if paused.pending_item is not None:
                pending.append(paused.pending_item)
                raw_count += 1

        # The feeder is already frozen. Drain its public queues before waiting
        # for outcomes: descriptors not accepted by a paused DataLoader must be
        # raw replay, not results we wait forever to receive. A worker's held
        # descriptor also belongs to raw replay and reduces the decoded suffix.
        while len(seen) < self.num_workers \
                or self._received_sequence < following - raw_count:
            # Both frontiers must settle, in either publication order. Waiting
            # for every acknowledgement before receiving results deadlocks a
            # worker suspended at ``yield outcome``; stopping at acknowledgements
            # alone can strand that outcome in the discarded DataLoader.
            while True:
                try:
                    paused = (self.pause_events.get_nowait()
                              if waiting_pause is None else waiting_pause)
                    waiting_pause = None
                except _queue.Empty:
                    break
                record(paused)
            if time.monotonic() >= deadline:
                raise TimeoutError("Streaming workers did not acknowledge checkpoint")
            try:
                waiting_pause = self.pause_events.get(
                    timeout=min(0.05, max(0.0, deadline - time.monotonic())))
            except _queue.Empty:
                # Advancing the public iterator releases a worker suspended at
                # ``yield outcome``. The next acknowledgement must then arrive
                # without asking that paused worker for another descriptor.
                if self._received_sequence < following - raw_count:
                    self._receive(next(self._iterator))
        outstanding = following - raw_count
        while self._received_sequence < outstanding:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Ordered streaming results did not reach the checkpoint frontier")
            self._receive(next(self._iterator))
        if self._received_sequence != outstanding:
            raise RuntimeError("Conveyor received beyond the frozen frontier")
        return pending, queued

    def capture(self, scheduler_checkpoint: Optional[dict] = None, *,
                scheduler_capture=None, timeout_s: float = 60.0) -> dict:
        if self._capturing or self.pause.is_set():
            raise RuntimeError("Conveyor checkpoint capture is already in progress")
        if (scheduler_checkpoint is None) == (scheduler_capture is None):
            raise ValueError("Provide one exact scheduler checkpoint or capture callback")
        self._capturing = True
        self._captured = True
        raw_committed = False
        try:
            self._ensure_iterator()
            self._feeder_resumed = False
            self.pause.set()
            self.resume_event.clear()
            self.dataset.begin_checkpoint_capture()
            # Stop new descriptor dispatch before advancing worker results.
            # The capture-only channel handles a feeder blocked by a full queue.
            self.dataset.pause_feeder_for_checkpoint(timeout_s=timeout_s)
            following = self.frontier.next_sequence
            if self.loader.num_workers > 0:
                # A paused DataLoader has not accepted any descriptors before
                # its first next(), so only per-worker pause acknowledgements
                # and the feeder's held queue need draining in that case.
                queued = ([] if following == 0
                          else self.router.drain(timeout_s))
                pending, queued = self._acknowledge_workers(
                    timeout_s, following, queued=queued)
            else:
                pending = []
                # Main-process credits precede this marker in the same queue.
                self.dataset._credit_q.put(CreditFlush(
                    self.dataset._checkpoint_epoch.value, 0))
                # No descriptor is accepted by another worker in the main-process
                # path. Once the worker returns, all public queues are frozen.
                queued = self.router.drain(timeout_s)
            raw = sorted([*pending, *queued], key=lambda item: item[0])
            if [item[0] for item in raw] != list(range(
                    following - len(raw), following)):
                raise RuntimeError("Conveyor raw descriptors are not the ordered suffix")
            processed = following - len(raw)
            self._freeze_active()
            if processed != self._received_sequence:
                raise RuntimeError("Conveyor decoded and raw frontiers do not meet")
            # Preserve recovery state before report/scheduler validation can
            # reject the capture. Resume must never lose drained descriptors.
            self._raw = raw
            raw_committed = True
            event_sequences = [event.sequence for event in self._ready]
            if event_sequences and event_sequences != list(range(
                    event_sequences[0], processed)):
                raise RuntimeError("Conveyor completed results are not an ordered suffix")
            if self.loader.num_workers == 0 and 0 not in self._workers:
                if 0 in self.dataset._stream_worker_states:
                    self._workers[0] = {
                        "state": copy_stream_state(
                            self.dataset._stream_worker_states[0]),
                        "rng": copy.deepcopy(
                            self.dataset._stream_worker_rngs[0]),
                    }
                elif processed == 0:
                    self._workers[0] = {
                        "state": {"consecutive_bad_batches": 0,
                                  "pending": [], "refill_attempts": 0},
                        "rng": capture_rng(),
                    }
                else:
                    raise RuntimeError("The single-worker stream has not started")
            # No feeder report or client-book mutation is permitted after the
            # final credit barriers.  The scheduler callback therefore sees
            # exactly the cumulative consumption in the client capture.
            self.dataset.pause_checkpoint_reports(timeout_s=timeout_s)
            self.dataset._client.report(force=True)
            if scheduler_capture is not None:
                scheduler_checkpoint = scheduler_capture()
            # In-memory scheduler captures use integer IDs; JSON transport
            # turns those keys into strings. Both describe the same frontier.
            consumed = {int(lid): int(value) for lid, value in
                        scheduler_checkpoint["state"]["lease_consumed"].items()}
            for lease_id, book in self.dataset._client._books.items():
                reported = consumed.get(int(lease_id))
                if reported is None and (
                        book.done == book.acked == 0
                        or book.final_acked and book.acked == book.size
                        and book.dealt + book.purged == book.size):
                    continue
                if reported is None or int(reported) != book.acked \
                        or book.done != book.acked:
                    raise ValueError(
                        "Scheduler and client consumption frontiers do not match")
            digest = _scheduler_digest(scheduler_checkpoint)
            client = self.dataset._client.training_checkpoint_state(
                scheduler_checkpoint)
            result = {
                "scheduler": copy.deepcopy(scheduler_checkpoint),
                "conveyor": {
                "format": CHECKPOINT_FORMAT,
                "version": CHECKPOINT_VERSION,
                "scheduler_sha256": digest,
                "num_workers": self.num_workers,
                "next_sequence": following,
                "received_sequence": processed,
                "events": list(self._ready),
                "descriptors": [
                    (sequence, descriptor, max(0.0, descriptor.deal_until
                                               - time.monotonic()))
                    for sequence, descriptor in raw],
                "workers": {str(worker): {
                    "state": value["state"], "rng": value["rng"]}
                            for worker, value in self._workers.items()},
                "client": client,
                },
            }
            # A successful capture remains frozen through model/optimizer
            # serialization. Its caller explicitly resumes after publication;
            # only failed captures use the recovery path below.
            self._feeder_resumed = True
            self._capture_complete = True
            return result
        finally:
            self._capturing = False
            if not raw_committed:
                # Worker/queue acknowledgements may be partial. Those descriptors
                # cannot be made live again with exactly-once semantics. Keep the
                # feeder paused and require recovery from an external checkpoint.
                self._broken_checkpoint = (
                    "Capture failed before committing its raw descriptor frontier")
            elif self.pause.is_set() and not self._feeder_resumed:
                # A committed frontier is still complete and resumable, but
                # feeder and scheduler must never be released independently.
                self._release_failed_capture()

    def _release_failed_capture(self) -> None:
        service = self._checkpoint_service
        if not self.pause.is_set() and (
                service is None or service._checkpoint_quiesce is None):
            return
        # A builder-restored conveyor is not paused itself, but its captured
        # scheduler and feeder remain frozen until this shared owner releases
        # them. Conveyor.resume() alone is the pause-idempotent operation.
        if service is None and not self.dataset.feeder_checkpoint_ready():
            return
        if service is not None and service._checkpoint_quiesce is not None:
            service.resume_after_checkpoint()
        self.dataset.resume_feeder_after_checkpoint()
        # Releasing only the two external owners would leave this consumer
        # paused forever after a committed late-capture or disk failure.
        self.resume()

    def resume_training_checkpoint_after_save(self) -> None:
        """Release only after the checkpoint owner has published successfully."""
        if not self._capture_complete:
            if self.pause.is_set() and self._broken_checkpoint is None:
                self._release_failed_capture()
            return
        self._release_failed_capture()
        self._capture_complete = False

    def resume(self) -> None:
        if self._broken_checkpoint is not None:
            raise RuntimeError(self._broken_checkpoint)
        if not self.pause.is_set():
            return
        # Retire the old routing generation before letting workers leave their
        # pause. No descriptor is published until replacement workers are ready.
        self.routing_generation.value += 1
        self.pause.clear()
        self.resume_event.set()
        self._iterator = None
        gc.collect()
        for worker, value in self._workers.items():
            self.dataset._stream_worker_states[worker] = copy.deepcopy(value["state"])
            self.dataset._stream_worker_rngs[worker] = copy.deepcopy(value["rng"])
        self._worker_offset = self._received_sequence % self.num_workers
        raw, self._raw = self._raw, []
        self._pending_raw = raw
        self._captured = False
        self.dataset._stream_worker_rngs.clear()
        self.dataset._stream_worker_last_items.clear()
        # Keep the feeder paused until _ensure_iterator has discarded the old
        # DataLoader. Waking its old workers before shutdown lets them consume
        # new descriptors whose results are then lost with that iterator.
        self._feeder_resumed = False

    def discard(self) -> None:
        # Dropping the public iterator reference triggers DataLoader's normal
        # worker cleanup; no private worker/task bookkeeping is manipulated.
        self._iterator = None
        self._active = None
        self._active_batches = deque()
        self._ready.clear()
        self._raw = []
        gc.collect()
        self.router.discard()
        self.pause_events.cancel_join_thread()
        self.worker_ready.cancel_join_thread()
        self.results.cancel_join_thread()


class StreamingConveyorLoader(torch.utils.data.DataLoader):
    """Ordered DataLoader with an explicit streaming checkpoint frontier."""

    def __init__(self, dataset, *, steps: int = 1000,
                 checkpoint_timeout_s: float = 60.0, **kwargs):
        num_workers = int(kwargs.get("num_workers", 0))
        if not kwargs.get("in_order", True):
            raise ValueError("Exact streaming replay requires in_order=True")
        if num_workers > 0 and kwargs.get("persistent_workers", False):
            raise ValueError("Conveyor restore requires persistent_workers=False")
        if kwargs.get("batch_size") is not None \
                or kwargs.get("collate_fn") is not None:
            raise ValueError(
                "Conveyor outcomes are already collated; batch_size and collate_fn must be None")
        kwargs["batch_size"] = None
        kwargs["collate_fn"] = None
        self.conveyor = StreamingConveyor(
            dataset, num_workers=max(1, num_workers),
            queue_depth=int(getattr(dataset, "_descriptor_queue_depth", 8)))
        self.conveyor.loader = self
        self.conveyor._base_worker_init_fn = kwargs.get("worker_init_fn")
        self._steps = int(steps)
        self._checkpoint_timeout_s = float(checkpoint_timeout_s)
        dataset.start(conveyor=self.conveyor, paused=True)
        if num_workers > 0:
            kwargs.setdefault("timeout", checkpoint_timeout_s)
        super().__init__(dataset, **kwargs)

    def __len__(self):
        return self._steps

    def __iter__(self):
        for batch in self.conveyor.iter_consumer():
            if isinstance(batch, dict):
                # One scheduler pack is one requested training unit. Decoded
                # replay must not overwrite a producer's explicit size.
                batch.setdefault("_requested_batch_size", 1)
            yield batch

    def capture_training_checkpoint(self, scheduler_checkpoint: Optional[dict] = None,
                                    *, scheduler_capture=None,
                                    timeout_s: float = 60.0,
                                    world_size: Optional[int] = None) -> dict:
        # Distributed callers must go through the coordinated owner. Infer the
        # initialized process group for the direct API so it cannot bypass that
        # contract merely by omitting an explicit world_size argument.
        if world_size is None:
            world_size = (torch.distributed.get_world_size()
                          if torch.distributed.is_available()
                          and torch.distributed.is_initialized() else 1)
        if int(world_size) != 1:
            raise NotImplementedError(
                "Distributed exact streaming capture requires a rank rendezvous")
        service = getattr(self.dataset, "scheduler_service", None)
        if service is None:
            raise NotImplementedError(
                "Separate-process scheduler capture requires its coordinator RPC")
        self.conveyor._checkpoint_service = service
        try:
            return self.conveyor.capture(
                scheduler_checkpoint, scheduler_capture=scheduler_capture,
                timeout_s=timeout_s)
        except BaseException:
            # A committed late failure may already have resumed both owners.
            # A partial raw frontier stays frozen and requires external recovery.
            if self.conveyor._broken_checkpoint is None \
                    and self.conveyor.pause.is_set():
                self.conveyor._release_failed_capture()
            raise

    def _training_checkpoint_payload(self, saved, scheduler_checkpoint,
                                     training_checkpoint):
        directory = (training_checkpoint if training_checkpoint is not None else
                     getattr(self.dataset, "training_checkpoint_payload", None))
        if (saved is None) != (scheduler_checkpoint is None):
            raise ValueError("Both conveyor and scheduler payloads are required")
        if saved is None:
            if not directory:
                raise ValueError("An exact training checkpoint payload is required")
            from .checkpoint_io import load_streaming_training_checkpoint
            _, payload = load_streaming_training_checkpoint(
                directory, dataset_identity=self._checkpoint_dataset_identity())
            saved = payload["conveyor"]
            scheduler_checkpoint = payload["scheduler"]
        return saved, scheduler_checkpoint

    def validate_training_checkpoint(self, saved: Optional[dict] = None,
                                     scheduler_checkpoint: Optional[dict] = None, *,
                                     training_checkpoint: Optional[str] = None) -> None:
        saved, scheduler_checkpoint = self._training_checkpoint_payload(
            saved, scheduler_checkpoint, training_checkpoint)
        self.conveyor.validate_training_checkpoint(saved, scheduler_checkpoint)

    def restore_training_checkpoint(self, saved: Optional[dict] = None,
                                    scheduler_checkpoint: Optional[dict] = None, *,
                                    training_checkpoint: Optional[str] = None) -> None:
        """Restore a committed exact payload before the paused feeder deals.

        The embedded factory has already restored the scheduler from the same
        directory. Every rank must still restore its own conveyor before any
        scheduler/feeder resume; this method only performs the local half.
        """
        directory = (training_checkpoint if training_checkpoint is not None else
                     getattr(self.dataset, "training_checkpoint_payload", None))
        saved, scheduler_checkpoint = self._training_checkpoint_payload(
            saved, scheduler_checkpoint, directory)
        self.conveyor.restore(saved, scheduler_checkpoint)

    def resume_after_checkpoint(self) -> None:
        """Release the feeder after the scheduler owner has resumed it.

        Nonzero ranks need the checkpoint coordinator's rendezvous here: a
        local scheduler handle alone cannot prove that leases are accepted.
        """
        self.conveyor.resume()

    def shutdown(self) -> None:
        self.conveyor.discard()
        self.dataset.shutdown()

    def _checkpoint_dataset_identity(self) -> str:
        service = getattr(self.dataset, "scheduler_service", None)
        if service is None:
            identity = getattr(
                self.dataset, "training_checkpoint_identity", None)
            if identity:
                return identity
            raise NotImplementedError(
                "Exact streaming capture requires its embedded scheduler")
        anchor_mode = ("event" if getattr(
            self.dataset.window_strategy, "single_anchor", False) else "frame")
        return service._manifest.fingerprint() + "|anchors=" + anchor_mode

    def capture_training_checkpoint_for_save(self, directory: str, *,
                                             world_size: int,
                                             rank: int = 0,
                                             timeout_s: float = 60.0) -> str:
        """Freeze this rank and durably save its exact streaming state.

        The caller owns publication of the whole model/optimizer checkpoint.
        This streaming sub-manifest alone does not authorize training resume.
        world_size == 1 keeps the embedded single-owner path; a larger world
        uses the per-rank coordinator below.
        """
        if int(world_size) == 1:
            if int(rank) != 0:
                raise ValueError("single-rank capture must run on rank zero")
            return self._capture_training_checkpoint_for_save_single(
                directory, timeout_s=timeout_s)
        return self._capture_training_checkpoint_for_save_distributed(
            directory, world_size=int(world_size), rank=int(rank),
            timeout_s=timeout_s)

    def _capture_training_checkpoint_for_save_single(
            self, directory: str, *, timeout_s: float) -> str:
        service = getattr(self.dataset, "scheduler_service", None)
        if service is None:
            raise NotImplementedError(
                "Separate-process scheduler capture requires its coordinator RPC")

        def capture():
            service.quiesce_for_checkpoint(timeout_s=timeout_s)
            return service.capture_training_checkpoint()

        self.conveyor._checkpoint_service = service
        try:
            payload = self.capture_training_checkpoint(
                scheduler_capture=capture, timeout_s=timeout_s)
        except BaseException:
            if self.conveyor._broken_checkpoint is None \
                    and self.conveyor.pause.is_set():
                self.conveyor._release_failed_capture()
            raise
        from .checkpoint_io import save_streaming_training_checkpoint
        try:
            return save_streaming_training_checkpoint(
                directory, service._state.snapshot_view(), payload,
                dataset_identity=self._checkpoint_dataset_identity())
        except BaseException:
            self.resume_training_checkpoint_after_save()
            raise

    def _capture_training_checkpoint_for_save_distributed(
            self, directory: str, *, world_size: int, rank: int,
            timeout_s: float) -> str:
        import json
        import os
        import shutil

        import torch.distributed as dist

        from .checkpoint_io import (
            load_scheduler_exchange, save_scheduler_exchange,
            save_streaming_training_checkpoint)
        from .scheduler.state import SchedulerState

        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError(
                "distributed exact streaming capture requires an initialized process group")
        if int(dist.get_world_size()) != world_size or int(dist.get_rank()) != rank:
            raise RuntimeError("rank/world_size mismatch during streaming capture")
        service = getattr(self.dataset, "scheduler_service", None)
        if rank == 0 and service is None:
            raise NotImplementedError(
                "rank zero must own the embedded scheduler")
        exchange = os.path.join(
            os.path.dirname(os.path.abspath(directory)), ".streaming-exchange")

        def barrier():
            dist.barrier()

        def scheduler_capture():
            # The capture callback runs only after this rank paused its feeder,
            # workers and reports. Wait for every rank to reach that frontier
            # before the owner quiesces the scheduler; otherwise a slower rank
            # can still lease or report against a quiescent service.
            barrier()
            if rank == 0:
                service.quiesce_for_checkpoint(timeout_s=timeout_s)
                checkpoint = service.capture_training_checkpoint()
                if os.path.isdir(exchange):
                    shutil.rmtree(exchange)
                save_scheduler_exchange(
                    exchange, service._state.snapshot_view(), checkpoint)
                barrier()
                return checkpoint
            barrier()
            _base, checkpoint = load_scheduler_exchange(exchange)
            return checkpoint

        self.conveyor._checkpoint_service = service
        try:
            payload = self.conveyor.capture(
                scheduler_capture=scheduler_capture, timeout_s=timeout_s)
        except BaseException:
            if self.conveyor._broken_checkpoint is None \
                    and self.conveyor.pause.is_set():
                self.conveyor._release_failed_capture()
            raise
        try:
            if rank == 0:
                save_streaming_training_checkpoint(
                    directory, service._state.snapshot_view(), payload,
                    dataset_identity=self._checkpoint_dataset_identity())
            barrier()
            if rank != 0:
                base = SchedulerState.load(
                    os.path.join(directory, "scheduler-base.npz"))
                with open(os.path.join(directory, "manifest.json"),
                          encoding="utf-8") as stream:
                    identity = json.load(stream)["dataset_identity"]
                save_streaming_training_checkpoint(
                    os.path.join(directory, f"rank{rank}"),
                    base.snapshot_view(), payload,
                    dataset_identity=identity)
            barrier()
        except BaseException:
            if self.conveyor._broken_checkpoint is None \
                    and self.conveyor.pause.is_set():
                self.conveyor._release_failed_capture()
            raise
        if rank == 0:
            shutil.rmtree(exchange, ignore_errors=True)
        return os.path.join(directory, "manifest.json")

    def resume_training_checkpoint_after_save(self) -> None:
        """Release the matching scheduler and conveyor exactly once."""
        self.conveyor.resume_training_checkpoint_after_save()
