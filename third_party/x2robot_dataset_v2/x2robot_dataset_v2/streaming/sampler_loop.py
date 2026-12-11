"""The two halves of the streaming sampling loop: main-process feeder +
whole-batch materialisation in the worker.

Pure functions for unit testing; wired up by dataset.py.  Process/thread
topology (per rank):

    main process                          DataLoader worker process (fork)
    ┌──────────────────────────┐          ┌─────────────────────────┐
    │ feeder thread (sole owner)│ desc_q   │ __iter__:               │
    │  LeaseClient.refill/deal ├─────────→│  take descriptor →       │
    │  credit ← credit_q        │←─────────┤  whole-batch _materialize│
    │  report (async, batched)  │ credit_q │  → collate; credit back  │
    └──────────────────────────┘          └─────────────────────────┘

- desc_q is bounded: natural backpressure — no new leases while the pool's
  work is not dealt out
- credit flows back once the worker finished (good or bad sample); the
  feeder alone sends reports (the client has no threads and is not
  thread-safe; the feeder is its sole owner — see client.py)
- requires the fork start method (Linux default): mp.Queues are inherited
  into workers by fork
"""
from __future__ import annotations

import bisect
import dataclasses
import logging
import os
import queue as _queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from x2robot_dataset_v2.streaming.client import BatchDescriptor, LeaseClient
from x2robot_dataset_v2.streaming.probe import ranges_to_indices

__all__ = ["stable_seed", "feeder_loop", "materialize_batch",
           "StreamingSource"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CreditFlush:
    """Epoch-tagged worker marker on the consumption-credit queue."""
    epoch: int
    worker_id: int


def _rewrite_to_local_pool(ep, pool):
    """Rewrite ``episode.path`` (source dir) to its buffer_dir copy so ALL
    path-based reads (mp4 decode + report/instruction/meta JSON) hit the
    job-private local SSD pool instead of shared JFS. ``ensure`` already copied
    the whole episode directory. Falls back to the source path if the local
    copy is not present (e.g. evicted between lease and read), so a miss slows
    down rather than fails.
    """
    src_root, buf_root = pool
    ap = os.path.abspath(ep.path)
    if not (ap + os.sep).startswith(src_root + os.sep):
        return ep
    local = os.path.join(buf_root, os.path.relpath(ap, src_root))
    if os.path.isdir(local):
        return dataclasses.replace(ep, path=local)
    return ep


def _episode_from_event(event: Dict[str, Any]):
    """A lease-meta sub-episode dict back to an Episode (``_nsf_ranges`` ->
    ``no_static_frames``)."""
    from x2robot_dataset_v2.common.episode import Episode
    ev = dict(event)
    nsf_ranges = ev.pop("_nsf_ranges", None)
    if nsf_ranges is not None:
        ev["no_static_frames"] = ranges_to_indices(nsf_ranges)
    return Episode.from_dict(ev)


def stable_seed(ep_idx: int, anchor: int, run_seed: int,
                generation: int = 0) -> int:
    """(episode, anchor, run_seed[, generation]) -> deterministic tagged_idx.

    Stable across runs/processes (no built-in hash(): it depends on
    PYTHONHASHSEED); splitmix-style mixing so neighbouring (ep, anchor)
    don't yield correlated seeds.

    ``generation``: under oversampling the same (ep, anchor) is
    re-issued across generations; mixing it in gives the second pass a
    different augmentation/caption draw.  Generation 0 is bit-identical to
    the old signature."""
    x = (ep_idx * 0x9E3779B97F4A7C15
         + anchor * 0xBF58476D1CE4E5B9
         + run_seed * 0x94D049BB133111EB
         + generation * 0xD6E8FEB86659FD93) & 0x7FFFFFFFFFFFFFFF
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & 0x7FFFFFFFFFFFFFFF
    x ^= x >> 27
    return int(x)


class StreamingSource:
    """Lightweight source shim required by the _materialize contract (its
    docstring explicitly allows one).

    Per-source processor overrides are an indexed-path config feature; the
    streaming path uses the global processors, except a source-level
    ``processors: {action: null}``: names listed in
    lease meta.processors_disabled are skipped here."""

    __slots__ = ("name", "source_type", "_disabled")

    def __init__(self, name: str, source_type: str,
                 disabled: Sequence[str] = ()):
        self.name = name
        self.source_type = source_type
        self._disabled = frozenset(disabled)

    def resolve_processor(self, name: str, global_fallback: Any = None) -> Any:
        if name in self._disabled:
            return None
        return global_fallback


def feed_once(client: LeaseClient) -> Optional[BatchDescriptor]:
    """One feeder decision: a batch, or None after asking for work (the
    caller backs off briefly).

    vga packs agree on the action/video class across ranks first: each rank
    votes the classes it can serve, the scheduler picks one.  No batch ->
    ask for work (HTTP failures are swallowed and counted by the client).
    A rank that cannot deal the decided class for pack_fallback_s deals a
    pack of any class for the round instead: every rank still deals one
    pack per round (skipping the round would leave it a pack behind for the
    rest of the run), and the round completes for the others.
    Shared with the simulator so it drives the same logic."""
    want = None
    if getattr(client, "pack_class_sync", False) and client.deal_mode == "pack":
        avail = client.available_classes()
        if not avail:
            client.refill()
            return None
        want = client.sync_pack_class(
            can_action=("action" in avail), can_video=("video" in avail),
            pooled=client.pooled_by_class())
        if want is None:
            client.refill()
            return None
    b = client.try_deal(want_class=want)
    overdue = want is not None and client.pack_class_overdue()
    if b is None and overdue:
        b = client.try_deal()
        if b is not None:
            client.note_pack_fallback(want, b)
    if b is not None:
        if want is not None:
            client.mark_pack_class_used()
        return b
    client.refill(want_class=client.fallback_class(want) if overdue else want)
    return None


def feeder_loop(
    client: LeaseClient,
    desc_q,                        # mp.Queue[BatchDescriptor], bounded
    credit_q,                      # mp.Queue[(lease_id, n) | CreditFlush]
    stop: threading.Event,
    *,
    idle_sleep_s: float = 0.05,
    bootstrap_timeout_s: float = 5400.0,
    checkpoint_pause: Optional[threading.Event] = None,
    checkpoint_paused: Optional[threading.Event] = None,
    checkpoint_ack_owner=None,
    checkpoint_report_paused=None,
    checkpoint_credit_flushed=None,
    checkpoint_credit_workers: int = 1,
    checkpoint_epoch=None,
) -> None:
    """Main-process feeder thread: the client's sole owner.

    A checkpoint pause first commits any already dealt descriptor.  A
    subsequent report freeze atomically follows that pause handshake.  Worker
    CreditFlush markers are processed in the same ordered credit stream as
    sample consumption, so the final scheduler report includes every outcome
    that the conveyor's worker acknowledgements committed.
    """
    t0 = time.monotonic()
    paused = False
    credit_flushes = set()
    credit_epoch = None
    identity = threading.current_thread()

    def acknowledge(event, owner, ready):
        if owner is None:
            if ready:
                event.set()
            else:
                event.clear()
            return
        with owner._checkpoint_lifecycle_lock:
            if owner._feeder is not identity:
                return
            owner._checkpoint_ack_owner = identity if ready else None
            if ready:
                event.set()
            else:
                event.clear()

    def drain_credits():
        nonlocal credit_epoch
        current_epoch = (checkpoint_epoch.value
                         if checkpoint_epoch is not None else credit_epoch)
        if current_epoch is not None and credit_epoch is None:
            credit_epoch = current_epoch
        if current_epoch is not None and current_epoch != credit_epoch:
            if current_epoch < credit_epoch:
                raise RuntimeError("Streaming credit checkpoint epoch moved backwards")
            # Arm the new epoch immediately. Waiting for its first marker would
            # let the previous epoch's complete worker set satisfy this barrier.
            credit_epoch = current_epoch
            credit_flushes.clear()
            if checkpoint_credit_flushed is not None:
                checkpoint_credit_flushed.clear()
        while True:
            try:
                credit = credit_q.get_nowait()
            except _queue.Empty:
                return
            if isinstance(credit, CreditFlush):
                if credit.epoch > credit_epoch:
                    credit_epoch = credit.epoch
                    credit_flushes.clear()
                if credit.epoch < credit_epoch:
                    continue
                credit_flushes.add(credit.worker_id)
                if checkpoint_credit_flushed is not None \
                        and credit_flushes >= checkpoint_credit_workers:
                    checkpoint_credit_flushed.set()
                continue
            lease_id, n = credit
            client.credit(lease_id, n)

    def report(*, force=False):
        if checkpoint_ack_owner is None:
            return client.report(force=force)
        # report() finishes before pause_checkpoint_reports() can acquire the
        # same lock.  There is no report/capture mutation race.
        with checkpoint_ack_owner._checkpoint_lifecycle_lock:
            if checkpoint_report_paused is not None:
                _, report_paused = checkpoint_report_paused
                if report_paused.is_set():
                    return False
            return client.report(force=force)

    while not stop.is_set():
        if (bootstrap_timeout_s > 0 and not client.ever_connected
                and time.monotonic() - t0 > bootstrap_timeout_s):
            logger.critical(
                "scheduler never answered /lease in %.0fs (%d failures) — "
                "rank0 bootstrap presumed dead; aborting this rank",
                bootstrap_timeout_s, client.http_errors)
            logging.shutdown()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(4)
        try:
            drain_credits()
            report()
            pause_requested = (
                checkpoint_pause is not None and checkpoint_pause.is_set())
            if pause_requested != paused:
                paused = pause_requested
                if checkpoint_paused is not None:
                    acknowledge(checkpoint_paused, checkpoint_ack_owner, paused)
            if paused:
                stop.wait(idle_sleep_s)
                continue
            b = feed_once(client)
            if b is not None:
                try:
                    desc_q.put(b, timeout=idle_sleep_s)
                    continue
                except _queue.Full:
                    while not stop.is_set():
                        if (checkpoint_pause is not None
                                and checkpoint_pause.is_set()
                                and hasattr(desc_q, "put_held_for_checkpoint")):
                            # Preserve the descriptor owned by this feeder
                            # without waiting for a worker to free queue space.
                            # The conveyor drains it into the raw frontier after
                            # every worker has acknowledged the pause.
                            desc_q.put_held_for_checkpoint(b)
                            break
                        try:
                            desc_q.put(b, timeout=0.2)
                            break
                        except _queue.Full:
                            drain_credits()
                            report()
                            if (checkpoint_pause is not None
                                    and checkpoint_pause.is_set()
                                    and checkpoint_paused is not None):
                                acknowledge(checkpoint_paused,
                                            checkpoint_ack_owner, False)
                    continue
            stop.wait(idle_sleep_s)
        except Exception:
            logger.exception("feeder iteration failed; backing off")
            stop.wait(0.2)
    if checkpoint_paused is not None:
        acknowledge(checkpoint_paused, checkpoint_ack_owner, False)
    client.report(force=True)                    # best-effort book flush before stopping


def materialize_batch(
    dataset,                       # X2RobotStreamingDataset (provides _materialize etc.)
    desc: BatchDescriptor,
    credit_q,
    *,
    run_seed: int,
) -> Optional[List[Dict[str, Any]]]:
    """Worker side: materialise one batch descriptor as a whole.

    Returns the list of sample dicts (for collate_fn); None when the whole
    batch is bad (the caller applies _bad_sample_all_bad_batch_policy);
    **[] for an expired batch** (skipped silently, distinct from all-bad).

    Bad samples: when ``_materialize`` returns _BadSample, **substitute a
    good sample from the same batch** (counted in
    dataset._bad_sample_substituted; the distinct-episodes structure only
    degrades on bad-data substitution — observable).
    Credit flows back good or bad: consumed = the worker no longer touches
    this episode's data (see client.py).  The indexed path's "retry another
    index" is unavailable — which frame to sample is the scheduler's
    decision, the worker may not choose (zero node autonomy)."""
    from x2robot_dataset_v2.common.episode import Episode
    from x2robot_dataset_v2.datasets.x2robot_dataset import _BadSample

    if time.monotonic() > desc.deal_until:
        # the descriptor sat in the queue / a paused worker past the lease
        # self-expiry window: the lease was released server-side and the
        # data may be evicted — drop the whole batch but still credit it
        # (anchors are burnt at issue; marking them processed lets the books
        # complete); the counter is observable.
        for spec in desc.samples:
            credit_q.put((spec.lease_id, 1))
        dataset._stale_batches_dropped = getattr(
            dataset, "_stale_batches_dropped", 0) + 1
        logger.warning("stale batch dropped (%d specs): consumption paused longer "
                       "than the lease self-expiry window (0.9xTTL)", len(desc.samples))
        return []

    good: List[Dict[str, Any]] = []
    bad = 0
    for spec in desc.samples:
        meta = dict(spec.meta or {})
        # scheduler-side dynamic fields, not Episode ctor parameters (the
        # frozen dataclass cls(**d) raises TypeError on unknown keys -> the
        # whole batch wrongly judged bad) — strip them before rebuilding
        gen = int(meta.pop("generation", 0))
        if meta.get("anchor_mode") == "event":
            # event anchors: anchor = event index, meta.events[k] is
            # the to_dict of that event's sub-Episode (no_static_frames
            # compressed for transport).  The local anchor is always 0:
            # after the single_anchor collapse iter_ed = iter_st+1 and the
            # only legal local position is 0 (same as indexed resolve)
            events = meta.get("events") or []
            if not (0 <= spec.anchor < len(events)):
                # meta/anchor mismatch (broken scheduler/probe contract)
                # counts as a bad sample, no worker crash — observable, the
                # batch goes on
                bad += 1
                dataset._bad_sample_seen += 1
                credit_q.put((spec.lease_id, 1))
                logger.error("event anchor %d out of range (E=%d) for %s",
                             spec.anchor, len(events), meta.get("path"))
                continue
            ep = _episode_from_event(events[spec.anchor])
            local_anchor = 0
        elif "events" in meta:
            # 帧锚点(indexed frame-index 模型):anchor 是该 episode 全部
            # sub-episode 锚点位拼成的一段 [0, Σ num_frames) 里的下标,
            # meta.event_offsets[k] 是第 k 条 sub-episode 的起点 —— 与
            # X2RobotFrameIndex.resolve(local) 同一口径
            events = meta.get("events") or []
            offsets = meta.get("event_offsets") or []
            k = bisect.bisect_right(offsets, spec.anchor) - 1
            if not (0 <= k < len(events)):
                bad += 1
                dataset._bad_sample_seen += 1
                credit_q.put((spec.lease_id, 1))
                logger.error("frame anchor %d has no sub-episode (offsets=%s) "
                             "for %s", spec.anchor, offsets[:8], meta.get("path"))
                continue
            ep = _episode_from_event(events[k])
            local_anchor = int(spec.anchor) - int(offsets[k])
        else:
            ep = Episode.from_dict(meta)
            local_anchor = spec.anchor
        # Local-pool read: point episode.path at the buffer_dir copy so decode
        # + JSON reads are served from the job-private local SSD (posix backend).
        _pool = getattr(dataset, "_local_pool", None)
        if _pool is not None:
            ep = _rewrite_to_local_pool(ep, _pool)
        src = StreamingSource(name=f"streaming:{spec.task}",
                              source_type=ep.source_type,
                              disabled=(spec.meta or {}).get(
                                  "processors_disabled") or ())
        out = dataset._materialize(
            ep, local_anchor,
            tagged_idx=stable_seed(spec.ep_idx, spec.anchor, run_seed,
                                   generation=gen),
            source=src)
        credit_q.put((spec.lease_id, 1))
        if isinstance(out, _BadSample):
            bad += 1
            dataset._bad_sample_seen += 1
        else:
            good.append(out)
    if not good:
        return None
    # pack semantics (same as indexed vga_packing +
    # bad_sample_tolerance): bad events are removed from the pack and the
    # rest is still a legal, shorter pack — substitution would be wrong
    # here: duplicating an event skews the sampling distribution and may
    # break the epilogue's layout-equality check.  Frame-anchor batches
    # keep round-robin substitution with good samples (batch size kept).
    if (bad and not desc.is_pack and
            getattr(dataset, '_bad_sample_partial_batch_policy', 'substitute') != 'refill'):
        dataset._bad_sample_substituted += bad
        i = 0
        while len(good) < len(desc.samples):     # round-robin substitution with good samples keeps the batch size
            good.append(good[i % len(good)])
            i += 1
    return good
