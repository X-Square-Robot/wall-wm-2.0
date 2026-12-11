"""Exact scheduler state for a quiescent training-checkpoint boundary.

The periodic snapshot is a crash-recovery mechanism: it deliberately drops
in-flight leases and rebuilds scheduling queues.  A checkpoint that replays
already-issued batches cannot use those semantics.  This separate, opt-in
format preserves the lease and queue identities needed by that replay.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Dict, Optional

import numpy as np

from .state import EpStatus, Lease, SchedulerState

CHECKPOINT_VERSION = 1
_INT64_MAX = np.iinfo(np.int64).max


def _bounded_int(value, message: str, *, minimum: int = 0,
                 maximum: int = _INT64_MAX) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if isinstance(value, str):
        if str(number) != value:
            raise ValueError(message)
    elif number != value:
        raise ValueError(message)
    if not minimum <= number <= maximum:
        raise ValueError(message)
    return number


def _age(value, message: str):
    if value is None:
        return None
    age = float(value)
    if not math.isfinite(age) or age < 0:
        raise ValueError(message)
    return age


def _json_lease(lease: Lease) -> dict:
    return {
        "lease_id": lease.lease_id,
        "node_id": lease.node_id,
        "ep_idx": lease.ep_idx,
        "anchors": lease.anchors.tolist(),
        "issued_at": lease.issued_at,
        "deadline": lease.deadline,
    }


def capture_scheduler_checkpoint(
        state: SchedulerState, service: Any,
        *, now: Optional[float] = None) -> Dict[str, Any]:
    """Capture while the service lock is held and no HTTP/ingest step can run.

    Lease times are rebased by ``now`` rather than retained as old deadlines:
    time spent restoring a stopped job must not expire data it still pins.
    Ingestion must already be quiescent; guessing at its inflight outcomes
    would fork the scheduling sequence.
    """
    if service._checkpoint_quiesce is None:
        raise RuntimeError("Exact scheduler checkpoint requires service quiescence")
    ingest = service._ingest
    if ingest is not None and not ingest.idle():
        raise RuntimeError(
            "Exact scheduler checkpoint requires quiescent ingestion")
    if now is None:
        now = float(service._now())
    leases = []
    for lease in state._leases.values():
        item = _json_lease(lease)
        item["issued_age_s"] = max(0.0, float(now) - lease.issued_at)
        item["deadline_remaining_s"] = max(0.0, lease.deadline - float(now))
        leases.append(item)

    def remaining(value):
        return None if value is None else max(0.0, float(value) - now)

    def age(value, *, infinite=None):
        if value == float("-inf"):
            return infinite
        return None if value is None else max(0.0, now - float(value))

    return {
        "format": "x2robot.scheduler.training_checkpoint",
        "version": CHECKPOINT_VERSION,
        "state": {
            "lease_seq": state._lease_seq,
            "lease_ttl_s": state.lease_ttl_s,
            "leases": leases,
            "lease_consumed": dict(state._lease_consumed),
            "consumed_anchors": state.consumed_anchors.tolist(),
            "delivered_fresh_anchors": state.delivered_fresh_anchors,
            "delivered_repeat_anchors": state.delivered_repeat_anchors,
            "leasable": {str(task): list(pool)
                         for task, pool in state._leasable.items()},
            "resident_buckets": {
                str(task): {str(level): [list(entry) for entry in entries]
                            for level, entries in buckets.items()}
                for task, buckets in state._res_buckets.items()},
            "resident_since_age_s": np.maximum(
                0.0, float(now) - state.resident_since).tolist(),
            "resident_stamp": state._res_stamp.tolist(),
            "ttl_fifo": [{"age_s": max(0.0, float(now) - since), "ep": int(ep)}
                         for since, ep in state._ttl_fifo],
            "target_share": (None if state.target_share is None
                             else state.target_share.tolist()),
            "target_cum": (None if state._target_cum is None
                           else state._target_cum.tolist()),
            "target_n": state._target_n,
        },
        "service": {
            "target_version": service._target_version,
            "target_list": copy.deepcopy(service._target_list),
            "target_checked_age_s": age(service._target_checked_at,
                                         infinite="never"),
            "warm_at": service._warm_at is not None,
            "pack_round": service._pack_round,
            "pack_votes": copy.deepcopy(service._pack_votes),
            "pack_acks": sorted(service._pack_acks),
            "pack_decided": service._pack_decided,
            "pack_first_vote_age_s": age(service._pack_first_vote_at),
            "pack_decided_age_s": age(service._pack_decided_at),
            "pack_stall_reported": service._pack_stall_reported,
            "pack_partial_decisions": service.pack_partial_decisions,
            "pack_ack_stalls": service.pack_ack_stalls,
        },
    }


def restore_scheduler_checkpoint(
        state: SchedulerState, service: Any, checkpoint: Dict[str, Any],
        *, now: Optional[float] = None) -> None:
    """Restore before starting scheduler threads, under the service lock.

    The periodic ``snapshot_view`` must already have been loaded.  No lease
    is dropped or converted to RESIDENT in this exact format.
    """
    if not isinstance(checkpoint, dict) \
            or checkpoint.get("format") != "x2robot.scheduler.training_checkpoint" \
            or checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported exact scheduler training checkpoint")
    if service._httpd is not None or service._threads:
        raise RuntimeError("Exact scheduler restore must precede service.start()")
    saved = checkpoint["state"]
    transient = checkpoint["service"]
    if now is None:
        now = float(service._now())
    # Build everything locally first.  A rejected payload must leave both the
    # state and the service exactly as the marked base load constructed them.
    leases = {}
    if not math.isclose(float(saved["lease_ttl_s"]), state.lease_ttl_s):
        raise ValueError("Checkpoint lease TTL does not match its marked base")
    for item in saved["leases"]:
        anchors = [_bounded_int(anchor, "Checkpoint lease anchor is invalid",
                                maximum=np.iinfo(np.int32).max)
                   for anchor in item["anchors"]]
        lease = Lease(
            lease_id=_bounded_int(item["lease_id"],
                                  "Checkpoint lease IDs must be positive and unique",
                                  minimum=1),
            node_id=str(item["node_id"]),
            ep_idx=_bounded_int(item["ep_idx"],
                                "Checkpoint lease references an unknown episode",
                                maximum=state.n_eps - 1),
            anchors=np.asarray(anchors, dtype=np.int32),
            issued_at=float(now) - _age(item["issued_age_s"],
                                       "Checkpoint lease timing is inconsistent"),
            deadline=float(now) + _age(item["deadline_remaining_s"],
                                       "Checkpoint lease timing is inconsistent"),
        )
        if lease.lease_id < 1 or lease.lease_id in leases:
            raise ValueError("Checkpoint lease IDs must be positive and unique")
        if not math.isfinite(lease.issued_at) \
                or not math.isfinite(lease.deadline) \
                or lease.issued_at > now \
                or lease.deadline < lease.issued_at \
                or not math.isclose(lease.deadline - lease.issued_at,
                                    state.lease_ttl_s):
            raise ValueError("Checkpoint lease timing is inconsistent")
        if not 0 <= lease.ep_idx < state.n_eps:
            raise ValueError("Checkpoint lease references an unknown episode")
        used = state._used_anchors.get(lease.ep_idx)
        if used is None or lease.anchors.ndim != 1 or lease.anchors.size == 0 \
                or np.unique(lease.anchors).size != lease.anchors.size \
                or not np.isin(lease.anchors, used).all():
            raise ValueError("Checkpoint lease anchors were not issued to its episode")
        leases[lease.lease_id] = lease
    lease_consumed = {_bounded_int(key, "Checkpoint report has an invalid lease ID"):
                      _bounded_int(value, "Checkpoint cumulative report is invalid")
                      for key, value in saved["lease_consumed"].items()}
    if any(lid not in leases or not 0 <= n <= leases[lid].anchors.size
           for lid, n in lease_consumed.items()):
        raise ValueError("Checkpoint cumulative report is out of bounds")
    lease_seq = int(saved["lease_seq"])
    if lease_seq < 0 or lease_seq < max([*leases, *lease_consumed], default=0):
        raise ValueError("Checkpoint lease sequence would reuse a lease ID")
    lease_refs = {}
    for lease in leases.values():
        ep = lease.ep_idx
        lease_refs[ep] = lease_refs.get(ep, 0) + 1
        if state.status[ep] != EpStatus.LEASED:
            raise ValueError("Checkpoint lease does not match its episode status")
    for ep in np.nonzero(state.status == EpStatus.LEASED)[0]:
        if int(ep) not in lease_refs:
            raise ValueError("Checkpoint LEASED episode has no lease")
    leasable = {int(task): deque(int(ep) for ep in eps)
                for task, eps in saved["leasable"].items()}
    if set(leasable) != set(range(state.n_tasks)):
        raise ValueError("Checkpoint task queues do not match the scheduler")
    for task, pool in leasable.items():
        if len(pool) != len(set(pool)):
            raise ValueError("Checkpoint task queue contains duplicate episodes")
        for ep in pool:
            if not 0 <= ep < state.n_eps or int(state.task_of[ep]) != task:
                raise ValueError("Checkpoint task queue has an invalid episode")
            if state.status[ep] not in (EpStatus.RESIDENT, EpStatus.LEASED) \
                    or (state.status[ep] == EpStatus.LEASED
                        and not state.shared_leases):
                raise ValueError("Checkpoint task queue violates lease exclusivity")
        eligible = ((state.status == EpStatus.RESIDENT)
                    | ((state.status == EpStatus.LEASED) & state.shared_leases))
        if state.shared_leases:
            # Exhausted shared episodes leave rotation at issue and are not
            # reinserted when their last lease is released.
            eligible &= state.total_anchors > state.used_count
        expected = {int(ep) for ep in np.nonzero(
            (state.task_of == task) & eligible)[0]}
        if set(pool) != expected:
            raise ValueError("Checkpoint task queue does not match resident episodes")
    res_buckets = {
        int(task): {int(level): [(int(ep), int(stamp)) for ep, stamp in entries]
                    for level, entries in buckets.items()}
        for task, buckets in saved["resident_buckets"].items()}
    res_stamp = np.asarray(saved["resident_stamp"], dtype=np.int64)
    resident_age = np.asarray(saved["resident_since_age_s"], dtype=np.float64)
    resident_since = float(now) - resident_age
    if res_stamp.shape != state._res_stamp.shape \
            or resident_since.shape != state.resident_since.shape:
        raise ValueError("Checkpoint residency arrays do not match the scheduler")
    if np.any(resident_age < 0) or not np.all(np.isfinite(resident_age)):
        raise ValueError("Checkpoint resident ages must be nonnegative")
    ttl_fifo = deque()
    live_ttl_eps = []
    for entry in saved["ttl_fifo"]:
        age_s = float(entry["age_s"])
        ep = int(entry["ep"])
        if not math.isfinite(age_s) or age_s < 0 \
                or not 0 <= ep < state.n_eps \
                or state.status[ep] not in (
                    EpStatus.RESIDENT, EpStatus.LEASED):
            raise ValueError("Checkpoint residency TTL queue is inconsistent")
        if resident_age[ep] == age_s:
            live_ttl_eps.append(ep)
        ttl_fifo.append((float(now) - age_s, ep))
    active_eps = np.nonzero((state.status == EpStatus.RESIDENT)
                            | (state.status == EpStatus.LEASED))[0]
    if sorted(live_ttl_eps) != active_eps.tolist() \
            or any(ttl_fifo[i][0] > ttl_fifo[i + 1][0]
                   for i in range(len(ttl_fifo) - 1)):
        raise ValueError("Checkpoint residency TTL queue does not match residency")
    target_share = (None if saved["target_share"] is None else
                    np.asarray(saved["target_share"], dtype=np.float64))
    target_cum = (None if saved["target_cum"] is None else
                  np.asarray(saved["target_cum"], dtype=np.float64))
    target_n = float(saved["target_n"])
    if not isinstance(saved["consumed_anchors"], list) \
            or len(saved["consumed_anchors"]) != state.consumed_anchors.size:
        raise ValueError("Checkpoint delivery counters are inconsistent")
    consumed_anchors = np.asarray([
        _bounded_int(value, "Checkpoint delivery counters are inconsistent")
        for value in saved["consumed_anchors"]], dtype=np.int64)
    if np.any(consumed_anchors > state.delivered_anchors) \
            or not math.isfinite(target_n) or target_n < 0:
        raise ValueError("Checkpoint delivery counters are inconsistent")
    for target in (target_share, target_cum):
        if target is not None and (target.shape != (state.n_tasks,)
                                   or np.any(target < 0)
                                   or not np.all(np.isfinite(target))):
            raise ValueError("Checkpoint target arrays are inconsistent")
    if (target_share is None) != (target_cum is None) \
            or (target_share is not None and
                not math.isclose(float(target_share.sum()), 1.0)):
        raise ValueError("Checkpoint target arrays are inconsistent")

    delivered_fresh = _bounded_int(
        saved["delivered_fresh_anchors"], "Checkpoint delivered counters are invalid")
    delivered_repeat = _bounded_int(
        saved["delivered_repeat_anchors"], "Checkpoint delivered counters are invalid")
    target_version = int(transient["target_version"])
    target_list = copy.deepcopy(transient["target_list"])
    warm_at = now if transient["warm_at"] else None

    def restore_age(value):
        value = _age(value, "Checkpoint service age must be finite and nonnegative")
        return None if value is None else float(now) - value

    target_age = transient["target_checked_age_s"]
    target_checked_at = (float("-inf") if target_age == "never"
                         else restore_age(target_age))
    pack_round = int(transient["pack_round"])
    pack_votes = copy.deepcopy(transient["pack_votes"])
    if not isinstance(pack_votes, dict):
        raise ValueError("Checkpoint pack votes must be a mapping")
    pack_acks = set(transient["pack_acks"])
    pack_decided = transient["pack_decided"]
    pack_first_vote_at = restore_age(transient["pack_first_vote_age_s"])
    pack_decided_at = restore_age(transient["pack_decided_age_s"])
    pack_stall_reported = bool(transient["pack_stall_reported"])
    pack_partial_decisions = int(transient["pack_partial_decisions"])
    pack_ack_stalls = int(transient["pack_ack_stalls"])

    state._leases = leases
    state._lease_consumed = lease_consumed
    state._lease_seq = lease_seq
    state.consumed_anchors[:] = consumed_anchors
    state.delivered_fresh_anchors = delivered_fresh
    state.delivered_repeat_anchors = delivered_repeat
    state._lease_refs = lease_refs
    state._leasable = leasable
    state._res_buckets = res_buckets
    state._res_stamp[:] = res_stamp
    state.resident_since[:] = resident_since
    state._ttl_fifo = ttl_fifo
    state.target_share = target_share
    state._target_cum = target_cum
    state._target_n = target_n
    state.stock, state.free_stock = state.count_stock()

    service._target_version = target_version
    service._target_list = target_list
    service._warm_at = warm_at
    service._target_checked_at = target_checked_at
    service._pack_round = pack_round
    service._pack_votes = pack_votes
    service._pack_acks = pack_acks
    service._pack_decided = pack_decided
    service._pack_first_vote_at = pack_first_vote_at
    service._pack_decided_at = pack_decided_at
    service._pack_stall_reported = pack_stall_reported
    service.pack_partial_decisions = pack_partial_decisions
    service.pack_ack_stalls = pack_ack_stalls
