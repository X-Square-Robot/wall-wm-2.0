"""Opt-in exact scheduler checkpoint, distinct from crash-recovery snapshots."""
import json

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.checkpoint_io import (
    EXCHANGE_PAYLOAD, load_scheduler_exchange, save_scheduler_exchange)
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState


class Clock:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value


def make_service(clock):
    manifest = Manifest([("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=7, est_ep_bytes=500, lease_ttl_s=100.0)
    for _ in range(4):
        ep = state.next_ingest_candidate(0)
        assert state.on_ingested(ep, anchor_ranges=np.array([[0, 40]], dtype=np.int32),
                                 size_bytes=500, now=clock())
    service = SchedulerService(state, manifest, None, warmup_resident_eps=0,
                               world_size=1, now_fn=clock)
    return state, service


def test_quiesce_stops_new_ingest_submissions():
    clock = Clock()
    _state, service = make_service(clock)

    class FakeIngest:
        def __init__(self):
            self.calls = []
            self.idle_calls = 0

        def idle(self):
            self.idle_calls += 1
            return self.idle_calls > 1

        def step(self, now, *, submit=True):
            self.calls.append(submit)

    fake = FakeIngest()
    service._ingest = fake
    service.quiesce_for_checkpoint(timeout_s=1)
    assert fake.calls == [False]
    assert fake.idle_calls == 2


def test_exact_checkpoint_preserves_active_leases_and_future_draws(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    issued = service._lease({"node_id": "rank:0", "wants": {"pick": 8}})["leases"]
    first_id = issued[0]["lease_id"]
    service._report({"node_id": "rank:0", "consumed_cum": {str(first_id): 1}})
    clock.value += 5
    service._pack_class({"node_id": "rank:0", "can_action": True})
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    checkpoint = json.loads(json.dumps(checkpoint))
    snapshot_path = tmp_path / "quiescent.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)

    expected = state.create_leases("rank:0", {0: 2}, now=clock())
    restored = SchedulerState.load(str(snapshot_path), now=clock() + 100)
    assert not restored._leases
    assert restored.training_checkpoint_pending
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]),
        None, warmup_resident_eps=0, world_size=1, now_fn=clock)
    clock.value += 100
    peer.restore_training_checkpoint(checkpoint)
    actual = restored.create_leases("rank:0", {0: 2}, now=clock())
    assert [(lease.ep_idx, lease.anchors.tolist()) for lease in actual] == [
        (lease.ep_idx, lease.anchors.tolist()) for lease in expected]
    assert restored._lease_seq == state._lease_seq - len(expected) + len(actual)
    assert list(restored._leasable[0]) == list(state._leasable[0])
    assert restored._lease_consumed == state._lease_consumed
    assert peer._pack_round == service._pack_round
    assert peer._pack_votes == service._pack_votes
    assert peer._pack_acks == service._pack_acks
    assert min(lease.deadline for lease in restored._leases.values()) > clock()

    remaining = max(len(lease["anchors"]) for lease in issued) - 1
    state.on_report("rank:0", {first_id: remaining + 1}, now=clock())
    restored.on_report("rank:0", {first_id: remaining + 1}, now=clock())
    assert state.consumed_anchors.tolist() == restored.consumed_anchors.tolist()
    assert (first_id in state._leases) == (first_id in restored._leases)


def test_exact_checkpoint_rejects_nonquiescent_ingestion():
    state, service = make_service(Clock())
    with pytest.raises(RuntimeError, match="not quiescent"):
        service.capture_training_checkpoint()
    service._ingest = type("Busy", (), {"idle": lambda self: False})()
    with pytest.raises(TimeoutError, match="did not quiesce"):
        service.quiesce_for_checkpoint(timeout_s=0)
    with pytest.raises(RuntimeError, match="requires quiescent ingestion"):
        service.capture_training_checkpoint()


def test_exact_checkpoint_rejects_mismatched_lease_status(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    service._lease({"node_id": "rank:0", "wants": {"pick": 1}})
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    checkpoint["state"]["leases"][0]["ep_idx"] = 99
    snapshot_path = tmp_path / "invalid.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    restored = SchedulerState.load(str(snapshot_path), now=clock())
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, now_fn=clock)
    with pytest.raises(ValueError, match="unknown episode"):
        peer.restore_training_checkpoint(checkpoint)


def test_exact_checkpoint_rejection_is_atomic_and_validates_counters(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    service._lease({"node_id": "rank:0", "wants": {"pick": 2}})
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    snapshot_path = tmp_path / "atomic.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    restored = SchedulerState.load(str(snapshot_path), now=clock())
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, now_fn=clock)
    before = restored.snapshot_view()
    service_before = {key: getattr(peer, key) for key in (
        "_target_version", "_target_list", "_target_checked_at", "_warm_at",
        "_pack_round", "_pack_votes", "_pack_acks", "_pack_decided",
        "_pack_first_vote_at", "_pack_decided_at")}

    invalid = json.loads(json.dumps(checkpoint))
    invalid["state"]["leases"].append(dict(invalid["state"]["leases"][0],
                                          lease_id=999, ep_idx=99))
    with pytest.raises(ValueError, match="unknown episode"):
        peer.restore_training_checkpoint(invalid)
    invalid = json.loads(json.dumps(checkpoint))
    invalid["service"]["pack_acks"] = [{"unhashable": True}]
    with pytest.raises(TypeError):
        peer.restore_training_checkpoint(invalid)
    after = restored.snapshot_view()
    assert set(before) == set(after)
    for key in before:
        assert np.array_equal(before[key], after[key]), key
    assert all(getattr(peer, key) == value
               for key, value in service_before.items())
    assert not restored._leases and restored.training_checkpoint_pending

    for edit, match in (
            (lambda c: c["state"].update(lease_seq=0), "reuse a lease ID"),
            (lambda c: c["state"]["lease_consumed"].update({"1": -999}),
             "cumulative report"),
            (lambda c: c["state"].update(consumed_anchors=[float("nan")]),
             "delivery counters"),
            (lambda c: c["state"].update(delivered_repeat_anchors="not-an-integer"),
             "delivered counters"),
            (lambda c: c["state"]["resident_since_age_s"].__setitem__(0, -1),
             "ages must be nonnegative"),
            (lambda c: c["state"]["ttl_fifo"][0].update(
                age_s=c["state"]["ttl_fifo"][0]["age_s"] + 1),
             "does not match residency"),
            (lambda c: c["state"]["leasable"].update({"0": [0, 1, 2, 3]}),
             "lease exclusivity")):
        invalid = json.loads(json.dumps(checkpoint))
        edit(invalid)
        with pytest.raises(ValueError, match=match):
            peer.restore_training_checkpoint(invalid)
        after = restored.snapshot_view()
        for key in before:
            assert np.array_equal(before[key], after[key]), key
        assert not restored._leases and restored.training_checkpoint_pending

    peer.restore_training_checkpoint(checkpoint)
    # An occupied port may retry restore against this same marked base.
    # Successful bind, rather than deserialization, consumes that eligibility.
    assert restored._leases and restored.training_checkpoint_pending
    leased = {lease.ep_idx for lease in restored._leases.values()}
    clock.value += 101
    evicted = restored.eviction_candidates(theta=1.0, now=clock(), ttl_s=100)
    assert set(evicted) == set(range(4)) - leased
    assert len(evicted) == len(set(evicted))
    assert all(int(restored.status[ep]) == 3 for ep in leased)


def test_exact_checkpoint_preserves_shared_lease_queue_exhaustion(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    state.set_shared_leases(True)
    issued = state.create_leases("rank:0", {0: 40}, now=clock())
    assert len(issued) == 1
    assert issued[0].anchors.size == 40
    assert issued[0].ep_idx not in state._leasable[0]
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    snapshot_path = tmp_path / "shared.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    restored = SchedulerState.load(str(snapshot_path), now=clock())
    restored.set_shared_leases(True)
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, now_fn=clock)
    peer.restore_training_checkpoint(checkpoint)
    assert list(restored._leasable[0]) == list(state._leasable[0])
    assert issued[0].ep_idx not in restored._leasable[0]


def test_exact_checkpoint_rejects_invalid_targets_and_ages(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    service._lease({"node_id": "rank:0", "wants": {"pick": 1}})
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    snapshot_path = tmp_path / "targets.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    for edit, match in (
            (lambda c: c["state"].update(target_share=[float("nan")]),
             "target arrays"),
            (lambda c: c["state"].update(target_share=[2.0]), "target arrays"),
            (lambda c: c["state"].update(target_cum=[float("inf")]),
             "target arrays"),
            (lambda c: c["service"].update(pack_first_vote_age_s=float("nan")),
             "service age")):
        restored = SchedulerState.load(str(snapshot_path), now=clock())
        peer = SchedulerService(restored, Manifest([
            ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
            warmup_resident_eps=0, now_fn=clock)
        invalid = json.loads(json.dumps(checkpoint))
        edit(invalid)
        with pytest.raises(ValueError, match=match):
            peer.restore_training_checkpoint(invalid)
        assert not restored._leases and restored.training_checkpoint_pending


def test_exact_checkpoint_preserves_int64_counters_and_rejects_overflow(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    service._lease({"node_id": "rank:0", "wants": {"pick": 1}})
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    snapshot_path = tmp_path / "integer-counters.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    checkpoint["state"]["consumed_anchors"] = [2**53 + 1]
    checkpoint["state"]["delivered_fresh_anchors"] = 2**53 + 1
    state.delivered_anchors[0] = 2**53 + 1
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    restored = SchedulerState.load(str(snapshot_path), now=clock())
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, now_fn=clock)
    peer.restore_training_checkpoint(checkpoint)
    assert restored.consumed_anchors[0] == 2**53 + 1

    restored = SchedulerState.load(str(snapshot_path), now=clock())
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, now_fn=clock)
    overflow = json.loads(json.dumps(checkpoint))
    overflow["state"]["consumed_anchors"] = [float(np.iinfo(np.int64).max)]
    with pytest.raises(ValueError, match="delivery counters"):
        peer.restore_training_checkpoint(overflow)
    assert not restored._leases


def test_exact_checkpoint_rejects_anchors_from_another_episode(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    issued = service._lease({"node_id": "rank:0", "wants": {"pick": 1}})["leases"][0]
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    moved = next(ep for ep in range(4) if ep != issued["ep_idx"])
    checkpoint["state"]["leases"][0]["ep_idx"] = moved
    state.status[:] = EpStatus.RESIDENT
    state.status[moved] = EpStatus.LEASED
    state._leasable[0] = type(state._leasable[0])(
        ep for ep in state._leasable[0] if ep != moved)
    snapshot_path = tmp_path / "wrong-episode.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    restored = SchedulerState.load(str(snapshot_path), now=clock())
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, now_fn=clock)
    with pytest.raises(ValueError, match="not issued"):
        peer.restore_training_checkpoint(checkpoint)
    assert not restored._leases and restored.training_checkpoint_pending


def test_exact_checkpoint_preserves_pack_timeout_age(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    service._world_size = 2
    service._pack_sync_timeout = 20.0
    service._task_class = np.asarray(["action"])
    service._pack_unit = lambda: 1
    service._pack_class({"node_id": "rank:0", "can_action": True})
    clock.value += 15
    service.quiesce_for_checkpoint()
    checkpoint = service.capture_training_checkpoint()
    snapshot_path = tmp_path / "timeout.npz"
    SchedulerState.write_snapshot(state.snapshot_view(), str(snapshot_path),
                                  training_checkpoint=True)
    clock.value += 5
    service.resume_after_checkpoint()
    expected = service._pack_class({"node_id": "rank:1", "can_action": True})
    assert not expected["wait"]

    restored = SchedulerState.load(str(snapshot_path), now=clock())
    peer = SchedulerService(restored, Manifest([
        ("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])]), None,
        warmup_resident_eps=0, world_size=2, pack_sync_timeout_s=20, now_fn=clock,
        task_layouts=[("action", "faceImg")])
    clock.value += 1000
    peer.restore_training_checkpoint(checkpoint)
    clock.value += 5
    peer.resume_after_checkpoint()
    actual = peer._pack_class({"node_id": "rank:1", "can_action": True})
    assert not actual["wait"]
    assert actual == expected


def test_scheduler_exchange_round_trip_and_tamper(tmp_path):
    clock = Clock()
    state, service = make_service(clock)
    service._lease({"node_id": "rank:0", "wants": {"pick": 2}})
    service.quiesce_for_checkpoint()
    checkpoint = json.loads(json.dumps(service.capture_training_checkpoint()))
    exchange = tmp_path / "exchange"
    save_scheduler_exchange(str(exchange), state.snapshot_view(), checkpoint)
    base, loaded = load_scheduler_exchange(str(exchange))
    assert base.training_checkpoint_pending
    assert json.loads(json.dumps(loaded)) == checkpoint
    payload = exchange / EXCHANGE_PAYLOAD
    tampered = bytearray(payload.read_bytes())
    tampered[-1] ^= 1
    payload.write_bytes(tampered)
    with pytest.raises(ValueError, match="verification failed"):
        load_scheduler_exchange(str(exchange))
