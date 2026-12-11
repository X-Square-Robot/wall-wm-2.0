"""Exact feeder-client checkpoint paired with the scheduler checkpoint."""
import copy
import json
import time

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState


def make_world(*, pack=False):
    manifest = Manifest([("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(6)])])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=31, est_ep_bytes=500, lease_ttl_s=60.0)
    for _ in range(6):
        ep = state.next_ingest_candidate(0)
        assert state.on_ingested(
            ep, anchor_ranges=np.array([[0, 40]], dtype=np.int32),
            size_bytes=500, now=1000.0,
            meta={"path": f"/store/pick/ep_{ep}", "num_frames": 40,
                  "cam_mapping": {"faceImg": "left"},
                  "event_costs": [13] * 40})
    kwargs = (dict(pack_budget_frames=30, max_segments=4, queue_depth=4,
                   pack_events=2, world_size=1,
                   task_layouts=[("action", "faceImg")]) if pack else {})
    service = SchedulerService(state, manifest, None, host="127.0.0.1", port=0,
                               warmup_resident_eps=0, **kwargs)
    service.start()
    return service, state


def make_client(service, *, pack=False):
    kwargs = (dict(deal_mode="pack", pack_budget_frames=30, max_segments=4,
                   pack_class_sync=True, action_num_views=1,
                   pack_fallback_s=60.0) if pack else {})
    return LeaseClient(f"http://127.0.0.1:{service.port}", "host:0", ["pick"], [1.0],
                       batch_size=2, prefetch_anchors=12, **kwargs)


def deal(client, want=None):
    for _ in range(100):
        batch = client.try_deal(want)
        if batch is not None:
            return batch
        client.refill(want)
    raise AssertionError("synthetic client did not deal")


def capture(service):
    service.quiesce_for_checkpoint()
    return service.capture_training_checkpoint()


def test_client_checkpoint_preserves_pool_reports_and_future_batches():
    service, state = make_world()
    try:
        client = make_client(service)
        first = deal(client)
        for spec in first.samples[:1]:
            client.credit(spec.lease_id)
        assert client.report(force=True)
        scheduler = capture(service)
        saved = json.loads(json.dumps(client.training_checkpoint_state(scheduler)))
        time.sleep(0.03)
        assert saved["books"] == client.training_checkpoint_state(scheduler)["books"]
        service.resume_after_checkpoint()
        expected = deal(client)
        peer = make_client(service)
        peer.restore_training_checkpoint(saved, scheduler)
        actual = deal(peer)
        assert actual.samples == expected.samples
        assert peer._pool == client._pool
        assert peer.batches_dealt == client.batches_dealt
        for lid, book in client._books.items():
            other = peer._books[lid]
            assert (other.size, other.dealt, other.done, other.acked,
                    other.final_acked) == (book.size, book.dealt, book.done,
                                           book.acked, book.final_acked)
            assert other.deal_until > 0
        service.resume_after_checkpoint()
        peer.credit(actual.samples[0].lease_id)
        assert peer.report(force=True)
        for lid, book in peer._books.items():
            assert state._lease_consumed.get(lid, 0) == book.done
    finally:
        service.stop()


def test_client_checkpoint_preserves_pack_round_and_pool():
    service, _ = make_world(pack=True)
    try:
        client = make_client(service, pack=True)
        for _ in range(100):
            if client.sync_pack_class(can_action=True, can_video=True,
                                      pooled=client.pooled_by_class()) is not None:
                break
            client.refill()
        else:
            raise AssertionError("pack class was not decided")
        batch = deal(client, "action")
        client.mark_pack_class_used()
        assert batch.is_pack
        scheduler = capture(service)
        saved = json.loads(json.dumps(client.training_checkpoint_state(scheduler)))
        saved_round = (client._pack_ack_round, client._last_sync_round,
                       client._alloc_group, client._alloc_dry)
        expected = client.try_deal("action")
        peer = make_client(service, pack=True)
        peer.restore_training_checkpoint(saved, scheduler)
        assert (peer._pack_ack_round, peer._last_sync_round,
                peer._alloc_group, peer._alloc_dry) == saved_round
        actual = peer.try_deal("action")
        assert (actual is None) == (expected is None)
        if actual is not None:
            assert actual.samples == expected.samples
        assert peer._pool == client._pool
        assert peer._books.keys() == client._books.keys()
        for lid, book in client._books.items():
            other = peer._books[lid]
            assert (other.size, other.dealt, other.done, other.acked) == (
                book.size, book.dealt, book.done, book.acked)
    finally:
        service.stop()


def test_client_checkpoint_rejects_mismatch_without_mutation():
    service, _ = make_world()
    try:
        client = make_client(service)
        deal(client)
        scheduler = capture(service)
        saved = client.training_checkpoint_state(scheduler)
        peer = make_client(service)
        peer.batches_dealt = 1
        with pytest.raises(RuntimeError, match="unused client"):
            peer.validate_training_checkpoint(saved, scheduler)
        with pytest.raises(RuntimeError, match="unused client"):
            peer.restore_training_checkpoint(saved, scheduler)
        peer.batches_dealt = 0
        opener = peer._opener
        before = copy.deepcopy({key: value for key, value in peer.__dict__.items()
                                if key != "_opener"})
        peer.validate_training_checkpoint(saved, scheduler)
        assert peer._opener is opener
        assert {key: value for key, value in peer.__dict__.items()
                if key != "_opener"} == before
        wrong = copy.deepcopy(saved)
        wrong["books"][0]["dealt"] += 1
        with pytest.raises(ValueError, match="pool and dealt counters"):
            peer.restore_training_checkpoint(wrong, scheduler)
        assert not peer._books and not peer._pool and peer.batches_dealt == 0
        wrong = copy.deepcopy(saved)
        wrong["books"][0]["done"] = 1
        wrong["books"][0]["acked"] = 1
        with pytest.raises(ValueError, match="lease counters"):
            peer.restore_training_checkpoint(wrong, scheduler)
        assert not peer._books and not peer._pool and peer.batches_dealt == 0
        wrong = copy.deepcopy(saved)
        wrong["node_id"] = "another:0"
        wrong = copy.deepcopy(saved)
        wrong["pool"][next(iter(wrong["pool"]))][0][1] = 40
        with pytest.raises(ValueError, match="not a scheduler-issued anchor"):
            peer.restore_training_checkpoint(wrong, scheduler)
        assert not peer._books and not peer._pool and peer.batches_dealt == 0
        wrong = copy.deepcopy(saved)
        wrong["target"] = ["not-a-number"]
        with pytest.raises(ValueError):
            peer.restore_training_checkpoint(wrong, scheduler)
        assert not peer._books and not peer._pool and peer.batches_dealt == 0
        peer.restore_training_checkpoint(saved, scheduler)
        assert peer._pool
        with pytest.raises(RuntimeError, match="unused client"):
            peer.restore_training_checkpoint(saved, scheduler)
    finally:
        service.stop()


def test_client_checkpoint_rejects_wrong_episode_and_mixed_capture():
    service, _ = make_world()
    try:
        client = make_client(service)
        for _ in range(2):
            deal(client)
        scheduler = capture(service)
        saved = client.training_checkpoint_state(scheduler)
        wrong = copy.deepcopy(saved)
        source = next(iter(wrong["pool"]))
        destination = str((int(source) + 1) % 6)
        wrong["pool"][destination] = [wrong["pool"].pop(source)[0]]
        with pytest.raises(ValueError, match="not a scheduler-issued anchor"):
            make_client(service).restore_training_checkpoint(wrong, scheduler)
        wrong = copy.deepcopy(saved)
        next(iter(wrong["scheduler_leases"].values()))["deadline_remaining_s"] += 30
        with pytest.raises(ValueError, match="captures do not match"):
            make_client(service).restore_training_checkpoint(wrong, scheduler)
    finally:
        service.stop()


def test_client_checkpoint_restores_after_self_expiry(monkeypatch):
    service, _ = make_world()
    clock = [1000.0]
    monkeypatch.setattr("x2robot_dataset_v2.streaming.client.time.monotonic",
                        lambda: clock[0])
    try:
        client = make_client(service)
        deal(client)
        clock[0] += 55
        client._purge_expired(clock[0])
        assert client.expired_purged_anchors
        scheduler = capture(service)
        saved = json.loads(json.dumps(client.training_checkpoint_state(scheduler)))
        peer = make_client(service)
        peer.restore_training_checkpoint(saved, scheduler)
        assert peer._pool == client._pool
        assert {lid: book.purged for lid, book in peer._books.items()} == {
            lid: book.purged for lid, book in client._books.items()}
        assert sum(book.purged for book in peer._books.values()) > 0
    finally:
        service.stop()


def test_client_checkpoint_rejects_invalid_targets_counters_and_ages():
    service, _ = make_world()
    try:
        client = make_client(service)
        deal(client)
        scheduler = capture(service)
        saved = client.training_checkpoint_state(scheduler)
        for field, value, match in (
                ("target", [0.0], "targets"),
                ("target", [float("nan")], "targets"),
                ("want_age_s", float("nan"), "want age"),
                ("last_report_age_s", -1, "report age"),
                ("leasable", [2**80], "array counter")):
            wrong = copy.deepcopy(saved)
            wrong[field] = value
            peer = make_client(service)
            with pytest.raises(ValueError, match=match):
                peer.restore_training_checkpoint(wrong, scheduler)
            assert not peer._books and not peer._pool and peer.batches_dealt == 0
        peer = make_client(service)
        peer.restore_training_checkpoint(saved, scheduler)
        assert peer._pool
    finally:
        service.stop()


def test_delayed_lease_response_does_not_receive_a_fresh_ttl(monkeypatch):
    from x2robot_dataset_v2.streaming import client as client_module
    clock = [1100.0]
    monkeypatch.setattr(client_module.time, "monotonic", lambda: clock[0])
    client = LeaseClient("http://127.0.0.1:1", "host:0", ["pick"], [1.0],
                         batch_size=1, prefetch_anchors=1)
    response = {
        "now": 100.0,
        "_received_mono": 1000.0,
        "leases": [{"lease_id": 1, "ep_idx": 0, "path": "/store/ep_0",
                    "task": "pick", "anchors": [0], "deadline": 160.0,
                    "meta": {"path": "/store/ep_0"}}],
    }
    assert client._add_leases(response) == 1
    book = client._books[1]
    assert book.deal_until == 1100.0 and book.hard_expiry == 1100.0
    clock[0] = 1101.0
    assert client.try_deal() is None
    assert book.purged == 1
