"""Feeder handshake for a quiescent training-checkpoint frontier."""
import queue
import threading
import time
import types

import pytest

import x2robot_dataset_v2.streaming.dataset as dataset_module
from x2robot_dataset_v2.streaming import sampler_loop
from x2robot_dataset_v2.streaming.conveyor import (
    DescriptorFrontier, DescriptorRouter)
from x2robot_dataset_v2.streaming.dataset import X2RobotStreamingDataset
from x2robot_dataset_v2.streaming.client import BatchDescriptor, SampleSpec


class Client:
    def __init__(self):
        self.ever_connected = True
        self.http_errors = 0
        self.credits = []
        self.reports = []

    def credit(self, lease_id, n=1):
        self.credits.append((lease_id, n))

    def report(self, *, force=False):
        self.reports.append(force)
        return True


def descriptor(anchor):
    return BatchDescriptor(samples=(SampleSpec(
        ep_idx=anchor, path=f"/store/ep_{anchor}", task="pick", anchor=anchor,
        lease_id=1, meta={}),))


def test_pause_commits_held_descriptor_before_acknowledging(monkeypatch):
    desc_q = queue.Queue(maxsize=1)
    blocker = descriptor(0)
    held = descriptor(1)
    desc_q.put(blocker)
    credit_q = queue.Queue()
    stop = threading.Event()
    pause = threading.Event()
    paused = threading.Event()
    feeding = threading.Event()
    resumed = threading.Event()
    calls = []

    def feed(_client):
        calls.append(len(calls))
        if len(calls) == 1:
            feeding.set()
            return held
        resumed.set()
        stop.set()
        return None

    monkeypatch.setattr(sampler_loop, "feed_once", feed)
    client = Client()
    thread = threading.Thread(target=sampler_loop.feeder_loop, args=(
        client, desc_q, credit_q, stop), kwargs={
            "idle_sleep_s": 0.005,
            "checkpoint_pause": pause,
            "checkpoint_paused": paused,
        })
    thread.start()
    try:
        assert feeding.wait(2)
        pause.set()
        credit_q.put((1, 1))
        deadline = time.monotonic() + 2
        while client.credits != [(1, 1)] and time.monotonic() < deadline:
            time.sleep(0.005)
        assert client.credits == [(1, 1)], "ordinary credits precede pause"
        time.sleep(0.05)
        assert not paused.is_set(), "a held descriptor is not yet committed"
        assert desc_q.get_nowait() is blocker
        assert paused.wait(2), "queue space must allow the held descriptor commit"
        assert desc_q.get_nowait() is held
        credit_q.put((1, 1))
        deadline = time.monotonic() + 2
        while client.credits != [(1, 1)] and time.monotonic() < deadline:
            time.sleep(0.005)
        assert client.credits == [(1, 1)], "credits may drain while paused"
        time.sleep(0.05)
        assert len(calls) == 1, "pause must not request another lease or deal"
        pause.clear()
        assert resumed.wait(2)
    finally:
        stop.set()
        thread.join(2)
    assert not thread.is_alive()
    assert not paused.is_set(), "an exited feeder cannot claim checkpoint readiness"


def test_capture_only_commit_preserves_full_queue_held_descriptor(monkeypatch):
    router = DescriptorRouter(1, 1)
    router.frontier = DescriptorFrontier()
    blocker = descriptor(0)
    held = descriptor(1)
    router.put(blocker, timeout=1)
    stop = threading.Event()
    pause = threading.Event()
    paused = threading.Event()
    feeding = threading.Event()
    client = Client()

    def feed(_client):
        feeding.set()
        return held

    monkeypatch.setattr(sampler_loop, "feed_once", feed)
    thread = threading.Thread(target=sampler_loop.feeder_loop, args=(
        client, router, queue.Queue(), stop), kwargs={
            "idle_sleep_s": 0.005, "checkpoint_pause": pause,
            "checkpoint_paused": paused})
    thread.start()
    try:
        assert feeding.wait(2)
        pause.set()
        assert paused.wait(2), "a full worker queue must not block capture"
        assert router.frontier.next_sequence == 2
        assert router.drain(2) == [(0, blocker), (1, held)]
        assert router.frontier.next_sequence == 2, "descriptor committed once"
        restored = [(2, descriptor(2)), (3, descriptor(3))]
        router.restore(restored)
        assert router.drain(2) == restored, "overflow restoration retains order"
    finally:
        stop.set()
        thread.join(2)
        router.discard()
    assert not thread.is_alive()


def test_idle_pause_blocks_feeding_until_resumed(monkeypatch):
    desc_q = queue.Queue()
    credit_q = queue.Queue()
    stop = threading.Event()
    pause = threading.Event()
    paused = threading.Event()
    calls = []

    def feed(_client):
        calls.append(len(calls))
        return None

    monkeypatch.setattr(sampler_loop, "feed_once", feed)
    client = Client()
    thread = threading.Thread(target=sampler_loop.feeder_loop, args=(
        client, desc_q, credit_q, stop), kwargs={
            "idle_sleep_s": 0.005,
            "checkpoint_pause": pause,
            "checkpoint_paused": paused,
        })
    thread.start()
    try:
        deadline = time.monotonic() + 2
        while not calls and time.monotonic() < deadline:
            time.sleep(0.005)
        pause.set()
        assert paused.wait(2)
        count = len(calls)
        time.sleep(0.05)
        assert len(calls) == count
        pause.clear()
        deadline = time.monotonic() + 2
        while len(calls) == count and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(calls) > count
    finally:
        stop.set()
        thread.join(2)
    assert not thread.is_alive()


def test_dataset_pause_api_requires_live_acknowledgement(monkeypatch):
    monkeypatch.setattr(sampler_loop, "feed_once", lambda _client: None)
    ds = X2RobotStreamingDataset(
        scheduler_url="http://127.0.0.1:1", node_id="host:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=1,
        decoder=None, processors={}, pipeline=())
    with pytest.raises(RuntimeError, match="not running"):
        ds.pause_feeder_for_checkpoint(timeout_s=0)
    try:
        ds.start()
        ds.pause_feeder_for_checkpoint(timeout_s=2)
        assert ds.feeder_checkpoint_ready()
        ds.resume_feeder_after_checkpoint()
        assert not ds.feeder_checkpoint_ready()
    finally:
        ds.shutdown()


def test_dataset_pause_preserves_a_current_paused_acknowledgement(monkeypatch):
    monkeypatch.setattr(sampler_loop, "feed_once", lambda _client: None)
    ds = X2RobotStreamingDataset(
        scheduler_url="http://127.0.0.1:1", node_id="host:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=1,
        decoder=None, processors={}, pipeline=())
    try:
        ds.start(paused=True)
        assert ds.feeder_checkpoint_ready()
        ds.pause_feeder_for_checkpoint(timeout_s=0)
        assert ds.feeder_checkpoint_ready()
    finally:
        ds.shutdown()


def test_new_capture_epoch_discards_previous_credit_flushes(monkeypatch):
    credit_q = queue.Queue()
    stop = threading.Event()
    pause = threading.Event()
    pause.set()
    paused = threading.Event()
    flushed = threading.Event()
    epoch = types.SimpleNamespace(value=1)
    monkeypatch.setattr(sampler_loop, "feed_once", lambda _client: None)
    client = Client()
    thread = threading.Thread(target=sampler_loop.feeder_loop, args=(
        client, queue.Queue(), credit_q, stop), kwargs={
            "idle_sleep_s": 0.005, "checkpoint_pause": pause,
            "checkpoint_paused": paused, "checkpoint_credit_flushed": flushed,
            "checkpoint_credit_workers": {0, 1}, "checkpoint_epoch": epoch})
    thread.start()
    try:
        credit_q.put(sampler_loop.CreditFlush(1, 0))
        credit_q.put(sampler_loop.CreditFlush(1, 1))
        assert flushed.wait(2)
        epoch.value = 2
        flushed.clear()
        credit_q.put(sampler_loop.CreditFlush(2, 0))
        time.sleep(0.1)
        assert not flushed.is_set(), "worker zero belongs to the old epoch"
        credit_q.put(sampler_loop.CreditFlush(2, 1))
        assert flushed.wait(2)
    finally:
        stop.set()
        thread.join(2)
    assert not thread.is_alive()


def test_shutdown_does_not_hold_lock_while_joining_feeder(monkeypatch):
    monkeypatch.setattr(dataset_module, "LeaseClient", lambda **kwargs: Client())
    ds = X2RobotStreamingDataset(
        scheduler_url="http://127.0.0.1:1", node_id="host:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=1,
        decoder=None, processors={}, pipeline=())
    ds.start()
    feeder = ds._feeder
    ds.pause_feeder_for_checkpoint(timeout_s=2)
    ds.shutdown(timeout_s=2)
    assert not feeder.is_alive()
    assert ds._feeder is None
    assert ds._client.reports[-1] is True
    ds.shutdown(timeout_s=0)


def test_dataset_restart_fails_closed_while_blocked_feeder_lives(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    class BlockingQueue:
        def put(self, value, timeout=None):
            started.set()
            release.wait(2)

    monkeypatch.setattr(sampler_loop, "feed_once", lambda _client: descriptor(1))
    ds = X2RobotStreamingDataset(
        scheduler_url="http://127.0.0.1:1", node_id="host:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=1,
        decoder=None, processors={}, pipeline=())
    ds._desc_q = BlockingQueue()
    ds.start()
    feeder = ds._feeder
    assert started.wait(2)
    with pytest.raises(TimeoutError, match="did not commit"):
        ds.pause_feeder_for_checkpoint(timeout_s=0.01)
    ds.shutdown(timeout_s=0)
    assert feeder.is_alive()
    with pytest.raises(RuntimeError, match="restart is unsafe"):
        ds.start()
    assert not ds.feeder_checkpoint_ready()
    release.set()
    feeder.join(2)
    assert not feeder.is_alive()
    ds.shutdown(timeout_s=0)


def test_stale_ack_cannot_satisfy_a_different_feeder(monkeypatch):
    ds = X2RobotStreamingDataset(
        scheduler_url="http://127.0.0.1:1", node_id="host:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=1,
        decoder=None, processors={}, pipeline=())
    ds.start()
    try:
        ds.pause_feeder_for_checkpoint(timeout_s=2)
        # Simulate an acknowledgement left by an old owner.  Readiness also
        # checks the current thread identity, not just the shared event.
        ds._checkpoint_ack_owner = threading.Thread()
        assert not ds.feeder_checkpoint_ready()
    finally:
        ds.shutdown()
