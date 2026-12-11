"""Exact successor replay through the real scheduler and DataLoader."""
import copy
import gc
import random

import numpy as np
import pytest
import torch

from x2robot_dataset_v2.streaming.client import BatchDescriptor, SampleSpec
from x2robot_dataset_v2.streaming.conveyor import (
    StreamOutcome, StreamingConveyorLoader, capture_rng, copy_stream_state,
    StreamingConveyor, WorkerPause)

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig, IngestPipeline, ProbeResult)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState
from x2robot_dataset_v2.streaming.dataset import X2RobotStreamingDataset


def make_world(tmp_path):
    paths = []
    source = tmp_path / "src" / "store"
    for i in range(6):
        directory = source / f"pick/ep_{i}"
        directory.mkdir(parents=True)
        (directory / "leftImg.mp4").write_bytes(b"x" * 500)
        paths.append(str(directory))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=5, est_ep_bytes=500, lease_ttl_s=60.0)
    backend = PosixBackend(str(source), str(tmp_path / "buf"))

    def probe(ep, path):
        episode = Episode(path=path, num_frames=40, st_frame=0, ed_frame=40,
                          length=40, episode_type="domain_x", task_name="pick",
                          cam_mapping={"faceImg": "left"})
        return ProbeResult(anchor_ranges=np.array([[0, 40]], dtype=np.int32),
                           meta=episode.to_dict())

    pipeline = IngestPipeline(state, backend, manifest, probe,
                              IngestConfig(oversize_alpha=1.0))
    service = SchedulerService(state, manifest, pipeline, host="127.0.0.1",
                               ingest_interval_s=0.05)
    service.start()
    import time
    deadline = time.monotonic() + 10
    from x2robot_dataset_v2.streaming.scheduler.state import EpStatus
    while int((state.status == EpStatus.RESIDENT).sum()) < 6 \
            and time.monotonic() < deadline:
        time.sleep(0.01)
    return service, state


def make_ds(service, *, batch=1, depth=8, **kwargs):
    return X2RobotStreamingDataset(
        scheduler_url=f"http://127.0.0.1:{service.port}", node_id="testhost:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=batch,
        descriptor_queue_depth=depth, decoder=None,
        pipeline=("stub",), **kwargs)


def rng_processor(data):
    return {
        "path": data["_episode"].path,
        "anchor": np.int64(data["_frame_local_idx"]),
        "seed": np.int64(data["_tagged_idx"]),
        "random": np.array([random.random(), float(np.random.random()),
                            float(torch.rand(()))], dtype=np.float64),
    }


def make_loader(svc, *, workers=0, processor=rng_processor, depth=8, batch=1, **kw):
    ds = make_ds(svc, batch=batch, depth=depth,
                 processors={"stub": processor}, **kw)
    kwargs = {"num_workers": workers, "in_order": True,
              "checkpoint_timeout_s": 10}
    if workers:
        kwargs["prefetch_factor"] = 1
    loader = StreamingConveyorLoader(ds, **kwargs)
    ds.scheduler_service = svc
    return ds, loader


def take(iterator, count):
    return [next(iterator) for _ in range(count)]


def assert_same(actual, expected):
    assert actual["path"] == expected["path"]
    for key in ("anchor", "seed", "random"):
        assert np.array_equal(actual[key], expected[key]), key


def capture_scheduler(service):
    def capture():
        service.quiesce_for_checkpoint(timeout_s=10)
        return service.capture_training_checkpoint()
    return capture


def restore_scheduler(service, state, saved, tmp_path, name, *, base=None):
    if base is None:
        path = tmp_path / f"marked-base-{name}.npz"
        SchedulerState.write_snapshot(state.snapshot_view(), str(path),
                                      training_checkpoint=True)
        base = SchedulerState.load(str(path))
    restored = base
    pipeline = IngestPipeline(
        restored, service._ingest._backend, service._manifest,
        service._ingest._probe, service._ingest._cfg)
    candidate = SchedulerService(
        restored, service._manifest, pipeline, host="127.0.0.1",
        ingest_interval_s=0.05, warmup_resident_eps=0)
    candidate.restore_training_checkpoint(saved)
    return candidate


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_restores_exact_successor_and_rng(tmp_path, workers):
    svc, state = make_world(tmp_path)
    loader = None
    services = [svc]
    try:
        _, loader = make_loader(svc, workers=workers, batch=workers or 1)
        it = iter(loader)
        take(it, 12)
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        checkpoint = json_roundtrip(saved)
        comparison_svc = restore_scheduler(
            svc, state, checkpoint["scheduler"], tmp_path, "comparison")
        services.append(comparison_svc)
        # The control is the uninterrupted scheduler and conveyor, not another
        # restore of the same checkpoint.
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        expected = take(it, 4)
        loader.shutdown()
        del it
        loader = None
        gc.collect()
        svc.stop()
        comparison_svc.start()

        _, loader = make_loader(comparison_svc, workers=workers, batch=workers or 1)
        loader.restore_training_checkpoint(checkpoint["conveyor"],
                                           checkpoint["scheduler"])
        actual = take(iter(loader), 4)
        for got, want in zip(actual, expected):
            assert_same(got, want)
    finally:
        if loader is not None:
            loader.shutdown()
        for service in services:
            service.stop()


def json_roundtrip(value):
    # Keep tensors/NumPy RNG state binary-safe while canonicalizing the JSON
    # dictionaries used by scheduler and client checkpoints.
    import json
    from dataclasses import fields, is_dataclass

    def normalize(item):
        if is_dataclass(item):
            return {"__dataclass__": type(item).__name__,
                    "fields": {field.name: normalize(getattr(item, field.name))
                               for field in fields(item)}}
        if isinstance(item, dict):
            return {str(k): normalize(v) for k, v in item.items()}
        if isinstance(item, tuple):
            return {"__tuple__": [normalize(v) for v in item]}
        if isinstance(item, list):
            return [normalize(v) for v in item]
        if isinstance(item, np.ndarray):
            return {"__ndarray__": item.tolist(), "dtype": str(item.dtype)}
        if isinstance(item, torch.Tensor):
            return {"__tensor__": item.tolist(), "dtype": str(item.dtype)}
        if isinstance(item, np.generic):
            return item.item()
        return item

    def restore(item):
        if isinstance(item, dict):
            if "__ndarray__" in item:
                return np.asarray(item["__ndarray__"], dtype=item["dtype"])
            if "__tensor__" in item:
                return torch.tensor(item["__tensor__"],
                                    dtype=getattr(torch, item["dtype"].split(".")[-1]))
            if "__dataclass__" in item:
                cls = {"BatchDescriptor": BatchDescriptor,
                       "SampleSpec": SampleSpec,
                       "StreamOutcome": StreamOutcome}[item["__dataclass__"]]
                return cls(**{name: restore(value) for name, value
                              in item["fields"].items()})
            if "__tuple__" in item:
                return tuple(restore(v) for v in item["__tuple__"])
            return {k: restore(v) for k, v in item.items()}
        if isinstance(item, list):
            return [restore(v) for v in item]
        return item

    return restore(json.loads(json.dumps(normalize(value))))


def test_decoded_outcome_replays_without_materialize_or_credit(tmp_path):
    svc, state = make_world(tmp_path)
    loader = None
    services = [svc]
    try:
        _, loader = make_loader(svc)
        it = iter(loader)
        take(it, 1)
        # An ordered DataLoader result has arrived, but its training batches
        # have not been consumed. This must be a decoded, not raw, frontier.
        conveyor = loader.conveyor
        conveyor._receive(next(conveyor._ensure_iterator()))
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        checkpoint = json_roundtrip(saved)
        assert [event.sequence for event in checkpoint["conveyor"]["events"]] == [1]
        assert checkpoint["conveyor"]["descriptors"][0][0] == 2
        comparison_svc = restore_scheduler(
            svc, state, checkpoint["scheduler"], tmp_path, "decoded")
        services.append(comparison_svc)
        loader.shutdown()
        del it
        loader = None
        gc.collect()
        svc.stop()
        comparison_svc.start()

        ds, loader = make_loader(comparison_svc)
        loader.restore_training_checkpoint(
            checkpoint["conveyor"], checkpoint["scheduler"])

        def reject_replay_side_effects(*args, **kwargs):
            raise AssertionError("Decoded replay materialized data or emitted credit")

        ds._process_stream_descriptor = reject_replay_side_effects
        ds._credit_q.put = reject_replay_side_effects
        actual = take(iter(loader), 1)
        assert_same(actual[0], checkpoint["conveyor"]["events"][0].batches[0])
    finally:
        if loader is not None:
            loader.shutdown()
        for service in services:
            service.stop()


@pytest.mark.parametrize("case", ["empty", "partial"])
def test_empty_and_partially_consumed_outcomes(tmp_path, case):
    svc, state = make_world(tmp_path)
    loader = None
    services = [svc]
    try:
        ds, loader = make_loader(svc, batch=2)
        import x2robot_dataset_v2.streaming.dataset as dataset_module
        import x2robot_dataset_v2.streaming.conveyor as conveyor_module
        original = dataset_module.materialize_batch
        calls = []

        def deterministic_outcome(desc, state):
            call = len(calls)
            calls.append(call)
            for spec in desc.samples:
                ds._credit_q.put((spec.lease_id, 1))
            state["refill_attempts"] += 1
            count = (0, 1, 5, 1)[call]
            state["pending"].extend(
                {"call": call, "row": row} for row in range(count))
            batches = []
            while len(state["pending"]) >= 2:
                batches.append(state["pending"][:2])
                del state["pending"][:2]
            if batches:
                state["refill_attempts"] = 0
            return StreamOutcome(-1, -1, batches, copy_stream_state(state), {})

        ds._process_stream_descriptor = deterministic_outcome
        ds.collate_fn = lambda rows: rows
        conveyor = loader.conveyor
        if case == "empty":
            # Descriptor zero produces no training batch but advances refill.
            conveyor._receive(next(conveyor._ensure_iterator()))
            assert conveyor._ready[-1].sequence == 0
            assert conveyor._ready[-1].batches == []
            conveyor._receive(next(conveyor._ensure_iterator()))
            assert conveyor._ready[-1].sequence == 1
            assert len(conveyor._ready[-1].batches) == 0
            conveyor._receive(next(conveyor._ensure_iterator()))
            assert conveyor._ready[-1].sequence == 2
            assert len(conveyor._ready[-1].batches) == 3
            first = next(iter(loader))
            assert len(first) == 2
        else:
            # Receive descriptor two's decoded outcome without consuming its
            # batches. Its first batch combines a pending row from descriptor
            # one with a new row; expose only that first batch to the trainer.
            outcome = next(conveyor._ensure_iterator())
            while outcome.sequence != 2:
                conveyor._receive(outcome)
                outcome = next(conveyor._ensure_iterator())
            conveyor._receive(outcome)
            it = iter(loader)
            first = next(it)
            assert len(first) == 2
            assert conveyor._active.sequence == 2
            assert len(conveyor._active_batches) == 2
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        checkpoint = json_roundtrip(saved)
        assert [event.sequence for event in checkpoint["conveyor"]["events"]] == [2]
        assert len(checkpoint["conveyor"]["events"][0].batches) == 2
        assert checkpoint["conveyor"]["workers"]["0"]["state"] == \
            checkpoint["conveyor"]["events"][-1].state
        comparison_svc = restore_scheduler(
            svc, state, checkpoint["scheduler"], tmp_path, case)
        services.append(comparison_svc)
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        expected = take(iter(loader), 2)
        loader.shutdown()
        loader = None
        gc.collect()
        svc.stop()
        comparison_svc.start()

        ds, loader = make_loader(comparison_svc, batch=2)
        loader.restore_training_checkpoint(
            checkpoint["conveyor"], checkpoint["scheduler"])
        replay_calls = []
        def replay_materialize(*args, **kwargs):
            replay_calls.append(args)
            return original(*args, **kwargs)

        conveyor_module.materialize_batch = replay_materialize
        ds._process_stream_descriptor = (
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("Saved decoded outcome was rematerialized")))
        ds._credit_q.put = (
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("Saved decoded outcome emitted credit")))
        actual = take(iter(loader), 2)
        assert actual == expected
        assert not replay_calls
    finally:
        dataset_module.materialize_batch = original
        conveyor_module.materialize_batch = original
        if loader is not None:
            loader.shutdown()
        for service in services:
            service.stop()


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_durable_exact_checkpoint_restores_real_capture(tmp_path, workers):
    from x2robot_dataset_v2.streaming.checkpoint_io import (
        load_streaming_training_checkpoint, save_streaming_training_checkpoint)

    svc, state = make_world(tmp_path)
    loader = None
    services = [svc]
    try:
        _, loader = make_loader(svc, workers=workers, batch=workers or 1)
        it = iter(loader)
        take(it, 12)
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        directory = tmp_path / f"committed-{workers}"
        save_streaming_training_checkpoint(
            str(directory), state.snapshot_view(), saved,
            dataset_identity=svc._manifest.fingerprint() + "|anchors=frame")
        base, checkpoint = load_streaming_training_checkpoint(
            str(directory),
            dataset_identity=svc._manifest.fingerprint() + "|anchors=frame")
        comparison_svc = restore_scheduler(
            svc, state, checkpoint["scheduler"], tmp_path,
            f"durable-{workers}", base=base)
        services.append(comparison_svc)
        # Resume the service before releasing the feeder; disk serialization
        # must not leave a live feeder leasing from a quiescent scheduler.
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        del it
        it = iter(loader)
        expected = take(it, 4)
        loader.shutdown()
        del it
        loader = None
        gc.collect()
        svc.stop()
        comparison_svc.start()

        _, loader = make_loader(comparison_svc, workers=workers,
                                batch=workers or 1)
        loader.restore_training_checkpoint(
            checkpoint["conveyor"], checkpoint["scheduler"])
        actual = take(iter(loader), 4)
        assert len(actual) == len(expected)
        for got, want in zip(actual, expected):
            assert_same(got, want)
    finally:
        if loader is not None:
            loader.shutdown()
        for service in services:
            service.stop()


@pytest.mark.parametrize("workers", [0, 4])
def test_capture_before_first_batch_preserves_the_initial_pause(tmp_path, workers):
    svc, _ = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc, workers=workers, batch=workers or 1)
        releases = []
        original_resume = ds.resume_feeder_after_checkpoint
        def record_resume():
            releases.append(True)
            return original_resume()
        ds.resume_feeder_after_checkpoint = record_resume
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        assert releases == []
        assert saved["conveyor"]["next_sequence"] == 0
        assert saved["conveyor"]["received_sequence"] == 0
        assert saved["conveyor"]["events"] == []
        assert saved["conveyor"]["descriptors"] == []
        assert ds.feeder_checkpoint_ready()
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        assert take(iter(loader), 1)
        assert releases == [True]
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()


@pytest.mark.parametrize("workers", [0, 4])
def test_durable_save_disk_error_resumes_committed_live_frontier(
        tmp_path, workers, monkeypatch):
    from x2robot_dataset_v2.streaming import checkpoint_io

    svc, _ = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc, workers=workers, batch=workers or 1)
        ds.scheduler_service = svc
        iterator = iter(loader)
        take(iterator, 3)

        def reject_disk(*args, **kwargs):
            raise OSError("Injected streaming checkpoint disk failure")

        monkeypatch.setattr(checkpoint_io, "save_streaming_training_checkpoint",
                            reject_disk)
        with pytest.raises(OSError, match="Injected streaming"):
            loader.capture_training_checkpoint_for_save(
                str(tmp_path / "unpublished" / "streaming"),
                world_size=1, timeout_s=10)
        assert svc._checkpoint_quiesce is None
        assert loader.conveyor._broken_checkpoint is None
        assert not loader.conveyor.pause.is_set()
        assert take(iterator, 2)
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()


def test_trainer_disk_failure_releases_capture_exactly_once(tmp_path, monkeypatch):
    from wall_x.trainer.fsdp_trainer.checkpoint_io import (
        streaming_checkpoint_for_save)

    svc, _ = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc)
        iterator = iter(loader)
        take(iterator, 2)
        saved = loader.capture_training_checkpoint_for_save(
            str(tmp_path / "initial-capture"), world_size=1, timeout_s=10)
        loader.resume_training_checkpoint_after_save()
        assert take(iterator, 1)
        from x2robot_dataset_v2.streaming import checkpoint_io

        def reject_disk(*args, **kwargs):
            raise OSError("Injected Trainer streaming disk failure")
        monkeypatch.setattr(checkpoint_io, "save_streaming_training_checkpoint",
                            reject_disk)
        with pytest.raises(OSError, match="Trainer streaming disk failure"):
            with streaming_checkpoint_for_save(
                    loader=loader, directory=str(tmp_path / "disk-failure"),
                    world_size=1, rank=0, timeout_s=10):
                pass
        assert take(iterator, 1)
        monkeypatch.undo()
        # The second successful capture returns a manifest before leaving its
        # owner context; model publication is outside this focused regression.
        with streaming_checkpoint_for_save(
                loader=loader, directory=str(tmp_path / "successful-capture"),
                world_size=1, rank=0, timeout_s=10) as manifest:
            assert svc._checkpoint_quiesce is not None
            assert ds.feeder_checkpoint_ready()
        assert take(iterator, 1)

        def stale_capture():
            svc.quiesce_for_checkpoint(timeout_s=10)
            checkpoint = svc.capture_training_checkpoint()
            checkpoint["state"]["lease_consumed"] = {}
            return checkpoint

        original_capture = loader.capture_training_checkpoint

        def inject_stale_capture(*, scheduler_capture, timeout_s):
            return original_capture(
                scheduler_capture=stale_capture, timeout_s=timeout_s)

        monkeypatch.setattr(loader, "capture_training_checkpoint",
                            inject_stale_capture)
        with pytest.raises(ValueError, match="consumption frontiers"):
            with streaming_checkpoint_for_save(
                    loader=loader, directory=str(tmp_path / "late-failure"),
                    world_size=1, rank=0, timeout_s=10):
                pass
        assert svc._checkpoint_quiesce is None
        assert not ds._checkpoint_pause.is_set()
        assert not loader.conveyor.pause.is_set()
        assert loader.conveyor._broken_checkpoint is None
        assert take(iterator, 1)

        # A late capture failure before the owner context is entered must not
        # leave a live feeder issuing requests to a quiescent scheduler.
        def reject_scheduler():
            svc.quiesce_for_checkpoint(timeout_s=10)
            raise OSError("Injected scheduler capture failure")
        loader.conveyor._checkpoint_service = svc
        with pytest.raises(OSError, match="scheduler capture failure"):
            loader.conveyor.capture(
                scheduler_capture=reject_scheduler, timeout_s=10)
        assert svc._checkpoint_quiesce is None
        assert not ds._checkpoint_pause.is_set()
        assert take(iterator, 1)
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()


def test_direct_capture_rejects_distributed_and_missing_coordinator(tmp_path):
    svc, _ = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc)
        with pytest.raises(NotImplementedError, match="rank rendezvous"):
            loader.capture_training_checkpoint(
                scheduler_capture=capture_scheduler(svc), world_size=2)
        assert not loader.conveyor.pause.is_set()
        ds.scheduler_service = None
        with pytest.raises(NotImplementedError, match="coordinator RPC"):
            loader.capture_training_checkpoint(
                scheduler_capture=capture_scheduler(svc))
        assert not loader.conveyor.pause.is_set()
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()


@pytest.mark.parametrize("workers", [0, 4])
def test_resume_keeps_feeder_paused_until_new_iterator(tmp_path, workers):
    svc, _ = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc, workers=workers, batch=workers or 1)
        it = iter(loader)
        take(it, 3)
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        releases = []
        original_resume = ds.resume_feeder_after_checkpoint

        def record_resume():
            releases.append(loader.conveyor._iterator)
            return original_resume()

        ds.resume_feeder_after_checkpoint = record_resume
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        # Old DataLoader workers have not necessarily exited yet. New deals
        # before their teardown can be consumed and lost with that iterator.
        assert releases == []
        saved_raw = saved["conveyor"]["descriptors"]
        if workers:
            assert saved_raw
            assert [item[:2] for item in loader.conveyor._pending_raw] == \
                [item[:2] for item in saved_raw]
        original_await = loader.conveyor._await_new_workers
        inherited = []

        def record_inherited_backlog():
            original_await()
            inherited.extend(loader.conveyor._restored_counts)

        loader.conveyor._await_new_workers = record_inherited_backlog
        assert take(it, 2)
        assert len(releases) == 1
        assert releases[0] is not None
        assert loader.conveyor._pending_raw == []
        if workers:
            expected = [0] * workers
            for sequence, _, _ in saved_raw:
                expected[sequence % workers] += 1
            assert inherited == expected
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()


def test_client_preflight_precedes_conveyor_restore(tmp_path):
    svc, state = make_world(tmp_path)
    loader = None
    services = [svc]
    try:
        _, loader = make_loader(svc)
        iterator = iter(loader)
        take(iterator, 3)
        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture_scheduler(svc), timeout_s=10)
        checkpoint = json_roundtrip(saved)
        comparison_svc = restore_scheduler(
            svc, state, checkpoint["scheduler"], tmp_path, "client-preflight")
        services.append(comparison_svc)
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        expected = take(iterator, 2)
        loader.shutdown()
        loader = None
        svc.stop()
        comparison_svc.start()

        restored_ds, restored = make_loader(comparison_svc)
        restored.validate_training_checkpoint(
            checkpoint["conveyor"], checkpoint["scheduler"])
        # Pure validation neither restores client state nor accepts a new host.
        assert restored_ds._client.batches_dealt == 0
        assert not restored_ds._client._pool
        restored_ds._client.node_id = "different-host:0"
        with pytest.raises(ValueError, match="Client checkpoint identity"):
            restored.validate_training_checkpoint(
                checkpoint["conveyor"], checkpoint["scheduler"])
        assert restored.conveyor._iterator is None
        assert not restored.conveyor._ready
        assert not restored_ds._client._pool
        restored_ds._client.node_id = checkpoint["conveyor"]["client"]["node_id"]
        restored.restore_training_checkpoint(
            checkpoint["conveyor"], checkpoint["scheduler"])
        actual = take(iter(restored), 2)
        for got, want in zip(actual, expected):
            assert_same(got, want)
        restored.shutdown()
    finally:
        if loader is not None:
            loader.shutdown()
        for service in services:
            service.stop()


def test_acknowledged_worker_result_is_still_collected():
    from queue import Queue

    conveyor = StreamingConveyor.__new__(StreamingConveyor)
    conveyor.num_workers = 1
    conveyor.pause_events = Queue()
    conveyor.pause_events.put(WorkerPause(0, {
        "consecutive_bad_batches": 0, "pending": [], "refill_attempts": 0}, {}))
    conveyor._workers = {}
    conveyor._received_sequence = 0
    conveyor._ready = __import__("collections").deque()
    outcome = StreamOutcome(0, 0, [{"training_batch": 1}], {}, {})
    conveyor._iterator = iter([outcome])

    pending, queued = conveyor._acknowledge_workers(
        timeout_s=1, following=1, queued=[])

    assert pending == []
    assert conveyor._received_sequence == 1
    assert list(conveyor._ready) == [outcome]


def test_held_descriptor_does_not_require_an_outcome():
    from queue import Queue

    conveyor = StreamingConveyor.__new__(StreamingConveyor)
    conveyor.num_workers = 1
    conveyor.pause_events = Queue()
    conveyor.pause_events.put(WorkerPause(0, {
        "consecutive_bad_batches": 0, "pending": [], "refill_attempts": 0}, {},
        pending_item=(0, BatchDescriptor(samples=[], deal_until=1.0))))
    conveyor._workers = {}
    conveyor._received_sequence = 0
    conveyor._ready = __import__("collections").deque()
    conveyor._iterator = iter([])

    pending, queued = conveyor._acknowledge_workers(
        timeout_s=1, following=1, queued=[])

    assert [item[0] for item in pending] == [0]
    assert conveyor._received_sequence == 0
    assert not conveyor._ready


def test_incomplete_capture_fails_closed_without_releasing_feeder(tmp_path):
    svc, _ = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc, workers=1)
        it = iter(loader)
        take(it, 3)
        conveyor = loader.conveyor

        def incomplete_acknowledgement(timeout_s, following, queued=None):
            raise TimeoutError("Injected incomplete worker acknowledgement")

        conveyor._acknowledge_workers = incomplete_acknowledgement
        releases = []
        ds.resume_feeder_after_checkpoint = lambda: releases.append(True)
        with pytest.raises(TimeoutError, match="Injected incomplete"):
            loader.capture_training_checkpoint(
                scheduler_capture=capture_scheduler(svc), timeout_s=1)
        assert releases == []
        assert conveyor.pause.is_set()
        assert ds._checkpoint_pause.is_set()
        with pytest.raises(RuntimeError, match="before committing"):
            loader.resume_after_checkpoint()
        with pytest.raises(RuntimeError, match="captured"):
            next(it)
        loader.shutdown()
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()


def test_capture_rejects_credit_not_yet_reported(tmp_path):
    svc, state = make_world(tmp_path)
    loader = None
    try:
        ds, loader = make_loader(svc)
        take(iter(loader), 1)

        def stale_capture():
            # Simulate an already-quiescent scheduler captured before the
            # final worker credits; it must not be accepted as this frontier.
            svc.quiesce_for_checkpoint(timeout_s=10)
            return svc.capture_training_checkpoint()

        # The real final flush is tested by the successor test above.  Here a
        # stale capture omits the final worker consumption credits.
        scheduler = stale_capture()
        scheduler["state"]["lease_consumed"] = {}
        with pytest.raises(ValueError, match="consumption frontiers"):
            loader.capture_training_checkpoint(scheduler, timeout_s=10)
        assert svc._checkpoint_quiesce is None
        assert not ds._checkpoint_pause.is_set()
        assert not loader.conveyor.pause.is_set()
        assert loader.conveyor._broken_checkpoint is None
        # Once the complete raw frontier commits, a rejected stale capture
        # releases all three owners; this differs from a partial precommit
        # failure, which remains fail closed for external recovery.
        assert take(iter(loader), 1)
    finally:
        if loader is not None:
            loader.shutdown()
        svc.stop()
