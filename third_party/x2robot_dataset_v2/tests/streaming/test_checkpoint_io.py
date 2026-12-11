"""Durable exact scheduler/conveyor checkpoint artifacts."""
import os


IDENTITY = "test-manifest|anchors=frame"

import numpy as np
import pytest
import torch

from x2robot_dataset_v2.streaming.checkpoint_io import (
    BASE, MANIFEST, PAYLOAD, TRAINING_COMPLETE,
    load_streaming_training_checkpoint, publish_training_checkpoint,
    save_streaming_training_checkpoint, verify_training_checkpoint_complete)
from x2robot_dataset_v2.streaming.client import BatchDescriptor, SampleSpec
from x2robot_dataset_v2.streaming.conveyor import (
    CHECKPOINT_FORMAT, CHECKPOINT_VERSION, StreamOutcome, _scheduler_digest,
    capture_rng)
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState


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
                               world_size=1, now_fn=clock, lease_max_anchors=4)
    return state, service



def payload(tmp_path):
    state, service = make_service(Clock())
    issued = service._lease({"node_id": "rank:0", "wants": {"pick": 4}})
    lease_id = issued["leases"][0]["lease_id"]
    assert len(issued["leases"][0]["anchors"]) > 1
    service._report({"node_id": "rank:0", "consumed_cum": {
        str(lease_id): 1}})
    service.quiesce_for_checkpoint()
    scheduler = service.capture_training_checkpoint()
    assert scheduler["state"]["lease_consumed"] == {lease_id: 1}
    spec = SampleSpec(0, "/public/example", "pick", 1, 1, {"meta": np.int64(2)})
    outcome = StreamOutcome(0, 0, [{"tensor": torch.arange(6).reshape(2, 3),
                                    "bfloat": torch.ones(2, dtype=torch.bfloat16),
                                    "array": np.arange(3, dtype=np.int32)}],
                            {"consecutive_bad_batches": 0,
                             "pending": [], "refill_attempts": 0}, capture_rng())
    conveyor = {"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION,
                "scheduler_sha256": _scheduler_digest(scheduler),
                "num_workers": 1, "next_sequence": 1, "received_sequence": 1,
                "events": [outcome],
                "descriptors": [(0, BatchDescriptor((spec,), deal_until=20.5), 10.5)],
                "workers": {"0": {"state": outcome.state, "rng": outcome.rng}},
                "client": {}}
    return state, scheduler, conveyor


def test_checkpoint_roundtrip_preserves_random_state(tmp_path):
    state, scheduler, conveyor = payload(tmp_path)
    rng = __import__("random").Random(1234)
    expected = rng.getstate()
    conveyor["events"][0].batches.append({"rng": rng})
    directory = tmp_path / "random-state"
    save_streaming_training_checkpoint(
        str(directory), state.snapshot_view(),
        {"scheduler": scheduler, "conveyor": conveyor},
        dataset_identity=IDENTITY)
    _base, restored = load_streaming_training_checkpoint(
        str(directory), dataset_identity=IDENTITY)
    got = restored["conveyor"]["events"][0].batches[-1]["rng"]
    assert isinstance(got, __import__("random").Random)
    assert got.getstate() == expected


def test_exact_checkpoint_roundtrip_preserves_types(tmp_path):
    state, scheduler, conveyor = payload(tmp_path)
    directory = tmp_path / "exact"
    save_streaming_training_checkpoint(str(directory), state.snapshot_view(),
                                      {"scheduler": scheduler, "conveyor": conveyor},
                                      dataset_identity=IDENTITY)
    base, restored = load_streaming_training_checkpoint(
        str(directory), dataset_identity=IDENTITY)
    assert base.training_checkpoint_pending
    assert restored["scheduler"] == scheduler
    assert restored["scheduler"]["state"]["lease_consumed"] == \
        scheduler["state"]["lease_consumed"]
    assert all(type(key) is int for key in
               restored["scheduler"]["state"]["lease_consumed"])
    restored_conveyor = restored["conveyor"]
    assert restored_conveyor["scheduler_sha256"] == conveyor["scheduler_sha256"]
    assert restored_conveyor["descriptors"][0][2] == 10.5
    assert restored_conveyor["descriptors"][0][1].samples[0].meta == {"meta": 2}
    assert isinstance(restored_conveyor["descriptors"][0][1].samples[0].meta["meta"], np.int64)
    event = restored_conveyor["events"][0]
    assert torch.equal(event.batches[0]["tensor"], conveyor["events"][0].batches[0]["tensor"])
    assert torch.equal(event.batches[0]["bfloat"], conveyor["events"][0].batches[0]["bfloat"])
    assert np.array_equal(event.batches[0]["array"], conveyor["events"][0].batches[0]["array"])
    assert torch.equal(event.rng["torch"], conveyor["events"][0].rng["torch"])
    assert np.array_equal(event.rng["numpy"][1], conveyor["events"][0].rng["numpy"][1])


def test_checkpoint_rejects_missing_commit_and_modified_artifacts(tmp_path):
    state, scheduler, conveyor = payload(tmp_path)
    directory = tmp_path / "exact"
    save_streaming_training_checkpoint(str(directory), state.snapshot_view(),
                                      {"scheduler": scheduler, "conveyor": conveyor},
                                      dataset_identity=IDENTITY)
    manifest = directory / MANIFEST
    original = manifest.read_bytes()
    manifest.unlink()
    with pytest.raises(FileNotFoundError):
        load_streaming_training_checkpoint(str(directory), dataset_identity=IDENTITY)
    manifest.write_bytes(original)
    with pytest.raises(ValueError, match="another dataset or anchor mode"):
        load_streaming_training_checkpoint(
            str(directory), dataset_identity="changed|anchors=event")
    with (directory / PAYLOAD).open("ab") as stream:
        stream.write(b"uncommitted")
    with pytest.raises(ValueError, match="artifact verification"):
        load_streaming_training_checkpoint(str(directory), dataset_identity=IDENTITY)
    with pytest.raises(FileExistsError):
        save_streaming_training_checkpoint(
            str(directory), state.snapshot_view(),
            {"scheduler": scheduler, "conveyor": conveyor},
            dataset_identity=IDENTITY)


@pytest.mark.parametrize("key", [np.int64(1), (1,)])
def test_checkpoint_rejects_unsupported_dictionary_keys(tmp_path, key):
    state, scheduler, conveyor = payload(tmp_path)
    directory = tmp_path / "bad-key"
    conveyor["client"] = {key: "not supported"}
    with pytest.raises(ValueError, match="Unsupported checkpoint dictionary key"):
        save_streaming_training_checkpoint(
            str(directory), state.snapshot_view(),
            {"scheduler": scheduler, "conveyor": conveyor},
            dataset_identity=IDENTITY)
    assert not directory.exists()


def test_failed_save_does_not_publish_a_checkpoint(tmp_path):
    state, scheduler, conveyor = payload(tmp_path)
    directory = tmp_path / "failed"
    conveyor["events"][0].batches.append(object())
    with pytest.raises(TypeError, match="Unsupported checkpoint value"):
        save_streaming_training_checkpoint(
            str(directory), state.snapshot_view(),
            {"scheduler": scheduler, "conveyor": conveyor},
            dataset_identity=IDENTITY)
    assert not directory.exists()


def complete_training_checkpoint(tmp_path, *, component_names=None):
    state, scheduler, conveyor = payload(tmp_path)
    directory = tmp_path / "training"
    directory.mkdir()
    save_streaming_training_checkpoint(
        str(directory / "streaming"), state.snapshot_view(),
        {"scheduler": scheduler, "conveyor": conveyor}, dataset_identity=IDENTITY)
    for name in ("config.yml", "seed.pth", "global_step.pth",
                 "current_epoch.pth", "world_size.pth", "rng_state_rank_0.pt"):
        (directory / name).write_bytes(name.encode("ascii"))
    if component_names is None:
        names = ("model.safetensors", "optimizer.pt", "scheduler.pt")
    else:
        names = ("components.json", "sampling.json", "data_rank_0.pt")
        names += tuple(part for name in component_names for part in (
            f"{name}.safetensors", f"{name}_optimizer.pt",
            f"{name}_scheduler.pt"))
    for name in names:
        (directory / name).write_bytes(name.encode("ascii"))
    return directory


@pytest.mark.parametrize("component_names", [None, ("student", "fake")])
def test_training_completion_binds_every_training_file(tmp_path, component_names):
    directory = complete_training_checkpoint(
        tmp_path, component_names=component_names)
    marker = publish_training_checkpoint(
        str(directory), component_names=component_names)
    verify_training_checkpoint_complete(str(directory))
    assert (directory / TRAINING_COMPLETE).samefile(marker)


@pytest.mark.parametrize("damage", [
    "marker", "manifest", "model", "optimizer", "rng", "extra", "symlink", "truncate"])
def test_training_completion_rejects_uncommitted_or_damaged_files(tmp_path, damage):
    directory = complete_training_checkpoint(tmp_path)
    publish_training_checkpoint(str(directory))
    if damage == "marker":
        (directory / TRAINING_COMPLETE).unlink()
    elif damage == "manifest":
        (directory / "streaming" / MANIFEST).unlink()
    elif damage == "model":
        (directory / "model.safetensors").write_bytes(b"substituted")
    elif damage == "optimizer":
        (directory / "optimizer.pt").unlink()
    elif damage == "rng":
        (directory / "rng_state_rank_0.pt").write_bytes(b"different RNG")
    elif damage == "extra":
        (directory / "uncommitted.pt").write_bytes(b"extra")
    elif damage == "symlink":
        (directory / "linked.pt").symlink_to(directory / "optimizer.pt")
    else:
        with (directory / "model.safetensors").open("ab") as stream:
            stream.truncate(1)
    with pytest.raises(ValueError):
        verify_training_checkpoint_complete(str(directory))


def test_training_completion_requires_all_named_component_files(tmp_path):
    directory = complete_training_checkpoint(tmp_path, component_names=("student",))
    (directory / "student_optimizer.pt").unlink()
    with pytest.raises(ValueError, match="omits required files"):
        publish_training_checkpoint(str(directory), component_names=("student",))
    assert not (directory / TRAINING_COMPLETE).exists()
