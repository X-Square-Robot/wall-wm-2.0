"""Small real committed payloads for trainer checkpoint seam tests."""
import numpy as np
import torch

from x2robot_dataset_v2.streaming.checkpoint_io import (
    publish_training_checkpoint, save_streaming_training_checkpoint)
from x2robot_dataset_v2.streaming.client import BatchDescriptor, SampleSpec
from x2robot_dataset_v2.streaming.conveyor import (
    CHECKPOINT_FORMAT, CHECKPOINT_VERSION, StreamOutcome, _scheduler_digest,
    capture_rng)
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState

IDENTITY = "test-manifest|anchors=frame"


def committed_training_checkpoint(directory, *, component_names=None):
    manifest = Manifest([("pick", 1.0, [f"/store/pick/ep_{i}" for i in range(4)])])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=7, est_ep_bytes=500, lease_ttl_s=100.0)
    for _ in range(4):
        episode = state.next_ingest_candidate(0)
        if not state.on_ingested(episode, anchor_ranges=np.array([[0, 40]], dtype=np.int32),
                                 size_bytes=500, now=1000.0):
            raise ValueError("Fixture could not ingest its synthetic episode")
    service = SchedulerService(state, manifest, None, warmup_resident_eps=0,
                               world_size=1, now_fn=lambda: 1000.0, lease_max_anchors=4)
    issued = service._lease({"node_id": "rank:0", "wants": {"pick": 4}})
    lease_id = issued["leases"][0]["lease_id"]
    service._report({"node_id": "rank:0", "consumed_cum": {str(lease_id): 1}})
    service.quiesce_for_checkpoint()
    scheduler = service.capture_training_checkpoint()
    spec = SampleSpec(0, "/public/example", "pick", 1, 1, {"meta": np.int64(2)})
    outcome = StreamOutcome(0, 0, [{"tensor": torch.arange(6).reshape(2, 3)}],
                            {"consecutive_bad_batches": 0,
                             "pending": [], "refill_attempts": 0}, capture_rng())
    conveyor = {
        "format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION,
        "scheduler_sha256": _scheduler_digest(scheduler), "num_workers": 1,
        "next_sequence": 1, "received_sequence": 1, "events": [outcome],
        "descriptors": [(0, BatchDescriptor((spec,), deal_until=20.5), 10.5)],
        "workers": {"0": {"state": outcome.state, "rng": outcome.rng}},
        "client": {},
    }
    directory.mkdir(parents=True, exist_ok=True)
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
            f"{name}.safetensors", f"{name}_optimizer.pt", f"{name}_scheduler.pt"))
    for name in names:
        (directory / name).write_bytes(name.encode("ascii"))
    publish_training_checkpoint(str(directory), component_names=component_names)
