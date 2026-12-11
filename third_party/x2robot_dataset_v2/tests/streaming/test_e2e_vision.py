"""Streaming end-to-end: leases -> decoder
interface -> real processors -> batch.

Real parts throughout: X2EpisodeProbe (directory discovery) -> scheduler ->
LeaseClient -> feeder -> worker -> VideoVisionProcessor (real resize /
transforms) -> MetadataProcessor -> collate.  The only fake is the decoder
backend (MockDecoder yields deterministic fake frames) — real mp4 + the
performance gate (median <= 100ms / >= 60 samples/s per node / lease P99
<= 50ms) are exercised separately with real data in the integration suite.
"""
import json
import time

import numpy as np
import pytest

from third_party.x2robot_dataset_v2.tests.conftest import MockDecoder
from x2robot_dataset_v2.processors.vision import VideoVisionProcessor
from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.dataset import X2RobotStreamingDataset
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig,
    IngestPipeline,
)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

N_EPS = 6
TOTAL = 41                      # → num_frames = 40


def make_world(tmp_path):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(N_EPS):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "faceImg.mp4").write_bytes(b"x" * 500)
        (d / f"ep_{i}.json").write_text(json.dumps({"total": TOTAL}))
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=3, est_ep_bytes=600, lease_ttl_s=60.0)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = X2EpisodeProbe(
        task_name_fn=lambda ep: manifest.task_name(
            int(manifest.task_of[ep])),
        cam_mapping={"faceImg": "face_view"})
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0))
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.05)
    svc.start()
    t0 = time.time()
    while time.time() - t0 < 10:
        if int((state.status == EpStatus.RESIDENT).sum()) >= N_EPS:
            break
        time.sleep(0.02)
    assert int((state.status == EpStatus.RESIDENT).sum()) >= N_EPS, \
        "the real probe did not make every episode resident"
    return svc, state


def test_lease_to_processor_to_batch(tmp_path):
    svc, state = make_world(tmp_path)
    ds = X2RobotStreamingDataset(
        scheduler_url=f"http://127.0.0.1:{svc.port}", node_id="testhost:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=4,
        decoder=MockDecoder(),
        processors={"vision": VideoVisionProcessor(
            resolution={"face_view": 64})},
        pipeline=("vision", "metadata"),
        is_train=False)     # eval path = pure Resize, output size deterministic
    try:
        it = iter(ds)
        t0 = time.time()
        n_batches, n_samples = 8, 0
        first = None
        for _ in range(n_batches):
            b = next(it)
            if first is None:
                first = b
            n_samples += 4
        dt = time.time() - t0
        # chain correctness: vision output = list[batch] -> list[camera] ->
        # list[frame] -> PIL Image (tensorisation happens in later
        # processors/epilogue of the production config)
        io_ = first["image_observations"]
        assert len(io_) == 4, f"batch dim should be 4, got {len(io_)}"
        img = io_[0][0][0]
        assert hasattr(img, "size"), f"expected a PIL Image, got {type(img)}"
        # resolution=64 snaps to a patch multiple (56=14x4 measured): assert
        # "bounded by the target and really shrunk", not the snapping rule
        assert max(img.size) <= 64, f"resolution cap not applied, size={img.size}"
        assert max(img.size) >= 32, f"shrunk absurdly, size={img.size}"
        # MetadataProcessor's output should be there too
        assert any("uid" in k or "frame" in k or "episode" in k
                   for k in first.keys()), list(first.keys())
        sps = n_samples / dt
        print(f"\n[streaming e2e/CI] {n_samples} samples in {dt:.2f}s "
              f"= {sps:.1f} samples/s (MockDecoder)")
        assert sps > 2.0      # loose CI floor; the hard gate runs with real data
    finally:
        ds.shutdown()
        svc.stop()


def test_probe_rejects_are_contained(tmp_path):
    """Mix in a bad episode (no metadata JSON): the probe rejects it, the rest serve as usual."""
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(N_EPS):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "faceImg.mp4").write_bytes(b"x" * 500)
        if i != 0:                                   # ep_0 has no JSON -> rejected
            (d / f"ep_{i}.json").write_text(json.dumps({"total": TOTAL}))
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=3, est_ep_bytes=600, lease_ttl_s=60.0)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = X2EpisodeProbe(task_name_fn=lambda ep: "pick",
                           cam_mapping={"faceImg": "face_view"})
    pipe = IngestPipeline(state, manifest=manifest, backend=backend,
                          probe=probe,
                          config=IngestConfig(oversize_alpha=1.0))
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.05)
    svc.start()
    try:
        t0 = time.time()
        while time.time() - t0 < 10:
            if (int((state.status == EpStatus.RESIDENT).sum()) >= N_EPS - 1
                    and int((state.status == EpStatus.REJECTED).sum()) >= 1):
                break
            time.sleep(0.02)
        assert int((state.status == EpStatus.RESIDENT).sum()) == N_EPS - 1
        assert int((state.status == EpStatus.REJECTED).sum()) == 1
    finally:
        svc.stop()
