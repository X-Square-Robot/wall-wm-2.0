"""Production builder uses the exact ordered streaming conveyor."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Keep the repository root ahead of vendored trees: prepending the streaming
# package would otherwise shadow the public ``tests`` package for spawn-based
# tests collected later in the same pytest session.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
streaming_root = str(ROOT / "third_party/x2robot_dataset_v2")
if streaming_root not in sys.path:
    sys.path.append(streaming_root)

from x2robot_dataset_v2.streaming.checkpoint_io import (
    save_streaming_training_checkpoint)
from x2robot_dataset_v2.streaming.config import _snapshot_identity
from wall_x.data.backends.x2robot_v2.build import load_x2robot_v2


def processor(data):
    return {"path": data["_episode"].path,
            "anchor": np.int64(data["_frame_local_idx"]),
            "x": np.ones(2, dtype=np.float32)}


def config(tmp_path):
    paths = []
    source = tmp_path / "src" / "store"
    for index in range(6):
        directory = source / f"pick/ep_{index}"
        directory.mkdir(parents=True)
        (directory / "leftImg.mp4").write_bytes(b"x" * 500)
        (directory / f"ep_{index}.json").write_text(json.dumps({"total": 41}))
        paths.append(str(directory))
    path = tmp_path / "streaming.yml"
    path.write_text(
        "dataset:\n"
        "  dataset_type: streaming\n"
        "  sampler: {batch_size: 1}\n"
        "  processors: {stub: {}}\n"
        "  streaming:\n"
        "    episode_type: domain_a\n"
        "    tasks:\n"
        "      - {name: pick, ratio: 1.0, paths: " + json.dumps(paths) + "}\n"
        "    buffer:\n"
        "      backend: posix\n"
        "      size_bytes: 100000\n"
        "      est_ep_bytes: 600\n"
        "      src_root: " + str(source) + "\n"
        "      buffer_dir: " + str(tmp_path / "buf") + "\n"
        "    scheduler: {port: 0, ingest_interval_s: 0.05, probe_workers: 0, oversize_alpha: 1.0}\n"
        "    cam_mapping: {leftImg: left}\n")
    return {"data": {"dataset_config_path": str(path), "num_workers": 0,
                     "streaming_in_order": True, "build_val_dataset": False},
            "hyperparams": {"batch_size_per_gpu": 1}}


def stop(wrapper, loader):
    if loader is not None:
        loader.shutdown()
    if wrapper is not None and wrapper._v2_dataset.scheduler_service is not None:
        wrapper._v2_dataset.scheduler_service.stop()


def test_builder_restores_exact_successor_and_batch_accounting(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    cfg = config(tmp_path)
    wrapper, loader, steps = load_x2robot_v2(cfg, rank=0, world_size=1)
    ds = wrapper._v2_dataset
    ds._processors["stub"] = processor
    ds._pipeline_order = ("stub",)
    svc = ds.scheduler_service
    try:
        assert type(loader).__name__ == "StreamingConveyorLoader"
        iterator = iter(loader)
        [next(iterator) for _ in range(3)]

        def capture():
            svc.quiesce_for_checkpoint(timeout_s=10)
            return svc.capture_training_checkpoint()

        saved = loader.capture_training_checkpoint(
            scheduler_capture=capture, timeout_s=10)
        directory = tmp_path / "exact"
        save_streaming_training_checkpoint(
            str(directory), svc._state.snapshot_view(), saved,
            dataset_identity=_snapshot_identity(svc._manifest, "frame"))
        svc.resume_after_checkpoint()
        loader.resume_after_checkpoint()
        expected = next(iterator)
        assert expected["_requested_batch_size"] == 1
    finally:
        stop(wrapper, loader)

    ctx = SimpleNamespace(resume_state={"training_checkpoint": str(directory)})
    restored_wrapper, restored, _ = load_x2robot_v2(
        cfg, ctx=ctx, rank=0, world_size=1)
    ds = restored_wrapper._v2_dataset
    ds._processors["stub"] = processor
    ds._pipeline_order = ("stub",)
    try:
        assert ds.training_checkpoint_payload == str(directory)
        # Construction validates and holds the stream; its checkpoint owner
        # releases it only after model, optimizer, cursor and RNG restore.
        assert restored.dataset.scheduler_service._checkpoint_quiesce is not None
        restored.restore_training_checkpoint()
        restored.dataset.scheduler_service.resume_after_checkpoint()
        restored.resume_after_checkpoint()
        actual = next(iter(restored))
        assert actual["path"] == expected["path"]
        assert np.array_equal(actual["anchor"], expected["anchor"])
        assert np.array_equal(actual["x"], expected["x"])
        assert actual["_requested_batch_size"] == 1
    finally:
        stop(restored_wrapper, restored)


def test_builder_refuses_unordered_streaming(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    cfg = config(tmp_path)
    cfg["data"]["streaming_in_order"] = False
    wrapper = loader = None
    try:
        with pytest.raises(ValueError, match="streaming_in_order=True"):
            wrapper, loader, _ = load_x2robot_v2(cfg, rank=0, world_size=1)
    finally:
        stop(wrapper, loader)
