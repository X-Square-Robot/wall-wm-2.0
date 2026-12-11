"""Config factory: spec parsing + from_config dispatch + multi-rank verification.

End-to-end materialised batches are covered
by test_e2e_vision; this file verifies assembly: one YAML -> scheduler up +
clients usable on every rank + removed scheduler keys refused + resume
path + indexed dispatch unaware.
"""
import dataclasses
import json
import os
import time

import numpy as np
import pytest

from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.config import (
    _expand_sources,
    build_manifest,
    parse_streaming_spec,
)
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus

N_EPS = 6
TOTAL = 41


def make_data(tmp_path, n_eps=N_EPS):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(n_eps):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "faceImg.mp4").write_bytes(b"x" * 500)
        (d / f"ep_{i}.json").write_text(json.dumps({"total": TOTAL}))
        paths.append(str(d))
    return src, paths


def base_cfg(tmp_path, paths, **stream_extra):
    stream = {
        "tasks": [{"name": "pick", "ratio": 1.0, "paths": paths}],
        "buffer": {"backend": "posix", "size_bytes": 100_000,
                   "est_ep_bytes": 600,
                   "src_root": str(tmp_path / "src" / "store"),
                   "buffer_dir": str(tmp_path / "buf")},
        "scheduler": {"port": 0, "ingest_interval_s": 0.05,
                      "probe_workers": 0, "oversize_alpha": 1.0},
        "cam_mapping": {"faceImg": "face_view"},
        "episode_type": "domain_a",
    }
    stream.update(stream_extra)
    return {"dataset_type": "streaming",
            "sampler": {"batch_size": 4},
            "streaming": stream}


class TestSpecParsing:
    def test_frames_budget_to_ratios(self, tmp_path):
        cfg = base_cfg(tmp_path, ["/x/a"])
        cfg["streaming"]["tasks"] = [
            {"name": "a", "frames": 120_000, "paths": ["/x/a"]},
            {"name": "b", "frames": 60_000, "paths": ["/x/b"]},
        ]
        spec = parse_streaming_spec(cfg, str(tmp_path))
        assert spec.task_ratios == [2 / 3, 1 / 3]        # r = F/ΣF
        assert spec.frames_budget == {"a": 120_000, "b": 60_000}

    def test_mixed_units_rejected(self, tmp_path):
        cfg = base_cfg(tmp_path, ["/x/a"])
        cfg["streaming"]["tasks"] = [
            {"name": "a", "frames": 10, "paths": ["/x/a"]},
            {"name": "b", "ratio": 0.5, "paths": ["/x/b"]},
        ]
        with pytest.raises(ValueError, match="mixes two semantics"):
            parse_streaming_spec(cfg, str(tmp_path))

    def test_neither_unit_rejected(self, tmp_path):
        cfg = base_cfg(tmp_path, ["/x/a"])
        cfg["streaming"]["tasks"] = [{"name": "a", "paths": ["/x/a"]}]
        with pytest.raises(ValueError, match="mutually exclusive"):
            parse_streaming_spec(cfg, str(tmp_path))

    def test_paths_txt_file(self, tmp_path):
        lst = tmp_path / "pick.txt"
        lst.write_text("# comment\n/x/ep0\n\n/x/ep1\n")
        cfg = base_cfg(tmp_path, str(lst))
        spec = parse_streaming_spec(cfg, str(tmp_path))
        assert spec.task_paths[0] == ["/x/ep0", "/x/ep1"]

    def test_paths_txt_preserves_literal_dollar_braces(self, tmp_path, monkeypatch):
        monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
        paths_dir = tmp_path / "literal${UNSET_DATASET_ROOT}"
        paths_dir.mkdir()
        lst = paths_dir / "pick.txt"
        lst.write_text("/x/ep0\n")
        cfg = base_cfg(tmp_path, str(lst))
        spec = parse_streaming_spec(cfg, str(tmp_path))
        assert spec.task_paths == [["/x/ep0"]]

    def test_batch_size_from_sampler_section(self, tmp_path):
        cfg = base_cfg(tmp_path, ["/x/a"])
        assert parse_streaming_spec(cfg, str(tmp_path)).batch_size == 4
        del cfg["sampler"]
        with pytest.raises(ValueError, match="batch_size"):
            parse_streaming_spec(cfg, str(tmp_path))

    def test_manifest_dedup_via_build(self, tmp_path):
        cfg = base_cfg(tmp_path, ["/x/a", "/x/a"])
        with pytest.raises(ValueError, match="duplicate"):
            build_manifest(parse_streaming_spec(cfg, str(tmp_path)))


def stub_processor(data):
    return {"path": data["_episode"].path,
            "anchor": np.int64(data["_frame_local_idx"]),
            "x": np.ones(2, dtype=np.float32)}


class TestFromConfigDispatch:
    def test_end_to_end_posix(self, tmp_path, monkeypatch):
        """One dict config -> scheduler up -> dataset yields batches -> state/health readable."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        ds, sampler = X2RobotDataset.from_config(cfg, split="train")
        try:
            assert sampler is None
            assert type(ds).__name__ == "X2RobotStreamingDataset"
            assert ds.scheduler_service is not None      # rank0 brought the scheduler up
            assert ds.scheduler_service._state.shared_leases is False   # batch mode
            # stub pipeline (from_config had no processors -> empty parts; stub
            # them so collate doesn't hit context objects — the real parts are
            # covered by test_e2e_vision)
            ds._processors["stub"] = stub_processor
            ds._pipeline_order = ("stub",)
            state = ds.scheduler_service._state
            t0 = time.time()
            while time.time() - t0 < 15:      # wait for residents first to avoid a false hang
                if int((state.status == EpStatus.RESIDENT).sum()) >= 4:
                    break
                time.sleep(0.05)
            assert int((state.status == EpStatus.RESIDENT).sum()) >= 4
            it = iter(ds)
            b = next(it)
            assert b["x"].shape == (4, 2)
            assert len(set(b["path"])) == 4
        finally:
            ds.shutdown()
            ds.scheduler_service.stop()

    def test_exact_scheduler_restore_reapplied_after_port_retry(
            self, tmp_path, monkeypatch):
        import socket
        from x2robot_dataset_v2.streaming import config
        import x2robot_dataset_v2.streaming.checkpoint_io as checkpoint_io
        from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService

        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        cfg = base_cfg(tmp_path, paths)
        cfg["streaming"]["scheduler"]["port"] = 0
        spec = parse_streaming_spec(cfg, str(tmp_path))
        blocker = socket.socket()
        blocker.bind(("0.0.0.0", 0))
        blocker.listen()
        port = blocker.getsockname()[1]
        cfg["streaming"]["scheduler"]["port"] = port
        spec = parse_streaming_spec(cfg, str(tmp_path))
        source = None
        saved = None
        try:
            # Capture a real initialized scheduler before introducing the retry.
            cfg["streaming"]["scheduler"]["port"] = 0
            source, _ = X2RobotDataset.from_config({"dataset": cfg}, split="train")
            source_svc = source.scheduler_service
            source_svc.quiesce_for_checkpoint(timeout_s=10)
            saved = source_svc.capture_training_checkpoint()
            from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState
            base_path = tmp_path / "port-retry-base.npz"
            SchedulerState.write_snapshot(
                source_svc._state.snapshot_view(), str(base_path),
                training_checkpoint=True)
        finally:
            if source is not None:
                source.shutdown()
                source.scheduler_service.stop()
        cfg["streaming"]["scheduler"]["port"] = port
        created = []
        original = SchedulerService.start

        def record_start(service):
            created.append(service)
            return original(service)

        monkeypatch.setattr(SchedulerService, "start", record_start)
        service = None
        try:
            # Supply the real captured payload and marked base through the
            # deserialization boundary; constructors, restore and bind are real.
            def load_checkpoint(*args, **kwargs):
                return SchedulerState.load(str(base_path)), {"scheduler": saved}
            monkeypatch.setattr(checkpoint_io, "load_streaming_training_checkpoint",
                                load_checkpoint)
            # Exercise real scheduler restore on both services around EADDRINUSE.
            # They share the marked base, so consuming it before bind would fail.
            _, service = config.bootstrap_scheduler(
                spec, None, cfg, rank=0, master_addr="127.0.0.1",
                master_port=port - 1, training_checkpoint="exact")
            assert len(created) == 2
            assert service is created[-1]
            assert service._checkpoint_quiesce is not None
            assert not service._state.training_checkpoint_pending
            service.resume_after_checkpoint()
            with pytest.raises(ValueError, match="marked base"):
                service.restore_training_checkpoint(saved)
            assert service._checkpoint_quiesce is None
        finally:
            if service is not None:
                service.stop()
            blocker.close()

    def test_non_rank0_builds_no_scheduler(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "3")
        monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
        monkeypatch.setenv("MASTER_PORT", "29500")
        src, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        # non-rank0 forbids an ephemeral port (undiscoverable, ctor error) -> the auto convention
        cfg["dataset"]["streaming"]["scheduler"]["port"] = "auto"
        ds, _ = X2RobotDataset.from_config(cfg, split="train")
        try:
            assert ds.scheduler_service is None
            # convention = discovery: MASTER_PORT+1
            assert ds._client_args["base_url"] == "http://10.0.0.1:29501"
            assert ds._client_args["node_id"].endswith(":3")
        finally:
            ds.shutdown()

    def test_val_split_refused(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        src, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        with pytest.raises(NotImplementedError, match="val"):
            X2RobotDataset.from_config(cfg, split="val")

    @pytest.mark.parametrize("section,key,value", [
        ("buffer", "min_episodes_per_task", 50),
        ("scheduler", "admission", "deficit"),
        ("scheduler", "admission", "quota"),
    ])
    def test_removed_scheme_keys_refused(self, tmp_path, monkeypatch,
                                         section, key, value):
        """The quota / deficit admission is gone: a config naming it fails
        at load instead of silently running due-point admission."""
        monkeypatch.setenv("RANK", "0")
        src, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        cfg["dataset"]["streaming"].setdefault(section, {})[key] = value
        with pytest.raises(ValueError, match=key):
            X2RobotDataset.from_config(cfg, split="train")


class TestResumeGuards:  # F2/F3: the two guards on the resume path
    def _boot(self, tmp_path, paths, snap_dir):
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        cfg["dataset"]["streaming"]["scheduler"]["snapshot_dir"] = \
            str(snap_dir)
        return X2RobotDataset.from_config(cfg, split="train")

    def _cycle(self, tmp_path, paths, snap_dir):
        """Run a round, then stop gracefully: stop writes a final snapshot."""
        ds, _ = self._boot(tmp_path, paths, snap_dir)
        svc = ds.scheduler_service
        ds.shutdown()
        svc.stop()

    def test_shutdown_cancels_credit_queue_join(self, tmp_path, monkeypatch):
        """A finished run must not block interpreter exit on an unread credit queue."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        _, paths = make_data(tmp_path)
        ds, _ = self._boot(tmp_path, paths, tmp_path / "snaps")
        svc = ds.scheduler_service
        try:
            assert not getattr(ds._credit_q, "_joincancelled", False)
            ds.shutdown()
            assert getattr(ds._credit_q, "_joincancelled", False)
        finally:
            ds.shutdown()
            svc.stop()

    def test_missing_snapshot_dir_is_created(self, tmp_path, monkeypatch):
        """A fresh snapshot_dir must be created so manifest.fp and snapshots persist."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        _, paths = make_data(tmp_path)
        snap_dir = tmp_path / "new-snaps"
        assert not snap_dir.exists()
        ds, _ = self._boot(tmp_path, paths, snap_dir)
        try:
            assert snap_dir.is_dir()
            assert (snap_dir / "manifest.fp").read_text().strip()
        finally:
            svc = ds.scheduler_service
            ds.shutdown()
            svc.stop()

    def test_corrupt_latest_falls_back_to_previous(self, tmp_path,
                                                   monkeypatch):
        """Newest snapshot corrupt (full-disk truncation etc.) -> fall back to the next, no crash, no reset."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        snap_dir = tmp_path / "snaps"
        self._cycle(tmp_path, paths, snap_dir)     # snap-00000000
        self._cycle(tmp_path, paths, snap_dir)     # snap-00000001
        from x2robot_dataset_v2.streaming.scheduler.snapshot import (
            SnapshotManager)
        snaps = SnapshotManager.snapshots(str(snap_dir))
        assert len(snaps) >= 2
        with open(snaps[-1], "wb") as f:
            f.write(b"truncated-by-full-disk")
        ds, _ = self._boot(tmp_path, paths, snap_dir)
        try:
            assert ds.scheduler_service is not None    # restored from the second-newest
        finally:
            svc = ds.scheduler_service
            ds.shutdown()
            svc.stop()

    def test_older_format_snapshot_refused(self, tmp_path, monkeypatch):
        """A snapshot an older scheduler wrote stops the start instead of
        being skipped: falling back past it would start fresh silently."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        snap_dir = tmp_path / "snaps"
        self._cycle(tmp_path, paths, snap_dir)
        from x2robot_dataset_v2.streaming.scheduler.snapshot import (
            SnapshotManager)
        from x2robot_dataset_v2.streaming.scheduler.state import (
            SnapshotFormatError)
        latest = SnapshotManager.snapshots(str(snap_dir))[-1]
        z = dict(np.load(latest))
        z.pop("task_ratio")                     # the older snapshot format
        np.savez(latest, **z)
        with pytest.raises(SnapshotFormatError, match="task_ratio"):
            self._boot(tmp_path, paths, snap_dir)

    def test_manifest_drift_refused(self, tmp_path, monkeypatch):
        """Resuming an old snapshot dir with a changed manifest -> indices silently bound wrong; must refuse to start."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        snap_dir = tmp_path / "snaps"
        self._cycle(tmp_path, paths, snap_dir)
        src2, paths2 = make_data(tmp_path / "other", n_eps=7)
        with pytest.raises(ValueError, match="another manifest"):
            self._boot(tmp_path, paths2, snap_dir)

    def test_manifest_drift_fresh_policy(self, tmp_path, monkeypatch):
        """snapshot_mismatch: fresh —— 活枚举的语料每次起 job 都会多几条
        episode,指纹逐次必变;配置端表态后旧快照归档到子目录,本次
        fresh 启动,而不是拒启逼人手动清目录。"""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        snap_dir = tmp_path / "snaps"
        self._cycle(tmp_path, paths, snap_dir)
        from x2robot_dataset_v2.streaming.scheduler.snapshot import (
            SnapshotManager)
        old_snaps = [os.path.basename(p)
                     for p in SnapshotManager.snapshots(str(snap_dir))]
        assert old_snaps
        src2, paths2 = make_data(tmp_path / "other", n_eps=7)
        cfg = {"dataset": base_cfg(tmp_path, paths2)}
        cfg["dataset"]["streaming"]["scheduler"]["snapshot_dir"] = \
            str(snap_dir)
        cfg["dataset"]["streaming"]["scheduler"]["snapshot_mismatch"] = \
            "fresh"
        ds, _ = X2RobotDataset.from_config(cfg, split="train")
        try:
            state = ds.scheduler_service._state
            assert state.n_eps == 7                    # 新清单,fresh
            assert SnapshotManager.snapshots(str(snap_dir)) == []
            stale = [d for d in os.listdir(snap_dir) if d.startswith("stale-")]
            assert len(stale) == 1
            archived = sorted(os.listdir(snap_dir / stale[0]))
            assert archived == sorted(old_snaps + ["manifest.fp"])
        finally:
            svc = ds.scheduler_service
            ds.shutdown()
            svc.stop()
        # 归档后的目录已按新清单落指纹:同清单再起 = 正常 resume
        with open(snap_dir / "manifest.fp") as f:
            fp = f.read()
        assert fp.startswith("1t-7e-")

    def test_manifest_mismatch_policy_validated(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        cfg["dataset"]["streaming"]["scheduler"]["snapshot_dir"] = \
            str(tmp_path / "snaps")
        cfg["dataset"]["streaming"]["scheduler"]["snapshot_mismatch"] = \
            "ignore"
        with pytest.raises(ValueError, match="snapshot_mismatch"):
            X2RobotDataset.from_config(cfg, split="train")


class TestExactCheckpointFactory:
    def test_embedded_bootstrap_restores_exact_successor(self, tmp_path,
                                                          monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        _, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        from x2robot_dataset_v2.streaming.checkpoint_io import (
            save_streaming_training_checkpoint)
        from x2robot_dataset_v2.streaming.config import _snapshot_identity
        from x2robot_dataset_v2.streaming.conveyor import StreamingConveyorLoader

        ds, _ = X2RobotDataset.from_config(cfg, split="train")
        svc = ds.scheduler_service
        ds._processors["stub"] = stub_processor
        ds._pipeline_order = ("stub",)
        loader = StreamingConveyorLoader(
            ds, num_workers=0, in_order=True, checkpoint_timeout_s=10)
        try:
            iterator = iter(loader)
            [next(iterator) for _ in range(3)]

            def capture():
                svc.quiesce_for_checkpoint(timeout_s=10)
                return svc.capture_training_checkpoint()

            saved = loader.capture_training_checkpoint(
                scheduler_capture=capture, timeout_s=10)
            directory = tmp_path / "committed"
            save_streaming_training_checkpoint(
                str(directory), svc._state.snapshot_view(), saved,
                dataset_identity=_snapshot_identity(svc._manifest, "frame"))
            svc.resume_after_checkpoint()
            loader.resume_after_checkpoint()
            expected = next(iterator)
        finally:
            loader.shutdown()
            svc.stop()

        restored, _ = X2RobotDataset.from_config(
            cfg, split="train", training_checkpoint=str(directory))
        restored_svc = restored.scheduler_service
        restored._processors["stub"] = stub_processor
        restored._pipeline_order = ("stub",)
        restored_loader = StreamingConveyorLoader(
            restored, num_workers=0, in_order=True, checkpoint_timeout_s=10)
        try:
            assert restored.training_checkpoint_payload == str(directory)
            assert restored_svc._checkpoint_quiesce is not None
            restored_loader.restore_training_checkpoint()
            restored_svc.resume_after_checkpoint()
            restored_loader.resume_after_checkpoint()
            actual = next(iter(restored_loader))
            assert actual["path"] == expected["path"]
            assert np.array_equal(actual["anchor"], expected["anchor"])
            assert np.array_equal(actual["x"], expected["x"])
        finally:
            restored_loader.shutdown()
            restored_svc.stop()

    def test_exact_restore_never_falls_back_to_crash_snapshot(
            self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        _, paths = make_data(tmp_path)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        cfg["dataset"]["streaming"]["scheduler"]["snapshot_dir"] = \
            str(tmp_path / "crash-snapshots")
        with pytest.raises(FileNotFoundError):
            X2RobotDataset.from_config(
                cfg, split="train",
                training_checkpoint=str(tmp_path / "missing-exact"))


EVENT_WINDOW = {"type": "event_window", "obs_horizon": 1,
                "params": {"min_clip_length": 5, "max_clip_length": 61,
                           "skip_interval": 2},
                "post_process": {"frame_align_to": 4}}


class TestEventPackingFactory:  # one-config vga assembly
    def _cfg(self, tmp_path, paths, **sampler_extra):
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        d = cfg["dataset"]
        d["window"] = dict(EVENT_WINDOW)
        d["sampler"] = {"type": "vga_packing", "batch_size": 4,
                        "segment_pack_budget_frames": 45,
                        "max_segments_per_sample": 8}
        d["sampler"].update(sampler_extra)
        return cfg

    def test_event_pack_e2e(self, tmp_path, monkeypatch):
        """event_window + vga_packing in one config -> event probe resident ->
        pack dealing -> frame-budget batches (41-frame world: one event per
        episode at cost 21, budget 45 -> exactly 2 events per pack)."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        src, paths = make_data(tmp_path)
        cfg = self._cfg(tmp_path, paths)
        ds, sampler = X2RobotDataset.from_config(cfg, split="train")
        try:
            assert sampler is None
            assert ds._client_args["deal_mode"] == "pack"
            assert ds._client_args["pack_budget_frames"] == 45
            assert ds.scheduler_service._state.shared_leases is True    # pack mode default
            ds._processors["stub"] = stub_processor
            ds._pipeline_order = ("stub",)
            state = ds.scheduler_service._state
            t0 = time.time()
            while time.time() - t0 < 15:
                if int((state.status == EpStatus.RESIDENT).sum()) >= 4:
                    break
                time.sleep(0.05)
            # event anchors resident: 1 event each (no slicing filter, degenerate)
            assert int(state.total_anchors[
                state.status == EpStatus.RESIDENT].max()) == 1
            b = next(iter(ds))
            assert b["x"].shape == (2, 2)          # 21x2=42 <= 45, the 3rd overflows
            assert len(set(b["path"])) == 2
        finally:
            ds.shutdown()
            ds.scheduler_service.stop()

    def test_vga_packing_requires_event_window(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        src, paths = make_data(tmp_path)
        cfg = self._cfg(tmp_path, paths)
        del cfg["dataset"]["window"]               # back to frame anchors
        with pytest.raises(ValueError, match="event_window"):
            X2RobotDataset.from_config(cfg, split="train")

    def test_consecutive_refused(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        src, paths = make_data(tmp_path)
        cfg = self._cfg(tmp_path, paths, consecutive_event_sampling=True)
        with pytest.raises(NotImplementedError, match="consecutive"):
            X2RobotDataset.from_config(cfg, split="train")

    def test_cosine_balance_parsed(self, tmp_path):
        cfg = self._cfg(tmp_path, None)
        d = cfg["dataset"]
        d["streaming"]["tasks"] = [
            {"name": "a", "events": 200, "paths": ["/x/a"],
             "inventory": 100},
        ]
        d["sampler"]["task_balance"] = {
            "type": "cosine_warmup", "unit": "events",
            "params": {"tau_start": 1.0, "tau_end": 3.0,
                       "warmup_epochs": 3}}
        spec = parse_streaming_spec(d, str(tmp_path))
        assert spec.balance == {"tau_start": 1.0, "tau_end": 3.0,
                                "warmup_epochs": 3.0, "inventory": [100]}
        assert spec.budget_unit == "events"
        assert spec.frames_budget == {"a": 200}    # ΣF epoch-axis denominator (events)
        # a missing inventory must fail loudly
        d["streaming"]["tasks"][0].pop("inventory")
        with pytest.raises(ValueError, match="inventory"):
            parse_streaming_spec(d, str(tmp_path))
        # ratio semantics + cosine = epoch_float stays None and τ(t) silently
        # never applies: assembly must blow up
        d["streaming"]["tasks"][0].update(ratio=1.0, inventory=100)
        d["streaming"]["tasks"][0].pop("events")
        with pytest.raises(ValueError, match="anchor-budget"):
            parse_streaming_spec(d, str(tmp_path))

    def test_budget_unit_gate(self, tmp_path, monkeypatch):
        """Event anchors + tasks[].frames (frame budget) = unit mismatch, rejected at assembly."""
        monkeypatch.setenv("RANK", "0")
        src, paths = make_data(tmp_path)
        cfg = self._cfg(tmp_path, paths)
        cfg["dataset"]["streaming"]["tasks"] = [
            {"name": "pick", "frames": 1_000_000, "paths": paths}]
        with pytest.raises(ValueError, match="budget unit vs anchor mode mismatch"):
            X2RobotDataset.from_config(cfg, split="train")


class TestMultiRankVerification:
    def test_four_clients_one_scheduler(self, tmp_path, monkeypatch):
        """Multi-rank verification: one scheduler x 4 clients, anchors globally unique across ranks."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        # size lower bound (contract): residents >> ranks x hoard. 4
        # clients x prefetch 48/16 = 3 distinct episodes each = demand 12 — a
        # 6-episode world is textbook count starvation (the first version of
        # this test reproduced it), so 16
        src, paths = make_data(tmp_path, n_eps=16)
        cfg = {"dataset": base_cfg(tmp_path, paths)}
        cfg["dataset"]["streaming"]["buffer"]["size_bytes"] = 200_000
        ds, _ = X2RobotDataset.from_config(cfg, split="train")
        svc = ds.scheduler_service
        try:
            state = svc._state
            t0 = time.time()
            while time.time() - t0 < 10:
                if int((state.status == EpStatus.RESIDENT).sum()) >= 16:
                    break
                time.sleep(0.02)
            url = f"http://127.0.0.1:{svc.port}"
            clients = [LeaseClient(url, f"host:{r}", ["pick"], [1.0],
                                   batch_size=2, prefetch_anchors=48)
                       for r in range(4)]
            seen = set()
            for _ in range(10):                  # 10 batches per client
                for cli in clients:
                    t1 = time.time()
                    b = None
                    while b is None and time.time() - t1 < 10:
                        b = cli.try_deal()
                        if b is None:
                            cli.refill()
                            time.sleep(0.01)
                    assert b is not None
                    for s in b.samples:
                        key = (s.ep_idx, s.anchor)
                        assert key not in seen   # globally unique across ranks
                        seen.add(key)
                        cli.credit(s.lease_id)
                    cli.report(force=True)
            assert len(seen) == 4 * 10 * 2
        finally:
            ds.shutdown()
            svc.stop()


class TestSourcesInclude:  # read-through of the original sources list
    def _sources_yml(self, tmp_path, n_topics=4, eps_per=6):
        """The original 2608 sources shape: topic level, with task_name/hq_caption."""
        import yaml as _yaml
        entries = []
        for i in range(n_topics):
            topic = tmp_path / "store" / f"robot{i%2}" / f"topic_{i}"
            for j in range(eps_per):
                d = topic / f"ep_{i}_{j}"
                d.mkdir(parents=True)
                (d / "faceImg.mp4").write_bytes(b"x" * 400)
                (d / f"ep_{i}_{j}.json").write_text('{"total": 41}')
            entries.append({
                "path": str(topic).replace(str(tmp_path / "store"),
                                           "/unlisted/FAKE"),
                "task_name": f"task_{i % 2}",       # 4 topics -> 2 tasks
                "hq_caption": bool(i % 2),
                "episode_type": "domain_a"})
        inc = tmp_path / "sources.yml"
        inc.write_text(_yaml.safe_dump(
            {"sources": [{"name": "s", "paths": entries}]},
            allow_unicode=True))
        return str(inc)

    def _cfg(self, tmp_path, inc, **extra):
        cfg = base_cfg(tmp_path, None)
        st = cfg["streaming"]
        del st["tasks"]
        st["sources_include"] = inc
        st["sources_path_map"] = {"/unlisted/FAKE": str(tmp_path / "store")}
        st.update(extra)
        return {"dataset": cfg}

    def test_parse_expands_deployment_paths(self, tmp_path, monkeypatch):
        inc = self._sources_yml(tmp_path)
        content = open(inc).read().replace("/unlisted/FAKE", "${DATA_ROOT}")
        open(inc, "w").write(content)
        monkeypatch.setenv("DATA_ROOT", "/unlisted/FAKE")
        spec = parse_streaming_spec(self._cfg(tmp_path, inc)["dataset"],
                                    str(tmp_path))
        assert set(spec.topic_cfgs) == {
            str(tmp_path / "store" / f"robot{i % 2}" / f"topic_{i}")
            for i in range(4)
        }

    def test_parse_groups_tasks_and_attrs(self, tmp_path):
        inc = self._sources_yml(tmp_path)
        spec = parse_streaming_spec(self._cfg(tmp_path, inc)["dataset"],
                                    str(tmp_path))
        assert spec.task_names == ["task_0", "task_1"]
        assert spec.sources_cfg is not None
        assert spec.task_attrs["task_0"]["hq_caption"] is False
        assert spec.task_attrs["task_1"]["hq_caption"] is True
        assert abs(sum(spec.task_ratios) - 1.0) < 1e-9

    def test_budget_ratios_survive_rank0_expansion(self, tmp_path):
        inc = self._sources_yml(tmp_path)
        spec = parse_streaming_spec(self._cfg(tmp_path, inc)["dataset"],
                                    str(tmp_path))
        ratio_mode = _expand_sources(spec)
        assert ratio_mode.task_ratios == pytest.approx([0.5, 0.5])   # 12 episodes each
        budget = dataclasses.replace(spec, frames_budget={"task_0": 10, "task_1": 30},
                                     task_ratios=[0.25, 0.75])
        assert _expand_sources(budget).task_ratios == [0.25, 0.75]

    def test_end_to_end_expansion(self, tmp_path, monkeypatch):
        """sources -> expand -> resident -> batches (full chain)."""
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        inc = self._sources_yml(tmp_path)
        cfg = self._cfg(tmp_path, inc)
        cfg["dataset"]["streaming"]["buffer"]["src_root"] = \
            str(tmp_path / "store")
        ds, sampler = X2RobotDataset.from_config(cfg, split="train")
        try:
            assert sampler is None
            state = ds.scheduler_service._state
            assert state.n_eps == 24                  # 4 topic x 6 eps
            assert state.n_tasks == 2
            t0 = time.time()
            while time.time() - t0 < 15:
                if int((state.status == EpStatus.RESIDENT).sum()) >= 8:
                    break
                time.sleep(0.05)
            assert int((state.status == EpStatus.RESIDENT).sum()) >= 8
        finally:
            ds.shutdown()
            ds.scheduler_service.stop()

    def test_split_deterministic_and_disjoint(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        inc = self._sources_yml(tmp_path, n_topics=2, eps_per=20)
        val_out = str(tmp_path / "val.txt")
        cfg = self._cfg(tmp_path, inc, train_test_split=0.8,
                        val_list_out=val_out)
        cfg["dataset"]["streaming"]["buffer"]["src_root"] = \
            str(tmp_path / "store")
        ds, _ = X2RobotDataset.from_config(cfg, split="train")
        try:
            state = ds.scheduler_service._state
            manifest = ds.scheduler_service._manifest
            train_paths = {manifest.path(i) for i in range(len(manifest))}
            val_paths = {l.strip() for l in open(val_out) if l.strip()}
            assert len(train_paths) + len(val_paths) == 40
            assert not (train_paths & val_paths)        # disjoint
            assert 4 <= len(val_paths) <= 12            # ~20% by count
        finally:
            ds.shutdown()
            ds.scheduler_service.stop()
