"""X2RobotStreamingDataset + sampler_loop closed-loop tests.

Real SchedulerService + real HTTP + real LeaseClient + feeder thread;
materialisation uses a stub processor (no decoding).  Under test is the
wiring and the protocol: deal -> mp.Queue -> whole-batch _materialize ->
collate -> credit back -> lease release.
"""
import time

import numpy as np
import pytest
import torch.utils.data

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.dataset import X2RobotStreamingDataset
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.sampler_loop import stable_seed
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig,
    IngestPipeline,
    ProbeResult,
)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

N_EPS = 6
FRAMES = 40


def episode_meta(path: str) -> dict:
    return Episode(path=path, num_frames=FRAMES, st_frame=0, ed_frame=FRAMES,
                   length=FRAMES, episode_type="domain_a", task_name="pick",
                   cam_mapping={"faceImg": "left"}).to_dict()


def make_world(tmp_path):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(N_EPS):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "leftImg.mp4").write_bytes(b"x" * 500)
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=5, est_ep_bytes=500, lease_ttl_s=60.0)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = lambda ep, p: ProbeResult(
        anchor_ranges=np.array([[0, FRAMES]], dtype=np.int32),
        meta=episode_meta(p))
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
    return svc, state


def stub_processor(data):
    ep = data["_episode"]
    assert ep.cam_mapping == {"faceImg": "left"}   # metadata fully restored
    return {
        "path": ep.path,
        "anchor": np.int64(data["_frame_local_idx"]),
        "seed": np.int64(data["_tagged_idx"]),
        "x": np.ones(2, dtype=np.float32),
    }


def make_ds(svc, *, batch=4, depth=4, **kw):
    return X2RobotStreamingDataset(
        scheduler_url=f"http://127.0.0.1:{svc.port}", node_id="testhost:0",
        task_names=["pick"], target_ratios=[1.0], batch_size=batch,
        descriptor_queue_depth=depth, decoder=None,
        processors={"stub": stub_processor}, pipeline=("stub",), **kw)


def take(iterable, n, timeout_s=20.0):
    out, it, t0 = [], iter(iterable), time.time()
    while len(out) < n:
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"only {len(out)}/{n} batches")
        out.append(next(it))
    return out


class TestMainProcessIteration:
    def test_collated_batches_distinct_eps(self, tmp_path):
        svc, state = make_world(tmp_path)
        ds = make_ds(svc)
        try:
            batches = take(ds, 5)
            for b in batches:
                assert b["x"].shape == (4, 2)          # whole-batch collate
                assert len(set(b["path"])) == 4        # episodes distinct within the batch
                for p, a, s in zip(b["path"], b["anchor"], b["seed"]):
                    ep_idx = int(p.rstrip("/").rsplit("_", 1)[-1])
                    assert int(s) == stable_seed(ep_idx, int(a), 0)  # stable seed
        finally:
            ds.shutdown()
            svc.stop()

    def test_credits_flow_and_leases_release(self, tmp_path):
        svc, state = make_world(tmp_path)
        ds = make_ds(svc)
        try:
            take(ds, 20)
            # credit -> report -> consumed leases release.  Asserting "an
            # unleased one exists" on a snapshot races (re-leased right after
            # release); instead prove "the release-re-lease cycle happened":
            # delivered beyond the first round's grant (N_EPS x 16) needs
            # re-issue after release
            first_grant = N_EPS * 16
            t0 = time.time()
            while time.time() - t0 < 10:
                if int(state.delivered_anchors.sum()) > first_grant:
                    break
                time.sleep(0.1)
            assert int(state.delivered_anchors.sum()) > first_grant
            assert ds.client_stats()["batches_dealt"] >= 20
            assert ds.client_stats()["http_errors"] == 0
        finally:
            ds.shutdown()
            svc.stop()

    def test_anchor_unique_across_everything(self, tmp_path):
        svc, state = make_world(tmp_path)
        ds = make_ds(svc, batch=2)
        try:
            seen = set()
            for b in take(ds, 25):
                for p, a in zip(b["path"], b["anchor"]):
                    key = (p, int(a))
                    assert key not in seen             # anchors globally unique
                    seen.add(key)
        finally:
            ds.shutdown()
            svc.stop()


class TestBadSample:
    def test_substitution_keeps_batch_size(self, tmp_path):
        svc, state = make_world(tmp_path)
        # poison 3/6: by pigeonhole every batch of 4 distinct episodes holds
        # >= 1 poisoned one — the substitution path fires deterministically
        # regardless of dealing tie order (with only 1 poisoned,
        # "fewest-remaining first" may skip it for a dozen batches, flaky)
        poisoned = ("ep_0", "ep_1", "ep_2")

        def flaky(data):
            if data["_episode"].path.endswith(poisoned):
                raise RuntimeError("corrupt episode (synthetic)")
            return stub_processor(data)

        ds = make_ds(svc)
        ds._processors["stub"] = flaky
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        try:
            batches = take(ds, 12)
            for b in batches:
                assert b["x"].shape == (4, 2)          # substitution keeps the batch size
                assert not any(p.endswith(poisoned) for p in b["path"])
            assert ds._bad_sample_seen >= 12           # >= 1 per batch (pigeonhole)
            assert ds._bad_sample_substituted == ds._bad_sample_seen
        finally:
            ds.shutdown()
            svc.stop()


class TestForkWorkers:
    def test_dataloader_two_workers(self, tmp_path):
        svc, state = make_world(tmp_path)
        ds = make_ds(svc).start()
        loader = torch.utils.data.DataLoader(ds, batch_size=None,
                                             num_workers=2)
        try:
            # >= 20 batches: 16-anchor leases and dealing concentrated on the
            # fewest-remaining mean 6 batches exhaust no lease, so the release
            # cycle structurally cannot fire (same for the main-process variant)
            batches = take(loader, 20, timeout_s=60.0)
            for b in batches:
                assert b["x"].shape == (4, 2)
                assert len(set(b["path"])) == 4
            # cross-process credit flow eventually drives the
            # "release-re-lease" cycle (same criterion as above: only possible
            # once delivered exceeds the first round's grant)
            first_grant = N_EPS * 16
            t0 = time.time()
            while time.time() - t0 < 15:
                if int(state.delivered_anchors.sum()) > first_grant:
                    break
                time.sleep(0.1)
            assert int(state.delivered_anchors.sum()) > first_grant
        finally:
            del loader
            ds.shutdown()
            svc.stop()


class TestValidation:
    def test_len_is_refused_without_sources(self, tmp_path):
        svc, _ = make_world(tmp_path)
        ds = make_ds(svc)
        try:
            with pytest.raises(TypeError, match="infinite stream"):
                len(ds)
        finally:
            ds.shutdown()
            svc.stop()


class TestStaleDescriptor:  # regression
    def test_expired_batch_dropped_with_credits(self):
        """A descriptor held past the lease self-expiry window: whole batch dropped, still credited, counted."""
        import queue as q
        from x2robot_dataset_v2.streaming.client import (
            BatchDescriptor, SampleSpec)
        from x2robot_dataset_v2.streaming.sampler_loop import (
            materialize_batch)

        specs = tuple(
            SampleSpec(ep_idx=i, path=f"/x/ep{i}", task="pick", anchor=0,
                       lease_id=100 + i, meta={}) for i in range(3))
        desc = BatchDescriptor(samples=specs, deal_until=0.0)  # expired long ago
        credit_q = q.Queue()

        class _Dummy:                                  # must not touch the materialisation path
            def _materialize(self, *a, **k):
                raise AssertionError("stale batch must not materialize")

        dummy = _Dummy()
        out = materialize_batch(dummy, desc, credit_q, run_seed=0)
        assert out == []                               # distinct from all-bad (None)
        assert dummy._stale_batches_dropped == 1
        got = sorted(credit_q.get_nowait() for _ in range(3))
        assert got == [(100, 1), (101, 1), (102, 1)]   # credit still sent


class TestStableSeedGeneration:  # generation mixed into the seed
    def test_gen_zero_bit_identical_to_old_signature(self):
        assert stable_seed(3, 7, 42) == stable_seed(3, 7, 42, generation=0)

    def test_generations_decorrelate(self):
        seeds = {stable_seed(3, 7, 42, generation=g) for g in range(8)}
        assert len(seeds) == 8                     # every generation draws differently


class TestEventMaterialization:  # the anchor = event index materialisation path
    def _event_meta(self, tmp_path):
        """Meta from a real probe (same shape as production), no hand-built Episode dict."""
        import json as _json
        from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe
        d = tmp_path / "ep_0"
        d.mkdir()
        (d / "faceImg.mp4").write_bytes(b"x" * 100)
        (d / "ep_0.json").write_text(_json.dumps({"total": 41}))
        pr = X2EpisodeProbe(
            cam_mapping={"faceImg": "face_view"},
            task_name_fn=lambda ep: "pick",
            anchor_mode="event",
            window_cfg={"type": "event_window", "obs_horizon": 1,
                        "params": {"min_clip_length": 5,
                                   "max_clip_length": 61,
                                   "skip_interval": 2},
                        "post_process": {"frame_align_to": 4}})(0, str(d))
        assert not pr.rejected
        return pr.meta

    def test_event_expand_and_local_anchor_zero(self, tmp_path):
        import queue
        from x2robot_dataset_v2.streaming.client import (
            BatchDescriptor, SampleSpec)
        from x2robot_dataset_v2.streaming.sampler_loop import (
            materialize_batch)
        meta = self._event_meta(tmp_path)
        seen = []

        class _DS:
            _bad_sample_seen = 0
            _bad_sample_substituted = 0

            def _materialize(self, ep, local_idx, *, tagged_idx, source):
                seen.append((ep, local_idx, tagged_idx))
                return {"path": ep.path}

        specs = (
            SampleSpec(ep_idx=0, path=meta["path"], task="pick",
                       anchor=0, lease_id=11, meta=meta),
            SampleSpec(ep_idx=1, path=meta["path"], task="pick",
                       anchor=5, lease_id=12, meta=meta),   # E=1 -> out of range
        )
        credit_q = queue.Queue()
        ds = _DS()
        out = materialize_batch(
            ds, BatchDescriptor(samples=specs), credit_q, run_seed=0)
        # an out-of-range event counts as bad + good-sample substitution, batch size kept
        assert len(out) == 2 and ds._bad_sample_seen == 1
        assert credit_q.qsize() == 2               # credit flows back good or bad
        ep, local_idx, _ = seen[0]
        assert local_idx == 0                      # 单锚塌缩:局部位恒 0
        assert ep.event_bounds is None or ep.event_bounds == [0, 41]
        assert len(ep.no_static_frames) == 41      # _nsf_ranges 已解压
        assert ep.num_frames == 1                  # margins 塌缩后的锚点数

    def test_frame_mode_unchanged(self, tmp_path):
        """Meta without anchor_mode takes the original frame-anchor path (regression guard)."""
        import queue
        from x2robot_dataset_v2.streaming.client import (
            BatchDescriptor, SampleSpec)
        from x2robot_dataset_v2.streaming.sampler_loop import (
            materialize_batch)
        seen = []

        class _DS:
            _bad_sample_seen = 0
            _bad_sample_substituted = 0

            def _materialize(self, ep, local_idx, *, tagged_idx, source):
                seen.append(local_idx)
                return {"ok": 1}

        meta = {"path": "/x/ep", "num_frames": 40, "st_frame": 0,
                "ed_frame": 40, "length": 41, "episode_type": "domain_a",
                "task_name": "pick", "cam_mapping": {"faceImg": "face_view"}}
        spec = SampleSpec(ep_idx=0, path="/x/ep", task="pick",
                          anchor=17, lease_id=1, meta=meta)
        out = materialize_batch(_DS(), BatchDescriptor(samples=(spec,)),
                                queue.Queue(), run_seed=0)
        assert len(out) == 1 and seen == [17]      # frame anchor passed as is
