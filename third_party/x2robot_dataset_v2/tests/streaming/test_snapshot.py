"""Snapshot / restore: manager behaviour + the kill -9 recovery loop.

Acceptance: transparent recovery after kill -9 of the scheduler —
- anchors issued pre-snapshot are **never** re-issued (used sets are in the
  snapshot);
- post-snapshot issues are the allowed crash fork window (re-issued, bounded);
- the same client rides across the restart: old books ignored + TTL
  self-clean, new grants don't collide (load skips ids);
- after restore every LEASED is RESIDENT again, the books balance.
"""
import json
import time
import urllib.request

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig,
    IngestPipeline,
    ProbeResult,
)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.snapshot import SnapshotManager
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

N_EPS = 6
ANCHORS = 40


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class TestManager:
    def test_interval_gating_and_rotation(self, tmp_path):
        clock = FakeClock()
        m = Manifest([("t", 1.0, ["/x/a"])])
        st = SchedulerState(m.task_of, m.ratios, 1000, rng_seed=1)
        mgr = SnapshotManager(str(tmp_path), interval_s=100.0, keep_n=2,
                              now_fn=clock)
        # first snapshot only when the first interval is due:
        # saving at startup is redundant for a restored deployment, and at 80M
        # holding the lock for seconds blocks the first /lease calls)
        assert mgr.maybe_save(st) is None
        clock.t += 101
        assert mgr.maybe_save(st) is not None      # due: first one
        assert mgr.maybe_save(st) is None          # not due
        clock.t += 101
        p2 = mgr.maybe_save(st)
        assert p2 is not None
        clock.t += 101
        p3 = mgr.maybe_save(st)
        # keep_n=2: only the newest two remain, latest points at the last
        import os
        snaps = sorted(f for f in os.listdir(tmp_path)
                       if f.startswith("snap-"))
        assert len(snaps) == 2
        assert SnapshotManager.latest(str(tmp_path)) == p3
        assert mgr.snapshots_taken == 3
        assert mgr.health()["age_s"] == 0.0

    def test_seq_continues_after_restart(self, tmp_path):
        m = Manifest([("t", 1.0, ["/x/a"])])
        st = SchedulerState(m.task_of, m.ratios, 1000, rng_seed=1)
        mgr1 = SnapshotManager(str(tmp_path), interval_s=1.0, keep_n=5)
        p1 = mgr1.save_now(st)
        mgr2 = SnapshotManager(str(tmp_path), interval_s=1.0, keep_n=5)
        p2 = mgr2.save_now(st)                     # a new manager does not overwrite history
        assert p2 > p1
        assert SnapshotManager.latest(str(tmp_path)) == p2

    def test_ctor_validation(self, tmp_path):
        with pytest.raises(ValueError):
            SnapshotManager(str(tmp_path), interval_s=0)
        with pytest.raises(ValueError):
            SnapshotManager(str(tmp_path), keep_n=0)

    def test_concurrent_save_view_distinct_files(self, tmp_path):
        """Regression: when the control loop's periodic save
        and stop's final save overlap (unlocked savez takes minutes at 80M,
        the window is real), without _io_lock they share a seq and a tmp and
        truncate each other.  Serialised, every call must get its own seq
        and its own file."""
        import threading
        m = Manifest([("t", 1.0, ["/x/a"])])
        st = SchedulerState(m.task_of, m.ratios, 1000, rng_seed=1)
        mgr = SnapshotManager(str(tmp_path), interval_s=1.0, keep_n=10)
        views = [st.snapshot_view() for _ in range(4)]
        paths, errs = [], []
        barrier = threading.Barrier(4)

        def go(v):
            barrier.wait()
            try:
                paths.append(mgr.save_view(v))
            except Exception as exc:            # pragma: no cover
                errs.append(exc)

        ts = [threading.Thread(target=go, args=(v,)) for v in views]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30)
        assert not errs
        assert len(set(paths)) == 4             # no duplicate seq
        for p in paths:                         # each fully readable
            assert SchedulerState.load(p).n_eps == 1
        assert mgr.snapshots_taken == 4


# -- kill -9 loop ------------------------------------------------------

def build_world(tmp_path, *, port=0, state=None, snap_dir=None):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(N_EPS):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "leftImg.mp4").write_bytes(b"x" * 500)
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    if state is None:
        state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                               rng_seed=9, est_ep_bytes=500,
                               lease_ttl_s=60.0)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = lambda ep, p: ProbeResult(
        anchor_ranges=np.array([[0, ANCHORS]], dtype=np.int32),
        meta={"path": p, "ep": ep})
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0))
    snap = (SnapshotManager(snap_dir, interval_s=3600.0)
            if snap_dir else None)
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           port=port, ingest_interval_s=0.05, snapshot=snap)
    svc.start()
    return svc, state, snap


def wait_resident(state, n, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if int((state.status == EpStatus.RESIDENT).sum()) >= n:
            return
        time.sleep(0.02)
    raise TimeoutError("not resident")


def consume(cli, n_batches, seen):
    got = 0
    t0 = time.time()
    while got < n_batches and time.time() - t0 < 15:
        b = cli.try_deal()
        if b is None:
            cli.refill()
            time.sleep(0.02)
            continue
        for s in b.samples:
            seen.add((s.ep_idx, s.anchor))
            cli.credit(s.lease_id)
        cli.report(force=True)
        got += 1
    assert got == n_batches, f"only {got}/{n_batches}"


def hard_kill(svc):
    """Simulate kill -9: close the socket and set the stop flags, but never
    take stop()'s graceful path (no ingest close, no final snapshot)."""
    svc._stop.set()
    svc._httpd.shutdown()
    svc._httpd.server_close()


class TestKillMinus9Resume:
    def test_full_cycle(self, tmp_path):
        snap_dir = str(tmp_path / "snaps")
        svc, state, snap = build_world(tmp_path, snap_dir=snap_dir)
        port = svc.port
        try:
            wait_resident(state, N_EPS)
            # prefetch=12: phase 1's pool cannot last into phase 2, so phase 2
            # necessarily issues after the snapshot — the fork-window branch
            # is really exercised
            cli = LeaseClient(f"http://127.0.0.1:{port}", "n:0", ["pick"],
                              [1.0], batch_size=2, prefetch_anchors=12)
            s1: set = set()
            consume(cli, 5, s1)                    # phase 1: before the snapshot
            with svc._lock:
                snap.save_now(state)
            s2: set = set()
            consume(cli, 3, s2)                    # phase 2: fork window
        finally:
            hard_kill(svc)

        # -- restore -------------------------------------------------------
        latest = SnapshotManager.latest(snap_dir)
        assert latest is not None
        st2 = SchedulerState.load(latest)
        # in-flight leases are not persisted: all back to RESIDENT, books balance
        assert int((st2.status == EpStatus.LEASED).sum()) == 0
        assert (st2.occupied_bytes >= 0).all() and (st2.reserved_bytes >= 0).all()
        svc2, _, _ = build_world(tmp_path, port=port, state=st2,
                                 snap_dir=snap_dir)
        try:
            s3: set = set()
            consume(cli, 12, s3)                   # the same client rides across the restart
            # core acceptance: anchors issued before the snapshot are never re-issued
            assert not (s1 & s3), f"pre-snapshot anchors re-issued: {s1 & s3}"
            # fork-window anchors may (and usually will) be re-issued — recorded, not forbidden
            assert len(s3) == 24
            # the collision guard did no harm (load skips ids): no mass rejection
            assert cli.protocol_errors == 0
            # k_measured is this process's increment: after restore it starts
            # None/small and must not be polluted by historic delivered into
            # an astronomical number
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=5) as r:
                h = json.loads(r.read())
            assert h["k_measured"] is None or h["k_measured"] < 1000
        finally:
            svc2.stop()

    def test_health_has_mr6_fields(self, tmp_path):
        snap_dir = str(tmp_path / "snaps")
        svc, state, snap = build_world(tmp_path, snap_dir=snap_dir)
        try:
            wait_resident(state, N_EPS)
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{svc.port}/health", timeout=5) as r:
                h = json.loads(r.read())
            assert "uptime_s" in h
            assert h["snapshot"]["interval_s"] == 3600.0
            assert "drops_pending" in h["ingest"]
            assert "k_measured" in h            # None before any eviction, but the key must exist
        finally:
            svc.stop()


class TestGracefulStop:
    def test_final_snapshot_on_stop(self, tmp_path):
        snap_dir = str(tmp_path / "snaps")
        svc, state, snap = build_world(tmp_path, snap_dir=snap_dir)
        wait_resident(state, N_EPS)
        taken_before = snap.snapshots_taken
        svc.stop()                                 # graceful stop -> final snapshot
        assert snap.snapshots_taken == taken_before + 1
        st2 = SchedulerState.load(SnapshotManager.latest(snap_dir))
        assert int((st2.status == EpStatus.RESIDENT).sum()) == N_EPS
