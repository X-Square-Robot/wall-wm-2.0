"""IngestPipeline unit tests: the ingest loop with PosixBackend + a fake probe."""
import os
import threading
import time

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.backend import OpResult, PosixBackend
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig,
    IngestPipeline,
    ProbeResult,
)
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState


def build_world(tmp_path, n_eps=4, ep_bytes=1000, buffer_bytes=100_000):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(n_eps):
        d = src / f"task0/ep_{i}"
        d.mkdir(parents=True)
        (d / "leftImg.mp4").write_bytes(b"x" * ep_bytes)
        paths.append(str(d))
    manifest = Manifest([("task0", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, buffer_bytes,
                           rng_seed=1, est_ep_bytes=ep_bytes)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    return manifest, state, backend, paths


def run_until_idle(pipe, timeout_s=10.0):
    t0 = time.time()
    now = 0.0
    while time.time() - t0 < timeout_s:
        pipe.step(now)
        now += 1.0
        if pipe.idle():
            # run another round to confirm nothing new was submitted (the queue may have just emptied and room reappeared)
            pipe.step(now)
            if pipe.idle():
                return
        time.sleep(0.01)
    raise TimeoutError("pipeline did not settle")


def ok_probe(ep, path):
    return ProbeResult(anchor_ranges=np.array([[0, 100]], dtype=np.int32))


class TestClosedLoop:
    def test_ingest_to_leasable(self, tmp_path):
        """Acceptance: ingest -> probe (filter) -> resident -> leasable, end to end."""
        manifest, state, backend, paths = build_world(tmp_path)
        pipe = IngestPipeline(state, backend, manifest, ok_probe)
        run_until_idle(pipe)
        assert pipe.metrics.ingested == 4
        assert (state.status == EpStatus.RESIDENT).sum() == 4
        # byte accounting is exact (pre-flight stat, not an estimate)
        assert state.occupied_bytes[0] == 4 * 1000
        # the buffer really holds data, and it is leasable
        assert backend.resident([paths[0]])[paths[0]] == 1.0
        leases = state.create_leases("n", {0: 10}, now=1.0)
        assert leases and leases[0].anchors.size == 10

    def test_byte_cap_bounds_ingest(self, tmp_path):
        manifest, state, backend, _ = build_world(
            tmp_path, n_eps=4, ep_bytes=1000, buffer_bytes=2000)
        pipe = IngestPipeline(state, backend, manifest, ok_probe,
                              IngestConfig(oversize_alpha=1.0))
        run_until_idle(pipe)
        assert pipe.metrics.ingested == 2          # only 2 fit
        assert state.occupied_bytes.sum() == state.buffer_bytes


class TestFailurePaths:
    def test_filter_rejection_drops_from_buffer(self, tmp_path):
        manifest, state, backend, paths = build_world(tmp_path, n_eps=2)
        def probe(ep, path):
            if path == paths[0]:
                return ProbeResult(rejected=True, reason="static frames")
            return ok_probe(ep, path)
        pipe = IngestPipeline(state, backend, manifest, probe)
        run_until_idle(pipe)
        assert pipe.metrics.rejected_by_filter == 1
        assert pipe.metrics.ingested == 1
        assert state.status[0] == EpStatus.REJECTED
        # drop is deliberately fire-and-forget (no control thread / service lock), poll for it
        t0 = time.time()
        while time.time() - t0 < 5.0:
            if backend.resident([paths[0]])[paths[0]] == 0.0:
                break
            time.sleep(0.02)
        assert backend.resident([paths[0]])[paths[0]] == 0.0   # dropped asynchronously

    def test_transient_probe_failure_retries_then_succeeds(self, tmp_path):
        manifest, state, backend, _ = build_world(tmp_path, n_eps=1)
        calls = {"n": 0}
        def flaky(ep, path):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("peer flake")
            return ok_probe(ep, path)
        pipe = IngestPipeline(state, backend, manifest, flaky,
                              IngestConfig(max_retries=3))
        run_until_idle(pipe)
        assert pipe.metrics.ingested == 1
        assert pipe.metrics.transient_aborted == 1
        assert calls["n"] == 2

    def test_retries_exhausted_requeues_io(self, tmp_path):
        manifest, state, backend, _ = build_world(tmp_path, n_eps=1)
        def always_fail(ep, path):
            raise TimeoutError("permanent flake")
        pipe = IngestPipeline(
            state, backend, manifest, always_fail,
            IngestConfig(max_retries=2, io_retry_cooldown_s=3600))
        # idle = both attempts processed and the episode parked in its
        # cooldown: a settled state, not a race against a wall-clock budget
        run_until_idle(pipe)
        assert pipe.metrics.io_exhausted_requeued == 1
        assert pipe._io_cooldown_until.keys() == {0}
        assert pipe.metrics.rejected_permanent == 0
        assert state.status[0] != EpStatus.REJECTED

    def test_oversized_skipped_with_counter(self, tmp_path):
        manifest, state, backend, _ = build_world(
            tmp_path, n_eps=2, ep_bytes=1000, buffer_bytes=3000)
        # alpha=0.25 -> cap 750B < 1000B -> all skipped
        pipe = IngestPipeline(state, backend, manifest, ok_probe,
                              IngestConfig(oversize_alpha=0.25))
        run_until_idle(pipe)
        assert pipe.metrics.oversized_skipped == 2
        assert pipe.metrics.ingested == 0
        assert pipe.metrics.rejected_permanent == 0   # not padded

    def test_empty_episode_permanent(self, tmp_path):
        manifest, state, backend, paths = build_world(tmp_path, n_eps=2)
        # empty episode 0's files -> stat_bytes = 0 -> permanent reject, no retry
        for f in os.listdir(paths[0]):
            os.remove(os.path.join(paths[0], f))
        pipe = IngestPipeline(state, backend, manifest, ok_probe)
        run_until_idle(pipe)
        assert pipe.metrics.rejected_permanent == 1
        assert pipe.metrics.ingested == 1
        assert state.status[0] == EpStatus.REJECTED


class TestDrainRobustness:  # regression
    def test_malformed_probe_result_cannot_wedge_state(self, tmp_path):
        """A default-constructed ProbeResult() (not rejected but
        anchor_ranges=None) once punched through the control thread's state
        transition: the episode stuck INGESTING, reserved bytes leaked
        chronically.  Now validated worker-side, retried as transient,
        rejected once the budget is spent, reservation fully returned."""
        manifest, state, backend, _ = build_world(tmp_path, n_eps=1)
        pipe = IngestPipeline(state, backend, manifest,
                              lambda ep, p: ProbeResult(),   # a legal-looking bad return
                              IngestConfig(max_retries=2))
        run_until_idle(pipe)
        assert pipe.metrics.rejected_permanent == 1
        assert pipe.metrics.internal_errors == 0        # drain not punched through
        assert state.status[0] == EpStatus.REJECTED     # not stuck INGESTING
        assert state.reserved_bytes[0] == 0             # reservation fully returned


class TestTurnover:
    def test_evict_creates_turnover(self, tmp_path):
        """Regression: without evict driving, a full buffer froze.
        Now anchors exhausted -> evict -> room -> next batch ingested, full
        turnover."""
        manifest, state, backend, paths = build_world(
            tmp_path, n_eps=4, ep_bytes=1000, buffer_bytes=2000)
        pipe = IngestPipeline(state, backend, manifest, ok_probe,
                              IngestConfig(oversize_alpha=1.0))
        run_until_idle(pipe)
        assert pipe.metrics.ingested == 2            # fill 2 first
        # exhaust all anchors of those 2
        while (ls := state.create_leases("n", {0: 100}, now=1.0,
                                         max_anchors_per_lease=1000)):
            for l in ls:
                state.on_report("n", {l.lease_id: l.anchors.size}, now=1.0)
        run_until_idle(pipe)                          # evict + ingest the next batch
        assert pipe.metrics.evicted >= 2
        assert pipe.metrics.ingested == 4             # turnover complete


class TestNoChurn:
    def test_no_churn_when_candidates_equal_residents(self, tmp_path):
        """Regression: dataset ≈ buffer and the only candidate
        is the episode just evicted -> an evict->re-ingest loop of the same
        episode (infinite bandwidth leak) must never happen."""
        manifest, state, backend, _ = build_world(
            tmp_path, n_eps=2, ep_bytes=1000, buffer_bytes=2000)
        pipe = IngestPipeline(state, backend, manifest, ok_probe,
                              IngestConfig(oversize_alpha=1.0))
        run_until_idle(pipe)
        assert pipe.metrics.ingested == 2
        # a little consumption (far from exhausted) -> buffer full, candidate pool empty
        ls = state.create_leases("n", {0: 5}, now=1.0)
        for l in ls:
            state.on_report("n", {l.lease_id: l.anchors.size}, now=1.0)
        before = (pipe.metrics.evicted, pipe.metrics.ingested)
        for i in range(10):                      # 10 control cycles
            pipe.step(float(i))
            time.sleep(0.02)
        run_until_idle(pipe)
        after = (pipe.metrics.evicted, pipe.metrics.ingested)
        assert after == before                   # zero churn


class _GatedBackend:
    """ensure() blocks until released: freezes the episode in INGESTING so the admission set can be asserted."""

    def __init__(self, ep_bytes=1000):
        self.gate = threading.Event()
        self._b = ep_bytes

    def ensure(self, paths):
        self.gate.wait(timeout=10)
        return {p: OpResult(True) for p in paths}

    def drop(self, paths):
        return {p: OpResult(True) for p in paths}

    def resident(self, paths):
        return {p: 1.0 for p in paths}

    def stat_bytes(self, paths):
        return {p: self._b for p in paths}

    def open(self, path):
        raise NotImplementedError


class TestAdmissionFairness:  # simulator finding #3 regression
    def test_slots_spread_across_tasks(self):
        """Sequentially greedy admission let task0 eat every inflight slot
        and later tasks starve (recorded: task2 first ingested at t=108s,
        task3 never within 120s).  Due-point admission books an admitted
        candidate's expected yield as pending stock, which pushes its task's
        runout back: with two equal tasks and inflight=2 each holds one
        slot."""
        paths0 = [f"/t0/ep{i}" for i in range(3)]
        paths1 = [f"/t1/ep{i}" for i in range(3)]
        manifest = Manifest([("task0", 0.5, paths0), ("task1", 0.5, paths1)])
        state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                               rng_seed=1, est_ep_bytes=1000)
        backend = _GatedBackend()
        pipe = IngestPipeline(state, backend, manifest, ok_probe,
                              IngestConfig(max_inflight=2))
        pipe.step(0.0)
        ing = np.nonzero(state.status == EpStatus.INGESTING)[0]
        tasks_in_flight = {int(state.task_of[e]) for e in ing}
        backend.gate.set()
        assert len(ing) == 2
        assert tasks_in_flight == {0, 1}, "both slots eaten by task0 = sequential-greedy regression"
        run_until_idle(pipe)


class _GatedDropBackend:
    """drop() blocks until released: simulates a real in-flight evict RPC (hundreds of ms to seconds)."""

    def __init__(self, ep_bytes=400):
        self.drop_gate = threading.Event()
        self._b = ep_bytes
        self._resident: set = set()

    def ensure(self, paths):
        for p in paths:
            self._resident.add(p)
        return {p: OpResult(True) for p in paths}

    def drop(self, paths):
        self.drop_gate.wait(timeout=10)
        for p in paths:
            self._resident.discard(p)
        return {p: OpResult(True) for p in paths}

    def resident(self, paths):
        return {p: 1.0 if p in self._resident else 0.0 for p in paths}

    def stat_bytes(self, paths):
        return {p: self._b for p in paths}

    def open(self, path):
        raise NotImplementedError


class TestEvictDropRace:  # regression
    def test_no_reingest_while_drop_in_flight(self):
        """While the eviction's drop RPC is in flight the episode must not
        become an ingest candidate again — otherwise ensure and drop land
        out of order on the same path, state says RESIDENT and the cache
        holds nothing (reproduced deterministically).  After landing it must
        return to the candidate buckets and re-ingest normally."""
        paths = [f"/t0/ep{i}" for i in range(2)]
        manifest = Manifest([("task0", 1.0, paths)])
        state = SchedulerState(manifest.task_of, manifest.ratios, 800,
                               rng_seed=1, est_ep_bytes=400)
        backend = _GatedDropBackend(ep_bytes=400)
        pipe = IngestPipeline(state, backend, manifest, ok_probe,
                              IngestConfig(oversize_alpha=1.0))
        # both resident (UNSEEN exhausted)
        t0 = time.time()
        while time.time() - t0 < 10:
            pipe.step(0.0)
            if (state.status == EpStatus.RESIDENT).sum() == 2:
                break
            time.sleep(0.01)
        assert (state.status == EpStatus.RESIDENT).sum() == 2
        ep_a = 0
        # evict A, the drop gated in flight
        pipe._evict_one(ep_a)
        assert state.status[ep_a] == EpStatus.EVICTED
        for i in range(5):
            pipe.step(float(i))
        # while in flight: must not be picked as a candidate (not in the bucket, the only candidate source is empty)
        assert state.status[ep_a] == EpStatus.EVICTED
        assert state.next_ingest_candidate(0) is None
        # release the drop -> landing event -> back to the candidate buckets -> normal re-ingest
        backend.drop_gate.set()
        t0 = time.time()
        while time.time() - t0 < 10:
            pipe.step(1.0)
            if state.status[ep_a] == EpStatus.RESIDENT:
                break
            time.sleep(0.01)
        assert state.status[ep_a] == EpStatus.RESIDENT
        assert backend.resident([paths[ep_a]])[paths[ep_a]] == 1.0


class TestScreenGate:  # phase-A reject -> zero stat/ensure
    def test_screened_episode_never_touches_backend(self, tmp_path):
        import numpy as np
        from x2robot_dataset_v2.streaming.manifest import Manifest
        from x2robot_dataset_v2.streaming.scheduler.ingest import (
            IngestConfig, IngestPipeline)
        from x2robot_dataset_v2.streaming.scheduler.state import (
            EpStatus, SchedulerState)

        class _CountingBackend:
            def __init__(self):
                self.stats = 0
                self.ensures = 0
                self.drops = 0

            def stat_bytes(self, paths):
                self.stats += 1
                return {p: 500 for p in paths}

            def ensure(self, paths):
                self.ensures += 1
                raise AssertionError("a screened episode must not be ensured")

            def drop(self, paths):
                self.drops += 1
                return {p: True for p in paths}

        class _ScreeningProbe:
            def probe_pre(self, path, task_name):
                return "EventClipFilter.slice_meta"   # reject all

            def __call__(self, ep, path):
                raise AssertionError("rejected in phase A, must not reach the full probe")

        manifest = Manifest([("t", 1.0, ["/x/ep_0", "/x/ep_1"])])
        state = SchedulerState(manifest.task_of, manifest.ratios, 10_000,
                               rng_seed=1, est_ep_bytes=500)
        be = _CountingBackend()
        pipe = IngestPipeline(state, be, manifest, _ScreeningProbe(),
                              IngestConfig(oversize_alpha=1.0,
                                           probe_workers=0))
        try:
            import time as _t
            t0 = _t.time()
            while _t.time() - t0 < 10:
                pipe.step(0.0)
                if int((state.status == EpStatus.REJECTED).sum()) == 2:
                    break
                _t.sleep(0.02)
            assert int((state.status == EpStatus.REJECTED).sum()) == 2
            assert be.ensures == 0                    # zero downloads
            assert be.stats == 0                      # not even a stat
            assert pipe.metrics.screened_out == 2
            assert pipe.metrics.rejected_by_filter == 2
            assert be.drops == 0      # never-ensured is never dropped
        finally:
            pipe.close()
