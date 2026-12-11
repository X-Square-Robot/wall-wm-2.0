"""The scheduler owns the target share every consumer chases: ratio mode,
an events budget, or cosine_warmup over the inventory, corrected online.

The inventory pass counts phase A only; the full chain after ingest keeps a
task-dependent share of those events.  state books (phase-A events, events
kept) on each episode's first probe; the service shrinks per-task survival
toward its episode type and the global rate, rescales the events budget
(ΣF) and the target weights, and ships the target to clients through
/lease, versioned.
"""
import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler import EpStatus, SchedulerState
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig, IngestPipeline, ProbeResult)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService

from .test_ingest import build_world, run_until_idle
from .test_state import make_state


class TestStateBooking:
    def test_first_probe_only(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        assert st.on_ingested(ep, anchor_ranges=np.array([[0, 3]]),
                              size_bytes=100, now=0.0, phase_a_events=5)
        assert (st.probed_a_events[0], st.probed_b_events[0]) == (5, 3)
        st.on_evicted(ep, requeue=True)
        assert st.next_ingest_candidate(0) == ep       # re-ingest
        st.on_ingested(ep, anchor_ranges=np.array([[0, 3]]),
                       size_bytes=100, now=1.0, phase_a_events=5)
        assert (st.probed_a_events[0], st.probed_b_events[0]) == (5, 3)

    def test_rejects_keep_nothing(self):
        st = make_state(n_eps=3, n_tasks=1)
        st.on_rejected(st.next_ingest_candidate(0), phase_a_events=4)
        st.on_oversized(st.next_ingest_candidate(0), phase_a_events=2)
        ep = st.next_ingest_candidate(0)
        assert not st.on_ingested(ep, anchor_ranges=np.zeros((0, 2)),
                                  size_bytes=100, now=0.0, phase_a_events=1)
        assert (st.probed_a_events[0], st.probed_b_events[0]) == (7, 0)

    def test_survives_snapshot(self, tmp_path):
        st = make_state(n_eps=1, n_tasks=1)
        st.on_rejected(st.next_ingest_candidate(0), phase_a_events=4)
        p = str(tmp_path / "snap.npz")
        st.save(p)
        st2 = SchedulerState.load(p, now=0.0)
        assert st2.probed_a_events[0] == 4 and st2.probed_b_events[0] == 0


class TestIngestCarriesPhaseA:
    def test_counts_reach_the_state(self, tmp_path):
        manifest, state, backend, _ = build_world(tmp_path, n_eps=4)

        class _Probe:
            def phase_a(self, path, task_name):
                return None, [object()] * 3            # 3 events in phase A

            def __call__(self, ep, path):              # the full chain keeps 2
                return ProbeResult(anchor_ranges=np.array([[0, 2]], dtype=np.int32))

        pipe = IngestPipeline(state, backend, manifest, _Probe(),
                              IngestConfig(oversize_alpha=1.0))
        try:
            run_until_idle(pipe)
        finally:
            pipe.close()
        n = int((state.status == EpStatus.RESIDENT).sum())
        assert n == 4
        assert state.probed_a_events[0] == 3 * n
        assert state.probed_b_events[0] == 2 * n


def _world(ratios, a=0, b=0, ingest=None, **svc_kw):
    manifest = Manifest([(f"t{i}", r, [f"/x/t{i}/ep"]) for i, r in enumerate(ratios)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 10_000,
                           rng_seed=0, est_ep_bytes=100)
    state.probed_a_events[:] = a
    state.probed_b_events[:] = b
    return SchedulerService(state, manifest, ingest, **svc_kw), state


def _svc(a, b, types, inv):
    """An events budget over the inventory, with (phase A, kept) evidence."""
    return _world([1.0 / len(inv)] * len(inv), a, b,
                  frames_budget_total=int(sum(inv)),
                  events_by_task=inv, task_types=types)


class TestTargetSources:
    def test_events_budget_without_evidence_is_the_inventory(self):
        svc, state = _svc([0, 0], [0, 0], ["x", "y"], [100, 300])
        assert svc._target_list == pytest.approx([0.25, 0.75])
        np.testing.assert_allclose(state.target_share, [0.25, 0.75])
        assert svc._budget() == pytest.approx(400.0)

    def test_cosine_parity_with_indexed_formula(self):
        """τ(t) over the inventory, bit-identical to indexed
        CosineWarmupBalance at integer epochs (t is continuous here)."""
        from x2robot_dataset_v2.samplers.task_balance import CosineWarmupBalance
        inv = np.array([100.0, 900.0])
        svc, state = _world(
            [0.1, 0.9], frames_budget_total=1000, events_by_task=inv,
            task_types=["x", "x"],
            balance={"tau_start": 1.0, "tau_end": 3.0, "warmup_epochs": 3,
                     "inventory": inv})
        ref = CosineWarmupBalance(tau_start=1.0, tau_end=3.0, warmup_epochs=3)
        for epoch in (0, 1, 2, 3, 7):
            state.delivered_anchors[:] = [0, epoch * 1000]
            svc._refresh_target(now=1e9 + epoch, force=True)
            w = inv ** ref._compute_alpha(epoch)
            np.testing.assert_allclose(state.target_share, w / w.sum(), rtol=3e-3)

    def test_shipped_when_stale_only(self):
        svc, state = _world([0.3, 0.7])                 # ratio mode
        np.testing.assert_allclose(state.target_share, [0.3, 0.7])
        r = svc._lease({"node_id": "n", "wants": {}, "target_version": 0})
        assert r["target_version"] == 1
        assert r["target_by_task"] == pytest.approx([0.3, 0.7])
        r = svc._lease({"node_id": "n", "wants": {}, "target_version": 1})
        assert "target_by_task" not in r
        r = svc._lease({"node_id": "n", "wants": {}})       # an older client
        assert "target_by_task" not in r


class TestServiceCorrection:
    def test_shrinkage_task_type_global(self):
        # t0 has evidence, t1 shares t0's type without evidence, t2/t3 are
        # another type without evidence
        svc, _ = _svc([1000, 0, 0, 0], [500, 0, 0, 0],
                      ["x", "x", "y", "y"], [100, 100, 100, 100])
        s_task, s_type, s_all = svc._survival()
        assert s_all == pytest.approx(700 / 1200)       # prior 1.0 x 200 events
        x = list(svc._type_names).index("x")
        y = list(svc._type_names).index("y")
        assert s_task[0] == pytest.approx(0.5, abs=0.01)   # own evidence dominates
        assert s_task[1] == pytest.approx(s_type[x])       # borrows its type
        assert s_type[y] == pytest.approx(s_all)           # no type evidence -> global

    def test_corrected_target_and_epoch_axis(self):
        svc, state = _svc([1000, 1000], [500, 1000], ["x", "y"], [1000, 1000])
        s_task = svc._survival()[0]
        assert svc._target_list == pytest.approx(list(s_task / s_task.sum()))
        assert svc._target_list[0] < 0.4                   # half of t0's events are lost
        state.delivered_anchors[0] = 300
        r = svc._lease({"node_id": "n", "wants": {}})
        assert r["epoch_float"] == pytest.approx(
            300 / float((1000 * s_task).sum()), rel=1e-4)

    def test_refresh_throttled_and_thresholded(self):
        svc, state = _svc([100, 100], [100, 100], ["x", "x"], [1000, 1000])
        assert svc._target_version == 1                    # published at construction
        state.probed_b_events[0] = 10
        svc._refresh_target(now=svc._target_checked_at + 10)   # within the period
        assert svc._target_version == 1
        svc._refresh_target(now=svc._target_checked_at + 40)
        assert svc._target_version == 2
        svc._refresh_target(now=svc._target_checked_at + 40)   # nothing moved
        assert svc._target_version == 2

    def test_health_reports_survival(self):
        svc, _ = _svc([1000, 0], [900, 0], ["x", "y"], [100, 100])
        h = svc._health()
        assert h["survival"]["phase_a_events_probed"] == 1000
        assert set(h["survival"]["by_type"]) == {"x", "y"}
        assert h["progress"]["budget_effective"] == pytest.approx(
            float((np.array([100, 100]) * svc._survival()[0]).sum()))
        assert h["progress"]["target_version"] == 1

    def test_zero_corrected_budget_is_kept(self):
        svc, _ = _world([1.0])
        svc._budget_total, svc._budget_eff = 100, 0.0
        assert svc._budget() == 0.0
        svc._budget_eff = None
        assert svc._budget() == 100

    def test_probe_without_phase_a_says_so(self, caplog):
        ingest = SimpleNamespace(_probe=SimpleNamespace(probe_pre=None))
        with caplog.at_level(logging.WARNING):
            svc, _ = _world([1.0], ingest=ingest, events_by_task=[10.0])
        assert svc._survival_available is False
        assert "has no phase_a" in caplog.text


class TestClientAdoption:
    def _resp(self, **extra):
        r = {"now": time.time(), "leases": [], "epoch_float": 0.0,
             "delivered_anchors_by_task": [0, 0], "leasable_by_task": [0, 0]}
        r.update(extra)
        return r

    def test_refill_adopts_the_schedulers_target(self):
        cli = LeaseClient("http://127.0.0.1:9", "t:0", ["a", "b"], [0.5, 0.5],
                          batch_size=2, prefetch_anchors=8)
        sent = []
        cli._post = lambda path, payload: (sent.append(payload), self._resp(
            target_version=3, target_by_task=[0.9, 0.1]))[1]
        cli.refill()
        assert sent[-1]["target_version"] == 0
        assert cli._target_version == 3
        assert cli.target_ratios == pytest.approx([0.9, 0.1])
        cli.refill()
        assert sent[-1]["target_version"] == 3

    def test_wrong_length_target_rejected(self):
        cli = LeaseClient("http://127.0.0.1:9", "t:0", ["a", "b"], [0.5, 0.5],
                          batch_size=2, prefetch_anchors=8)
        cli._post = lambda path, payload: self._resp(
            target_version=1, target_by_task=[1.0])
        cli.refill()
        assert cli.protocol_errors == 1 and cli._target_version == 0
