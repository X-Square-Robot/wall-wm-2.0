"""Due-point scheduling: stock, lanes, admission / swap, scheduler-side
allocation and the client's scheduler-allocation pack mode.

Every order across tasks is by due point -- the global delivered count at
which a target integral reaches the next anchor (finish time) or runs past
the stock (runout); lanes (pack group x episode type) aggregate tasks, and
inside a lane allocation goes to the task furthest behind in anchors.
"""
import numpy as np
import pytest

from x2robot_dataset_v2.streaming.backend import BufferBackend, OpResult
from x2robot_dataset_v2.streaming.client import LeaseClient, group_key, layout_key
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig, IngestPipeline, ProbeResult)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

V3 = ("face_view", "left_wrist_view", "right_wrist_view")
ACT = layout_key({f"c{i}": v for i, v in enumerate(V3)})
VID = layout_key({"c0": "face_view"})


def _state(shares, n_eps=4, buffer_bytes=10_000, est=100):
    manifest = Manifest([(f"t{i}", r, [f"/t{i}/{j}" for j in range(n_eps)])
                         for i, r in enumerate(shares)])
    st = SchedulerState(manifest.task_of, manifest.ratios, buffer_bytes,
                        rng_seed=0, est_ep_bytes=est)
    return manifest, st


def _resident(st, task, anchors=10, size=100, meta=None):
    ep = st.next_ingest_candidate(task)
    assert st.on_ingested(ep, anchor_ranges=np.array([[0, anchors]]),
                          size_bytes=size, now=0.0, meta=meta)
    return ep


class TestStock:
    def test_incremental_matches_recount(self, tmp_path):
        _, st = _state([0.5, 0.5], n_eps=6)
        rng = np.random.default_rng(0)
        eps = [_resident(st, t, anchors=int(rng.integers(3, 30)))
               for t in (0, 0, 0, 1, 1, 1)]

        def check():
            stock, free = st.count_stock()
            np.testing.assert_array_equal(st.stock, stock)
            np.testing.assert_array_equal(st.free_stock, free)
        check()
        leases = st.create_leases("n", {0: 12, 1: 5}, now=1.0,
                                  max_anchors_per_lease=4)
        check()
        st.on_report("n", {leases[0].lease_id: leases[0].anchors.size}, now=2.0)
        check()
        st.expire_leases(now=1e9)
        check()
        st.on_evicted(eps[1])
        check()
        st.save(str(tmp_path / "s"))
        st2 = SchedulerState.load(str(tmp_path / "s.npz"))
        np.testing.assert_array_equal(st2.stock, st.stock)
        np.testing.assert_array_equal(st2.free_stock, st.free_stock)

    def test_leased_stock_is_not_free(self):
        _, st = _state([1.0])
        _resident(st, 0, anchors=10)
        st.create_leases("n", {0: 4}, now=0.0)
        assert st.stock[0] == 6 and st.free_stock[0] == 0


class TestDuePoints:
    def test_finish_time_and_runout(self):
        _, st = _state([0.25, 0.75])
        np.testing.assert_allclose(st.due(), [4.0, 4 / 3])
        np.testing.assert_allclose(st.due([3, 0]), [16.0, 4 / 3])
        st.delivered_anchors[:] = [1, 0]           # D = 1
        np.testing.assert_allclose(st.due(), [8.0, 4 / 3])
        np.testing.assert_allclose(st.due_of([1], [2.0]), [4.0])

    def test_due_of_a_set(self):
        _, st = _state([0.2, 0.3, 0.5])
        st.delivered_anchors[:] = [4, 1, 0]        # D = 5
        assert st.due_set([0, 1], 10) == pytest.approx(5 + (15 - 2.5) / 0.5)
        assert st.due_set(np.array([False, False, True]), 1) == pytest.approx(2.0)

    def test_lane_aggregates(self):
        _, st = _state([0.1, 0.1, 0.8])
        st.set_lanes([0, 0, 1])
        due = st.lane_due_fn()
        np.testing.assert_allclose(due([0, 1], 0.0), [5.0, 1.25])
        np.testing.assert_allclose(due([0], 1.0), [10.0])
        with pytest.raises(ValueError):
            st.set_lanes([0, 1])

    def test_deliveries_stay_booked_at_the_old_shares(self):
        _, st = _state([0.5, 0.5])
        st.delivered_anchors[:] = [50, 50]
        st.set_target([0.1, 0.9])
        st.delivered_anchors[:] = [60, 140]
        np.testing.assert_allclose(st.expected_anchors(), [60, 140])

    def test_victim_is_highest_usage_unleased_unsampled_ok(self):
        _, st = _state([1.0])
        a = _resident(st, 0, anchors=10)
        b = _resident(st, 0, anchors=10)
        (lease,) = st.create_leases("n", {0: 5}, now=0.0)
        used = lease.ep_idx
        other = b if used == a else a
        assert st.peek_victim(0) == other          # the used one is leased
        st.on_report("n", {lease.lease_id: 5}, now=1.0)
        assert st.peek_victim(0) == used           # released: highest usage
        st.on_evicted(used)
        assert st.peek_victim(0) == other          # never sampled, still a victim


class _Backend(BufferBackend):
    def ensure(self, paths):
        return {p: OpResult(True) for p in paths}

    def drop(self, paths):
        return {p: OpResult(True) for p in paths}

    def resident(self, paths):
        return {p: 1.0 for p in paths}

    def stat_bytes(self, paths):
        return {p: 100 for p in paths}

    def open(self, path):
        raise NotImplementedError


class _SyncIngest(IngestPipeline):
    """Work items finish at submit; drops land at once."""

    def _spawn(self, item):
        self._done.put(self._work_inner(item))

    def _drop_async(self, path, *, ep=-1):
        from x2robot_dataset_v2.streaming.scheduler.ingest import (
            _DROP_DONE, _WorkDone, _WorkItem)
        if ep >= 0:
            self._done.put(_WorkDone(item=_WorkItem(ep, -1, path, 0),
                                     kind=_DROP_DONE))


def _pipe(st, manifest, **cfg):
    cfg.setdefault("oversize_alpha", 1.0)
    cfg.setdefault("oversize_min_bytes", 1000)
    return _SyncIngest(
        st, _Backend(), manifest,
        lambda ep, p: ProbeResult(anchor_ranges=np.array([[0, 10]])),
        IngestConfig(probe_workers=0, drop_workers=1, **cfg))


class TestDueAdmission:
    def test_the_lane_that_runs_out_first_then_its_task(self):
        manifest, st = _state([0.1, 0.1, 0.8], buffer_bytes=10_000)
        st.set_lanes([0, 0, 1])
        pipe = _pipe(st, manifest, max_inflight=1)
        spawned = []
        spawn = pipe._spawn
        pipe._spawn = lambda item: (spawned.append(item.task), spawn(item))
        try:
            for i in range(5):
                pipe.step(float(i))
            # lane 1 (share 0.8) is due at 1.25, lane 0 (0.2) at 5; 10 anchors
            # of stock move lane 1's runout to 13.75, so lane 0 is next (its
            # first task by id), then lane 1 until its runout passes lane 0's
            # 55
            assert spawned == [2, 0, 2, 2, 2]
            assert pipe._pending.sum() > 0           # the last one in flight
            pipe._drain_done(5.0)
            assert pipe._pending.sum() == pytest.approx(0.0)
            np.testing.assert_array_equal(st.stock, st.count_stock()[0])
        finally:
            pipe.close()

    def test_pending_stock_is_booked_while_in_flight(self):
        manifest, st = _state([1.0], buffer_bytes=10_000)
        pipe = _pipe(st, manifest, max_inflight=1)
        pipe._spawn = lambda item: None           # never completes
        try:
            pipe.step(0.0)
            assert pipe.inflight == 1 and pipe._pending[0] > 0
        finally:
            pipe.close()


class TestSwap:
    @pytest.mark.parametrize("rate,swapped", [
        (0.0, 1),          # evicts from the lane that lasts longest
        (10.0, 0),         # hysteresis: M = 6000 anchors blocks a marginal swap
    ])
    def test_swap_and_hysteresis(self, rate, swapped):
        # t0 (share 0.9) waits empty-handed; t1 (0.1) holds the buffer
        manifest, st = _state([0.9, 0.1], n_eps=4, buffer_bytes=250, est=100)
        _resident(st, 1, anchors=50)
        _resident(st, 1, anchors=50)
        pipe = _pipe(st, manifest, max_inflight=1, swap_hysteresis_s=600.0)
        pipe._rate_last = rate
        try:
            pipe.step(0.0)
            assert pipe.metrics.swapped == swapped
            assert pipe.metrics.swap_blocked == 1 - swapped
            assert (st.status[st.task_of == 1]
                    == EpStatus.RESIDENT).sum() == 2 - swapped
        finally:
            pipe.close()


def alloc_world(shares, types, layouts, *, ws=1, anchors=100, **svc_kw):
    manifest, st = _state(shares, n_eps=2, buffer_bytes=10**9)
    svc = SchedulerService(st, manifest, None, task_types=types,
                           task_layouts=layouts, pack_events=10,
                           lease_max_anchors=64, world_size=ws, **svc_kw)
    for t in range(len(shares)):
        _resident(st, t, anchors=anchors, meta={"cam_mapping": {}})
    return svc, st


class TestAllocation:
    def test_group_then_lane_then_deficit(self):
        svc, st = alloc_world([0.2, 0.1, 0.3, 0.4], ["X", "X", "Y", "V"],
                              [ACT, ACT, ACT, VID])
        r = svc._lease_alloc({"node_id": "n", "class": "action",
                              "group": None, "n": 60})
        # each task's only resident is now leased: nothing left to lease
        assert r["group"] == group_key(ACT) and r["dry"]
        got = np.zeros(4, int)
        for l in r["leases"]:
            got[int(l["task"][1:])] += len(l["anchors"])
        assert got.sum() == 60 and got[3] == 0
        assert got[0] + got[1] == 30 and got[2] == 30   # lanes X, Y: 0.3 : 0.3
        assert got[0] == 20 and got[1] == 10            # inside X: 0.2 : 0.1

    def test_dry_group(self):
        svc, st = alloc_world([0.5, 0.5], ["X", "V"], [ACT, VID], anchors=3)
        r = svc._lease_alloc({"node_id": "n", "class": "video",
                              "group": group_key(VID), "n": 10})
        assert r["dry"] and sum(len(l["anchors"]) for l in r["leases"]) == 3
        r = svc._lease_alloc({"node_id": "n", "class": "video",
                              "group": None, "n": 10})
        assert r["group"] is None and r["dry"] and r["leases"] == []


def pack_client(**kw):
    kw.setdefault("pack_budget_frames", 26)
    return LeaseClient("http://127.0.0.1:9", "t:0", ["act", "vid"], [0.7, 0.3],
                       batch_size=1, prefetch_anchors=4, deal_mode="pack",
                       pack_alloc="scheduler", **kw)


def pack_lease(ep, n, layout=V3):
    return {"lease_id": 100 + ep, "ep_idx": ep, "path": f"/p{ep}",
            "task": "act", "anchors": list(range(n)), "deadline": 1e12,
            "meta": {"cam_mapping": {f"c{i}": v for i, v in enumerate(layout)},
                     "event_costs": [13] * n}}


class TestSchedulerAllocClient:
    def test_refill_protocol_and_pinning(self):
        cli = pack_client()
        sent = []
        replies = [{"now": 0.0, "group": group_key(ACT), "dry": False,
                    "leases": [pack_lease(0, 1)]},
                   {"now": 0.0, "group": group_key(ACT), "dry": False,
                    "leases": [pack_lease(1, 1)]}]
        cli._post = lambda path, p: (sent.append(p), replies.pop(0))[1]
        cli.refill("action")
        assert sent[0]["group"] is None and sent[0]["class"] == "action"
        assert cli._alloc_group == group_key(ACT)
        cli.refill("action")
        assert sent[1]["group"] == group_key(ACT) and sent[1]["n"] == 1
        b = cli.try_deal("action")
        assert b is not None and len(b.samples) == 2
        assert cli._alloc_group is None              # the next pack is re-chosen

    def test_dry_deals_underfilled_then_unpins(self):
        cli = pack_client()
        cli._post = lambda path, p: {"now": 0.0, "group": group_key(ACT),
                                     "dry": True, "leases": [pack_lease(0, 1)]}
        cli.refill("action")
        b = cli.try_deal("action")
        assert b is not None and len(b.samples) == 1
        assert cli._alloc_group is None and not cli._alloc_dry

    def test_leftovers_never_pin(self):
        cli = pack_client()
        sent = []
        cli._post = lambda path, p: (sent.append(p), {
            "now": 0.0, "group": None, "dry": True, "leases": []})[1]
        cli._add_leases({"now": 0.0, "leases": [pack_lease(0, 1)]})
        cli.refill("action")
        assert sent[-1]["group"] is None


class TestSharedLeases:
    def _st(self):
        _, st = _state([1.0])
        st.set_shared_leases(True)
        ep = _resident(st, 0, anchors=30)
        return st, ep

    def test_one_episode_many_nodes_disjoint_anchors(self):
        st, ep = self._st()
        leases = []
        for node in ("a", "b", "c"):
            leases += st.create_leases(node, {0: 8}, now=0.0,
                                       max_anchors_per_lease=8)
        assert {l.ep_idx for l in leases} == {ep} and len(leases) == 3
        drawn = np.concatenate([l.anchors for l in leases])
        assert np.unique(drawn).size == drawn.size == 24
        assert st.status[ep] == EpStatus.LEASED
        assert st.stock[0] == st.free_stock[0] == 6
        np.testing.assert_array_equal(st.count_stock()[1], st.free_stock)

    def test_pinned_until_the_last_lease_is_released(self):
        st, ep = self._st()
        a = st.create_leases("a", {0: 10}, now=0.0)[0]
        b = st.create_leases("b", {0: 10}, now=0.0)[0]
        st.on_report("a", {a.lease_id: 10}, now=1.0)
        assert st.status[ep] == EpStatus.LEASED
        assert st.peek_victim(0) is None           # still pinned by b
        st.on_report("b", {b.lease_id: 10}, now=2.0)
        assert st.status[ep] == EpStatus.RESIDENT
        assert st.peek_victim(0) == ep
        c = st.create_leases("c", {0: 20}, now=3.0)
        assert sum(l.anchors.size for l in c) == 10   # only the unused 10

    def test_exhausted_leaves_the_rotation(self):
        st, ep = self._st()
        st.create_leases("a", {0: 30}, now=0.0, max_anchors_per_lease=30)
        assert st.create_leases("b", {0: 5}, now=0.0) == []
        assert st.stock[0] == st.free_stock[0] == 0


class TestPackSizeAndGate:
    """Events per pack and the start gate come from the config and the
    events actually ingested, not constants."""

    def _svc(self, **kw):
        manifest, st = _state([0.5, 0.5], n_eps=4, buffer_bytes=10**9)
        pipe = _pipe(st, manifest, max_inflight=1)
        svc = SchedulerService(st, manifest, pipe, task_types=["X", "V"],
                               task_layouts=[ACT, VID], world_size=2, **kw)
        return svc, st, pipe

    def test_pack_events_from_budget_and_measured_cost(self):
        svc, st, pipe = self._svc(pack_budget_frames=3200, max_segments=100)
        try:
            assert svc._pack_n() is None           # nothing measured yet
            pipe._cost_sum, pipe._cost_n = 53.0 * 10, 10
            assert svc._pack_n() == pytest.approx(3200 / 53.0)
            pipe._cost_sum, pipe._cost_n = 10.0 * 10, 10
            assert svc._pack_n() == 100            # capped by max_segments
        finally:
            pipe.close()

    def test_costs_are_booked_from_ingested_events(self):
        svc, st, pipe = self._svc(pack_budget_frames=3200, max_segments=100)
        pipe._probe = lambda ep, p: ProbeResult(
            anchor_ranges=np.array([[0, 2]]),
            meta={"event_costs": [41, 61, 999]})  # event 2 not kept
        try:
            for i in range(3):
                pipe.step(float(i))
            assert pipe.mean_event_cost() == pytest.approx(51.0)
        finally:
            pipe.close()

    def test_gate_threshold_is_ranks_x_depth_x_pack(self):
        svc, st, pipe = self._svc(pack_budget_frames=3200, max_segments=100,
                                  queue_depth=4, warmup_resident_eps=None)
        try:
            assert svc._warm_threshold() is None and svc._warm_at is None
            pipe._cost_sum, pipe._cost_n = 64.0, 1   # 50 events per pack
            assert svc._warm_threshold() == 2 * 4 * 50
            svc._check_warm(0.0)
            assert svc._warm_at is None             # nothing resident yet
            assert svc._pack_class({"node_id": "a"})["wait"]
        finally:
            pipe.close()

    def test_gate_off_and_explicit(self):
        svc, _, pipe = self._svc(warmup_resident_eps=0)
        pipe.close()
        assert svc._warm_at is not None
        svc, _, pipe = self._svc(warmup_resident_eps=7)
        pipe.close()
        assert svc._warm_threshold() == 7
