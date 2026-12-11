"""LeaseClient unit tests: against a real SchedulerService + real HTTP.

Covers the four behaviours validated in the simulator + two reporting
contracts:
- batch-descriptor dealing: B distinct episodes, never a degraded batch
- metadata pass-through: probe.meta -> state -> /lease -> SampleSpec.meta
- TTL self-expiry (0.9x, converted from the server clock anchor)
- cumulative reporting + pruning (books cleared after the final ack;
  released episodes return to the leasable rotation)
"""
import time

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.client import (
    BatchDescriptor, LeaseClient, layout_key)
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig,
    IngestPipeline,
    ProbeResult,
)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import EpStatus, SchedulerState

N_EPS = 6
ANCHORS_PER_EP = 40


def make_world(tmp_path, *, lease_ttl_s=60.0, n_eps=N_EPS):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(n_eps):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "leftImg.mp4").write_bytes(b"x" * 500)
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=11, est_ep_bytes=500,
                           lease_ttl_s=lease_ttl_s)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = lambda ep, p: ProbeResult(
        anchor_ranges=np.array([[0, ANCHORS_PER_EP]], dtype=np.int32),
        meta={"num_frames": ANCHORS_PER_EP, "cam_mapping": {"faceImg": "left"},
              "ep": ep})
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0))
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.05)
    svc.start()
    return svc, state


def wait_all_resident(state, n, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if int((state.status == EpStatus.RESIDENT).sum()) >= n:
            return
        time.sleep(0.02)
    raise TimeoutError("episodes not resident")


def make_client(svc, *, batch=4, prefetch=32, **kw):
    return LeaseClient(f"http://127.0.0.1:{svc.port}", "testhost:0",
                       ["pick"], [1.0], batch_size=batch,
                       prefetch_anchors=prefetch, **kw)


def deal_with_refill(cli, timeout=5.0, want_class=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = cli.try_deal(want_class)
        if b is not None:
            return b
        cli.refill(want_class)
        time.sleep(0.02)
    return None


class TestDealing:
    def test_batch_distinct_and_meta(self, tmp_path):
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc)
            b = deal_with_refill(cli)
            assert isinstance(b, BatchDescriptor)
            assert len(b.samples) == 4
            assert len({s.ep_idx for s in b.samples}) == 4  # distinct within the batch
            for s in b.samples:
                assert s.task == "pick"
                assert s.meta["num_frames"] == ANCHORS_PER_EP  # metadata passed through
                assert s.meta["ep"] == s.ep_idx
                assert 0 <= s.anchor < ANCHORS_PER_EP
                assert s.path
        finally:
            svc.stop()

    def test_anchor_never_repeats_across_batches(self, tmp_path):
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            # prefetch >= B x lease_max_anchors (16): one refill yields B
            # distinct episodes; credit+report at the real cadence so leases
            # complete their lifecycle and return to rotation — otherwise in
            # a small world leases drain the residents and dealing stalls
            # (same mechanism as the simulator's starvation zone, correct)
            cli = make_client(svc, batch=2, prefetch=48)
            seen = set()
            for _ in range(20):
                b = deal_with_refill(cli)
                assert b is not None
                for s in b.samples:
                    key = (s.ep_idx, s.anchor)
                    assert key not in seen  # anchors globally unique (issued = used)
                    seen.add(key)
                    cli.credit(s.lease_id)
                cli.report(force=True)
        finally:
            svc.stop()

    def test_no_degraded_batch(self, tmp_path):
        # residents < B: never enough, must keep returning None
        svc, state = make_world(tmp_path, n_eps=2)
        try:
            wait_all_resident(state, 2)
            cli = make_client(svc, batch=4)
            for _ in range(10):
                cli.refill()
                assert cli.try_deal() is None
            assert cli.stats()["pool_distinct_eps"] <= 2
        finally:
            svc.stop()


class TestTTL:
    def test_self_invalidation(self, tmp_path):
        svc, state = make_world(tmp_path, lease_ttl_s=0.6)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc, batch=4, prefetch=8)
            assert cli.refill() > 0
            time.sleep(0.7)     # > 0.9 x 0.6s: all self-expired
            assert cli.try_deal() is None
            assert cli.expired_purged_anchors > 0
            assert cli.stats()["pool_anchors"] == 0
        finally:
            svc.stop()

    def test_books_pruned_after_hard_expiry(self, tmp_path):
        svc, state = make_world(tmp_path, lease_ttl_s=0.4)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc, batch=4, prefetch=8,
                              expired_prune_grace_s=0.2)
            cli.refill()
            assert cli.stats()["open_leases"] > 0
            time.sleep(0.8)     # hard expiry 0.4 + grace 0.2
            cli.report(force=True)
            assert cli.stats()["open_leases"] == 0  # pruning contract: books don't pile up
        finally:
            svc.stop()


class TestReporting:
    def test_credit_report_release_cycle(self, tmp_path):
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc, batch=4, prefetch=8)
            b = deal_with_refill(cli)
            assert b is not None
            # worker confirms -> report -> a fully consumed lease is released back to rotation
            for s in b.samples:
                cli.credit(s.lease_id)
            assert cli.report(force=True)
            # deal and credit every remaining anchor of each lease; the lease
            # should release: its episode returns to RESIDENT (not stuck LEASED)
            for _ in range(200):
                b2 = cli.try_deal()
                if b2 is None:
                    if cli.refill() == 0:
                        break
                    continue
                for s in b2.samples:
                    cli.credit(s.lease_id)
                cli.report(force=True)
            cli.report(force=True)
            leased = int((state.status == EpStatus.LEASED).sum())
            resident = int((state.status == EpStatus.RESIDENT).sum())
            evicted = int((state.status == EpStatus.EVICTED).sum())
            # an episode that completed its lifecycle is either RESIDENT again
            # or (fully used) evicted by θ to EVICTED — the latter is a normal
            # control-loop action; asserting RESIDENT alone is timing-sensitive.
            assert resident + evicted > 0
            assert cli.stats()["open_leases"] == leased  # books aligned with the server
        finally:
            svc.stop()

    def test_report_is_cumulative_and_idempotent(self, tmp_path):
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc, batch=2, prefetch=8)
            b = deal_with_refill(cli)
            for s in b.samples:
                cli.credit(s.lease_id)
            assert cli.report(force=True)
            delivered_1 = int(state.delivered_anchors.sum())
            # ack watermark: unchanged values are not re-sent (meaningless under idempotent cumulatives)
            assert cli.report(force=True) is False
            cli.credit(b.samples[0].lease_id)       # sent again only with a new increment
            assert cli.report(force=True) is True
            assert int(state.delivered_anchors.sum()) == delivered_1
        finally:
            svc.stop()


class TestValidation:
    def test_bad_ctor_args(self):
        with pytest.raises(ValueError):
            LeaseClient("http://x", "n", ["a"], [1.0], batch_size=0,
                        prefetch_anchors=8)
        with pytest.raises(ValueError):
            LeaseClient("http://x", "n", ["a"], [1.0], batch_size=2,
                        prefetch_anchors=8, ttl_margin=1.5)

    def test_http_failure_is_swallowed(self):
        cli = LeaseClient("http://127.0.0.1:9", "n", ["a"], [1.0],
                          batch_size=2, prefetch_anchors=8,
                          http_timeout_s=0.2)
        assert cli.refill() == 0            # unreachable: no raise, counted
        assert cli.http_errors == 1
        assert cli.try_deal() is None


class TestProtocolGuards:  # regressions
    def test_metaless_lease_rejected(self, tmp_path):
        """Residents on the server without meta (pure-scheduling deployments) -> reject instead of crashing the worker."""
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            with svc._lock:
                state._ep_meta.clear()
            cli = make_client(svc)
            assert cli.refill() == 0
            assert cli.protocol_errors > 0
            assert cli.try_deal() is None
        finally:
            svc.stop()

    def test_missing_now_rejected(self, tmp_path):
        """Response without 'now': a default of 0 yields a ~56-year TTL and
        disables self-expiry/pruning — reject the whole round."""
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc)
            orig = cli._post

            def strip_now(path, payload):
                resp = orig(path, payload)
                if resp is not None:
                    resp.pop("now", None)
                return resp

            cli._post = strip_now
            assert cli.refill() == 0
            assert cli.protocol_errors == 1
            assert cli.stats()["open_leases"] == 0
        finally:
            svc.stop()

    def test_duplicate_lease_id_rejected(self, tmp_path):
        """A bare scheduler restart resets lease_seq and collides: reject, don't overwrite the old book."""
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc)
            assert cli.refill() > 0
            seen = list(cli._books.keys())
            orig = cli._post

            def collide(path, payload):
                resp = orig(path, payload)
                if resp and resp.get("leases"):
                    resp["leases"][0]["lease_id"] = seen[0]
                return resp

            cli._post = collide
            cli.refill()
            assert cli.protocol_errors >= 1
            assert cli._books[seen[0]].dealt == 0      # old book not overwritten
        finally:
            svc.stop()

    def test_task_list_mismatch_ignored(self, tmp_path):
        """Task tables of different length on the two sides: ignore the field rather than let numpy's broadcast blow up the feeder."""
        svc, state = make_world(tmp_path)
        try:
            wait_all_resident(state, N_EPS)
            cli = make_client(svc)
            orig = cli._post

            def widen(path, payload):
                resp = orig(path, payload)
                if resp is not None and "delivered_anchors_by_task" in resp:
                    resp["delivered_anchors_by_task"] = [0, 0, 0]  # wrong length
                return resp

            cli._post = widen
            assert cli.refill() > 0            # leases still accepted, field ignored
            assert cli.protocol_errors >= 1
            # the controller still works (_delivered stays on the cold-start path = by target ratio)
            assert deal_with_refill(cli) is not None
        finally:
            svc.stop()


def make_event_world(tmp_path, *, n_eps=6, n_events=4, cost=13):
    """Event-anchor world: E events per episode, constant cost (for packing tests)."""
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(n_eps):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "leftImg.mp4").write_bytes(b"x" * 500)
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=11, est_ep_bytes=500)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = lambda ep, p: ProbeResult(
        anchor_ranges=np.array([[0, n_events]], dtype=np.int32),
        meta={"anchor_mode": "event", "path": p,
              "cam_mapping": {"faceImg": "left"},
              "events": [{"path": p}] * n_events,
              "event_costs": [cost] * n_events})
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0))
    # packs are allocated by the scheduler, per layout group; shared leases
    # as in production (exclusive ones pin an episode to the rank's first,
    # budget-sized request, so a one-episode world deals one event)
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.05, shared_leases=True,
                           task_layouts=[layout_key({"faceImg": "left"})])
    svc.start()
    return svc, state


def _inject(cli, ep, anchors_costs, *, layout=("left",), lease_id=1000):
    """Inject pool entries directly (bypassing HTTP): anchors_costs = [(anchor, cost), ...]"""
    from collections import deque
    from x2robot_dataset_v2.streaming.client import _LeaseBook
    lease_id = int(lease_id + ep)
    costs = {}
    for a, c in anchors_costs:
        costs[a] = c
    meta = {"anchor_mode": "event",
            "cam_mapping": {f"cam{i}": v for i, v in enumerate(layout)},
            "events": [{}] * (max(costs) + 1),
            "event_costs": [costs.get(i, 1) for i in range(max(costs) + 1)]}
    cli._pool[ep] = deque((lease_id, a) for a, _ in anchors_costs)
    cli._ep_info[ep] = (f"/x/ep_{ep}", "pick", meta)
    cli._books[lease_id] = _LeaseBook(
        size=len(anchors_costs), deal_until=float("inf"),
        hard_expiry=float("inf"))
    cli._gauge_anchors += len(anchors_costs)


def _lone_pack_client(**kw):
    """Bare client with no HTTP interaction (for direct pool injection; the ctor doesn't dial)."""
    kw.setdefault("deal_mode", "pack")
    kw.setdefault("pack_budget_frames", 40)
    return LeaseClient("http://127.0.0.1:9", "t:0", ["pick"], [1.0],
                       batch_size=4, prefetch_anchors=64, **kw)


class TestPackDealing:  # client-side assembly with vga_packing semantics
    def _pack_client(self, svc, **kw):
        kw.setdefault("deal_mode", "pack")
        kw.setdefault("pack_budget_frames", 40)
        return make_client(svc, prefetch=64, **kw)

    def test_budget_and_pack_flag(self, tmp_path):
        svc, state = make_event_world(tmp_path)
        try:
            wait_all_resident(state, 6)
            cli = self._pack_client(svc)          # budget 40, cost 13
            b = deal_with_refill(cli, want_class="video")
            assert b is not None and b.is_pack
            assert len(b.samples) == 3            # 13x3=39 <= 40, the 4th overflows
        finally:
            svc.stop()

    def test_same_episode_multi_event_legal(self, tmp_path):
        svc, state = make_event_world(tmp_path, n_eps=1, n_events=8)
        try:
            wait_all_resident(state, 1)
            cli = self._pack_client(svc)
            b = deal_with_refill(cli, want_class="video")
            assert b is not None
            assert len({s.ep_idx for s in b.samples}) == 1   # all the same episode
            assert len(b.samples) == 3
            # event indices all distinct (dedup unit = (ep, event))
            assert len({s.anchor for s in b.samples}) == len(b.samples)
        finally:
            svc.stop()

    def test_max_segments_cap(self, tmp_path):
        svc, state = make_event_world(tmp_path, cost=1)
        try:
            wait_all_resident(state, 6)
            cli = self._pack_client(svc, pack_budget_frames=10_000,
                                    max_segments=5)
            b = deal_with_refill(cli, want_class="video")
            assert b is not None and len(b.samples) == 5
        finally:
            svc.stop()

    def test_oversize_single_event_pack(self):
        cli = _lone_pack_client(pack_budget_frames=40)
        _inject(cli, 0, [(0, 100)])
        b = cli.try_deal()
        assert b is not None and len(b.samples) == 1   # first event unconditionally

    def test_supply_gating_no_underfull_pack(self):
        cli = _lone_pack_client(pack_budget_frames=100)
        _inject(cli, 0, [(0, 13), (1, 13)])   # pending 26 < 100
        assert cli.try_deal() is None          # wait for refill, no under-filled pack

    def test_layout_groups_never_mix(self):
        # budget 26 = the group's pending cost: passes the supply gate, the pack holds exactly the two events
        cli = _lone_pack_client(pack_budget_frames=26)
        _inject(cli, 0, [(0, 13), (1, 13)], layout=("a",))
        _inject(cli, 1, [(0, 13), (1, 13)], layout=("a", "b"))
        b = cli.try_deal()
        assert b is not None
        keys = {tuple(sorted((s.meta["cam_mapping"] or {}).values()))
                for s in b.samples}
        assert len(keys) == 1                  # single layout

    def test_frame_meta_rejected_loudly(self):
        import pytest as _pytest
        from collections import deque
        from x2robot_dataset_v2.streaming.client import _LeaseBook
        cli = _lone_pack_client()
        cli._pool[0] = deque([(7, 0)])
        cli._ep_info[0] = ("/x/e", "pick", {"cam_mapping": {"c": "v"}})
        cli._books[7] = _LeaseBook(size=1, deal_until=float("inf"),
                                   hard_expiry=float("inf"))
        with _pytest.raises(RuntimeError, match="event_costs"):
            cli.try_deal()

    def test_ctor_validation(self):
        import pytest as _pytest
        with _pytest.raises(ValueError, match="pack_budget_frames"):
            _lone_pack_client(pack_budget_frames=0)
        with _pytest.raises(ValueError, match="deal_mode"):
            _lone_pack_client(deal_mode="nope")
        with _pytest.raises(ValueError, match="removed"):    # client-side allocation
            _lone_pack_client(pack_alloc="client")
        assert not LeaseClient("http://x", "t:0", ["a"], [1.0], batch_size=1,
                               prefetch_anchors=4).scheduler_alloc   # batch: wants


class TestWantsWFQ:  # normalized lag: every task gets its share, big or small
    def _cli(self, names, target, **kw):
        kw.setdefault("batch_size", 1)
        kw.setdefault("prefetch_anchors", 40)
        return LeaseClient("http://127.0.0.1:9", "t:0", names, target, **kw)

    @staticmethod
    def _run(cli, rounds, n):
        idx = {nm: i for i, nm in enumerate(cli.task_names)}
        d = np.zeros(len(idx))
        for _ in range(rounds):
            cli._delivered = d.copy()
            cli._target_cum = cli._target * d.sum()
            for name, k in cli._wants(n).items():
                d[idx[name]] += k
        return d

    def test_small_tasks_get_their_turn(self):
        """One task at half the share, 999 at 0.05% each, 40 anchors a
        refill: the small tasks each get their one anchor per ~2000; an
        absolute deficit handed them nothing."""
        names = ["big"] + [f"s{i}" for i in range(999)]
        target = np.array([0.5] + [0.5 / 999] * 999)
        d = self._run(self._cli(names, target), rounds=50, n=40)
        assert d.sum() == 2000
        assert (d == 0).sum() == 0
        assert d[0] == pytest.approx(1000, abs=2)

    def test_proportional_over_time(self):
        target = np.array([0.6, 0.3, 0.1])
        d = self._run(self._cli(["a", "b", "c"], target), rounds=100, n=7)
        np.testing.assert_allclose(d / d.sum(), target, atol=0.005)

    def test_stock_mask(self):
        cli = self._cli(["a", "b", "c"], [0.4, 0.4, 0.2])
        cli._leasable = np.array([0, 3, 3])
        assert set(cli._wants(10)) == {"b", "c"}          # no stock, not asked


class TestLayoutKey:
    V3 = ("face_view", "left_wrist_view", "right_wrist_view")

    def test_layout_key_ignores_raw_camera_names(self):
        x2 = layout_key({"faceImg": "face_view", "leftImg": "left_wrist_view",
                         "rightImg": "right_wrist_view"})
        robomind = layout_key({"camera_left": "left_wrist_view",
                               "camera_right": "right_wrist_view",
                               "camera_top": "face_view"})
        assert x2 == robomind and x2[0] == "action"
        assert layout_key({"a": "face_view"})[0] == "video"
        assert layout_key(dict(zip("abc", self.V3)), ("action",))[0] == "video"


class TestPackPoisonGuard:  # frame-anchor leases must not enter the pack pool
    def test_refill_rejects_costless_leases(self):
        cli = _lone_pack_client()
        frame_lease = {"lease_id": 1, "ep_idx": 0, "path": "/x/ep_0",
                       "task": "pick", "anchors": [0, 1], "deadline": 1e12,
                       "meta": {"cam_mapping": {"faceImg": "left"}}}   # no event_costs
        added = cli._add_leases({"now": 0.0, "leases": [frame_lease]})
        assert added == 0                      # rejected, none pooled
        assert cli.protocol_errors > 0
        assert cli.try_deal() is None          # no more RuntimeError spin starvation


class TestPackCongruence:  # Wan mod-4 contract verified with real training
    def test_trim_to_mod4_remainder1(self):
        cli = _lone_pack_client(pack_budget_frames=91,    # 7x13: passes the supply gate
                                pack_count_congruence=(4, 1),
                                max_segments=100)
        _inject(cli, 0, [(i, 13) for i in range(7)])   # 7 events
        b = cli.try_deal()
        assert b is not None and len(b.samples) == 5   # 7→5(≡1 mod 4)
        # the 2 rolled-back events are still pooled for the next pack
        assert cli._gauge_anchors == 2
        b2 = cli.try_deal()
        assert b2 is None or len(b2.samples) % 4 == 1

    def test_unsatisfiable_trim_returns_everything(self):
        """A (4,0)-style config with 1 % m != r: trimming down to one spec
        still fails -> everything goes back.  The last spec used to be popped
        and then neither dealt nor returned (anchor silently lost, lease left
        waiting for TTL)."""
        cli = _lone_pack_client(pack_budget_frames=39,    # 3x13
                                pack_count_congruence=(4, 0))
        _inject(cli, 0, [(i, 13) for i in range(3)])
        assert cli.try_deal() is None
        assert cli._gauge_anchors == 3
        assert cli._books[1000].dealt == 0

    def test_bookkeeping_restored(self):
        cli = _lone_pack_client(pack_budget_frames=78,    # 6x13: passes the supply gate
                                pack_count_congruence=(4, 1))
        _inject(cli, 0, [(i, 13) for i in range(6)])
        b = cli.try_deal()
        assert len(b.samples) == 5
        book = cli._books[1000]
        assert book.dealt == 5                          # 6 dealt, 1 returned
