"""Monitoring counters on SchedulerState: balance (consumed) + freshness.

These back the wandb `stream/*` panel: delivered is issue-time ("issued = used",
so expired leases and dropped packs count), consumed is what nodes reported
actually training on, and the freshness block answers "is the pool turning
over, or are we re-sampling the same residents".
"""
import numpy as np

from x2robot_dataset_v2.streaming.scheduler import EpStatus, SchedulerState

from .test_state import ingest, make_state


class TestConsumedAccounting:
    def test_consumed_tracks_reports_not_issues(self):
        st = make_state(n_eps=4, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep)
        (lease,) = st.create_leases("node0", {0: 10}, now=1.0)
        assert st.delivered_anchors[0] == 10
        assert st.consumed_anchors[0] == 0          # issued != consumed

        st.on_report("node0", {lease.lease_id: 4}, now=2.0)
        assert st.consumed_anchors[0] == 4
        # cumulative, not delta: re-reporting the same total adds nothing
        st.on_report("node0", {lease.lease_id: 4}, now=2.1)
        assert st.consumed_anchors[0] == 4
        st.on_report("node0", {lease.lease_id: 10}, now=3.0)
        assert st.consumed_anchors[0] == 10
        assert st.status[ep] == EpStatus.RESIDENT   # full report releases

    def test_expired_lease_counts_delivered_but_not_consumed(self):
        st = make_state(n_eps=4, n_tasks=1, lease_ttl_s=10.0)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep)
        st.create_leases("node0", {0: 8}, now=0.0)
        st.expire_leases(now=100.0)
        assert st.delivered_anchors[0] == 8         # issue-time accounting
        assert st.consumed_anchors[0] == 0          # nothing ever trained
        # -> consumed/delivered < 1 is the delivery-loss read-out

    def test_over_report_clamped(self):
        st = make_state(n_eps=4, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep)
        (lease,) = st.create_leases("node0", {0: 5}, now=1.0)
        st.on_report("node0", {lease.lease_id: 999}, now=2.0)
        assert st.consumed_anchors[0] == 5          # never exceeds the lease

    def test_unknown_lease_ignored(self):
        st = make_state(n_eps=4, n_tasks=1)
        st.on_report("node0", {12345: 7}, now=1.0)
        assert st.consumed_anchors[0] == 0
        assert st.reports_ignored == 1

    def test_per_task_attribution(self):
        st = make_state(n_eps=8, n_tasks=2)
        for t in (0, 1):
            ep = st.next_ingest_candidate(t)
            ingest(st, ep)
        (l0,) = st.create_leases("node0", {0: 3}, now=1.0)
        (l1,) = st.create_leases("node0", {1: 6}, now=1.0)
        st.on_report("node0", {l0.lease_id: 3, l1.lease_id: 6}, now=2.0)
        assert st.consumed_anchors.tolist() == [3, 6]


class TestFreshness:
    def test_fresh_vs_repeat_split_by_generation(self):
        # one episode only: UNSEEN outranks EVICTED in the ingest queue, so a
        # second candidate would be picked before our re-queued one
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=4)
        # generation 0: every anchor issued is "fresh"
        while True:
            got = st.create_leases("node0", {0: 4}, now=1.0)
            if not got:
                break
            for l in got:
                st.on_report("node0", {l.lease_id: l.anchors.size}, now=1.0)
        assert st.delivered_fresh_anchors == 4
        assert st.delivered_repeat_anchors == 0

        # a real second generation: exhausted -> evicted -> re-ingested
        assert ep in st.eviction_candidates(theta=1.0, now=2.0, ttl_s=1e9)
        st.on_evicted(ep)
        assert st.next_ingest_candidate(0) == ep     # re-queued after evict
        ingest(st, ep, n_anchors=4, now=3.0)
        assert int(st.generation[ep]) == 1
        st.create_leases("node0", {0: 2}, now=4.0)
        assert st.delivered_fresh_anchors == 4       # unchanged
        assert st.delivered_repeat_anchors == 2      # second pass = repeats

    def test_freshness_block_shape_and_ranges(self):
        st = make_state(n_eps=10, n_tasks=2)
        for t in (0, 1):
            for _ in range(3):
                ep = st.next_ingest_candidate(t)
                ingest(st, ep, n_anchors=10, now=0.0)
        st.create_leases("node0", {0: 5}, now=1.0)

        fr = st.stats(now=100.0)["freshness"]
        assert fr["resident"] > 0
        for k in ("resident_usage_p50", "resident_usage_p90",
                  "exhausted_resident_frac", "top1pct_usage_share",
                  "coverage"):
            assert 0.0 <= float(fr[k]) <= 1.0, (k, fr[k])
        # ages are measured from `now`, which the caller passes in
        assert fr["resident_age_s_p50"] == 100.0
        assert fr["resident_age_s_max"] == 100.0
        assert len(fr["coverage_by_task"]) == 2
        assert fr["coverage"] > 0.0     # some episodes have been touched

    def test_age_omitted_without_now(self):
        st = make_state(n_eps=4, n_tasks=1)
        ingest(st, st.next_ingest_candidate(0))
        fr = st.stats()["freshness"]
        assert "resident_age_s_p50" not in fr      # no clock inside the module
        assert "coverage" in fr

    def test_coverage_advances_monotonically(self):
        st = make_state(n_eps=10, n_tasks=1)
        cov = [st.stats()["freshness"]["coverage"]]
        for _ in range(4):
            ep = st.next_ingest_candidate(0)
            if ep is None:
                break
            ingest(st, ep)
            cov.append(st.stats()["freshness"]["coverage"])
        assert cov == sorted(cov) and cov[-1] > cov[0]


class TestStatsShape:
    def test_new_top_level_keys(self):
        st = make_state(n_eps=6, n_tasks=2)
        s = st.stats(now=1.0)
        assert len(s["consumed_anchors_by_task"]) == 2
        # the manifest ratios are the target until the service sets one
        assert abs(st.target_share.sum() - 1.0) < 1e-9


class TestOversizedIsNotARejection:
    """oversized is a config signal (floor/alpha too small), not a data
    problem: it must not feed rejected_count, which /health turns into the
    'coverage bug' read-out tasks_never_delivered."""

    def test_separate_counter_same_terminal_state(self):
        st = make_state(n_eps=4, n_tasks=2)
        ep = st.next_ingest_candidate(0)
        st.on_oversized(ep)
        assert st.status[ep] == EpStatus.REJECTED       # never a candidate again
        assert st.oversized_count.tolist() == [1, 0]
        assert st.rejected_count.tolist() == [0, 0]      # not a reject
        assert st.reserved_bytes[0] == 0                 # reservation released
        s = st.stats()
        assert s["oversized_by_task"] == [1, 0]
        assert s["rejected_by_task"] == [0, 0]

    def test_rejected_unchanged(self):
        st = make_state(n_eps=4, n_tasks=2)
        ep = st.next_ingest_candidate(1)
        st.on_rejected(ep)
        assert st.rejected_count.tolist() == [0, 1]
        assert st.oversized_count.tolist() == [0, 0]
