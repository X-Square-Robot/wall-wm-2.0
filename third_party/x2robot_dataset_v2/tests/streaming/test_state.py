"""Unit tests for SchedulerState — the pure-logic scheduler core.

Covers the design invariants:
- anchor no-collision (within a residency, across residencies, across leases)
- exclusive leases
- issue-time accounting + idempotent cumulative reports
- byte accounting under long-tailed episode sizes
- bucket lazy deletion
- snapshot round-trip incl. RNG continuation
- determinism (same seed + same call sequence -> same decisions)
- scale integration test (5M episodes)
"""
import json
import time

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.scheduler import (
    EpStatus, SchedulerState, SnapshotFormatError)


def make_state(n_eps=20, n_tasks=2, buffer_bytes=1_000_000, seed=42, **kw):
    task_of = np.arange(n_eps) % n_tasks
    ratios = np.full(n_tasks, 1.0 / n_tasks)
    kw.setdefault("est_ep_bytes", 100)
    return SchedulerState(task_of, ratios, buffer_bytes, rng_seed=seed, **kw)


def ingest(st, ep, n_anchors=100, size_bytes=100, now=0.0):
    assert st.on_ingested(ep, anchor_ranges=np.array([[0, n_anchors]]),
                          size_bytes=size_bytes, now=now)


# ----------------------------------------------------------------------
# Lifecycle
# ----------------------------------------------------------------------

class TestLifecycle:
    def test_full_cycle(self):
        st = make_state()
        ep = st.next_ingest_candidate(0)
        assert ep is not None and st.status[ep] == EpStatus.INGESTING
        ingest(st, ep)
        assert st.status[ep] == EpStatus.RESIDENT

        leases = st.create_leases("node0", {0: 10}, now=1.0)
        assert len(leases) == 1 and leases[0].ep_idx == ep
        assert st.status[ep] == EpStatus.LEASED
        assert leases[0].anchors.size == 10

        st.on_report("node0", {leases[0].lease_id: 10}, now=2.0)
        assert st.status[ep] == EpStatus.RESIDENT

        # consume everything -> eviction candidate
        while True:
            got = st.create_leases("node0", {0: 50}, now=3.0)
            if not got:
                break
            for l in got:
                st.on_report("node0", {l.lease_id: l.anchors.size}, now=3.0)
        cands = st.eviction_candidates(theta=1.0, now=4.0, ttl_s=1e9)
        assert ep in cands
        st.on_evicted(ep)
        assert st.status[ep] == EpStatus.EVICTED

    def test_rejected_never_candidate_again(self):
        st = make_state(n_eps=2, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        st.on_rejected(ep)
        assert st.status[ep] == EpStatus.REJECTED
        assert st.rejected_count[0] == 1
        seen = set()
        while (e := st.next_ingest_candidate(0)) is not None:
            seen.add(e)
            st.on_rejected(e)
        assert ep not in seen

    def test_state_guard_raises(self):
        st = make_state()
        with pytest.raises(ValueError, match="expected INGESTING"):
            ingest(st, 0)  # ep 0 is UNSEEN, not INGESTING


# ----------------------------------------------------------------------
# Anchor no-collision
# ----------------------------------------------------------------------

class TestAnchors:
    def test_no_collision_within_residency(self):
        st = make_state()
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        seen = np.zeros(0, dtype=np.int32)
        for _ in range(10):
            leases = st.create_leases("n", {0: 10}, now=0.0)
            assert len(leases) == 1
            a = leases[0].anchors
            assert np.intersect1d(a, seen).size == 0
            seen = np.union1d(seen, a)
            st.on_report("n", {leases[0].lease_id: a.size}, now=0.0)
        assert seen.size == 100  # exactly exhausted, no dupes

    def test_no_collision_across_residencies(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        l1 = st.create_leases("n", {0: 30}, now=0.0)[0]
        st.on_report("n", {l1.lease_id: 30}, now=0.0)
        # evict via TTL, then re-ingest the same episode
        st.on_evicted(st.eviction_candidates(theta=2.0, now=1e9, ttl_s=1.0)[0])
        ep2 = st.next_ingest_candidate(0)
        assert ep2 == ep
        ingest(st, ep2, n_anchors=100)
        l2 = st.create_leases("n", {0: 70}, now=1.0, max_anchors_per_lease=1000)[0]
        assert np.intersect1d(l1.anchors, l2.anchors).size == 0
        assert l2.anchors.size == 70  # exactly the remainder

    def test_anchors_respect_ranges(self):
        st = make_state()
        ep = st.next_ingest_candidate(0)
        st.on_ingested(ep, anchor_ranges=np.array([[10, 20], [50, 60]]),
                       size_bytes=100, now=0.0)
        lease = st.create_leases("n", {0: 20}, now=0.0)[0]
        a = lease.anchors
        assert a.size == 20
        assert np.all(((a >= 10) & (a < 20)) | ((a >= 50) & (a < 60)))

    def test_exhausted_episode_yields_no_lease(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=5)
        l = st.create_leases("n", {0: 5}, now=0.0)[0]
        st.on_report("n", {l.lease_id: 5}, now=0.0)
        assert st.create_leases("n", {0: 5}, now=0.0) == []
        # exhausted -> eviction candidate at theta=1.0
        assert ep in st.eviction_candidates(theta=1.0, now=0.0, ttl_s=1e9)

    def test_issue_time_accounting(self):
        st = make_state()
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        st.create_leases("n", {0: 10}, now=0.0)
        assert st.used_count[ep] == 10          # counted at issue, no report yet
        assert st.delivered_anchors[0] == 10


# ----------------------------------------------------------------------
# Exclusive lease + expiry (tier 1 failure semantics)
# ----------------------------------------------------------------------

class TestLeases:
    def test_exclusive(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=1000)
        assert len(st.create_leases("nodeA", {0: 10}, now=0.0)) == 1
        # same episode must not be granted again while leased
        assert st.create_leases("nodeB", {0: 10}, now=0.0) == []

    def test_expiry_releases_episode_not_anchors(self):
        st = make_state(n_eps=1, n_tasks=1, lease_ttl_s=10.0)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        l = st.create_leases("nodeA", {0: 30}, now=0.0)[0]
        assert st.expire_leases(now=5.0) == []          # not yet
        assert st.expire_leases(now=11.0) == [l.lease_id]
        assert st.status[ep] == EpStatus.RESIDENT       # episode leasable again
        l2 = st.create_leases("nodeB", {0: 100}, now=12.0,
                              max_anchors_per_lease=1000)[0]
        # issued-but-unconsumed anchors are NOT recycled
        assert np.intersect1d(l.anchors, l2.anchors).size == 0
        assert l2.anchors.size == 70

    def test_report_idempotent_and_unknown_ignored(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        l = st.create_leases("n", {0: 10}, now=0.0)[0]
        st.on_report("n", {l.lease_id: 10}, now=1.0)
        st.on_report("n", {l.lease_id: 10}, now=2.0)    # duplicate: no effect
        st.on_report("n", {99999: 10}, now=2.0)         # unknown: ignored
        st.on_report("other", {l.lease_id: 10}, now=2.0)  # wrong node: ignored
        assert st.status[ep] == EpStatus.RESIDENT

    def test_wants_split_across_episodes(self):
        st = make_state(n_eps=6, n_tasks=1, buffer_bytes=10_000)
        for _ in range(3):
            ep = st.next_ingest_candidate(0)
            ingest(st, ep, n_anchors=8)
        leases = st.create_leases("n", {0: 20}, now=0.0)
        assert sum(l.anchors.size for l in leases) == 20
        assert len(leases) == 3  # 8 + 8 + 4 across three episodes


# ----------------------------------------------------------------------
# Byte-based slots (long tail: account by bytes)
# ----------------------------------------------------------------------

class TestSlots:
    def test_byte_accounting_and_reservation(self):
        st = make_state(n_eps=10, n_tasks=2, buffer_bytes=1000,
                        est_ep_bytes=100)
        held = lambda: (st.occupied_bytes + st.reserved_bytes).tolist()
        assert held() == [0, 0]
        ep = st.next_ingest_candidate(0)
        assert held() == [100, 0]                    # reserved estimate
        ingest(st, ep, size_bytes=350)               # actual bigger than est.
        assert held() == [350, 0]                    # corrected to actual
        st.on_evicted(st.eviction_candidates(
            theta=0.0, now=0.0, ttl_s=0.0)[0])
        assert held() == [0, 0]                      # freed

    def test_rejected_releases_reservation(self):
        st = make_state(buffer_bytes=1000, est_ep_bytes=100)
        ep = st.next_ingest_candidate(0)
        st.on_rejected(ep)
        assert st.reserved_bytes[0] == 0


# ----------------------------------------------------------------------
# Candidate selection: unseen order, buckets, lazy deletion
# ----------------------------------------------------------------------

class TestCandidates:
    def test_unseen_respects_task(self):
        st = make_state(n_eps=10, n_tasks=2)
        for _ in range(5):
            ep = st.next_ingest_candidate(1)
            assert st.task_of[ep] == 1
        assert st.next_ingest_candidate(1) is None   # task 1 exhausted

    def test_unseen_before_evicted(self):
        st = make_state(n_eps=4, n_tasks=1)
        e0 = st.next_ingest_candidate(0)
        ingest(st, e0, n_anchors=10)
        st.create_leases("n", {0: 5}, now=0.0)
        st.expire_leases(now=1e9)
        st.on_evicted(st.eviction_candidates(theta=0.0, now=1e9, ttl_s=0.0)[0])
        nxt = st.next_ingest_candidate(0)
        assert nxt != e0                              # UNSEEN preferred
        assert st.status[e0] == EpStatus.EVICTED

    def test_bucket_orders_by_usage(self):
        st = make_state(n_eps=2, n_tasks=1, buffer_bytes=10_000)
        usages = {}
        for take in (80, 20):                        # ep A 80%, ep B 20%
            ep = st.next_ingest_candidate(0)
            ingest(st, ep, n_anchors=100)
            for l in st.create_leases("n", {0: take}, now=0.0):
                st.on_report("n", {l.lease_id: l.anchors.size}, now=0.0)
            usages[ep] = take
        for ep in st.eviction_candidates(theta=0.0, now=0.0, ttl_s=0.0):
            st.on_evicted(ep)
        # lower-usage episode must come back first
        first = st.next_ingest_candidate(0)
        assert usages[first] == 20

    def test_stale_bucket_entry_skipped(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        st.on_evicted(st.eviction_candidates(theta=0.0, now=0, ttl_s=0)[0])
        # re-ingest through the bucket, then evict again -> two pushes existed;
        # the stale first entry must not resurface after the second pop
        e2 = st.next_ingest_candidate(0)
        assert e2 == ep
        ingest(st, e2, n_anchors=100)
        st.on_evicted(st.eviction_candidates(theta=0.0, now=0, ttl_s=0)[0])
        assert st.next_ingest_candidate(0) == ep
        assert st.next_ingest_candidate(0) is None    # no ghost duplicates


# ----------------------------------------------------------------------
# Determinism + snapshot (reproducible / exact resume)
# ----------------------------------------------------------------------

def drive(st, steps=30):
    """A fixed deterministic op sequence; returns decision trace."""
    trace = []
    for i in range(steps):
        t = i % st.n_tasks
        if i % 3 == 0:
            ep = st.next_ingest_candidate(t)
            if ep is not None:
                ingest(st, ep, n_anchors=50, now=float(i))
                trace.append(("ing", ep))
        leases = st.create_leases(f"n{i % 2}", {t: 7}, now=float(i))
        for l in leases:
            trace.append(("lease", l.ep_idx, tuple(l.anchors.tolist())))
            if i % 2 == 0:
                st.on_report(l.node_id, {l.lease_id: l.anchors.size},
                             now=float(i))
        for ep in st.eviction_candidates(theta=0.9, now=float(i), ttl_s=1e9):
            st.on_evicted(ep)
            trace.append(("evict", ep))
    return trace


class TestDeterminismAndSnapshot:
    def test_same_seed_same_trace(self):
        t1 = drive(make_state(n_eps=12, seed=7))
        t2 = drive(make_state(n_eps=12, seed=7))
        assert t1 == t2

    def test_different_seed_different_trace(self):
        assert (drive(make_state(n_eps=12, seed=7))
                != drive(make_state(n_eps=12, seed=8)))

    def test_snapshot_resume_is_deterministic(self, tmp_path):
        """The crash-recovery promise is "same snapshot -> subsequent
        decisions uniquely determined", not step-by-step equality with a
        process that never crashed — in-flight leases are not persisted by
        design (a node's report of an unknown id is ignored, the episode is
        leasable again, burnt anchors cannot collide), so a fork across the
        crash is allowed.  Verified here: loading the same snapshot twice and
        driving on gives identical results."""
        a = make_state(n_eps=12, seed=7)
        drive(a, steps=15)
        p = str(tmp_path / "snap.npz")
        a.save(p)
        b1 = SchedulerState.load(p)
        b2 = SchedulerState.load(p)
        assert drive(b1, steps=15) == drive(b2, steps=15)

    def test_snapshot_preserves_used_anchors(self, tmp_path):
        a = make_state(n_eps=1, n_tasks=1, seed=3)
        ep = a.next_ingest_candidate(0)
        ingest(a, ep, n_anchors=100)
        l1 = a.create_leases("n", {0: 40}, now=0.0)[0]
        p = str(tmp_path / "s.npz")
        a.save(p)
        b = SchedulerState.load(p)
        # leases are transient: episode is RESIDENT again after load, but the
        # 40 issued anchors stay burned
        assert b.status[ep] == EpStatus.RESIDENT
        l2 = b.create_leases("n", {0: 100}, now=1.0)[0]
        assert np.intersect1d(l1.anchors, l2.anchors).size == 0
        assert l2.anchors.size == 60

    def test_stats_shape(self):
        st = make_state()
        s = st.stats()
        assert s["eps_by_status"]["UNSEEN"] == 20
        assert s["buffer_fill"] == 0.0


# ----------------------------------------------------------------------
# Scale integration test (5M episodes)
# ----------------------------------------------------------------------

class TestScale:
    def test_5m_episodes(self):
        n, t = 5_000_000, 200
        t0 = time.perf_counter()
        st = make_state(n_eps=n, n_tasks=t, buffer_bytes=40_000_000_000_000,
                        est_ep_bytes=100_000_000)
        init_s = time.perf_counter() - t0
        assert init_s < 10.0, f"init took {init_s:.1f}s"

        t0 = time.perf_counter()
        for i in range(1000):
            ep = st.next_ingest_candidate(i % t)
            ingest(st, ep, n_anchors=2000, size_bytes=100_000_000)
        for i in range(100):
            leases = st.create_leases("n", {i % t: 64}, now=0.0)
            assert leases
        ops_s = time.perf_counter() - t0
        assert ops_s < 5.0, f"1000 ingests + 100 leases took {ops_s:.1f}s"

        t0 = time.perf_counter()
        st.eviction_candidates(theta=0.9, now=1.0, ttl_s=1e9)
        assert time.perf_counter() - t0 < 1.0


# ----------------------------------------------------------------------
# Regression tests for review fixes
# ----------------------------------------------------------------------

class TestReviewFixes:
    def test_task_id_overflow_rejected(self):
        with pytest.raises(ValueError, match="out of range"):
            SchedulerState(np.array([0, 70000]), np.array([0.5, 0.5]), 1000)

    def test_negative_task_rejected(self):
        with pytest.raises(ValueError, match="out of range"):
            SchedulerState(np.array([0, -1]), np.array([0.5, 0.5]), 1000)

    def test_overlapping_ranges_merged(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        assert st.on_ingested(ep, anchor_ranges=np.array([[0, 10], [5, 15]]),
                              size_bytes=100, now=0.0)
        assert st.total_anchors[ep] == 15          # unique count, not 20
        got = np.zeros(0, dtype=np.int32)
        while (ls := st.create_leases("n", {0: 50}, now=0.0)):
            for l in ls:
                got = np.union1d(got, l.anchors)
                st.on_report("n", {l.lease_id: l.anchors.size}, now=0.0)
        assert got.size == 15                      # fully drainable
        # exhausted -> theta=1.0 eviction reachable
        assert ep in st.eviction_candidates(theta=1.0, now=0.0, ttl_s=1e9)

    def test_empty_ranges_rejected(self):
        st = make_state(buffer_bytes=1000, est_ep_bytes=100)
        ep = st.next_ingest_candidate(0)
        ok = st.on_ingested(ep, anchor_ranges=np.zeros((0, 2), dtype=np.int32),
                            size_bytes=100, now=0.0)
        assert ok is False
        assert st.status[ep] == EpStatus.REJECTED
        assert st.rejected_count[0] == 1
        assert st.reserved_bytes[0] == 0           # reservation released
        # never becomes a candidate again -> no reingest loop
        while (e := st.next_ingest_candidate(0)) is not None:
            assert e != ep
            st.on_rejected(e)

    def test_task_bounds_validated(self):
        st = make_state(n_tasks=2)
        with pytest.raises(ValueError, match="out of range"):
            st.next_ingest_candidate(99)
        with pytest.raises(ValueError, match="out of range"):
            st.create_leases("n", {99: 1}, now=0.0)

    def test_snapshot_suffix_and_atomic(self, tmp_path):
        st = make_state(n_eps=4, seed=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep)
        bare = str(tmp_path / "snap")               # no .npz on either side
        st.save(bare)
        b = SchedulerState.load(bare)
        assert b.status[ep] == EpStatus.RESIDENT
        leftovers = [f for f in tmp_path.iterdir() if ".tmp" in f.name]
        assert leftovers == []                      # atomic replace, no debris

    def test_reports_ignored_counter(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep)
        l = st.create_leases("n", {0: 5}, now=0.0)[0]
        st.on_report("n", {99999: 5}, now=0.0)          # unknown id
        st.on_report("other", {l.lease_id: 5}, now=0.0)  # node mismatch
        assert st.stats()["reports_ignored"] == 2
        st.on_report("n", {l.lease_id: 5}, now=0.0)      # valid one still works
        assert st.status[ep] == EpStatus.RESIDENT


class TestIngestAborted:
    def test_aborted_returns_to_candidates(self):
        st = make_state(n_eps=1, n_tasks=1, buffer_bytes=1000, est_ep_bytes=100)
        ep = st.next_ingest_candidate(0)
        assert st.reserved_bytes[0] == 100            # estimate reserved
        st.on_ingest_aborted(ep)
        assert st.status[ep] == EpStatus.EVICTED
        assert st.reserved_bytes[0] == 0              # reservation released
        assert st.next_ingest_candidate(0) == ep     # retryable

    def test_aborted_requeue_false_parks_episode(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        st.on_ingest_aborted(ep, requeue=False)
        assert st.next_ingest_candidate(0) is None   # does not come back on its own

    def test_aborted_guard(self):
        st = make_state()
        with pytest.raises(ValueError, match="expected INGESTING"):
            st.on_ingest_aborted(0)

    def test_aborted_then_ingest_keeps_used_anchors(self):
        """An aborted retry must not lose the cross-residency dedup memory."""
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=100)
        l1 = st.create_leases("n", {0: 40}, now=0.0)[0]
        st.on_report("n", {l1.lease_id: 40}, now=0.0)
        st.on_evicted(st.eviction_candidates(theta=2.0, now=1e9, ttl_s=1.0)[0])
        ep2 = st.next_ingest_candidate(0)
        st.on_ingest_aborted(ep2)                    # first re-entry fails
        ep3 = st.next_ingest_candidate(0)
        ingest(st, ep3, n_anchors=100)               # second succeeds
        l2 = st.create_leases("n", {0: 100}, now=1.0,
                              max_anchors_per_lease=1000)[0]
        assert np.intersect1d(l1.anchors, l2.anchors).size == 0
        assert l2.anchors.size == 60


class TestSnapshotFormat:
    def _two_resident(self):
        task_of = np.zeros(2, dtype=np.uint16)
        st = SchedulerState(task_of, np.array([1.0]), 10_000, rng_seed=1,
                            est_ep_bytes=1000)
        assert st.next_ingest_candidate(0) is not None
        assert st.next_ingest_candidate(0) is not None
        st.on_ingested(0, anchor_ranges=np.array([[0, 10]], dtype=np.int32),
                       size_bytes=1000, now=0.0, meta={"path": "/x/a"})
        st.on_ingested(1, anchor_ranges=np.array([[0, 10]], dtype=np.int32),
                       size_bytes=1000, now=0.0, meta=None)
        return st

    @pytest.mark.parametrize("key", [
        "task_ratio", "generation", "ep_meta_json", "probed_a_events",
        "meta.generations_advanced"])
    def test_older_format_refused(self, tmp_path, key):
        """Streaming snapshots are not backward compatible: one lacking a
        field the current scheduler writes is refused by name, never
        filled with defaults."""
        view = self._two_resident().snapshot_view()
        if key.startswith("meta."):
            meta = json.loads(bytes(view["meta_json"]).decode())
            meta.pop(key[len("meta."):])
            view["meta_json"] = np.frombuffer(json.dumps(meta).encode(),
                                              dtype=np.uint8)
        elif key == "ep_meta_json":
            view.pop("ep_meta_obj")              # write_snapshot then writes none
        else:
            view.pop(key)
        p = str(tmp_path / "old.npz")
        SchedulerState.write_snapshot(view, p)
        with pytest.raises(SnapshotFormatError, match=key):
            SchedulerState.load(p, now=0.0)

    def test_new_snapshot_metaless_resident_kept(self, tmp_path):
        """A missing meta is legal (simulator / pure scheduling
        deployments): the resident is kept; those with meta restore as
        usual. Crash protection is the client's rejection."""
        st = self._two_resident()
        p = str(tmp_path / "snap.npz")
        st.save(p)
        st2 = SchedulerState.load(p)
        assert st2.status[0] == EpStatus.RESIDENT
        assert st2.status[1] == EpStatus.RESIDENT      # kept even without meta
        assert st2.ep_meta(0) == {"path": "/x/a"}
        assert st2.ep_meta(1) is None


class TestResidentBucketScale:  # eviction O(N) -> O(victims)
    def test_eviction_calls_fast_at_1m(self):
        """1M episodes, 200k residents: the swap victim lookup and the θ/TTL
        scan must both be decoupled from N (the old O(N) full scan was
        ~100ms at this scale, ~2s/call under the lock at 80M)."""
        import time as _t
        n = 1_000_000
        task_of = np.zeros(n, dtype=np.uint16)
        st = SchedulerState(task_of, np.array([1.0]), 10**12, rng_seed=1,
                            est_ep_bytes=100_000_000)
        n_res = 200_000
        # lay out the resident state directly (1M ingests through the public API is too slow; test fixture exemption)
        st.status[:n_res] = EpStatus.RESIDENT
        st.total_anchors[:n_res] = 100
        st.used_count[:n_res] = np.random.default_rng(0).integers(
            1, 100, size=n_res)
        st.size_bytes[:n_res] = 100_000_000
        st.resident_since[:n_res] = 1000.0
        st.occupied_bytes[0] = int(n_res) * 100_000_000
        for e in range(n_res):
            st._res_push(e)
            st._ttl_fifo.append((1000.0, e))
        t0 = _t.perf_counter()
        victims = []
        for _ in range(5):
            v = st.peek_victim(0)
            victims.append(v)
            st.on_evicted(v, requeue=False)
        dt_evict = _t.perf_counter() - t0
        assert len(set(victims)) == 5
        # victims come from the top level (highest usage within 1/256 granularity)
        assert (st.used_count[victims] >= 95).all()
        t0 = _t.perf_counter()
        cands = st.eviction_candidates(theta=1.0, now=1010.0, ttl_s=3600.0)
        dt_scan = _t.perf_counter() - t0
        assert cands == []          # none exhausted, none expired
        # thresholds leave room for CI jitter; the order of magnitude stands:
        # the old O(N) full scan is ~100ms at this scale
        assert dt_evict < 0.25, f"swap victims {dt_evict*1e3:.1f}ms"
        assert dt_scan < 0.25, f"θ/TTL scan {dt_scan*1e3:.1f}ms"


class TestResidentBucketDuplicates:  # F1 regression
    """_release_lease re-pushes into the resident bucket on every release and
    most releases stay in the same level (64 anchors/lease vs 100 anchors
    per level) -> the same ep hangs twice in one level.  The old lazy
    deletion validated only (status, bucket), so both entries were "valid":
    eviction popped the same ep twice -> the second on_evicted hit the
    RESIDENT assert and the whole eviction step crashed; the θ scan returned
    duplicates.  Fix: push-stamp triple validation, stale entries always
    fail."""

    def _leased_released_once(self, st, ep, n=8, now=0.0):
        """Lease n anchors and let the lease expire: used grows by n, the
        driver is _release_lease's same-level re-push (total 25600 -> n=8 is
        far below 100 anchors per level)."""
        got = st.create_leases("n", {0: n}, now=now,
                               max_anchors_per_lease=n)
        assert [l.ep_idx for l in got] == [ep]
        st.expire_leases(now=now + st.lease_ttl_s + 1)

    def test_swap_victim_no_double_pop(self):
        task_of = np.zeros(1, dtype=np.uint16)
        st = SchedulerState(task_of, np.array([1.0]), 10_000, rng_seed=1,
                            est_ep_bytes=1000)
        assert st.next_ingest_candidate(0) == 0
        st.on_ingested(0, anchor_ranges=np.array([[0, 25600]],
                                                 dtype=np.int32),
                       size_bytes=1000, now=0.0)
        self._leased_released_once(st, 0)      # level 0 now holds two entries
        assert st.peek_victim(0) == 0
        st.on_evicted(0, requeue=False)        # may be evicted only once
        assert st.status[0] == EpStatus.EVICTED
        # the duplicate entry must not offer the evicted episode again
        assert st.peek_victim(0) is None

    def test_theta_scan_no_duplicates(self):
        task_of = np.zeros(3, dtype=np.uint16)
        st = SchedulerState(task_of, np.array([1.0]), 10_000, rng_seed=1,
                            est_ep_bytes=1000)
        for _ in range(3):
            ep = st.next_ingest_candidate(0)   # candidate order is random; follow the return value
            assert ep is not None
            st.on_ingested(ep, anchor_ranges=np.array([[0, 25600]],
                                                      dtype=np.int32),
                           size_bytes=1000, now=0.0)
        # lease each once (fewest-used rotation naturally reaches each) then expire all
        for _ in range(3):
            got = st.create_leases("n", {0: 8}, now=0.0,
                                   max_anchors_per_lease=8)
            assert len(got) == 1
        st.expire_leases(now=st.lease_ttl_s + 1)
        # tiny θ: all three cross the line.  The old θ loop appended without
        # entering seen -> the same-level duplicates returned [., ., ., ., ., .]
        cands = st.eviction_candidates(theta=1e-9, now=10.0,
                                       ttl_s=float("inf"))
        assert sorted(cands) == [0, 1, 2], f"θ scan duplicates: {cands}"

    def test_stale_entry_cannot_shadow_later_state(self):
        """stamp semantics: after a release re-push the old entry can never
        validate on any path (even if status/bucket happen to match again)."""
        task_of = np.zeros(1, dtype=np.uint16)
        st = SchedulerState(task_of, np.array([1.0]), 10_000, rng_seed=1,
                            est_ep_bytes=1000)
        assert st.next_ingest_candidate(0) == 0
        st.on_ingested(0, anchor_ranges=np.array([[0, 25600]],
                                                 dtype=np.int32),
                       size_bytes=1000, now=0.0)
        for i in range(3):                     # three same-level re-pushes: four entries
            self._leased_released_once(st, 0, now=float(i * 10_000))
        # only the newest entry counts: one victim, then none
        assert st.peek_victim(0) == 0
        st.on_evicted(0, requeue=False)
        assert st.peek_victim(0) is None


class TestGenerationRollover:  # generation advance: oversampling support for F_i > inventory
    def _exhaust(self, st, ep, total):
        """Lease every anchor of ep (issued = used)."""
        drawn = 0
        while drawn < total:
            got = st.create_leases("n", {0: total - drawn}, now=0.0,
                                   max_anchors_per_lease=total)
            assert got, "leases must be granted before exhaustion"
            drawn += sum(l.anchors.size for l in got)
            st.expire_leases(now=st.lease_ttl_s + 1)
        assert st.used_count[ep] == total

    def test_exhausted_episode_reincarnates(self):
        """Exhausted -> two-phase eviction -> requeue advances the generation:
        +1, used set cleared, ingestable and leasable again, delivered
        cumulative not rolled back (epoch axis)."""
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=10, size_bytes=100)
        self._exhaust(st, ep, 10)
        delivered0 = int(st.delivered_anchors[0])
        # old behaviour: an exhausted episode skipped requeue = dead forever, the task starved
        st.on_evicted(ep, requeue=False)
        st.requeue_evicted(ep)
        assert st.generation[ep] == 1
        assert st.generations_advanced == 1
        assert st.used_count[ep] == 0
        assert ep not in st._used_anchors
        # next generation: ingestable again, every anchor drawable again
        assert st.next_ingest_candidate(0) == ep
        ingest(st, ep, n_anchors=10, size_bytes=100)
        got = st.create_leases("n", {0: 4}, now=0.0)
        assert sum(l.anchors.size for l in got) == 4
        assert int(st.delivered_anchors[0]) == delivered0 + 4  # cumulative

    def test_direct_requeue_path_also_advances(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=5, size_bytes=100)
        self._exhaust(st, ep, 5)
        st.on_evicted(ep, requeue=True)        # direct path (used by the θ scan)
        assert st.generation[ep] == 1
        assert st.next_ingest_candidate(0) == ep

    def test_partial_use_does_not_advance(self):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=10, size_bytes=100)
        st.create_leases("n", {0: 3}, now=0.0)
        st.expire_leases(now=st.lease_ttl_s + 1)
        st.on_evicted(ep, requeue=True)
        assert st.generation[ep] == 0          # not exhausted, no generation advance
        assert st.used_count[ep] == 3          # used set kept (cross-residency dedup)

    def test_generation_survives_snapshot(self, tmp_path):
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=5, size_bytes=100)
        self._exhaust(st, ep, 5)
        st.on_evicted(ep, requeue=True)
        p = str(tmp_path / "snap.npz")
        st.save(p)
        st2 = SchedulerState.load(p, now=0.0)
        assert st2.generation[ep] == 1
        assert st2.generations_advanced == 1

    def test_oversized_count_survives_snapshot(self, tmp_path):
        st = make_state(n_eps=1, n_tasks=1)
        st.on_oversized(st.next_ingest_candidate(0))
        p = str(tmp_path / "snap.npz")
        st.save(p)
        assert SchedulerState.load(p, now=0.0).oversized_count[0] == 1


class TestGenerationReviewFixes:  # regressions
    def _exhaust(self, st, ep, total):
        drawn = 0
        while drawn < total:
            got = st.create_leases("n", {0: total - drawn}, now=0.0,
                                   max_anchors_per_lease=total)
            assert got
            drawn += sum(l.anchors.size for l in got)
            st.expire_leases(now=st.lease_ttl_s + 1)

    def test_load_buckets_lost_ingest_once(self, tmp_path):
        """An episode snapshotted mid re-ingest (INGESTING, with a used set)
        is bucketed exactly once on resume — steps 3 and 4 each pushing it
        used to leave two entries."""
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=5, size_bytes=100)
        st.create_leases("n", {0: 2}, now=0.0)
        st.expire_leases(now=st.lease_ttl_s + 1)
        st.on_evicted(ep, requeue=True)
        assert st.next_ingest_candidate(0) == ep       # re-ingest in flight
        p = str(tmp_path / "snap.npz")
        st.save(p)
        st2 = SchedulerState.load(p, now=0.0)
        entries = [e for lv in st2._buckets.get(0, {}).values() for e in lv]
        assert entries == [ep]

    def test_load_revives_exhausted_evicted(self, tmp_path):
        """#2: a crash inside the two-phase eviction window (booked out, drop
        in flight, not requeued) -> resume must advance the generation and
        revive it; the old guard made the starvation recur on every restore."""
        st = make_state(n_eps=1, n_tasks=1)
        ep = st.next_ingest_candidate(0)
        ingest(st, ep, n_anchors=5, size_bytes=100)
        self._exhaust(st, ep, 5)
        st.on_evicted(ep, requeue=False)       # the snapshot lands exactly in this window
        p = str(tmp_path / "snap.npz")
        st.save(p)
        st2 = SchedulerState.load(p, now=0.0)
        assert st2.generation[ep] == 1
        assert st2.next_ingest_candidate(0) == ep

    def test_recycled_gen_yields_to_partial_current_gen(self):
        """#6: a generation-advanced episode enters the tail level
        (n_buckets) — partially used episodes of this generation structurally
        go first, so near-exhausted ones are not oversampled repeatedly."""
        st = make_state(n_eps=2, n_tasks=1)
        c1 = st.next_ingest_candidate(0)
        ingest(st, c1, n_anchors=4, size_bytes=100)
        self._exhaust(st, c1, 4)
        st.on_evicted(c1, requeue=True)        # generation advance -> tail level
        assert st._bucket_of[c1] == st.n_buckets
        c2 = st.next_ingest_candidate(0)       # UNSEEN first
        assert c2 != c1
        ingest(st, c2, n_anchors=4, size_bytes=100)
        st.create_leases("n", {0: 1}, now=0.0, max_anchors_per_lease=1)
        st.expire_leases(now=st.lease_ttl_s + 1)
        st.on_evicted(c2, requeue=True)        # partially used: normal level (64)
        assert st.next_ingest_candidate(0) == c2   # this generation's old one first
        assert st.next_ingest_candidate(0) == c1   # only then the next generation
