"""Mechanism integration test: run a small 24-second simulation and assert the
core mechanisms hold (evict+sim MR).

Duration margin: a 4000MB buffer fills in ~10s at 400MB/s of
simulated bandwidth, and demand-driven eviction only starts after that — 24s
leaves ~14s of margin for evicted>0, so thread-scheduling jitter on a loaded
CI box does not go falsely red.

Real state/ingest/service + HTTP + simulated clients; verifies:
- turnover happens (ingest and evict, no freeze)
- the two structural invariants: anchors globally unique, episodes distinct
  within a batch
- cumulative task balance converges within a loose tolerance
"""
from third_party.x2robot_dataset_v2.tests.support.scheduler_simulation import run_sim


def test_mechanism_closed_loop():
    out = run_sim(n_eps=400, ratios=(0.6, 0.3, 0.1), buffer_mb=4000,
                  bandwidth_mb_s=400.0, ranks=2, samples_per_s=10.0,
                  batch=4, duration_s=24.0, seed=3, quiet=True)
    # structural invariants: not even once
    assert out["INVARIANT_anchor_dups"] == 0
    assert out["INVARIANT_batch_dup_eps"] == 0
    # turnover: ingest and evict (0 here without evict wiring / a dead zone)
    assert out["ingest_metrics"]["ingested"] > 0
    assert out["ingest_metrics"]["evicted"] > 0
    # sampling is flowing
    assert out["samples"] > 50
    # delayed gratification: cumulative shares converge (short run, loose tolerance)
    assert out["balance_cum_max_dev"] < 0.25
    assert out["client_errors"] == 0
