"""/health carries the monitoring blocks the wandb stream/* panel reads.

Exercises the real path rank0 uses: service -> LeaseClient.health() (which
must bypass http_proxy), not a hand-rolled urlopen.
"""
import time

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig, IngestPipeline, ProbeResult)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState


@pytest.fixture
def world(tmp_path):
    src = tmp_path / "src" / "store"
    by_task = {"pick": [], "place": []}
    for task in by_task:
        for i in range(3):
            d = src / f"{task}/ep_{i}"
            d.mkdir(parents=True)
            (d / "leftImg.mp4").write_bytes(b"x" * 500)
            by_task[task].append(str(d))
    manifest = Manifest([(t, 0.5, p) for t, p in by_task.items()])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=7, est_ep_bytes=500)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = lambda ep, p: ProbeResult(
        anchor_ranges=np.array([[0, 50]], dtype=np.int32))
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0))
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.05)
    svc.start()
    yield svc, state
    svc.stop()


def _client(svc):
    return LeaseClient(base_url=f"http://127.0.0.1:{svc.port}",
                       node_id="node0", task_names=["pick", "place"],
                       target_ratios=[0.5, 0.5], batch_size=4,
                       prefetch_anchors=64)


def _wait_resident(client, n, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = client.health()
        if h and h["eps_by_status"]["RESIDENT"] >= n:
            return h
        time.sleep(0.05)
    pytest.fail("episodes never became resident")


class TestHealthMonitoringBlocks:
    def test_blocks_present_and_shaped(self, world):
        svc, _ = world
        client = _client(svc)
        health = _wait_resident(client, 4)

        assert len(health["consumed_anchors_by_task"]) == 2
        shares = health["target_share_by_task"]
        assert abs(sum(shares) - 1.0) < 1e-9

        bal = health["balance"]
        assert bal["tasks_total"] == 2
        assert bal["consumed_total"] == 0        # nothing reported yet
        assert bal["tasks_never_delivered"] == 0  # nothing rejected either

        fr = health["freshness"]
        assert fr["resident"] >= 4
        assert 0.0 <= fr["coverage"] <= 1.0
        assert len(fr["coverage_by_task"]) == 2
        # the service passes its clock in, so ages are real numbers here
        assert fr["resident_age_s_p50"] >= 0.0
        assert fr["delivered_fresh_anchors"] == 0

    def test_lease_then_report_moves_the_counters(self, world):
        svc, _ = world
        client = _client(svc)
        _wait_resident(client, 4)

        leased = client._post("/lease", {"node_id": "node0",
                                         "wants": {"pick": 6}})
        assert leased and leased["leases"]
        after_lease = client.health()
        assert sum(after_lease["delivered_anchors_by_task"]) == 6
        assert sum(after_lease["consumed_anchors_by_task"]) == 0
        # first generation -> every issued anchor counts as fresh
        assert after_lease["freshness"]["delivered_fresh_anchors"] == 6
        assert after_lease["freshness"]["delivered_repeat_anchors"] == 0

        consumed = {str(l["lease_id"]): len(l["anchors"])
                    for l in leased["leases"]}
        client._post("/report", {"node_id": "node0",
                                 "consumed_cum": consumed})
        after_report = client.health()
        assert sum(after_report["consumed_anchors_by_task"]) == 6
        assert after_report["balance"]["consumed_total"] == 6

    def test_client_health_bypasses_proxy(self, world, monkeypatch):
        """http_proxy must not hijack the monitoring poll (the /lease 502s)."""
        svc, _ = world
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")   # dead proxy
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
        client = _client(svc)
        assert client.health() is not None

    def test_health_failure_returns_none(self):
        client = LeaseClient(base_url="http://127.0.0.1:1", node_id="n",
                             task_names=["a"], target_ratios=[1.0],
                             batch_size=1, prefetch_anchors=8)
        assert client.health() is None
        assert client.http_errors == 0   # monitoring must not dirty lease health
