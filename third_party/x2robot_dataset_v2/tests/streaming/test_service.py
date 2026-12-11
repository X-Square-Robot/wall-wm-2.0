"""SchedulerService HTTP round-trip tests: end to end = ingest loop + /lease + /report + /health."""
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from x2robot_dataset_v2.streaming.backend import PosixBackend
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.ingest import (
    IngestConfig, IngestPipeline, ProbeResult)
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState


def http(port, path, payload=None):
    url = f"http://127.0.0.1:{port}{path}"
    if payload is None:
        r = urllib.request.urlopen(url, timeout=5)
    else:
        req = urllib.request.Request(
            url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=5)
    return r.status, json.loads(r.read())


def make_world(tmp_path, **svc_kw):
    src = tmp_path / "src" / "store"
    paths = []
    for i in range(3):
        d = src / f"pick/ep_{i}"
        d.mkdir(parents=True)
        (d / "leftImg.mp4").write_bytes(b"x" * 500)
        paths.append(str(d))
    manifest = Manifest([("pick", 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                           rng_seed=7, est_ep_bytes=500)
    backend = PosixBackend(str(src), str(tmp_path / "buf"))
    probe = lambda ep, p: ProbeResult(
        anchor_ranges=np.array([[0, 50]], dtype=np.int32))
    pipe = IngestPipeline(state, backend, manifest, probe,
                          IngestConfig(oversize_alpha=1.0))
    svc = SchedulerService(state, manifest, pipe, host="127.0.0.1",
                           ingest_interval_s=0.05, **svc_kw)
    svc.start()
    return svc, state


@pytest.fixture
def world(tmp_path):
    svc, state = make_world(tmp_path)
    yield svc, state
    svc.stop()


def wait_resident(port, n, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, h = http(port, "/health")
        if h["eps_by_status"]["RESIDENT"] >= n:
            return h
        time.sleep(0.05)
    raise TimeoutError("ingest did not settle")


class TestAuth:
    def test_token_gates_writes_not_health(self, tmp_path):
        svc, _ = make_world(tmp_path, auth_token="s3cret")
        try:
            wait_resident(svc.port, 3)                  # /health needs no token
            body = {"node_id": "nodeA", "wants": {"pick": 1}}
            with pytest.raises(urllib.error.HTTPError) as ei:
                http(svc.port, "/lease", body)
            assert ei.value.code == 403
            with pytest.raises(urllib.error.HTTPError) as ei:   # non-ASCII header: 403, not a dropped connection
                urllib.request.urlopen(urllib.request.Request(
                    f"http://127.0.0.1:{svc.port}/lease", json.dumps(body).encode(),
                    {"Content-Type": "application/json", "X-Stream-Token": "s3crét"}),
                    timeout=5)
            assert ei.value.code == 403
            req = urllib.request.Request(
                f"http://127.0.0.1:{svc.port}/lease", json.dumps(body).encode(),
                {"Content-Type": "application/json", "X-Stream-Token": "s3cret"})
            assert urllib.request.urlopen(req, timeout=5).status == 200
        finally:
            svc.stop()

    def test_lease_client_sends_token(self, tmp_path):
        from x2robot_dataset_v2.streaming.client import LeaseClient
        svc, _ = make_world(tmp_path, auth_token="s3cret")
        try:
            wait_resident(svc.port, 3)
            def client(token):
                return LeaseClient(f"http://127.0.0.1:{svc.port}", "n:0",
                                   ["pick"], [1.0], batch_size=1,
                                   prefetch_anchors=8, auth_token=token)
            good, bad = client("s3cret"), client("wrong")
            good.refill()
            assert good.ever_connected and good.http_errors == 0
            bad.refill()
            assert not bad.ever_connected and bad.http_errors == 1   # 403
        finally:
            svc.stop()


class TestService:
    def test_end_to_end(self, world):
        svc, state = world
        h = wait_resident(svc.port, 3)          # the background ingest loop completes on its own
        assert h["ingest"]["ingested"] == 3

        st, r = http(svc.port, "/lease",
                     {"node_id": "nodeA", "wants": {"pick": 20}})
        assert st == 200 and r["leases"]
        total = sum(len(l["anchors"]) for l in r["leases"])
        assert total == 20
        lease = r["leases"][0]
        assert "/pick/ep_" in lease["path"]
        assert lease["task"] == "pick"

        # report cumulatives (idempotent): two identical reports, the second has no effect
        payload = {"node_id": "nodeA", "consumed_cum": {
            str(l["lease_id"]): len(l["anchors"]) for l in r["leases"]}}
        assert http(svc.port, "/report", payload)[0] == 200
        assert http(svc.port, "/report", payload)[0] == 200
        _, h2 = http(svc.port, "/health")
        assert h2["active_leases"] == 0
        assert h2["delivered_anchors_by_task"] == [20]

    def test_bad_requests(self, world):
        svc, _ = world
        # unknown task name -> 400, not 500
        import urllib.error
        with pytest.raises(urllib.error.HTTPError) as e:
            http(svc.port, "/lease", {"node_id": "n", "wants": {"nope": 1}})
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as e:
            http(svc.port, "/nothing", {})
        assert e.value.code == 404

    def test_unknown_lease_report_counted(self, world):
        svc, _ = world
        wait_resident(svc.port, 3)
        http(svc.port, "/report", {"node_id": "ghost",
                                   "consumed_cum": {"99999": 5}})
        _, h = http(svc.port, "/health")
        assert h["reports_ignored"] == 1


class TestReviewFixes110:
    def test_lease_expiry_without_ingest(self, tmp_path):
        """Critical: in a pure-scheduling config (ingest=None), leases
        held by a dead node must still expire and release, otherwise the
        leasable pool silently drains."""
        import numpy as np
        manifest = Manifest([("pick", 1.0, ["/store/pick/ep_0"])])
        state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                               rng_seed=1, est_ep_bytes=500,
                               lease_ttl_s=0.2)          # short TTL
        # make one resident by hand (bypassing ingest, exactly the ingest=None scenario)
        ep = state.next_ingest_candidate(0)
        state.on_ingested(ep, anchor_ranges=np.array([[0, 50]]),
                          size_bytes=500, now=time.time())
        svc = SchedulerService(state, manifest, None, host="127.0.0.1",
                               ingest_interval_s=0.05)
        svc.start()
        try:
            st, r = http(svc.port, "/lease",
                         {"node_id": "doomed", "wants": {"pick": 5}})
            assert r["leases"]
            t0 = time.time()                              # the node "dies", never reports
            while time.time() - t0 < 5.0:
                _, h = http(svc.port, "/health")
                if h["active_leases"] == 0:
                    break
                time.sleep(0.05)
            assert h["active_leases"] == 0                # the expiry loop runs unconditionally
            # the episode is leasable again
            _, r2 = http(svc.port, "/lease",
                         {"node_id": "alive", "wants": {"pick": 5}})
            assert r2["leases"]
        finally:
            svc.stop()

    def test_content_length_bounds(self, world):
        """Warning: a negative / huge Content-Length must be a 400 without reading the body."""
        import socket
        svc, _ = world
        for bad_len in ("-1", str(64 << 20)):
            with socket.create_connection(("127.0.0.1", svc.port), timeout=5) as c:
                c.sendall((f"POST /report HTTP/1.1\r\nHost: x\r\n"
                           f"Content-Length: {bad_len}\r\n\r\n").encode())
                resp = c.recv(4096).decode()
            assert " 400 " in resp.splitlines()[0]


class TestGenerationAndProgress:  # generation in leases + epoch axis
    def test_lease_meta_carries_generation(self, world):
        svc, state = world
        wait_resident(svc.port, 3)
        with svc._lock:
            for ep in range(3):
                state._ep_meta[ep] = {"path": f"/x/ep_{ep}"}
            state.generation[:3] = 2
        _, r = http(svc.port, "/lease",
                    {"node_id": "n", "wants": {"pick": 4}})
        assert r["leases"]
        for l in r["leases"]:
            assert l["meta"]["generation"] == 2
        # the meta held by state must not be polluted by the injection (snapshots and later leases read it)
        assert "generation" not in state._ep_meta[r["leases"][0]["ep_idx"]]

    def test_meta_none_stays_none(self, world):
        """The client's guard against meta-less leases must not be fooled by {"generation":0}."""
        svc, state = world
        wait_resident(svc.port, 3)     # the stub probe yields no meta -> ep_meta missing
        _, r = http(svc.port, "/lease",
                    {"node_id": "n", "wants": {"pick": 4}})
        assert r["leases"] and all(l["meta"] is None for l in r["leases"])

    def test_health_progress_block(self, world):
        svc, state = world
        wait_resident(svc.port, 3)
        svc._budget_total = 1000                   # ΣF (the factory injects it via the ctor)
        http(svc.port, "/lease", {"node_id": "n", "wants": {"pick": 20}})
        _, h = http(svc.port, "/health")
        p = h["progress"]
        assert p["delivered_total"] == 20
        assert p["budget_total"] == 1000
        assert p["epoch_float"] == 0.02
        assert p["generations_advanced"] == 0


class TestConfigValidation:  # lease_max_anchors lower bound
    """Drawing 0 anchors treats every polled episode as exhausted and drops it
    from rotation without requeue; one /lease silently empties the whole
    queue — must blow up at construction / call time."""

    def _tiny(self):
        manifest = Manifest([("pick", 1.0, ["/x/ep_0"])])
        state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                               rng_seed=7, est_ep_bytes=500)
        return manifest, state

    def test_lease_max_anchors_zero_rejected(self):
        manifest, state = self._tiny()
        with pytest.raises(ValueError, match="lease_max_anchors"):
            SchedulerService(state, manifest, None, host="127.0.0.1",
                             lease_max_anchors=0)

    def test_create_leases_zero_cap_rejected(self):
        manifest, state = self._tiny()
        with pytest.raises(ValueError, match="max_anchors_per_lease"):
            state.create_leases("n1", {0: 5}, now=0.0,
                                max_anchors_per_lease=0)
