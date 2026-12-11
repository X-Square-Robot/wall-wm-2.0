"""Metadata-only stress check: 64 real HTTP clients, no GPU or JuiceFS I/O."""
import numpy as np
from x2robot_dataset_v2.streaming.client import LeaseClient
from x2robot_dataset_v2.streaming.manifest import Manifest
from x2robot_dataset_v2.streaming.scheduler.service import SchedulerService
from x2robot_dataset_v2.streaming.scheduler.state import SchedulerState


def test_64_clients_prefetch_then_release_8_slot_episodes(tmp_path):
    paths = [f'/synthetic/episode_{i}' for i in range(6144)]
    manifest = Manifest([('task', 1.0, paths)])
    state = SchedulerState(manifest.task_of, manifest.ratios, int(1e13),
                           rng_seed=42, est_ep_bytes=150_000_000, lease_ttl_s=3600)
    for _ in paths:
        i = state.next_ingest_candidate(0)
        assert i is not None
        path = paths[i]
        assert state.on_ingested(i, anchor_ranges=np.array([[0, 8]], dtype=np.int32),
                                 size_bytes=150_000_000, now=0,
                                 meta={'path': path, 'num_frames': 8})
    svc = SchedulerService(state, manifest, None, host='127.0.0.1', world_size=64)
    svc.start()
    seen, held = set(), []
    try:
        # Fast ranks hoard 25 batches before the next rank starts. No worker
        # credits until every rank has data: 16 worker prefetch + 8 queue + 1 held.
        for rank in range(64):
            client = LeaseClient(f'http://127.0.0.1:{svc.port}', f'node:{rank}',
                                 ['task'], [1.0], batch_size=16, prefetch_anchors=48)
            samples = []
            for _ in range(25):
                batch = None
                for attempt in range(32):
                    batch = client.try_deal()
                    if batch is not None:
                        break
                    client.refill()
                assert batch is not None, (rank, client.stats())
                assert len({s.ep_idx for s in batch.samples}) == 16
                for sample in batch.samples:
                    assert 0 <= sample.anchor < 8
                    key = (sample.ep_idx, sample.anchor)
                    assert key not in seen
                    seen.add(key)
                    samples.append(sample)
            held.append((client, samples))
        assert len(seen) == 64 * 25 * 16
        for client, samples in held:
            for sample in samples:
                client.credit(sample.lease_id)
            assert client.report(force=True)
        assert int(state.consumed_anchors.sum()) == len(seen)
        path = tmp_path / 'state.npz'
        state.save(str(path))
        restored = SchedulerState.load(str(path))
        assert restored.buffer_bytes == int(1e13)
        assert np.array_equal(restored.total_anchors, state.total_anchors)
    finally:
        svc.stop()
