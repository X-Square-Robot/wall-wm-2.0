from x2robot_dataset_v2.streaming.config import (
    StreamingSpec,
    _load_expanded_manifest_cache,
    _save_expanded_manifest_cache,
    build_manifest,
)


def test_expanded_manifest_cache_roundtrip_preserves_run_local_settings(tmp_path):
    spec = StreamingSpec(
        task_names=["task"],
        task_ratios=[1.0],
        task_paths=[["/ep0", "/ep1"]],
        frames_budget=None,
        budget_unit=None,
        buffer_backend="direct",
        buffer_bytes=0,
        est_ep_bytes=0,
        backend_params={"src_root": "/x2robot"},
        cam_mapping={},
        episode_type="default",
        scheduler={"snapshot_dir": "/old"},
        client={},
        batch_size=1,
        sources_cfg={"topics_by_task": {}},
    )
    manifest = build_manifest(spec)
    path = tmp_path / "expanded.pkl"
    _save_expanded_manifest_cache(str(path), spec, manifest)

    current = type(spec)(**{
        **vars(spec),
        "scheduler": {"snapshot_dir": "/new"},
        "client": {"prefetch_anchors": 3},
        "batch_size": 7,
    })
    loaded_spec, loaded_manifest = _load_expanded_manifest_cache(str(path), current)
    assert loaded_spec.scheduler["snapshot_dir"] == "/new"
    assert loaded_spec.client["prefetch_anchors"] == 3
    assert loaded_spec.batch_size == 7
    assert len(loaded_manifest) == 2
    assert loaded_manifest.path(1) == "/ep1"
    assert loaded_manifest.fingerprint() == manifest.fingerprint()
