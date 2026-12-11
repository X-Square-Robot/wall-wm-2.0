from __future__ import annotations

import json
import os

import numpy as np
import pytest

from x2robot_dataset_v2.cache import EpisodeCache
from x2robot_dataset_v2.common.av_sync import (
    apply_av_sync_to_episode_dict,
    av_sync_config_from_data_config,
    canonical_source_path,
    load_av_sync_table,
    resolve_av_sync_lag,
    video_to_action_indices,
)
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.angle_outlier_filter import AngleOutlierFilter
from x2robot_dataset_v2.filters.static_frame_filter import StaticFrameFilter
from x2robot_dataset_v2.filters.takeover_filter import TakeoverFilter
from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
from x2robot_dataset_v2.processors.action.vga_event_action_processor import (
    VGAEventActionProcessor,
)
from x2robot_dataset_v2.samplers.frame_index import (
    X2RobotFrameIndex,
    _episode_list_cache_entries,
    _topic_slice_identity,
)
from x2robot_dataset_v2.samplers.shared_episode_catalog import (
    SharedEpisodeCatalog,
    make_episode_catalog_key,
)


META = (
    "avsync_agg_v2_pytest | "
    "corrected_action[t]=action[t+lag], lag<0=动作早于画面"
)


def _write_table(path, entries, *, meta=META):
    path.write_text(
        json.dumps({"_meta": meta, **entries}, ensure_ascii=False),
        encoding="utf-8",
    )
    load_av_sync_table.cache_clear()


def _config(table_path):
    return {
        "av_sync": {
            "enabled": True,
            "table_path": os.fspath(table_path),
            "min_confidence": 0.6,
            "source_anchor": "/test_data/collection",
        }
    }


def test_source_anchor_lookup_and_fallbacks(tmp_path):
    table_path = tmp_path / "lag.json"
    _write_table(
        table_path,
        {
            "/test_data/collection/10000/valid": [-3, 0.6],
            "/test_data/collection/10000/low": [4, 0.59],
            "/test_data/collection/10000/isolated": [None, 0],
        },
    )
    cfg = _config(table_path)

    assert canonical_source_path(
        "/test_data/collection/10000/valid",
        "/test_data/collection",
    ) == "/test_data/collection/10000/valid"
    assert resolve_av_sync_lag(
        "/test_data/collection/10000/valid", cfg
    ) == -3
    assert resolve_av_sync_lag(
        "/test_data/collection/10000/low", cfg
    ) == 0
    assert resolve_av_sync_lag(
        "/test_data/collection/10000/isolated", cfg
    ) == 0
    assert resolve_av_sync_lag(
        "/other_data/other/10000/valid", cfg
    ) == 0


def test_source_anchor_matching_preserves_boundaries_and_order():
    assert canonical_source_path(
        '/mnt/data/primary/robot/topic', '/primary'
    ) == '/primary/robot/topic'
    assert canonical_source_path(
        '/mnt/data/primary-suffix/robot/topic', '/primary'
    ) is None
    assert canonical_source_path(
        '/mnt/data/primary/robot/topic/', '/primary/'
    ) == '/primary/robot/topic'
    assert canonical_source_path(
        '/mnt/data/secondary/primary/topic', '/primary'
    ) == '/primary/topic'


def test_table_path_does_not_expand_literal_dollar_braces_twice(
    tmp_path, monkeypatch,
):
    monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
    path = tmp_path / "literal${UNSET_DATASET_ROOT}" / "lag.json"
    config = av_sync_config_from_data_config({
        "av_sync": {"table_path": str(path), "source_anchor": ["/data"]},
    })
    assert config["table_path"] == str(path)
    assert config["source_anchors"] == ["/data"]


def test_source_anchor_is_required(tmp_path):
    table_path = tmp_path / "lag.json"
    _write_table(table_path, {})
    with pytest.raises(ValueError, match="source_anchor is required"):
        av_sync_config_from_data_config(
            {"av_sync": {"enabled": True, "table_path": os.fspath(table_path)}}
        )


def test_table_convention_is_validated(tmp_path):
    table_path = tmp_path / "bad.json"
    _write_table(table_path, {}, meta="wrong sign convention")
    with pytest.raises(ValueError, match="must declare"):
        load_av_sync_table(os.fspath(table_path))


def test_packaging_metadata_does_not_affect_topic_lookup(tmp_path):
    table_path = tmp_path / "packaged.json"
    _write_table(table_path, {
        "/test_data/collection/10000/valid": [-3, 0.9],
        "_packaging": {"source_root": "/mount/private-data"},
    })
    table = load_av_sync_table(os.fspath(table_path))
    assert table["/test_data/collection/10000/valid"] == [-3, 0.9]
    assert "_packaging" not in table
    assert resolve_av_sync_lag(
        "/test_data/collection/10000/valid",
        _config(table_path),
    ) == -3


def test_strict_overlap_and_mapping():
    negative = {"length": 10, "st_frame": 0, "ed_frame": 10, "num_frames": 10}
    apply_av_sync_to_episode_dict(negative, -2)
    assert negative == {
        "length": 10,
        "st_frame": 2,
        "ed_frame": 10,
        "num_frames": 8,
        "av_sync_lag": -2,
    }
    assert video_to_action_indices([2, 3, 9], -2) == [
        0,
        1,
        7,
    ]

    positive = {
        "length": 10,
        "st_frame": 0,
        "ed_frame": 10,
        "num_frames": 3,
        "no_static_frames": [0, 8, 9],
    }
    apply_av_sync_to_episode_dict(positive, 2)
    assert positive["ed_frame"] == 8
    assert positive["no_static_frames"] == [0]
    assert positive["num_frames"] == 1


@pytest.mark.parametrize(
    "lag,expected_bounds",
    [(10, (0, 10)), (-10, (0, 10))],
)
def test_lag_without_overlap_falls_back_to_zero_like_reference(
    lag,
    expected_bounds,
):
    episode = {"length": 10, "st_frame": 0, "ed_frame": 10, "num_frames": 10}
    apply_av_sync_to_episode_dict(episode, lag)
    assert (episode["st_frame"], episode["ed_frame"]) == expected_bounds
    assert episode["num_frames"] == 10
    assert episode["av_sync_lag"] == 0


def test_cache_identity_is_scoped_by_source_anchor(tmp_path):
    table_path = tmp_path / "lag.json"
    _write_table(
        table_path,
        {
            "/test_data/collection/10000/task": [-2, 0.9],
            "/test_data/collection/10000/zero": [0, 0.9],
        },
    )
    cfg = _config(table_path)
    inside = "/test_data/collection/10000/task"
    outside = "/other_data/other/10000/task"
    zero = "/test_data/collection/10000/zero"

    identity = _topic_slice_identity(
        {"source_type": "action"}, inside, cfg
    )
    assert identity == {"av_sync_lag": -2}
    assert _topic_slice_identity(
        {"source_type": "action"}, outside, cfg
    ) == {}
    assert _topic_slice_identity(
        {"source_type": "action"}, zero, cfg
    ) == {}

    base = EpisodeCache.compute_key(inside, [], 0.9)
    aligned = EpisodeCache.compute_key(inside, [], 0.9, identity)
    assert aligned != base


def test_frame_cache_identity_is_limited_to_action_sources(tmp_path):
    table_path = tmp_path / "lag.json"
    _write_table(
        table_path,
        {"/test_data/collection/10000/task": [-2, 0.9]},
    )
    cfg = _config(table_path)
    topic = "/test_data/collection/10000/task"

    assert _topic_slice_identity(
        {"source_type": "multimodal"}, topic, cfg
    ) == {}
    assert _topic_slice_identity(
        {"source_type": "action"}, topic, cfg
    ) == {"av_sync_lag": -2}
    assert _episode_list_cache_entries(
        [{"path": f"{topic}/ep0", "source_type": "action"}],
        cfg,
    ) == [{"path": f"{topic}/ep0", "av_sync_lag": -2}]


def test_frame_index_crops_before_sampling(tmp_path):
    topic = tmp_path / "test_data" / "collection" / "10000" / "task"
    episode_dir = topic / "ep0"
    episode_dir.mkdir(parents=True)
    (episode_dir / "ep0.json").write_text(
        json.dumps({"total": 10, "data": [{} for _ in range(10)]}),
        encoding="utf-8",
    )
    table_path = tmp_path / "lag.json"
    _write_table(
        table_path,
        {"/test_data/collection/10000/task": [-2, 0.9]},
    )

    index = X2RobotFrameIndex.from_yaml(
        [{"path": os.fspath(topic), "episode_type": "domain_x"}],
        data_config={
            **_config(table_path),
            "train_test_split": 1.0,
            "action_horizon": 1,
        },
    )

    episode = index.episodes[0]
    assert episode.av_sync_lag == -2
    assert (episode.st_frame, episode.ed_frame, episode.num_frames) == (2, 10, 8)


@pytest.mark.parametrize(
    "lag,st_frame,ed_frame,local_idx,obs_value,future_values",
    [
        (-2, 2, 10, 2, 2.0, [3.0, 4.0]),
        (2, 0, 8, 2, 4.0, [5.0, 6.0]),
    ],
)
def test_action_processor_maps_video_indices_once(
    lag,
    st_frame,
    ed_frame,
    local_idx,
    obs_value,
    future_values,
):
    values = np.arange(10, dtype=np.float64).reshape(10, 1)
    processor = ActionProcessor(
        predict_action_keys=["joint"],
        obs_action_keys=["joint"],
        action_horizon=2,
        low_dim_obs_horizon=1,
        normalizer_config={"type": "none"},
    )
    processor._load_actions = lambda episode: (
        {"joint": values},
        {"joint": values},
    )
    episode = Episode(
        path="/data/ep",
        num_frames=ed_frame - st_frame,
        st_frame=st_frame,
        ed_frame=ed_frame,
        length=10,
        episode_type="domain_x",
        av_sync_lag=lag,
    )

    result = processor.process(
        episode,
        frame_idx=st_frame + local_idx,
        local_idx=local_idx,
        is_train=False,
    )
    assert result["unnorm_proprioception"].flatten().tolist() == [obs_value]
    assert result["unnorm_action"].flatten().tolist() == future_values


def test_action_processor_allows_different_raw_lengths():
    obs_values = np.arange(5, dtype=np.float64).reshape(5, 1)
    pred_values = np.arange(100, 108, dtype=np.float64).reshape(8, 1)
    processor = ActionProcessor(
        predict_action_keys=["pred_joint"],
        obs_action_keys=["obs_joint"],
        action_horizon=1,
        low_dim_obs_horizon=1,
        normalizer_config={"type": "none"},
    )
    action_data = {
        "obs_joint": obs_values,
        "pred_joint": pred_values,
    }
    processor._load_actions = lambda episode: (
        action_data,
        action_data,
    )
    episode = Episode(
        path="/data/ep",
        num_frames=7,
        st_frame=0,
        ed_frame=7,
        length=8,
        episode_type="domain_x",
        av_sync_lag=1,
    )

    result = processor.process(
        episode,
        frame_idx=3,
        local_idx=3,
        is_train=False,
    )

    assert result["unnorm_proprioception"].flatten().tolist() == [4.0]
    assert result["unnorm_action"].flatten().tolist() == [105.0]


def test_filter_coordinate_helpers():
    episode = Episode(
        path="/data/ep",
        num_frames=8,
        st_frame=2,
        ed_frame=10,
        length=10,
        episode_type="domain_x",
        av_sync_lag=-2,
    )
    filter_ = StaticFrameFilter(action_keys=["joint"])

    assert filter_.action_indices_for_video(
        episode,
        [3, 5],
    ) == [1, 3]
    assert filter_.video_indices_for_action(
        episode,
        [0, 3],
    ) == [2, 5]


def test_static_filter_preserves_v1_next_action_offset():
    filter_ = StaticFrameFilter(action_keys=["joint"])
    actions = {"joint": np.arange(10, dtype=np.float32).reshape(10, 1)}
    episode = Episode(
        path="/data/ep",
        num_frames=8,
        st_frame=2,
        ed_frame=10,
        length=10,
        episode_type="domain_x",
        av_sync_lag=-2,
    )
    sampled = filter_._stack_raw_actions(episode, actions, [4])
    assert sampled[:, 0].tolist() == [3.0]  # 4 + lag(-2) + v1 offset(1)


def test_action_derived_filters_return_video_coordinates(tmp_path):
    episode_dir = tmp_path / "ep0"
    episode_dir.mkdir()
    (episode_dir / "ep0.json").write_text(
        json.dumps({"file_list": {"接管": "3 6"}}),
        encoding="utf-8",
    )
    episode = Episode(
        path=os.fspath(episode_dir),
        num_frames=8,
        st_frame=2,
        ed_frame=10,
        length=10,
        episode_type="domain_x",
        av_sync_lag=-2,
    )

    takeover = TakeoverFilter()
    assert takeover._load_takeover_ranges(episode) == [(5, 8)]

    angles = AngleOutlierFilter(window_extend=0)
    angles._load_angle_data = lambda ep: {
        "rotation": np.zeros((10, 1), dtype=np.float32)
    }
    angles._detect_outliers = lambda data: {3}
    assert angles.apply(episode, list(range(2, 10))) == [2, 3, 4, 6, 7, 8, 9]


@pytest.mark.parametrize(
    "lag,st_frame,ed_frame,all_indices,obs_horizon,obs_values,action_values",
    [
        (-2, 2, 10, [2, 3, 4, 5, 6], 1, [0.0], [1.0, 2.0, 3.0, 4.0]),
        (2, 0, 8, [0, 1, 2, 3, 4], 3, [2.0, 2.0, 2.0], [3.0, 4.0, 5.0, 6.0]),
    ],
)
def test_vga_event_maps_dense_and_observation_indices(
    lag,
    st_frame,
    ed_frame,
    all_indices,
    obs_horizon,
    obs_values,
    action_values,
):
    values = np.arange(10, dtype=np.float64).reshape(10, 1)
    processor = VGAEventActionProcessor(
        action_num_views=0,
        predict_action_keys=["joint"],
        obs_action_keys=["joint"],
        low_dim_obs_horizon=obs_horizon,
        normalizer_config={"type": "none"},
    )
    processor._load_actions = lambda episode: (
        {"joint": values},
        {"joint": values},
    )
    episode = Episode(
        path="/data/ep",
        num_frames=ed_frame - st_frame,
        st_frame=st_frame,
        ed_frame=ed_frame,
        length=10,
        episode_type="domain_x",
        no_static_frames=list(range(st_frame, ed_frame)),
        av_sync_lag=lag,
    )
    result = processor.process_event(
        episode,
        {"all_indices": all_indices},
        skip_interval=1,
        is_train=False,
    )
    assert result["unnorm_proprioception"].flatten().tolist() == obs_values
    assert result["unnorm_action"].flatten().tolist() == action_values


def test_shared_catalog_roundtrip(tmp_path):
    episode = Episode(
        path="/data/ep",
        num_frames=8,
        st_frame=2,
        ed_frame=10,
        length=10,
        episode_type="domain_x",
        av_sync_lag=-2,
    )
    key = make_episode_catalog_key(
        [episode], namespace="pytest", source_name="action"
    )
    unaligned_episode = Episode(
        path="/data/ep",
        num_frames=8,
        st_frame=2,
        ed_frame=10,
        length=10,
        episode_type="domain_x",
    )
    assert key != make_episode_catalog_key(
        [unaligned_episode], namespace="pytest", source_name="action"
    )
    catalog = SharedEpisodeCatalog.build_or_open(
        [episode], cache_key=key, root_dir=os.fspath(tmp_path)
    )
    assert catalog.resolve_episode(0).av_sync_lag == -2
