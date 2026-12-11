from __future__ import annotations

import numpy as np
import pytest

from wall_x.data.backends.x2robot_v2.episode_random_sampler import (
    sample_one_random_window_per_episode,
)
from wall_x.data.backends.x2robot_v2.build import _uses_sampler


EPISODES = {
    "pick": [(0, 5), (5, 3)],
    "push": [(20, 4)],
}


def test_episode_sampler_registration_is_recipe_scoped() -> None:
    custom = {"dataset": {"sampler": {"type": "episode_random_window"}}}
    standard = {"dataset": {"sampler": {"type": "frame"}}}

    assert _uses_sampler(custom, "episode_random_window")
    assert not _uses_sampler(standard, "episode_random_window")
    assert not _uses_sampler(None, "episode_random_window")


def test_episode_random_sampler_draws_exactly_one_valid_anchor_per_episode():
    sampled = sample_one_random_window_per_episode(EPISODES, np.random.RandomState(42))

    assert len(sampled) == 3
    assert 0 <= sampled[0] < 5
    assert 5 <= sampled[1] < 8
    assert 20 <= sampled[2] < 24


def test_episode_random_sampler_is_reproducible_and_changes_with_epoch_seed():
    first = sample_one_random_window_per_episode(EPISODES, np.random.RandomState(10235))
    repeated = sample_one_random_window_per_episode(
        EPISODES, np.random.RandomState(10235)
    )
    next_epoch = sample_one_random_window_per_episode(
        EPISODES, np.random.RandomState(10236)
    )

    assert first == repeated
    assert first != next_epoch


def test_episode_random_sampler_can_select_episode_balanced_subset_without_replacement():
    sampled = sample_one_random_window_per_episode(
        EPISODES,
        np.random.RandomState(7),
        target_episode_counts={"pick": 1, "push": 1},
    )

    assert len(sampled) == 2
    assert sum(0 <= index < 8 for index in sampled) == 1
    assert sum(20 <= index < 24 for index in sampled) == 1


def test_registered_sampler_draws_one_window_per_episode_and_shards_by_rank():
    pytest.importorskip("x2robot_dataset_v2")

    from x2robot_dataset_v2.common.episode import Episode
    from x2robot_dataset_v2.samplers.data_source import DataSource
    from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
    from x2robot_dataset_v2.samplers.frame_sampler import BaseSampler

    from wall_x.data.backends.x2robot_v2.episode_random_sampler import (
        register_episode_random_window_sampler,
    )

    register_episode_random_window_sampler()
    episodes = [
        Episode(
            path=f"/data/episode_{episode_id}",
            num_frames=20 + episode_id,
            st_frame=0,
            ed_frame=20 + episode_id,
            length=20 + episode_id,
            episode_type="domain_x",
            task_name=f"task_{episode_id % 2}",
            cam_mapping={"cam0": "cam0"},
        )
        for episode_id in range(5)
    ]
    source = DataSource("default", X2RobotFrameIndex(episodes))
    common_cfg = {
        "type": "episode_random_window",
        "batch_size": 2,
        "seed": 10235,
        "num_replicas": 2,
    }

    rank_zero = BaseSampler.from_config(sources=[source], cfg={**common_cfg, "rank": 0})
    rank_one = BaseSampler.from_config(sources=[source], cfg={**common_cfg, "rank": 1})
    rank_zero_indices = list(rank_zero)
    rank_one_indices = list(rank_one)

    assert rank_zero._task_frame_indices == {}
    assert rank_one._task_frame_indices == {}
    # Five episodes are padded to a complete 2-rank x BS2 global batch pair.
    assert len(rank_zero_indices) == 4
    assert len(rank_one_indices) == 4
    combined = rank_zero_indices + rank_one_indices
    assert len(set(combined)) >= 5
    assert all(0 <= index < source.total_frames for index in combined)
