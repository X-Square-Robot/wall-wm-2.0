"""Integration tests: FrameIndex -> DataSource -> X2RobotSampler -> __iter__."""

from __future__ import annotations

from collections import Counter
from itertools import islice
from typing import Optional

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from x2robot_dataset_v2.samplers.frame_sampler import (
    BaseSampler,
    StreamingPretrainSampler,
    X2RobotSampler,
)
from x2robot_dataset_v2.samplers.task_balance import (
    EpisodeScaledBalance,
    PowerLawBalance,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ep(
    path: str = "/data/ep0",
    st: int = 0,
    ed: int = 100,
    task_name: str = "others",
    cam_mapping: Optional[dict] = None,
) -> Episode:
    return Episode(
        path=path,
        num_frames=ed - st,
        st_frame=st,
        ed_frame=ed,
        length=ed,
        episode_type="domain_x",
        task_name=task_name,
        cam_mapping=cam_mapping or {"cam0": "cam0"},
    )


def _make_sampler(
    episodes=None,
    task_balance=None,
    batch_size=1,
    seed=42,
) -> X2RobotSampler:
    if episodes is None:
        episodes = [
            _ep(f"/data/ep{i}", st=0, ed=50, task_name=f"task_{i % 3}")
            for i in range(6)
        ]
    fi = X2RobotFrameIndex(episodes)
    source = DataSource("default", fi)
    return X2RobotSampler(
        sources=[source],
        batch_size=batch_size,
        task_balance=task_balance,
        seed=seed,
        num_replicas=1,
        rank=0,
    )


def _make_streaming_sampler(
    episodes=None,
    task_balance=None,
    batch_size=1,
    seed=42,
    num_replicas=1,
    rank=0,
    sample_episode_prefix_ratio=1.0,
    locality_block_size=1,
    shuffle_buffer_size=0,
) -> StreamingPretrainSampler:
    if episodes is None:
        episodes = [
            _ep(f"/data/ep{i}", st=0, ed=50, task_name=f"task_{i % 3}")
            for i in range(6)
        ]
    fi = X2RobotFrameIndex(episodes)
    source = DataSource("default", fi)
    return StreamingPretrainSampler(
        sources=[source],
        batch_size=batch_size,
        task_balance=task_balance,
        seed=seed,
        num_replicas=num_replicas,
        rank=rank,
        sample_episode_prefix_ratio=sample_episode_prefix_ratio,
        locality_block_size=locality_block_size,
        shuffle_buffer_size=shuffle_buffer_size,
    )


# ---------------------------------------------------------------------------
# Full pipeline: FrameIndex -> DataSource -> X2RobotSampler -> __iter__
# ---------------------------------------------------------------------------


class TestFullPipeline:

    def test_basic_iteration(self):
        """Sampler produces valid indices that can be iterated."""
        sampler = _make_sampler()
        indices = list(sampler)
        assert len(indices) > 0
        # All indices should be in valid range
        total_frames = sum(
            ep.num_frames for ep in sampler.sources[0].frame_index.episodes
        )
        for idx in indices:
            assert 0 <= idx < total_frames

    def test_deterministic_with_same_seed(self):
        """Same seed + epoch -> same indices."""
        s1 = _make_sampler(seed=42)
        s2 = _make_sampler(seed=42)
        assert list(s1) == list(s2)

    def test_different_seed_different_order(self):
        """Different seeds -> different index order."""
        s1 = _make_sampler(seed=42)
        s2 = _make_sampler(seed=99)
        l1, l2 = list(s1), list(s2)
        assert sorted(l1) == sorted(l2)
        assert l1 != l2

    def test_set_epoch_changes_order(self):
        """Different epochs produce different orderings."""
        sampler = _make_sampler()
        indices_0 = list(sampler)
        sampler.set_epoch(1)
        indices_1 = list(sampler)
        # Same set of indices, different order
        assert sorted(indices_0) == sorted(indices_1)
        assert indices_0 != indices_1

    def test_len_matches_iteration(self):
        """After iterating, len(sampler) matches actual iteration count."""
        sampler = _make_sampler()
        actual = list(sampler)
        # After iteration, cached length should match
        assert len(actual) == len(sampler)


# ---------------------------------------------------------------------------
# DistributedSampler compatibility (single GPU)
# ---------------------------------------------------------------------------


class TestDistributedCompat:

    def test_single_gpu_mode(self):
        """Single-GPU mode (num_replicas=1, rank=0) works correctly."""
        sampler = _make_sampler()
        indices = list(sampler)
        assert len(indices) > 0

    def test_is_sampler(self):
        """X2RobotSampler is a torch Sampler."""
        import torch

        sampler = _make_sampler()
        assert isinstance(sampler, torch.utils.data.Sampler)

    def test_state_dict_round_trip(self):
        """state_dict / load_state_dict preserves state."""
        sampler = _make_sampler()
        sampler.set_epoch(5)
        state = sampler.state_dict()
        assert state["epoch"] == 5
        assert state["seed"] == 42

        sampler2 = _make_sampler(seed=0)
        sampler2.load_state_dict(state)
        assert sampler2.epoch == 5


# ---------------------------------------------------------------------------
# Task balance in sampler
# ---------------------------------------------------------------------------


class TestTaskBalanceInSampler:

    def test_with_task_balance(self):
        """Sampler with task_balance rebalances the distribution."""
        # Create imbalanced data: 90% "common", 10% "rare"
        eps_common = [
            _ep(f"/data/common_{i}", st=0, ed=100, task_name="common") for i in range(9)
        ]
        eps_rare = [
            _ep("/data/rare_0", st=0, ed=100, task_name="rare"),
        ]
        all_eps = eps_common + eps_rare

        strategy = PowerLawBalance(alpha=0.0)  # uniform rebalancing
        sampler = _make_sampler(episodes=all_eps, task_balance=strategy)
        indices = list(sampler)

        # Count tasks
        fi = sampler.sources[0].frame_index
        task_counts = Counter()
        for idx in indices:
            ep, _ = fi.resolve(idx)
            task_counts[ep.task_name] += 1

        # With alpha=0, rare should be significantly upweighted from natural 10%
        # Note: frame-level sampling caps at available frames, so ratio won't reach 50%
        rare_ratio = task_counts["rare"] / len(indices)
        assert (
            rare_ratio > 0.1
        ), f"rare ratio {rare_ratio} should be > 0.1 after rebalancing"


# ---------------------------------------------------------------------------
# unit="events" (event-level sampling contract)
# ---------------------------------------------------------------------------


def _event_ep(path: str, st: int, ed: int, task_name: str) -> Episode:
    """An event-sliced sub-episode (as produced by EventClipFilter.slice)."""
    return Episode(
        path=path,
        num_frames=ed - st,
        st_frame=st,
        ed_frame=ed,
        length=ed,
        episode_type="domain_x",
        task_name=task_name,
        cam_mapping={"cam0": "cam0"},
        event_bounds=[st, ed],
        event_caption_source="distribute",
    )


class TestEventsUnit:

    def test_events_unit_emits_one_index_per_event(self):
        """unit='events': each selected event contributes exactly one index."""
        eps = [
            _event_ep(f"/data/a/ev{i}", st=0, ed=50, task_name="task_a")
            for i in range(3)
        ] + [
            _event_ep(f"/data/b/ev{i}", st=0, ed=80, task_name="task_b")
            for i in range(2)
        ]
        strategy = PowerLawBalance(alpha=1.0)  # natural proportion -> all events
        strategy.unit = "events"
        sampler = _make_sampler(episodes=eps, task_balance=strategy)
        indices = list(sampler)

        # 5 events -> exactly 5 indices, one per event sub-episode.
        assert len(indices) == 5
        fi = sampler.sources[0].frame_index
        episodes_seen = {fi.resolve(idx)[0].path for idx in indices}
        assert len(episodes_seen) == 5

    def test_events_unit_does_not_expand_frames(self):
        """unit='events' emits anchors; unit='episodes' expands all frames."""
        eps = [
            _event_ep(f"/data/a/ev{i}", st=0, ed=50, task_name="task_a")
            for i in range(3)
        ]
        s_events = PowerLawBalance(alpha=1.0)
        s_events.unit = "events"
        s_episodes = PowerLawBalance(alpha=1.0)
        s_episodes.unit = "episodes"

        n_events = len(list(_make_sampler(episodes=eps, task_balance=s_events)))
        n_episodes = len(list(_make_sampler(episodes=eps, task_balance=s_episodes)))
        assert n_events == 3
        assert n_episodes == 3 * 50

    def test_events_unit_requires_event_bounds(self):
        """unit='events' on non-event data fails loud at construction."""
        eps = [_ep(f"/data/ep{i}", st=0, ed=50, task_name="task_a") for i in range(3)]
        strategy = PowerLawBalance(alpha=1.0)
        strategy.unit = "events"
        with pytest.raises(ValueError, match="unit='events' requires event-sliced data"):
            _make_sampler(episodes=eps, task_balance=strategy)

    def test_events_unit_caps_at_available_events(self):
        """Uniform targets are capped by the task's actual event count."""
        eps = [
            _event_ep(f"/data/common/ev{i}", st=0, ed=50, task_name="common")
            for i in range(9)
        ] + [_event_ep("/data/rare/ev0", st=0, ed=50, task_name="rare")]
        strategy = PowerLawBalance(alpha=0.0)  # uniform: budget 10 -> 5 each
        strategy.unit = "events"
        sampler = _make_sampler(episodes=eps, task_balance=strategy)
        indices = list(sampler)

        fi = sampler.sources[0].frame_index
        task_counts = Counter(fi.resolve(idx)[0].task_name for idx in indices)
        assert task_counts["common"] == 5
        assert task_counts["rare"] == 1  # capped at its single event


# ---------------------------------------------------------------------------
# Multi-source tests
# ---------------------------------------------------------------------------


class TestFromConfigIntegration:
    """Tests for building samplers via from_config in integration context."""

    def test_base_sampler_from_config_dispatch(self):
        """BaseSampler.from_config dispatches to X2RobotSampler and produces valid output."""
        episodes = [
            _ep(f"/data/ep{i}", st=0, ed=50, task_name=f"task_{i % 3}")
            for i in range(6)
        ]
        fi = X2RobotFrameIndex(episodes)
        source = DataSource("default", fi)

        sampler = BaseSampler.from_config(
            sources=[source],
            cfg={"type": "default", "batch_size": 2, "seed": 42},
        )
        assert isinstance(sampler, X2RobotSampler)
        assert sampler.batch_size == 2
        indices = list(sampler)
        assert len(indices) > 0
        # All indices in valid range
        total = source.total_frames
        for idx in indices:
            assert 0 <= idx < total


class TestMultiSource:

    def test_two_sources(self):
        """Sampler works with two sources."""
        eps_a = [_ep(f"/data/a/ep{i}", st=0, ed=30, task_name="pick") for i in range(3)]
        eps_b = [_ep(f"/data/b/ep{i}", st=0, ed=20, task_name="pour") for i in range(2)]

        fi_a = X2RobotFrameIndex(eps_a)
        fi_b = X2RobotFrameIndex(eps_b)
        src_a = DataSource("action", fi_a)
        src_b = DataSource("sim", fi_b)

        sampler = X2RobotSampler(
            sources=[src_a, src_b],
            batch_size=1,
            num_replicas=1,
            rank=0,
        )

        indices = list(sampler)
        total = src_a.total_frames + src_b.total_frames
        assert len(indices) == total


class TestStreamingPretrainSampler:

    def test_from_config_dispatch(self):
        episodes = [
            _ep(f"/data/ep{i}", st=0, ed=10, task_name="pick") for i in range(3)
        ]
        source = DataSource("default", X2RobotFrameIndex(episodes))
        sampler = BaseSampler.from_config(
            sources=[source],
            cfg={"type": "pretrain_streaming", "batch_size": 4, "seed": 7},
        )
        assert isinstance(sampler, StreamingPretrainSampler)
        assert sampler.batch_size == 4

    def test_from_config_dispatches_shuffle_buffer_params(self):
        episodes = [
            _ep(f"/data/ep{i}", st=0, ed=32, task_name="pick") for i in range(2)
        ]
        source = DataSource("default", X2RobotFrameIndex(episodes))
        sampler = BaseSampler.from_config(
            sources=[source],
            cfg={
                "type": "pretrain_streaming",
                "batch_size": 4,
                "seed": 7,
                "locality_block_size": 8,
                "shuffle_buffer_size": 32,
            },
        )
        assert isinstance(sampler, StreamingPretrainSampler)
        assert sampler.state_dict()["locality_block_size"] == 8
        assert sampler.state_dict()["shuffle_buffer_size"] == 32

    def test_no_balance_covers_all_frames_without_materialized_frame_table(self):
        episodes = [
            _ep("/data/a", st=0, ed=7, task_name="a"),
            _ep("/data/b", st=0, ed=11, task_name="b"),
            _ep("/data/c", st=0, ed=13, task_name="c"),
        ]
        sampler = _make_streaming_sampler(episodes=episodes, seed=123)
        indices = list(sampler)

        assert len(indices) == 31
        assert sorted(indices) == list(range(31))
        assert indices != list(range(31))
        assert not hasattr(sampler, "_task_frame_indices")

    def test_sample_episode_prefix_ratio_excludes_episode_tails(self):
        episodes = [
            _ep("/data/a", st=0, ed=10, task_name="a"),
            _ep("/data/b", st=0, ed=10, task_name="b"),
        ]
        sampler = _make_streaming_sampler(
            episodes=episodes, seed=123, sample_episode_prefix_ratio=0.9
        )
        indices = list(sampler)

        assert len(indices) == 18
        assert not ({9, 19} & set(indices))
        assert not hasattr(sampler, "_task_frame_indices")

    def test_distributed_ranks_are_disjoint_without_padding(self):
        episodes = [_ep("/data/a", st=0, ed=60, task_name="a")]
        ranks = [
            _make_streaming_sampler(
                episodes=episodes, seed=5, num_replicas=3, rank=rank
            )
            for rank in range(3)
        ]
        rank_indices = [list(s) for s in ranks]

        assert [len(x) for x in rank_indices] == [20, 20, 20]
        assert set(rank_indices[0]).isdisjoint(rank_indices[1])
        assert set(rank_indices[0]).isdisjoint(rank_indices[2])
        assert set(rank_indices[1]).isdisjoint(rank_indices[2])
        assert sorted(i for xs in rank_indices for i in xs) == list(range(60))

    def test_distributed_padding_handles_world_larger_than_epoch(self):
        episodes = [_ep("/data/a", st=0, ed=3, task_name="a")]
        ranks = [
            _make_streaming_sampler(
                episodes=episodes, seed=5, num_replicas=10, rank=rank
            )
            for rank in range(10)
        ]
        rank_indices = [list(s) for s in ranks]

        assert [len(x) for x in rank_indices] == [1] * 10
        assert all(0 <= idx < 3 for xs in rank_indices for idx in xs)
        assert sorted(set(i for xs in rank_indices for i in xs)) == [0, 1, 2]

    def test_episode_scaled_frame_targets_are_capped_at_available_frames(self):
        episodes = [
            _ep("/data/common_0", st=0, ed=10, task_name="common"),
            _ep("/data/common_1", st=0, ed=10, task_name="common"),
            _ep("/data/rare_0", st=0, ed=5, task_name="rare"),
        ]
        balance = EpisodeScaledBalance(counts_per_task={"common": 1, "rare": 2})
        sampler = _make_streaming_sampler(
            episodes=episodes, task_balance=balance, seed=123
        )
        fi = sampler.sources[0].frame_index

        counts = Counter()
        indices = list(sampler)
        for idx in indices:
            ep, _ = fi.resolve(idx)
            counts[ep.task_name] += 1

        assert counts["common"] == 10
        assert counts["rare"] == 5
        assert sum(counts.values()) == len(sampler)
        assert len(indices) == len(set(indices))

    def test_resume_tail_matches_baseline(self):
        sampler = _make_streaming_sampler(seed=77)
        sampler.set_epoch(3)
        baseline = list(sampler)
        cut = len(baseline) // 2

        producer = _make_streaming_sampler(seed=77)
        producer.set_epoch(3)
        head = list(islice(producer, cut))
        producer.advance(cut)

        resumed = _make_streaming_sampler(seed=0)
        resumed.load_state_dict(producer.state_dict())
        tail = list(resumed)

        assert head + tail == baseline

    def test_large_frame_count_len_and_prefix_iteration_are_constant_memory(self):
        episodes = [
            _ep("/data/huge_0", st=0, ed=1_000_000_000, task_name="huge"),
            _ep("/data/huge_1", st=0, ed=1_000_000_000, task_name="huge"),
        ]
        sampler = _make_streaming_sampler(episodes=episodes, seed=9)

        assert len(sampler) == 2_000_000_000
        first = list(islice(sampler, 8))
        assert len(first) == 8
        assert all(0 <= idx < 2_000_000_000 for idx in first)
        assert len(set(first)) == len(first)

    def test_episode_unit_balance_is_rejected(self):
        episodes = [_ep("/data/a", st=0, ed=10, task_name="a")]
        sampler = BaseSampler.from_config(
            sources=[DataSource("default", X2RobotFrameIndex(episodes))],
            cfg={
                "type": "pretrain_streaming",
                "batch_size": 1,
                "task_balance": {
                    "type": "power_law",
                    "params": {"alpha": 1.0},
                    "unit": "episodes",
                },
            },
        )
        with pytest.raises(ValueError, match="unit='frames'"):
            len(sampler)

    def test_locality_block_keeps_samples_contiguous_within_block(self):
        episodes = [_ep("/data/a", st=0, ed=64, task_name="a")]
        sampler = _make_streaming_sampler(
            episodes=episodes,
            seed=11,
            locality_block_size=4,
        )

        indices = list(sampler)

        assert len(indices) == 64
        assert sorted(indices) == list(range(64))
        assert indices != list(range(64))
        for start in range(0, len(indices), 4):
            block = indices[start:start + 4]
            assert block == list(range(block[0], block[0] + len(block)))

    def test_locality_block_distributed_ranks_are_disjoint(self):
        episodes = [_ep("/data/a", st=0, ed=96, task_name="a")]
        ranks = [
            _make_streaming_sampler(
                episodes=episodes,
                seed=17,
                num_replicas=3,
                rank=rank,
                locality_block_size=4,
            )
            for rank in range(3)
        ]
        rank_indices = [list(s) for s in ranks]

        assert [len(x) for x in rank_indices] == [32, 32, 32]
        assert set(rank_indices[0]).isdisjoint(rank_indices[1])
        assert set(rank_indices[0]).isdisjoint(rank_indices[2])
        assert set(rank_indices[1]).isdisjoint(rank_indices[2])
        assert sorted(i for xs in rank_indices for i in xs) == list(range(96))

    def test_locality_block_distributed_rejects_unaligned_tail(self):
        episodes = [_ep("/data/a", st=0, ed=100, task_name="a")]
        sampler = _make_streaming_sampler(
            episodes=episodes,
            seed=17,
            num_replicas=3,
            rank=0,
            locality_block_size=8,
        )

        with pytest.raises(ValueError, match="locality_block_size > 1"):
            list(sampler)

    def test_shuffle_buffer_covers_all_frames_but_breaks_output_locality(self):
        episodes = [_ep("/data/a", st=0, ed=128, task_name="a")]
        sampler = _make_streaming_sampler(
            episodes=episodes,
            batch_size=8,
            seed=23,
            locality_block_size=8,
            shuffle_buffer_size=32,
        )

        indices = list(sampler)

        assert len(indices) == 128
        assert sorted(indices) == list(range(128))
        assert indices != list(range(128))
        assert any(
            block != list(range(block[0], block[0] + len(block)))
            for block in (indices[i:i + 8] for i in range(0, len(indices), 8))
        )

    def test_shuffle_buffer_distributed_ranks_are_disjoint(self):
        episodes = [_ep("/data/a", st=0, ed=192, task_name="a")]
        ranks = [
            _make_streaming_sampler(
                episodes=episodes,
                batch_size=8,
                seed=29,
                num_replicas=3,
                rank=rank,
                locality_block_size=8,
                shuffle_buffer_size=32,
            )
            for rank in range(3)
        ]
        rank_indices = [list(s) for s in ranks]

        assert [len(x) for x in rank_indices] == [64, 64, 64]
        assert set(rank_indices[0]).isdisjoint(rank_indices[1])
        assert set(rank_indices[0]).isdisjoint(rank_indices[2])
        assert set(rank_indices[1]).isdisjoint(rank_indices[2])
        assert sorted(i for xs in rank_indices for i in xs) == list(range(192))

    def test_shuffle_buffer_resume_tail_matches_baseline(self):
        sampler = _make_streaming_sampler(
            batch_size=8,
            seed=31,
            locality_block_size=8,
            shuffle_buffer_size=32,
        )
        sampler.set_epoch(2)
        baseline = list(sampler)
        cut = len(baseline) // 3

        producer = _make_streaming_sampler(
            batch_size=8,
            seed=31,
            locality_block_size=8,
            shuffle_buffer_size=32,
        )
        producer.set_epoch(2)
        head = list(islice(producer, cut))
        producer.advance(cut)

        resumed = _make_streaming_sampler(
            batch_size=8,
            seed=0,
            locality_block_size=1,
            shuffle_buffer_size=0,
        )
        resumed.load_state_dict(producer.state_dict())
        tail = list(resumed)

        assert head + tail == baseline
