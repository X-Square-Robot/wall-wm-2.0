"""Tests for X2RobotSampler -- distributed sampler with task balance."""

import json
from typing import List

import pytest

from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from x2robot_dataset_v2.samplers.frame_sampler import (
    BaseSampler,
    X2RobotSampler,
    SAMPLER_REGISTRY,
    register_sampler,
)
from third_party.x2robot_dataset_v2.tests.conftest import make_episode


def _make_sources() -> List[DataSource]:
    """Two sources: action (30 frames) and multimodal (20 frames)."""
    action_eps = [
        make_episode(f"/data/action/ep{i}", num_frames=10, task_name="pick")
        for i in range(3)
    ]
    mm_eps = [
        make_episode(f"/data/mm/ep{i}", num_frames=10, task_name="vqa")
        for i in range(2)
    ]
    return [
        DataSource("action", X2RobotFrameIndex(action_eps)),
        DataSource("multimodal", X2RobotFrameIndex(mm_eps)),
    ]


class TestBasicIteration:
    def test_produces_indices(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, batch_size=1, seed=0, num_replicas=1, rank=0)
        indices = list(sampler)
        assert len(indices) > 0

    def test_indices_in_valid_range(self) -> None:
        sources = _make_sources()
        total = sum(s.total_frames for s in sources)
        sampler = X2RobotSampler(sources, batch_size=1, seed=0, num_replicas=1, rank=0)
        for idx in sampler:
            assert 0 <= idx < total

    def test_shuffled(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, batch_size=1, seed=0, num_replicas=1, rank=0)
        indices = list(sampler)
        # Extremely unlikely to be sorted if shuffled
        assert indices != sorted(indices)


class TestDeterminism:
    def test_same_seed_same_indices(self) -> None:
        sources = _make_sources()
        s1 = X2RobotSampler(sources, seed=123, num_replicas=1, rank=0)
        s2 = X2RobotSampler(sources, seed=123, num_replicas=1, rank=0)
        assert list(s1) == list(s2)

    def test_different_seed_different_indices(self) -> None:
        sources = _make_sources()
        s1 = X2RobotSampler(sources, seed=0, num_replicas=1, rank=0)
        s2 = X2RobotSampler(sources, seed=1, num_replicas=1, rank=0)
        assert list(s1) != list(s2)

    def test_different_epoch_different_indices(self) -> None:
        sources = _make_sources()
        s1 = X2RobotSampler(sources, seed=0, epoch=0, num_replicas=1, rank=0)
        s2 = X2RobotSampler(sources, seed=0, epoch=1, num_replicas=1, rank=0)
        assert list(s1) != list(s2)


class TestSetEpoch:
    def test_set_epoch_reshuffles(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, epoch=0, num_replicas=1, rank=0)
        indices_e0 = list(sampler)
        sampler.set_epoch(1)
        indices_e1 = list(sampler)
        assert indices_e0 != indices_e1
        assert sorted(indices_e0) == sorted(indices_e1)


class TestResume:
    def test_state_dict_roundtrip(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=42, epoch=3, num_replicas=1, rank=0)
        state = sampler.state_dict()
        assert state["seed"] == 42
        assert state["epoch"] == 3
        assert state["consumed"] == 0

    def test_load_state_dict_reproduces(self) -> None:
        sources = _make_sources()
        s1 = X2RobotSampler(sources, seed=42, epoch=5, num_replicas=1, rank=0)
        state = s1.state_dict()

        s2 = X2RobotSampler(sources, seed=0, epoch=0, num_replicas=1, rank=0)
        s2.load_state_dict(state)
        assert list(s1) == list(s2)

    def test_load_state_dict_legacy_without_consumed(self) -> None:
        """Older ckpts (no `consumed` field) resume from epoch start."""
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=7, epoch=2, num_replicas=1, rank=0)
        sampler.load_state_dict({"seed": 9, "epoch": 4})  # no `consumed`
        assert sampler.consumed == 0
        assert sampler.epoch == 4
        assert sampler._seed == 9


class TestMidEpochResume:
    """Resume support for in-epoch checkpoints via `consumed` + `advance`."""

    def test_advance_increments_consumed(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, num_replicas=1, rank=0)
        assert sampler.consumed == 0
        sampler.advance(3)
        sampler.advance(2)
        assert sampler.consumed == 5

    def test_advance_negative_raises(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, num_replicas=1, rank=0)
        with pytest.raises(ValueError):
            sampler.advance(-1)

    def test_iter_skips_consumed(self) -> None:
        """__iter__ yields only the tail after `consumed` samples."""
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, epoch=4, num_replicas=1, rank=0)
        full = list(sampler)
        assert len(full) > 5

        sampler = X2RobotSampler(
            sources, seed=0, epoch=4, consumed=5, num_replicas=1, rank=0
        )
        tail = list(sampler)
        assert tail == full[5:]

    def test_set_epoch_resets_consumed(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, epoch=0, num_replicas=1, rank=0)
        sampler.advance(7)
        assert sampler.consumed == 7
        sampler.set_epoch(1)
        assert sampler.consumed == 0
        assert len(list(sampler)) == len(list(
            X2RobotSampler(sources, seed=0, epoch=1, num_replicas=1, rank=0)
        ))

    def test_state_dict_persists_consumed(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=42, epoch=3, num_replicas=1, rank=0)
        sampler.advance(11)
        state = sampler.state_dict()
        assert state == {"seed": 42, "epoch": 3, "consumed": 11}

    def test_resume_yields_byte_identical_tail(self) -> None:
        """Mid-epoch ckpt → restore → tail batches identical to uninterrupted run."""
        sources = _make_sources()

        # Baseline: full epoch
        baseline = list(
            X2RobotSampler(sources, seed=42, epoch=2, num_replicas=1, rank=0)
        )
        cut = len(baseline) // 2

        # Simulate: train half the epoch, save ckpt.
        producer = X2RobotSampler(sources, seed=42, epoch=2, num_replicas=1, rank=0)
        it = iter(producer)
        first_half = [next(it) for _ in range(cut)]
        producer.advance(cut)  # trainer commits "I learned from `cut` samples"
        ckpt = producer.state_dict()

        # Resume from a fresh sampler.
        resumed = X2RobotSampler(sources, seed=0, epoch=0, num_replicas=1, rank=0)
        resumed.load_state_dict(ckpt)
        second_half = list(resumed)

        assert first_half + second_half == baseline

    def test_len_decreases_after_advance(self) -> None:
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, num_replicas=1, rank=0)
        full_len = len(sampler)
        sampler.advance(3)
        assert len(sampler) == full_len - 3

    def test_len_clamped_to_zero(self) -> None:
        """Over-advancing doesn't produce negative len."""
        sources = _make_sources()
        sampler = X2RobotSampler(sources, seed=0, num_replicas=1, rank=0)
        sampler.advance(10**9)
        assert len(sampler) == 0
        assert list(sampler) == []


class TestDistributedResume:
    """Multi-rank resume: combined tails should cover the full per-rank workload."""

    def test_each_rank_resumes_independently(self) -> None:
        """For each rank: first_half + restored tail == full epoch baseline."""
        sources = _make_sources()
        world_size = 4

        for rank in range(world_size):
            baseline = list(X2RobotSampler(
                sources, seed=99, epoch=1,
                num_replicas=world_size, rank=rank,
            ))
            cut = max(1, len(baseline) // 3)

            producer = X2RobotSampler(
                sources, seed=99, epoch=1,
                num_replicas=world_size, rank=rank,
            )
            it = iter(producer)
            head = [next(it) for _ in range(cut)]
            producer.advance(cut)
            ckpt = producer.state_dict()

            resumed = X2RobotSampler(
                sources, seed=0, epoch=0,
                num_replicas=world_size, rank=rank,
            )
            resumed.load_state_dict(ckpt)
            tail = list(resumed)

            assert head + tail == baseline, f"rank {rank} resume tail mismatch"

    def test_no_overlap_across_ranks_after_resume(self) -> None:
        """Cross-rank: combined post-resume tails contain no duplicates."""
        sources = _make_sources()
        world_size = 4
        cut_per_rank = 2

        all_tails: List[int] = []
        all_heads: List[int] = []
        for rank in range(world_size):
            producer = X2RobotSampler(
                sources, seed=7, epoch=0,
                num_replicas=world_size, rank=rank,
            )
            it = iter(producer)
            head = [next(it) for _ in range(cut_per_rank)]
            producer.advance(cut_per_rank)
            resumed = X2RobotSampler(
                sources, seed=0, epoch=0,
                num_replicas=world_size, rank=rank,
            )
            resumed.load_state_dict(producer.state_dict())
            all_heads.extend(head)
            all_tails.extend(list(resumed))

        combined = all_heads + all_tails
        # Same epoch, all ranks together should cover unique indices
        # equal to one full pass (modulo padding).
        assert len(combined) == len(set(combined)) or \
               len(combined) - len(set(combined)) <= world_size  # padding tolerance


class TestSamplerRegistry:
    """Tests for SAMPLER_REGISTRY and register_sampler."""

    def test_default_registered(self) -> None:
        """X2RobotSampler is registered as 'default'."""
        assert "default" in SAMPLER_REGISTRY
        assert SAMPLER_REGISTRY["default"] is X2RobotSampler

    def test_register_custom(self) -> None:
        """Custom sampler can be registered and looked up."""
        @register_sampler("test_custom")
        class _TestSampler(BaseSampler):
            def __init__(self, sources, batch_size=1, **kwargs):
                self.sources = sources
                self._batch_size = batch_size

            def __iter__(self):
                return iter([])

            def __len__(self):
                return 0

            def set_epoch(self, epoch):
                pass

            @property
            def batch_size(self):
                return self._batch_size

            @classmethod
            def from_config(cls, sources, cfg):
                return cls(sources=sources, batch_size=cfg.get("batch_size", 1))

        assert "test_custom" in SAMPLER_REGISTRY
        # Cleanup
        del SAMPLER_REGISTRY["test_custom"]

    def test_unknown_type_raises(self) -> None:
        """from_config raises ValueError for unknown sampler type."""
        with pytest.raises(ValueError, match="Unknown sampler type"):
            BaseSampler.from_config([], {"type": "nonexistent"})

    def test_base_sampler_is_abstract(self) -> None:
        """Cannot instantiate BaseSampler directly."""
        with pytest.raises(TypeError):
            BaseSampler()


class TestFromConfig:
    """Tests for X2RobotSampler.from_config and BaseSampler.from_config dispatch."""

    def test_minimal_config(self) -> None:
        """from_config with minimal settings produces a working sampler."""
        sources = _make_sources()
        sampler = X2RobotSampler.from_config(
            sources=sources,
            cfg={"type": "default", "batch_size": 1, "seed": 0},
        )
        assert isinstance(sampler, X2RobotSampler)
        assert sampler.batch_size == 1
        indices = list(sampler)
        assert len(indices) > 0

    def test_with_task_balance(self) -> None:
        """from_config with task_balance config."""
        sources = _make_sources()
        sampler = X2RobotSampler.from_config(
            sources=sources,
            cfg={
                "type": "default",
                "batch_size": 1,
                "seed": 42,
                "task_balance": {"type": "power_law", "params": {"alpha": 0.3}},
            },
        )
        assert isinstance(sampler, X2RobotSampler)
        indices = list(sampler)
        assert len(indices) > 0

    def test_task_balance_report_path(self, tmp_path) -> None:
        """from_config writes task-balance report when configured."""
        sources = _make_sources()
        report_path = tmp_path / "task_balance_report.json"
        sampler = X2RobotSampler.from_config(
            sources=sources,
            cfg={
                "type": "default",
                "batch_size": 1,
                "seed": 42,
                "task_balance_report_path": str(report_path),
                "task_balance": {
                    "type": "episode_scaled",
                    "params": {"counts_per_task": {"pick": 2, "vqa": 1}},
                },
            },
        )

        indices = list(sampler)
        assert len(indices) == 30

        report = json.loads(report_path.read_text())
        assert report["sampler_type"] == "default"
        assert report["unit"] == "frames"
        assert report["total_target_count"] == 30
        by_task = {row["task"]: row for row in report["tasks"]}
        assert by_task["pick"]["available_frames"] == 30
        assert by_task["pick"]["available_episodes"] == 3
        assert by_task["pick"]["target_count"] == 20
        assert by_task["pick"]["actual_sampled_count"] == 20
        assert by_task["vqa"]["available_frames"] == 20
        assert by_task["vqa"]["available_episodes"] == 2
        assert by_task["vqa"]["target_count"] == 10
        assert by_task["vqa"]["actual_sampled_count"] == 10

    def test_sample_episode_prefix_ratio_without_task_balance(self) -> None:
        """sample_episode_prefix_ratio excludes each episode tail."""
        sources = _make_sources()
        sampler = X2RobotSampler.from_config(
            sources=sources,
            cfg={
                "type": "default",
                "batch_size": 1,
                "seed": 42,
                "sample_episode_prefix_ratio": 0.9,
            },
        )

        indices = list(sampler)
        assert len(indices) == 45
        assert not ({9, 19, 29, 39, 49} & set(indices))

    def test_sample_episode_prefix_ratio_with_episode_scaled_report(
        self, tmp_path
    ) -> None:
        """episode_scaled targets are computed from prefix-truncated frames."""
        sources = _make_sources()
        report_path = tmp_path / "task_balance_report.json"
        sampler = X2RobotSampler.from_config(
            sources=sources,
            cfg={
                "type": "default",
                "batch_size": 1,
                "seed": 42,
                "sample_episode_prefix_ratio": 0.9,
                "task_balance_report_path": str(report_path),
                "task_balance": {
                    "type": "episode_scaled",
                    "params": {"counts_per_task": {"pick": 2, "vqa": 1}},
                },
            },
        )

        indices = list(sampler)
        assert len(indices) == 27
        assert not ({9, 19, 29, 39, 49} & set(indices))

        report = json.loads(report_path.read_text())
        assert report["sample_episode_prefix_ratio"] == 0.9
        assert report["total_available_frames"] == 45
        assert report["total_target_count"] == 27
        by_task = {row["task"]: row for row in report["tasks"]}
        assert by_task["pick"]["available_frames"] == 27
        assert by_task["pick"]["target_count"] == 18
        assert by_task["vqa"]["available_frames"] == 18
        assert by_task["vqa"]["target_count"] == 9

    def test_sample_episode_prefix_ratio_rejects_invalid_value(self) -> None:
        sources = _make_sources()
        with pytest.raises(ValueError, match="sample_episode_prefix_ratio"):
            X2RobotSampler.from_config(
                sources=sources,
                cfg={
                    "type": "default",
                    "batch_size": 1,
                    "sample_episode_prefix_ratio": 0.0,
                },
            )

    def test_dispatch_via_base(self) -> None:
        """BaseSampler.from_config dispatches to X2RobotSampler for type='default'."""
        sources = _make_sources()
        sampler = BaseSampler.from_config(
            sources=sources,
            cfg={"type": "default", "batch_size": 4, "seed": 0},
        )
        assert isinstance(sampler, X2RobotSampler)
        assert sampler.batch_size == 4
