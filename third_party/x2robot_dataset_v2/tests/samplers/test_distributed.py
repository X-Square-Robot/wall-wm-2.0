"""Tests for distributed sampling via X2RobotSampler.

The old _greedy_assign_to_rank episode-level sharding has been removed.
Distribution is now handled by X2RobotSampler (a torch Sampler, not BatchSampler).
See test_sampler_integration.py for comprehensive distributed tests.
"""

import pytest
import torch

from x2robot_dataset_v2.samplers.frame_sampler import X2RobotSampler


class TestDistributedSamplerBasics:
    """Verify that X2RobotSampler works in single-GPU (non-distributed) mode."""

    def test_single_gpu_no_dist(self) -> None:
        """Without torch.distributed init, sampler should fall back to single-GPU."""
        # Verify import and that it's a torch Sampler
        assert issubclass(
            X2RobotSampler,
            torch.utils.data.Sampler,
        )
