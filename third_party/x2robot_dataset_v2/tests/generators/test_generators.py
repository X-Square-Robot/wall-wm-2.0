"""Unit tests for x2robot_dataset_v2.generators module.

Covers: Generator ABC, NoiseGenerator, DDPMTimeGenerator,
        FlowTimeGenerator, CFGMaskGenerator.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from x2robot_dataset_v2.generators.base import Generator
from x2robot_dataset_v2.generators.noise import NoiseGenerator
from x2robot_dataset_v2.generators.ddpm_time import DDPMTimeGenerator
from x2robot_dataset_v2.generators.flow_time import FlowTimeGenerator
from x2robot_dataset_v2.generators.cfg_mask import CFGMaskGenerator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CPU = torch.device("cpu")
LARGE_BATCH = 10_000  # large enough for statistical assertions


# ---------------------------------------------------------------------------
# TestGeneratorBase
# ---------------------------------------------------------------------------

class TestGeneratorBase:
    """Tests for the Generator abstract base class."""

    def test_abstract_cannot_instantiate(self):
        """Generator ABC must not be directly instantiable."""
        with pytest.raises(TypeError):
            Generator()  # type: ignore[abstract]

    def test_subclass_must_implement_generate(self):
        """A subclass that omits generate() raises TypeError on instantiation."""

        class IncompleteGenerator(Generator):
            pass  # generate() not implemented

        with pytest.raises(TypeError):
            IncompleteGenerator()

    def test_call_dispatches_to_generate(self):
        """__call__ should return the same result as generate()."""

        class ConstantGenerator(Generator):
            def generate(self, batch_size: int, device=CPU) -> torch.Tensor:
                return torch.zeros(batch_size, device=device)

        gen = ConstantGenerator()
        result_call = gen(4, CPU)
        result_generate = gen.generate(4, CPU)
        assert torch.equal(result_call, result_generate)

    def test_repr_contains_class_name(self):
        """__repr__ should contain the subclass name."""

        class TinyGenerator(Generator):
            def __init__(self):
                self.value = 42

            def generate(self, batch_size: int, device=CPU) -> torch.Tensor:
                return torch.zeros(batch_size, device=device)

        gen = TinyGenerator()
        assert "TinyGenerator" in repr(gen)
        assert "42" in repr(gen)


# ---------------------------------------------------------------------------
# TestNoiseGenerator
# ---------------------------------------------------------------------------

class TestNoiseGenerator:
    """Tests for NoiseGenerator."""

    def test_output_shape_1d(self):
        """Output shape should be (batch_size, *shape) for 1-D shape."""
        gen = NoiseGenerator(shape=(8,))
        out = gen.generate(4, CPU)
        assert out.shape == (4, 8)

    def test_output_shape_2d(self):
        """Output shape should be (batch_size, horizon, dof) for 2-D shape."""
        gen = NoiseGenerator(shape=(10, 7))
        out = gen.generate(6, CPU)
        assert out.shape == (6, 10, 7)

    def test_output_shape_scalar(self):
        """Scalar shape () yields output (batch_size,)."""
        gen = NoiseGenerator(shape=())
        out = gen.generate(5, CPU)
        assert out.shape == (5,)

    def test_output_dtype(self):
        """Output dtype must be float32."""
        gen = NoiseGenerator(shape=(4,))
        out = gen.generate(8, CPU)
        assert out.dtype == torch.float32

    def test_mean_approx_zero(self):
        """Mean of large-batch output should be approximately 0."""
        gen = NoiseGenerator(shape=(16,))
        out = gen.generate(LARGE_BATCH, CPU)
        assert abs(out.mean().item()) < 0.05, f"Mean too far from 0: {out.mean().item()}"

    def test_std_approx_one(self):
        """Standard deviation of large-batch output should be approximately 1."""
        gen = NoiseGenerator(shape=(16,))
        out = gen.generate(LARGE_BATCH, CPU)
        std = out.std().item()
        assert 0.95 < std < 1.05, f"Std too far from 1: {std}"

    def test_device_cpu(self):
        """Output tensor should reside on the requested CPU device."""
        gen = NoiseGenerator(shape=(4,))
        out = gen.generate(4, CPU)
        assert out.device.type == "cpu"

    def test_different_calls_different_output(self):
        """Two consecutive calls (without fixed seed) should differ."""
        gen = NoiseGenerator(shape=(32,))
        out1 = gen.generate(16, CPU)
        out2 = gen.generate(16, CPU)
        assert not torch.equal(out1, out2), "Two calls returned identical tensors"

    def test_deterministic_with_manual_seed(self):
        """With the same manual seed the output should be identical."""
        gen = NoiseGenerator(shape=(8,))
        torch.manual_seed(42)
        out1 = gen.generate(4, CPU)
        torch.manual_seed(42)
        out2 = gen.generate(4, CPU)
        assert torch.equal(out1, out2)

    def test_shape_stored_as_tuple(self):
        """Shape passed as a list should be stored as a tuple."""
        gen = NoiseGenerator(shape=[3, 4])
        assert isinstance(gen.shape, tuple)
        assert gen.shape == (3, 4)


# ---------------------------------------------------------------------------
# TestDDPMTimeGenerator
# ---------------------------------------------------------------------------

class TestDDPMTimeGenerator:
    """Tests for DDPMTimeGenerator."""

    def test_output_shape(self):
        """Output shape should be exactly (batch_size,)."""
        gen = DDPMTimeGenerator(num_steps=1000)
        out = gen.generate(8, CPU)
        assert out.shape == (8,)

    def test_output_dtype_is_long(self):
        """Output dtype should be integer (torch.int64 / LongTensor)."""
        gen = DDPMTimeGenerator(num_steps=1000)
        out = gen.generate(8, CPU)
        assert out.dtype == torch.int64

    def test_value_range_default(self):
        """All timesteps must lie in [0, num_steps - 1] for default 1000 steps."""
        gen = DDPMTimeGenerator(num_steps=1000)
        out = gen.generate(LARGE_BATCH, CPU)
        assert out.min().item() >= 0
        assert out.max().item() <= 999

    def test_value_range_custom_steps(self):
        """Value range respects a custom num_steps."""
        gen = DDPMTimeGenerator(num_steps=50)
        out = gen.generate(LARGE_BATCH, CPU)
        assert out.min().item() >= 0
        assert out.max().item() <= 49

    def test_batch_independence(self):
        """Different samples in the same batch should not all be equal."""
        gen = DDPMTimeGenerator(num_steps=1000)
        out = gen.generate(64, CPU)
        # With 1000 steps and 64 samples it's astronomically unlikely all are equal
        assert out.unique().numel() > 1, "All timesteps identical – sampling is not independent"

    def test_device_cpu(self):
        """Output tensor should be on CPU."""
        gen = DDPMTimeGenerator(num_steps=1000)
        out = gen.generate(4, CPU)
        assert out.device.type == "cpu"

    def test_num_steps_one(self):
        """Edge case: num_steps=1 should always produce timestep 0."""
        gen = DDPMTimeGenerator(num_steps=1)
        out = gen.generate(16, CPU)
        assert (out == 0).all()

    def test_large_batch_covers_range(self):
        """With enough samples all timesteps in a small range should appear."""
        gen = DDPMTimeGenerator(num_steps=10)
        out = gen.generate(10_000, CPU)
        assert out.unique().numel() == 10, "Not all 10 timesteps were sampled"


# ---------------------------------------------------------------------------
# TestFlowTimeGenerator
# ---------------------------------------------------------------------------

class TestFlowTimeGenerator:
    """Tests for FlowTimeGenerator (uniform / logit_normal / cosine schedules)."""

    # -- uniform schedule --------------------------------------------------

    def test_output_shape_uniform(self):
        gen = FlowTimeGenerator(schedule="uniform")
        out = gen.generate(8, CPU)
        assert out.shape == (8,)

    def test_value_range_uniform(self):
        gen = FlowTimeGenerator(schedule="uniform")
        out = gen.generate(LARGE_BATCH, CPU)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0

    def test_output_dtype_uniform(self):
        gen = FlowTimeGenerator(schedule="uniform")
        out = gen.generate(8, CPU)
        assert out.dtype == torch.float32

    # -- logit_normal schedule ---------------------------------------------

    def test_output_shape_logit_normal(self):
        gen = FlowTimeGenerator(schedule="logit_normal", mean=0.0, sigma=1.0)
        out = gen.generate(8, CPU)
        assert out.shape == (8,)

    def test_value_range_logit_normal(self):
        """logit_normal output is clamped to (eps, 1-eps) so strictly in (0,1)."""
        gen = FlowTimeGenerator(schedule="logit_normal", mean=0.0, sigma=1.0, eps=1e-5)
        out = gen.generate(LARGE_BATCH, CPU)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0

    def test_logit_normal_clamp(self):
        """eps clamping means values are never exactly 0 or 1."""
        eps = 1e-5
        gen = FlowTimeGenerator(schedule="logit_normal", mean=0.0, sigma=1.0, eps=eps)
        out = gen.generate(LARGE_BATCH, CPU)
        assert (out > eps - 1e-9).all()
        assert (out < 1.0 - eps + 1e-9).all()

    # -- cosine schedule ---------------------------------------------------

    def test_output_shape_cosine(self):
        gen = FlowTimeGenerator(schedule="cosine")
        out = gen.generate(8, CPU)
        assert out.shape == (8,)

    def test_value_range_cosine(self):
        """Cosine schedule: 1 - cos(u*pi/2), u in [0,1] maps to [0,1]."""
        gen = FlowTimeGenerator(schedule="cosine")
        out = gen.generate(LARGE_BATCH, CPU)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0 + 1e-6  # tiny floating-point tolerance

    def test_cosine_monotone_property(self):
        """Sorted output should stay in [0, 1] with no wraparound artifacts."""
        gen = FlowTimeGenerator(schedule="cosine")
        out = gen.generate(LARGE_BATCH, CPU).sort().values
        assert out[0].item() >= 0.0
        assert out[-1].item() <= 1.0 + 1e-6

    # -- invalid schedule --------------------------------------------------

    def test_invalid_schedule_raises(self):
        """Unknown schedule name should raise ValueError."""
        gen = FlowTimeGenerator(schedule="invalid_schedule")
        with pytest.raises(ValueError, match="Unknown schedule"):
            gen.generate(4, CPU)

    # -- device ------------------------------------------------------------

    def test_device_cpu(self):
        gen = FlowTimeGenerator(schedule="uniform")
        out = gen.generate(4, CPU)
        assert out.device.type == "cpu"


# ---------------------------------------------------------------------------
# TestCFGMaskGenerator
# ---------------------------------------------------------------------------

class TestCFGMaskGenerator:
    """Tests for CFGMaskGenerator."""

    def test_output_shape(self):
        """Output shape should be (batch_size,)."""
        gen = CFGMaskGenerator(drop_prob=0.5)
        out = gen.generate(8, CPU)
        assert out.shape == (8,)

    def test_output_dtype_float(self):
        """Output dtype should be float (float32)."""
        gen = CFGMaskGenerator(drop_prob=0.5)
        out = gen.generate(8, CPU)
        assert out.dtype == torch.float32

    def test_output_is_binary(self):
        """All values must be exactly 0.0 or 1.0."""
        gen = CFGMaskGenerator(drop_prob=0.3)
        out = gen.generate(LARGE_BATCH, CPU)
        assert ((out == 0.0) | (out == 1.0)).all(), "Non-binary values found in mask"

    def test_mask_ratio_approx(self):
        """Mean of mask should be close to drop_prob for large batches."""
        drop_prob = 0.3
        gen = CFGMaskGenerator(drop_prob=drop_prob)
        out = gen.generate(LARGE_BATCH, CPU)
        observed = out.mean().item()
        assert abs(observed - drop_prob) < 0.02, (
            f"Observed mask ratio {observed:.4f} deviates too much from {drop_prob}"
        )

    def test_zero_prob(self):
        """drop_prob=0 should produce all-zero mask (no drops)."""
        gen = CFGMaskGenerator(drop_prob=0.0)
        out = gen.generate(128, CPU)
        assert (out == 0.0).all(), "Expected all zeros for drop_prob=0"

    def test_one_prob(self):
        """drop_prob=1 should produce all-one mask (all dropped)."""
        gen = CFGMaskGenerator(drop_prob=1.0)
        out = gen.generate(128, CPU)
        assert (out == 1.0).all(), "Expected all ones for drop_prob=1"

    def test_device_cpu(self):
        """Output tensor should reside on CPU."""
        gen = CFGMaskGenerator(drop_prob=0.1)
        out = gen.generate(4, CPU)
        assert out.device.type == "cpu"

    def test_invalid_drop_prob_negative(self):
        """Negative drop_prob must raise ValueError."""
        with pytest.raises(ValueError):
            CFGMaskGenerator(drop_prob=-0.1)

    def test_invalid_drop_prob_above_one(self):
        """drop_prob > 1 must raise ValueError."""
        with pytest.raises(ValueError):
            CFGMaskGenerator(drop_prob=1.5)

    def test_large_batch_has_both_values(self):
        """For mid-range probability, both 0 and 1 should appear in a large batch."""
        gen = CFGMaskGenerator(drop_prob=0.5)
        out = gen.generate(1000, CPU)
        assert (out == 0.0).any(), "Expected some non-dropped samples"
        assert (out == 1.0).any(), "Expected some dropped samples"
