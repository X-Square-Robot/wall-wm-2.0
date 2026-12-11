"""``chunk_relative_targets.translation_step_scale``: the per-step
translation scale on the data side.

Step ``k`` of a chunk-relative target is the displacement after ``k + 1`` steps, so
under one scale the late steps' targets are ~30x the early ones'. ``mean_velocity``
divides step ``k``'s translation delta by ``max(k + 1, min_steps)`` -- a per-step
rescale of the LENGTH, the direction untouched -- before the companding and the
(mean, std) step. Like the companding, the transform is a pure function; what mostly
needs guarding is the fail-closed contract, because a metres-per-step statistics file
and a metres one look equally legal.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from x2robot_dataset_v2.processors.action.chunk_relative_action import (
    COMPANDING_RADIAL_ASINH,
    STEP_SCALE_MEAN_VELOCITY,
    STEP_SCALE_NONE,
    check_translation_step_scale,
    compand_translation,
    expand_translation,
    resolve_translation_step_scale,
    scale_translation_steps,
    step_scale_divisors,
    unscale_translation_steps,
)

CHUNK = 16
CONTRACT = {"type": STEP_SCALE_MEAN_VELOCITY, "min_steps": 4}
POSITION_DIMS = [0, 1, 2, 10, 11, 12]
OTHER_DIMS = [d for d in range(20) if d not in POSITION_DIMS]


def _window(seed=0, chunks=2):
    """[3, chunks * CHUNK, 20] chunk-relative targets whose displacement grows with the step,
    the way a real chunk's does (a steady velocity plus noise)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 0.004, size=(3, 1, 20))
    k = np.arange(1, CHUNK + 1, dtype=np.float64)
    x = np.tile(k[None, :, None], (3, chunks, 20)) * v + rng.normal(0.0, 0.0005, size=(3, chunks * CHUNK, 20))
    x[..., 9] = 0.3
    x[..., 19] = 0.7
    return x


def test_the_divisors_are_the_step_count_floored_at_min_steps():
    assert step_scale_divisors(8, CONTRACT).tolist() == [4, 4, 4, 4, 5, 6, 7, 8]
    assert step_scale_divisors(8, {"type": STEP_SCALE_MEAN_VELOCITY, "min_steps": 1}).tolist() == list(range(1, 9))
    assert step_scale_divisors(8, None).tolist() == [1.0] * 8
    assert step_scale_divisors(8, {"type": STEP_SCALE_NONE}).tolist() == [1.0] * 8


def test_only_the_length_is_rescaled_and_the_direction_is_not():
    x = _window()
    y = scale_translation_steps(x.copy(), None, CHUNK, CONTRACT)
    div = np.tile(step_scale_divisors(CHUNK, CONTRACT), 2)
    for lo in (0, 10):
        a, b = x[..., lo : lo + 3], y[..., lo : lo + 3]
        assert np.allclose(b * div[None, :, None], a, atol=1e-15)
        ra, rb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        cos = (a * b).sum(-1) / (ra * rb)
        assert np.abs(cos - 1.0).max() < 1e-12, "the direction must not move"


def test_a_steady_motion_has_the_same_target_at_every_step_after_min_steps():
    # this is the point: before, step 16's target was 16x step 1's; a per-step
    # target of a constant-velocity chunk is flat (from min_steps on), so nothing
    # resets at the chunk boundary
    x = np.zeros((1, 2 * CHUNK, 20))
    x[0, :, 0] = np.tile(np.arange(1, CHUNK + 1), 2) * 0.002
    y = scale_translation_steps(x, None, CHUNK, CONTRACT)
    steady = y[0, 3:CHUNK, 0]
    assert np.allclose(steady, 0.002)
    assert np.allclose(y[0, CHUNK + 3 :, 0], 0.002)
    assert np.allclose(y[0, :3, 0], np.array([1, 2, 3]) * 0.002 / 4)


def test_the_transform_is_exactly_invertible_and_the_none_contract_is_the_identity():
    x = _window(1)
    y = scale_translation_steps(x.copy(), None, CHUNK, CONTRACT)
    assert np.abs(unscale_translation_steps(y, None, CHUNK, CONTRACT) - x).max() < 1e-15
    assert np.array_equal(scale_translation_steps(x.copy(), None, CHUNK, None), x)
    assert np.array_equal(scale_translation_steps(x.copy(), None, CHUNK, {"type": STEP_SCALE_NONE}), x)


def test_only_the_position_blocks_are_touched():
    x = _window(2)
    y = scale_translation_steps(x.copy(), None, CHUNK, CONTRACT)
    assert np.array_equal(y[..., OTHER_DIMS], x[..., OTHER_DIMS])


def test_a_torch_window_keeps_its_type_and_shape():
    x = torch.as_tensor(_window(3), dtype=torch.float32)
    y = scale_translation_steps(x, None, CHUNK, CONTRACT)
    assert isinstance(y, torch.Tensor) and y.shape == x.shape and y.dtype == x.dtype
    back = unscale_translation_steps(y, None, CHUNK, CONTRACT)
    assert torch.allclose(back, x, atol=1e-6)


def test_a_horizon_that_is_not_whole_chunks_is_refused():
    with pytest.raises(ValueError, match="whole multiple of chunk_size"):
        scale_translation_steps(np.zeros((1, 20, 20)), None, CHUNK, CONTRACT)


def test_it_composes_with_the_companding_in_the_documented_order():
    # data side: displacement -> per-step -> compand -> (mean, std); the inverse
    # order (serving) is unnormalize -> expand -> unscale. Round trip exactly.
    knee = 0.0015
    x = _window(4)
    z = compand_translation(scale_translation_steps(x.copy(), None, CHUNK, CONTRACT), None, knee)
    back = unscale_translation_steps(expand_translation(z, None, knee), None, CHUNK, CONTRACT)
    assert np.abs(back - x).max() < 1e-12
    # and the companding knee then bites at a per-step length, not a per-chunk one:
    # a 16 mm displacement at step 16 is 1 mm per step, below a 1.5 mm knee -> linear
    one = np.zeros((1, CHUNK, 20))
    one[0, CHUNK - 1, 0] = 0.016
    zz = compand_translation(scale_translation_steps(one, None, CHUNK, CONTRACT), None, knee)
    assert abs(zz[0, CHUNK - 1, 0] - 0.001) < 0.001 * 0.08


def test_resolve_normalizes_and_refuses_what_it_cannot_implement():
    assert resolve_translation_step_scale(None) == {"type": STEP_SCALE_NONE}
    assert resolve_translation_step_scale({}) == {"type": STEP_SCALE_NONE}
    assert resolve_translation_step_scale("mean_velocity") == {"type": STEP_SCALE_MEAN_VELOCITY, "min_steps": 4}
    assert resolve_translation_step_scale({"type": "mean_velocity", "min_steps": 1}) == {
        "type": STEP_SCALE_MEAN_VELOCITY, "min_steps": 1}
    with pytest.raises(ValueError, match="must be one of"):
        resolve_translation_step_scale({"type": "instant_velocity"})
    for bad in (0, -1, 2.5, True, "4"):
        with pytest.raises(ValueError, match="min_steps"):
            resolve_translation_step_scale({"type": "mean_velocity", "min_steps": bad})


def test_a_stats_file_computed_for_a_different_step_scale_is_refused():
    check_translation_step_scale({"translation_step_scale": CONTRACT}, CONTRACT, source="ok")
    check_translation_step_scale({}, None, source="both plain")
    check_translation_step_scale({"translation_step_scale": {"type": "none"}}, None, source="explicit none")
    for provenance, contract, why in (
        ({}, CONTRACT, "plain file, per-step recipe"),
        ({"translation_step_scale": CONTRACT}, None, "per-step file, plain recipe"),
        ({"translation_step_scale": CONTRACT}, {"type": "mean_velocity", "min_steps": 1}, "same type, other floor"),
    ):
        with pytest.raises(ValueError, match="derive the statistics"):
            check_translation_step_scale(provenance, contract, source=why)


def test_the_processor_parses_the_key_and_applies_it_between_the_guard_and_the_companding():
    import inspect

    from x2robot_dataset_v2.processors.action import (
        chunk_relative_ee20_action_processor as m,
    )

    src = inspect.getsource(m)
    assert 'targets.get("translation_step_scale")' in src
    # raw-metre guard -> per-step rescale -> companding -> (mean, std)
    guard = src.index("max_delta_m={limit_m:g}")
    step = src.index("chunk_rel = scale_translation_steps(")
    transform = src.index("chunk_rel = compand_translation(")
    normalize = src.index("normalize_relative_action_zscore(chunk_rel", transform)
    assert guard < step < transform < normalize
    # the stats loader is told the contract, so the file's provenance is checked
    assert "translation_step_scale=getattr(self, \"_translation_step_scale\", None)" in src
    # and it is refused outright on an absolute target (a pose is not a delta)
    assert "translation_step_scale applies to chunk-relative" in src
