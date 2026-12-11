"""``chunk_relative_targets.translation_companding`` / ``max_delta_m``: the
shared-scale contract on the data side.

The transform itself (radial asinh on the translation delta's LENGTH) is a pure
function tested below. What this file mostly guards is the FAIL-CLOSED part: a
statistics file's (mean, std) look equally legal whether or not the numbers they
scale were companded first, so the only thing standing between a recipe and a
silently mis-scaled training target is the contract check.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from x2robot_dataset_v2.processors.action.chunk_relative_action import (
    COMPANDING_NONE,
    COMPANDING_RADIAL_ASINH,
    DEFAULT_COMPANDING_KNEE_M,
    check_translation_companding,
    compand_translation,
    expand_translation,
    resolve_translation_companding,
)

KNEE = 0.010
CONTRACT = {"type": COMPANDING_RADIAL_ASINH, "knee_m": KNEE}
POSITION_DIMS = [0, 1, 2, 10, 11, 12]
OTHER_DIMS = [d for d in range(20) if d not in POSITION_DIMS]


def _chunk(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.05, size=(3, 16, 20))
    x[..., 9] = 0.3
    x[..., 19] = 0.7
    return x


def test_length_is_compressed_and_direction_is_not():
    x = _chunk()
    y = compand_translation(x.copy(), None, KNEE)
    for lo in (0, 10):
        a, b = x[..., lo : lo + 3].reshape(-1, 3), y[..., lo : lo + 3].reshape(-1, 3)
        ra, rb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        assert (rb <= ra + 1e-12).all(), "the length must never grow"
        cos = (a * b).sum(-1) / (ra * rb)
        assert np.abs(cos - 1.0).max() < 1e-12, "the direction must not move"


def test_the_transform_is_exactly_invertible():
    x = _chunk(1)
    assert np.abs(expand_translation(compand_translation(x.copy(), None, KNEE), None, KNEE) - x).max() < 1e-12


def test_only_the_position_blocks_are_touched():
    x = _chunk(2)
    y = compand_translation(x.copy(), None, KNEE)
    assert np.array_equal(y[..., OTHER_DIMS], x[..., OTHER_DIMS])


def test_it_is_smooth_at_the_origin_where_most_of_the_data_lives():
    # asinh(t)/t -> 1, so a near-zero step is neither NaN nor discontinuous:
    # a per-axis transform would instead have infinite slope at 0 on each axis
    tiny = np.zeros((1, 1, 20))
    tiny[0, 0, 0] = 1e-9
    out = compand_translation(tiny.copy(), None, KNEE)
    assert np.isfinite(out).all()
    assert abs(float(out[0, 0, 0]) - 1e-9) < 1e-18
    zeros = np.zeros((2, 2, 20))
    assert np.abs(compand_translation(zeros.copy(), None, KNEE)).max() == 0.0


def test_a_torch_chunk_keeps_its_type_and_shape():
    x = torch.as_tensor(_chunk(3), dtype=torch.float32)
    y = compand_translation(x, None, KNEE)
    assert isinstance(y, torch.Tensor) and y.shape == x.shape and y.dtype == x.dtype


@pytest.mark.parametrize(
    "mm, expected_mm",
    [(0.1, 0.100), (1.0, 0.998), (10.0, 8.814), (100.0, 29.982), (500.0, 46.053)],
)
def test_the_knee_separates_the_linear_end_from_the_logarithmic_one(mm, expected_mm):
    x = np.zeros((1, 1, 20))
    x[0, 0, 0] = mm / 1000.0
    got = float(compand_translation(x, None, KNEE)[0, 0, 0]) * 1000.0
    assert abs(got - expected_mm) < 0.01


def test_resolve_normalizes_and_refuses_what_it_cannot_implement():
    assert resolve_translation_companding(None) == {"type": COMPANDING_NONE}
    assert resolve_translation_companding({"type": COMPANDING_NONE}) == {"type": COMPANDING_NONE}
    assert resolve_translation_companding(COMPANDING_RADIAL_ASINH) == {
        "type": COMPANDING_RADIAL_ASINH,
        "knee_m": DEFAULT_COMPANDING_KNEE_M,
    }
    with pytest.raises(ValueError, match="must be one of"):
        resolve_translation_companding({"type": "sqrt"})
    with pytest.raises(ValueError, match="knee_m must be > 0"):
        resolve_translation_companding({"type": COMPANDING_RADIAL_ASINH, "knee_m": -1})


def test_a_stats_file_computed_for_a_different_companding_is_refused():
    check_translation_companding({"translation_companding": CONTRACT}, CONTRACT, source="ok")
    check_translation_companding({}, None, source="both plain")
    for provenance, contract, why in (
        ({}, CONTRACT, "plain file, companded recipe"),
        ({"translation_companding": CONTRACT}, None, "companded file, plain recipe"),
        (
            {"translation_companding": CONTRACT},
            {"type": COMPANDING_RADIAL_ASINH, "knee_m": 0.02},
            "same type, different knee",
        ),
    ):
        with pytest.raises(ValueError, match="recompute the statistics"):
            check_translation_companding(provenance, contract, source=why)


def test_the_processor_parses_both_keys_and_applies_them_in_the_right_order():
    import inspect

    from x2robot_dataset_v2.processors.action import (
        chunk_relative_ee20_action_processor as m,
    )

    src = inspect.getsource(m)
    assert 'targets.get("translation_companding")' in src
    assert 'targets.get("max_delta_m")' in src
    # the raw-metre guard must run BEFORE the transform: after companding a 50 m
    # delta is an ordinary number and no normalized-space bound can see it
    guard = src.index("max_delta_m={limit_m:g}")
    transform = src.index("chunk_rel = compand_translation(")
    normalize = src.index("normalize_relative_action_zscore(chunk_rel", transform)
    assert guard < transform < normalize
    # and companding is refused outright on an absolute target (a pose is not a delta)
    assert "cannot be combined with target_space: absolute" in src
