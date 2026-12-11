import json

import numpy as np
import pytest

from wall_x.model.vap.runtime.evaluation import MaskedL1Accumulator


def test_masked_l1_uses_element_weights_and_rollout_chunks():
    accumulator = MaskedL1Accumulator()
    accumulator.update(
        predicted=np.asarray([[1.0, 2.0, 10.0], [3.0, 4.0, 20.0]]),
        target=np.zeros((2, 3)),
        dof_mask=np.asarray([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        chunk_indices=np.asarray([0, 1]),
    )

    metrics = accumulator.metrics({"arm": 2, "gripper": 1})
    assert metrics["l1_norm"] == pytest.approx(18.0 / 4.0)
    assert metrics["first_a0_l1_norm"] == pytest.approx(11.0 / 2.0)
    assert metrics["rollout_l1_norm"] == pytest.approx(7.0 / 2.0)
    assert metrics["per_chunk"]["0"]["l1_norm"] == pytest.approx(5.5)
    assert metrics["per_chunk"]["1"]["l1_norm"] == pytest.approx(3.5)
    assert metrics["per_dof_group"]["arm"]["l1_norm"] == pytest.approx(8.0 / 3.0)
    assert metrics["per_dof_group"]["gripper"]["l1_norm"] == pytest.approx(10.0)


def test_accumulator_state_is_json_resumable_and_merge_exact():
    first = MaskedL1Accumulator()
    first.update(
        np.asarray([[1.0, 2.0]]),
        np.zeros((1, 2)),
        np.ones((1, 2)),
        np.asarray([0]),
    )
    second = MaskedL1Accumulator()
    second.update(
        np.asarray([[3.0, 4.0]]),
        np.zeros((1, 2)),
        np.asarray([[1.0, 0.0]]),
        np.asarray([1]),
    )

    restored = MaskedL1Accumulator.from_state_dict(
        json.loads(json.dumps(first.state_dict()))
    )
    restored.merge(second)
    assert restored.metrics() == {
        "l1_norm": 2.0,
        "first_a0_l1_norm": 1.5,
        "rollout_l1_norm": 3.0,
        "valid_values": 3.0,
        "per_chunk": {
            "0": {"l1_norm": 1.5, "valid_values": 2.0},
            "1": {"l1_norm": 3.0, "valid_values": 1.0},
        },
        "per_dimension_l1_norm": [2.0, 2.0],
    }


def test_accumulator_rejects_nonfinite_values_in_valid_dofs():
    accumulator = MaskedL1Accumulator()
    with pytest.raises(ValueError, match="non-finite"):
        accumulator.update(
            np.asarray([[np.nan, 1.0]]),
            np.zeros((1, 2)),
            np.ones((1, 2)),
            np.asarray([0]),
        )
