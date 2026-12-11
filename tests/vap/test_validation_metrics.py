import pytest
import torch

from wall_x.trainer.adapters.vap_base_adapter import _masked_action_error_sums


def _finalize(stats, prefix):
    weight = stats[f"{prefix}_weight"]
    l1 = stats[f"{prefix}_abs_sum"] / weight
    mse = stats[f"{prefix}_sq_sum"] / weight
    return l1.item(), mse.sqrt().item(), mse.item(), weight.item()


def test_openloop_action_metrics_use_dof_and_tail_valid_masks():
    predicted = torch.tensor(
        [[[1.0, 100.0], [2.0, 200.0], [3.0, 300.0], [4.0, 400.0]]]
    )
    target = torch.zeros_like(predicted)
    dof_mask = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]]
    )
    # The last action step is right padding and must not affect any metric.
    valid = torch.tensor([[True, True, True, False]])
    stats = _masked_action_error_sums(
        predicted,
        target,
        dof_mask,
        action_valid_mask=valid,
        action_steps_per_chunk=2,
    )

    all_l1, all_l2, all_mse, all_weight = _finalize(stats, "all")
    assert all_weight == 3
    assert all_l1 == pytest.approx(2.0)
    assert all_mse == pytest.approx(14.0 / 3.0)
    assert all_l2 == pytest.approx((14.0 / 3.0) ** 0.5)
    assert _finalize(stats, "a0")[0] == pytest.approx(1.5)
    assert _finalize(stats, "a1")[0] == pytest.approx(3.0)


def test_openloop_action_metrics_accept_per_dof_valid_mask():
    predicted = torch.ones(1, 4, 2)
    target = torch.zeros_like(predicted)
    stats = _masked_action_error_sums(
        predicted,
        target,
        torch.ones_like(predicted),
        action_valid_mask=torch.tensor(
            [[[True, False], [True, True], [False, False], [False, True]]]
        ),
        action_steps_per_chunk=2,
    )
    assert _finalize(stats, "all") == pytest.approx((1.0, 1.0, 1.0, 4.0))


def test_openloop_action_metrics_reject_bad_valid_mask_shape():
    actions = torch.zeros(1, 4, 2)
    with pytest.raises(ValueError, match="action_valid_mask"):
        _masked_action_error_sums(
            actions,
            actions,
            torch.ones_like(actions),
            action_valid_mask=torch.ones(1, 3),
            action_steps_per_chunk=2,
        )
