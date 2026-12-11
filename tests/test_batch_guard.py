import torch

from wall_x.data.backends.x2robot_v2.build import _V2DatasetWrapper
from wall_x.trainer.fsdp_trainer import batch_guard


def test_is_all_bad_batch_requires_explicit_true_marker() -> None:
    assert batch_guard.is_all_bad_batch({batch_guard.ALL_BAD_BATCH_KEY: True})
    assert not batch_guard.is_all_bad_batch({batch_guard.ALL_BAD_BATCH_KEY: False})
    assert not batch_guard.is_all_bad_batch(torch.tensor([1.0]))


def test_synchronized_bad_batch_rank_count_votes_before_forward(
    monkeypatch,
) -> None:
    def fake_all_reduce(votes: torch.Tensor) -> torch.Tensor:
        # Simulate two other ranks reporting all-bad packs.
        votes.add_(2)
        return votes

    monkeypatch.setattr(batch_guard, "all_reduce", fake_all_reduce)

    local_all_bad, bad_rank_count = batch_guard.synchronized_bad_batch_rank_count(
        {batch_guard.ALL_BAD_BATCH_KEY: True},
        torch.device("cpu"),
    )

    assert local_all_bad is True
    assert bad_rank_count == 3


def test_x2robot_wrapper_only_enables_opted_in_policy() -> None:
    class Dataset:
        _bad_sample_all_bad_batch_policy = "synchronized_skip"

    enabled = _V2DatasetWrapper(Dataset(), None, 0)
    disabled = _V2DatasetWrapper(object(), None, 0)

    assert enabled.synchronized_bad_batch_skip_enabled is True
    assert disabled.synchronized_bad_batch_skip_enabled is False
