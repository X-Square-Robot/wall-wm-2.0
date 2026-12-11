import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wall_x.config.loader import _build_scheduler_config  # noqa: E402
from wall_x.config.hyperparams_config import ConstantSchedulerConfig  # noqa: E402
from wall_x.trainer.scheduler.scheduler import (  # noqa: E402
    create_constant_scheduler,
    create_cosine_scheduler,
    rebase_resumed_learning_rates,
)


def test_constant_scheduler_supports_warmup_per_lr_group():
    params = [
        torch.nn.Parameter(torch.tensor([1.0])),
        torch.nn.Parameter(torch.tensor([2.0])),
    ]
    optimizer = torch.optim.SGD(
        [
            {"params": [params[0]], "lr": 1.0},
            {"params": [params[1]], "lr": 0.1},
        ]
    )

    scheduler = create_constant_scheduler(optimizer, num_warmup_steps=4)

    assert scheduler.get_last_lr() == pytest.approx([0.2, 0.02])

    expected_lrs = [
        [0.4, 0.04],
        [0.6, 0.06],
        [0.8, 0.08],
        [1.0, 0.1],
        [1.0, 0.1],
    ]
    for expected_lr in expected_lrs:
        optimizer.step()
        scheduler.step()
        assert scheduler.get_last_lr() == pytest.approx(expected_lr)


def test_constant_scheduler_config_keeps_num_warmup_steps():
    sched = _build_scheduler_config(
        {
            "scheduler_type": "constant",
            "num_warmup_steps": 1000,
            "num_training_steps": 20000,
        }
    )

    assert isinstance(sched, ConstantSchedulerConfig)
    assert sched.num_warmup_steps == 1000
    assert sched.num_training_steps == 20000


def test_rebase_resumed_learning_rates_preserves_scheduler_progress():
    old_param = torch.nn.Parameter(torch.tensor([1.0]))
    old_optimizer = torch.optim.AdamW([old_param], lr=2.5e-5)
    old_scheduler = create_cosine_scheduler(
        old_optimizer,
        num_warmup_steps=1000,
        num_training_steps=30000,
        peak_lr=2.5e-5,
        end_lr=2.5e-6,
    )
    for _ in range(3001):
        old_optimizer.step()
        old_scheduler.step()

    new_param = torch.nn.Parameter(torch.tensor([1.0]))
    new_optimizer = torch.optim.AdamW([new_param], lr=1.0e-5)
    new_scheduler = create_cosine_scheduler(
        new_optimizer,
        num_warmup_steps=1000,
        num_training_steps=30000,
        peak_lr=1.0e-5,
        end_lr=1.0e-6,
    )
    target_base_lrs = list(new_scheduler.base_lrs)
    new_optimizer.load_state_dict(old_optimizer.state_dict())
    new_scheduler.load_state_dict(old_scheduler.state_dict())
    # The restored scheduler is the source of truth for current progress. This
    # deliberately simulates an optimizer group LR that was not restored yet.
    new_optimizer.param_groups[0]["lr"] = 9.99e-9

    resumed_epoch = new_scheduler.last_epoch
    old_lr = old_scheduler.get_last_lr()[0]
    rebased = rebase_resumed_learning_rates(
        new_optimizer, new_scheduler, target_base_lrs
    )

    assert new_scheduler.last_epoch == resumed_epoch
    assert new_scheduler.base_lrs == pytest.approx([1.0e-5])
    assert rebased == pytest.approx([old_lr * 0.4])
    assert new_optimizer.param_groups[0]["lr"] == pytest.approx(old_lr * 0.4)

    old_optimizer.step()
    old_scheduler.step()
    new_optimizer.step()
    new_scheduler.step()
    assert new_scheduler.get_last_lr()[0] == pytest.approx(
        old_scheduler.get_last_lr()[0] * 0.4
    )
