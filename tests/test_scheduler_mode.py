"""reset_scheduler is the single owner of the training-mode timesteps."""

from types import SimpleNamespace

from wall_x.model.vga.scheduler_mode import (
    TRAIN_TIMESTEPS,
    reset_scheduler,
)


class _Sched:
    def __init__(self):
        self.calls = []

    def set_timesteps(self, n, training=False):
        self.calls.append((n, training))


def _pipe(separate):
    return SimpleNamespace(
        scheduler=_Sched(), action_scheduler=_Sched(), separate_flow_matching=separate
    )


def test_resets_both_schedulers_through_fsdp_wrapper():
    pipe = _pipe(separate=True)
    reset_scheduler(SimpleNamespace(module=SimpleNamespace(pipe=pipe)))
    assert pipe.scheduler.calls == [(TRAIN_TIMESTEPS, True)]
    assert pipe.action_scheduler.calls == [(TRAIN_TIMESTEPS, True)]


def test_single_flow_matching_leaves_action_scheduler_alone():
    pipe = _pipe(separate=False)
    reset_scheduler(SimpleNamespace(pipe=pipe))
    assert pipe.scheduler.calls == [(TRAIN_TIMESTEPS, True)]
    assert pipe.action_scheduler.calls == []


def test_no_pipe_is_a_noop():
    reset_scheduler(SimpleNamespace())
    reset_scheduler(SimpleNamespace(module=SimpleNamespace()))
