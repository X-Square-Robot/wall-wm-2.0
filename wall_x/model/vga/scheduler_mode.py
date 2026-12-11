"""Flow-matching scheduler: training-mode timesteps, defined once.

Two callers: ``VGAAdapter`` (after ``create_model`` and after every
validation, on all ranks) and the ``validate_*`` functions (rank 0, on
their success path).  Lives with the model, not the validation package,
whose ``__init__`` pulls cv2/matplotlib/wandb — ``create_model`` must not.
"""

TRAIN_TIMESTEPS = 1000


def reset_scheduler(model):
    """Put the (action) scheduler back into training mode; no-op without a pipe."""
    root = model.module if hasattr(model, "module") else model
    pipe = getattr(root, "pipe", None)
    if pipe is None or not hasattr(pipe, "scheduler"):
        return
    pipe.scheduler.set_timesteps(TRAIN_TIMESTEPS, training=True)
    if getattr(pipe, "separate_flow_matching", False):
        pipe.action_scheduler.set_timesteps(TRAIN_TIMESTEPS, training=True)
