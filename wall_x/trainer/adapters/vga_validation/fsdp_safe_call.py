"""Helpers for running VGA validation through the correct FSDP2 boundary."""


def _root_module(model):
    return model.module if hasattr(model, "module") else model


def maybe_move_pipe_to_device(model, device):
    """Avoid moving a FSDP2-sharded pipeline after root wrapping."""
    root = _root_module(model)
    if getattr(root, "_wallx_fsdp2_root_wrapped", False):
        return
    if hasattr(root, "pipe"):
        root.pipe.to(device)


def run_pipe_inference(model, **pipe_kwargs):
    """Run pipe inference via the root module so FSDP2 hooks materialize params."""
    root = _root_module(model)
    if hasattr(root, "pipe_inference"):
        return model(pipe_inference_kwargs=pipe_kwargs)
    return root.pipe(**pipe_kwargs)


def first_action_sequence_for_plot(actions):
    """Return a single [T, D] action sequence for validation plots."""
    if actions.dim() == 3:
        return actions[0]
    if actions.dim() == 2:
        return actions
    raise ValueError(
        f"Expected validation actions with shape [B, T, D] or [T, D], got {tuple(actions.shape)}"
    )
