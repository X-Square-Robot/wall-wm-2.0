"""Dataset cursor accounting helpers for distributed training."""

import numbers

import torch


def dataset_cursor_identity(dataset_state):
    """Extract the rank-invariant fields that define a resumed sampler plan."""
    if dataset_state is None:
        return None
    if not isinstance(dataset_state, dict):
        raise TypeError(
            "dataset resume state must be a dict, "
            f"got {type(dataset_state).__name__}"
        )

    sampler_state = dataset_state.get("train_sampler")
    if not isinstance(sampler_state, dict):
        sampler_state = dataset_state.get("sampler")
    if not isinstance(sampler_state, dict):
        sampler_state = dataset_state

    return {
        "format_version": dataset_state.get("format_version"),
        "backend": dataset_state.get("backend"),
        "world_size": dataset_state.get("world_size"),
        "epoch": sampler_state.get("epoch"),
        "seed": sampler_state.get("seed"),
        "consumed": sampler_state.get("consumed"),
    }


def batch_sample_count(batch, fallback_batch_size: int) -> int:
    """Return the number of samples represented by one local batch."""
    if isinstance(batch, dict):
        if "_batch_sample_count" in batch:
            value = batch["_batch_sample_count"]
            if torch.is_tensor(value):
                if value.numel() != 1:
                    raise ValueError(
                        "_batch_sample_count must be scalar, "
                        f"got shape={tuple(value.shape)}"
                    )
                value = value.item()
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise TypeError(
                    "_batch_sample_count must be an integer, "
                    f"got {type(value).__name__}"
                )
            value = int(value)
            if value <= 0:
                raise ValueError(f"_batch_sample_count must be positive, got {value}")
            return value

        for value in batch.values():
            if torch.is_tensor(value) and value.ndim > 0:
                return int(value.shape[0])
            if isinstance(value, (list, tuple)):
                return len(value)
        return fallback_batch_size
    if torch.is_tensor(batch) and batch.ndim > 0:
        return int(batch.shape[0])
    if isinstance(batch, (list, tuple)):
        return len(batch)
    return fallback_batch_size


def validate_resume_dataset_cursors(cursors):
    """Require every rank to restore the same sampler plan and cursor."""
    present = [value for value in cursors if value is not None]
    if not present:
        return None
    if len(present) != len(cursors) or any(
        value != present[0] for value in present[1:]
    ):
        raise RuntimeError(
            f"dataset resume cursor mismatch across ranks: cursors={cursors}"
        )
    return present[0]
