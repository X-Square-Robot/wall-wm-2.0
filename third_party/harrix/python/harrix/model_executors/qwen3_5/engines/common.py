"""Track-neutral helpers for the Qwen3.5 engines.

Qwen3.5 differs from qwen2_5 at the batch level in two ways that both tracks
must honour: the flow path derives its own zero start state (no
``padding_action`` is passed to the model), and the cached flow path requires
every row of a batch to share one action-block layout.
"""

from __future__ import annotations

import dataclasses

from harrix.model_executors.qwen_vlact.engine_common import (
    finalize_model,
    load_checkpoint_state_dict,
    unpack_model_outputs,
)


@dataclasses.dataclass(frozen=True)
class TorchPreparedBatch:
    """Engine-native batch; ``rtc`` stays opaque to the wallx track."""

    batch_size: int
    model_input: dict
    num_inference_timesteps: int
    rtc: object | None = None


def validate_action_layout(model_input):
    """Fail loud when a batch mixes action-block layouts.

    Qwen3.5's cached flow path assumes every row starts its action block at
    the same position with no right padding after it. Dataset V2 pads on the
    right, so a mixed-length batch violates this silently and yields wrong
    actions. Callers that need mixed layouts must bucket by layout upstream
    (or serve with max_batch_size=1).
    """

    action_mask = model_input.get("moe_token_types")
    if action_mask is None or action_mask.shape[0] <= 1:
        return
    starts = []
    ends = []
    for row in range(action_mask.shape[0]):
        positions = action_mask[row].nonzero(as_tuple=True)[0]
        if positions.numel() == 0:
            raise ValueError(
                f"Qwen3.5 batch row {row} carries no action tokens; "
                "the prompt template did not emit an action block"
            )
        starts.append(int(positions[0].item()))
        ends.append(int(positions[-1].item()))
        if int(positions[-1].item() - positions[0].item() + 1) != positions.numel():
            raise ValueError(
                f"Qwen3.5 batch row {row} has a non-contiguous action block; "
                "the cached flow path requires one contiguous block per row"
            )
    sequence_length = int(action_mask.shape[1])
    if len(set(starts)) != 1 or len(set(ends)) != 1:
        raise ValueError(
            "Qwen3.5 batch mixes action-block layouts "
            f"(starts={sorted(set(starts))}, ends={sorted(set(ends))}); "
            "bucket requests by identical layout upstream or serve with "
            "max_batch_size=1"
        )
    if ends[0] != sequence_length - 1:
        raise ValueError(
            "Qwen3.5 batch has right padding after the action block "
            f"(action ends at {ends[0]}, sequence length {sequence_length}); "
            "the cached flow path cannot attend past the action block"
        )


__all__ = [
    "TorchPreparedBatch",
    "finalize_model",
    "load_checkpoint_state_dict",
    "unpack_model_outputs",
    "validate_action_layout",
]
