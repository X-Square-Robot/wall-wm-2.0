"""Track-neutral helpers for the Qwen2.5 engines.

Only the family prepared-batch type lives here; verbatim-shared functions
moved to the lineage library when qwen3_5 became their second consumer.
"""

from __future__ import annotations

import dataclasses

import torch

from harrix.model_executors.qwen_vlact.engine_common import (
    compute_padding_action,
    finalize_model,
    load_checkpoint_state_dict,
    unpack_model_outputs,
)


@dataclasses.dataclass(frozen=True)
class TorchPreparedBatch:
    """Engine-native batch; ``rtc`` stays opaque to the wallx track.

    Carries the batch size rather than the requests. The engines held the
    whole neutral form to call len() on it, which let them reach back past
    their own input to anything else a request happens to have.
    """

    batch_size: int
    model_input: dict
    padding_action: torch.Tensor
    num_inference_timesteps: int
    rtc: object | None = None


__all__ = [
    "TorchPreparedBatch",
    "compute_padding_action",
    "finalize_model",
    "load_checkpoint_state_dict",
    "unpack_model_outputs",
]
