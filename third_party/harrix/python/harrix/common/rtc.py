"""Family-neutral RTC request context."""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class RtcContext:
    """Raw checkpoint-layout action prefix before model preparation."""

    action_prefix: np.ndarray
    inference_delay: int
    num_steps: int | None = None

    def __post_init__(self):
        prefix = np.asarray(self.action_prefix, dtype=np.float32)
        if prefix.ndim != 2:
            raise ValueError(
                f"RTC action_prefix must have shape [T, D]; got {prefix.shape}"
            )
        if self.inference_delay <= 0 or self.inference_delay > prefix.shape[0]:
            raise ValueError(
                "RTC inference_delay must be in [1, prefix length]; "
                f"got delay={self.inference_delay}, prefix={prefix.shape}"
            )
        if self.num_steps is not None and self.num_steps <= 0:
            raise ValueError("RTC num_steps must be positive")
        object.__setattr__(self, "action_prefix", prefix)


__all__ = ["RtcContext"]
