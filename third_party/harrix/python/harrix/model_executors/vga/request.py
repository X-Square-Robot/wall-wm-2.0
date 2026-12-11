"""Public request contract for the VGA model family."""

from __future__ import annotations

import dataclasses

from harrix.common.robot import RobotExecutorRequest


@dataclasses.dataclass(frozen=True)
class VGARequest(RobotExecutorRequest):
    """Robot request plus VGA inference-window controls."""

    num_frames: int | None = None
    action_sampling_steps: int | None = None


__all__ = ["VGARequest"]
