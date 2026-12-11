"""Model-agnostic robot observation and action contracts."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

import numpy as np

from harrix.common.rtc import RtcContext

if TYPE_CHECKING:
    from harrix.common.robot_state_action import RobotStateActionData


@dataclasses.dataclass(frozen=True)
class RobotObservation:
    """Robot state and semantic camera views exposed to model families.

    ``recent_views``: the camera views observed between the previous policy
    call and this one (oldest first, EXCLUDING ``views`` itself), for
    families whose policy consumes the executed history as a video clip
    (wall-x MoT's ``mot_history_clip``). Empty for every other family and
    for the first call of an episode.
    """

    state: RobotStateActionData
    views: Mapping[str, np.ndarray]
    recent_views: tuple[Mapping[str, np.ndarray], ...] = ()


@dataclasses.dataclass(frozen=True)
class RobotExecutorRequest:
    """Model-neutral robot request consumed by family preprocessors."""

    observation: RobotObservation
    instruction: str
    rtc: RtcContext | None = None
    policy_mode: str | None = None


@dataclasses.dataclass(frozen=True)
class RobotAction:
    """Robot action before hardware-specific wire serialization."""

    control_mode: str | None = None
    left: np.ndarray | None = None
    right: np.ndarray | None = None
    state_action: RobotStateActionData | None = None
    model_action: np.ndarray | None = None
    debug: Mapping[str, Any] = dataclasses.field(default_factory=dict, compare=False)

    def __post_init__(self):
        if self.control_mode not in {None, "ee", "joint"}:
            raise ValueError(f"Unsupported control_mode: {self.control_mode!r}")
        if (self.left is None) != (self.right is None):
            raise ValueError("RobotAction left/right arms must be provided together")
        for name in ("left", "right"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=np.float32)
                if value.ndim != 2:
                    raise ValueError(
                        f"RobotAction {name} must have shape [T,D]; got {value.shape}"
                    )
                object.__setattr__(self, name, value)
        if self.left is not None and self.left.shape != self.right.shape:
            raise ValueError(
                f"Left/right action shapes differ: {self.left.shape} != {self.right.shape}"
            )
        if self.model_action is not None:
            model_action = np.asarray(self.model_action, dtype=np.float32)
            if model_action.ndim != 2:
                raise ValueError(
                    "RobotAction model_action must have shape [T,D]; "
                    f"got {model_action.shape}"
                )
            object.__setattr__(self, "model_action", model_action)
        if self.left is None and self.state_action is None:
            raise ValueError("RobotAction requires arm actions or state_action")


__all__ = ["RobotAction", "RobotExecutorRequest", "RobotObservation"]
