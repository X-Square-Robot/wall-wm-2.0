"""Public request contract for the vga_mot model family."""

from __future__ import annotations

import dataclasses
from typing import Hashable, Optional

from harrix.common.robot import RobotExecutorRequest


@dataclasses.dataclass(frozen=True)
class VgaMotRequest(RobotExecutorRequest):
    """Robot request plus the session identity MoT's server-side history is keyed on.

    ``RobotObservation`` carries only the current frame (see this family's
    engine docstring); a caller's episode identity has nowhere else to ride,
    so it rides here rather than widening the neutral observation every
    family shares. ``None`` is a legitimate key -- a caller running one
    episode at a time needs not set it.
    """

    session_key: Optional[Hashable] = None


__all__ = ["VgaMotRequest"]
