"""MoT chunk-AR execution-engine contract."""

from __future__ import annotations

import dataclasses
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from harrix.model_executors.base import Engine

if TYPE_CHECKING:
    from harrix.model_executors.vga_mot.preprocessing import VgaMotPreparedBatch


#: Whether a track can denoise video and actions on independent schedules
#: (RCM-style: overlap video denoising with in-flight action execution, for
#: inference speedup). The wallx track is synchronous-only --
#: see ``engines/wallx.py`` and wall_x's own ``mot/policy.py`` docstring --
#: so it declares this false; a future async track declares it true.
ENGINE_CAPABILITY_KEYS = ("async_action_denoising",)


@dataclasses.dataclass(frozen=True)
class VgaMotEngineOutput:
    """Backend-neutral output consumed by the vga_mot family executor.

    ``normalized_actions``: the model's action targets, still in the
    checkpoint's normalized space -- chunk-relative deltas or absolute poses
    per the checkpoint's ``target_space`` (``VgaMotModelSpec.action_target_
    space``); unnormalizing them (and, for deltas, composing them onto
    ``anchor``) to recover absolute pose is the postprocessor's job, not this
    engine's (see this package's ``postprocessing.py``). ``anchor``: the raw physical
    proprio each sample's chunk was conditioned on, echoed back by
    ``MotChunkARPolicy.step()`` rather than re-derived, so a batch/session
    ordering bug shows up as a mismatch instead of silently reusing whatever
    the postprocessor already has.
    """

    normalized_actions: Any
    anchor: Any


class VgaMotEngine(Engine):
    """Execution capability required by the vga_mot family lifecycle.

    Narrows the generic ``Engine`` role to this family's prepared batch and
    output type; the members stay abstract so a backend that skips one fails
    to instantiate rather than returning None at inference.
    """

    config: Any
    implementation: str

    @abstractmethod
    def infer_batch(self, prepared: "VgaMotPreparedBatch") -> VgaMotEngineOutput: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def metadata(self) -> dict: ...


__all__ = [
    "ENGINE_CAPABILITY_KEYS",
    "VgaMotEngine",
    "VgaMotEngineOutput",
]
