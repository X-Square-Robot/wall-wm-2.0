"""VGA execution-engine contract."""

from __future__ import annotations

import dataclasses
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from harrix.model_executors.base import Engine

if TYPE_CHECKING:
    from harrix.model_executors.vga.preprocessing import VGAPreparedBatch


ENGINE_CAPABILITY_KEYS = ("video_decode",)
ACTION_PREDICTION_TYPES = frozenset({"v_pred", "x_pred", "v_pred_uni", "x_pred_uni"})


def resolve_action_prediction_type(value: str) -> str:
    if not isinstance(value, str) or value not in ACTION_PREDICTION_TYPES:
        raise ValueError(
            f"unsupported action_pred_type: {value!r}; expected one of "
            f"{sorted(ACTION_PREDICTION_TYPES)}"
        )
    return value.removesuffix("_uni")


@dataclasses.dataclass(frozen=True)
class VGAEngineOutput:
    """Backend-neutral output consumed by the VGA family executor."""

    normalized_actions: Any
    videos: object | None = None


class VGAEngine(Engine):
    """Execution capability required by the VGA family lifecycle.

    Narrows the generic ``Engine`` role to this family's prepared batch and
    output type; the members stay abstract so a backend that skips one fails
    to instantiate rather than returning None at inference.
    """

    config: Any
    implementation: str

    @abstractmethod
    def infer_batch(self, prepared: VGAPreparedBatch) -> VGAEngineOutput: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def metadata(self) -> dict: ...


__all__ = [
    "ACTION_PREDICTION_TYPES",
    "ENGINE_CAPABILITY_KEYS",
    "VGAEngine",
    "VGAEngineOutput",
    "resolve_action_prediction_type",
]
