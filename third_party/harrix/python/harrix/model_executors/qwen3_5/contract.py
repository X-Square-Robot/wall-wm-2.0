"""Interface for Qwen3.5 inference through the Wall-X model."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from harrix.model_executors.base import Engine

if TYPE_CHECKING:
    from harrix.model_executors.qwen3_5.preprocessing import Qwen3_5PreparedInput

class Qwen3_5Engine(Engine):
    """Capability one execution track must provide to the family executor.

    Narrows the generic ``Engine`` role with this family's prepared-input type;
    the members stay abstract so a track that skips one fails to instantiate
    rather than returning None at inference.
    """

    config: Any
    implementation: str
    #: One of qwen_vlact.ACTION_SPACES: which space infer_batch's actions are
    #: in, so the postprocessor converts exactly once and only when needed.
    action_space: str

    @abstractmethod
    def infer_batch(self, prepared: "Qwen3_5PreparedInput") -> list[dict]: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def metadata(self) -> dict: ...


__all__ = ["Qwen3_5Engine"]
