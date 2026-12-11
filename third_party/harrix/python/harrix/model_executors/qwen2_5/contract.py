"""Qwen2.5 engine contract shared by both execution tracks.

An engine is one execution track for the family:

- ``wallx`` (config value ``"vanilla"``): follows the wall-x training model
  class; algorithm changes apply on the next deployment.
- ``overlay`` (config value ``"optimized"``): harrix-optimized subclass;
  infra pins and optimizes it, synced back via the parity test.

``metadata`` must name the track under ``"engine"`` and declare every key in
``ENGINE_CAPABILITY_KEYS`` under ``"capabilities"`` so composition roots can
validate feature requests (e.g. RTC) at build time instead of first-request.

This module must stay import-free of ``engines/`` (types only, no cycles).
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from harrix.model_executors.base import Engine

if TYPE_CHECKING:
    from harrix.model_executors.qwen2_5.preprocessing import Qwen2_5PreparedInput

ENGINE_CAPABILITY_KEYS = ("rtc",)


class Qwen2_5Engine(Engine):
    """Capability one execution track must provide to the family executor.

    Narrows the generic ``Engine`` role with this family's prepared-input type.
    The members stay abstract: redeclaring one without ``@abstractmethod``
    would override the base's abstract version with a concrete method whose
    body is ``...``, so a track that forgot to implement it would instantiate
    fine and return None at inference.
    """

    config: Any
    implementation: str
    #: One of qwen_vlact.ACTION_SPACES: which space infer_batch's actions are
    #: in, so the postprocessor converts exactly once and only when needed.
    action_space: str

    @abstractmethod
    def infer_batch(self, prepared: Qwen2_5PreparedInput) -> list[dict]: ...

    @abstractmethod
    def reset(self) -> None: ...

    @property
    @abstractmethod
    def metadata(self) -> dict: ...


__all__ = ["ENGINE_CAPABILITY_KEYS", "Qwen2_5Engine"]
