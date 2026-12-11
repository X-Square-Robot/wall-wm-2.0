"""Qwen2.5 family nominal types over the shared lineage decoder."""

from __future__ import annotations

from harrix.model_executors.qwen_vlact.postprocessing import QwenVLActOutputPostprocessor


class Qwen2_5OutputPostprocessor(QwenVLActOutputPostprocessor):
    """Family nominal type; behavior lives in the shared lineage decoder."""


__all__ = ["Qwen2_5OutputPostprocessor"]
