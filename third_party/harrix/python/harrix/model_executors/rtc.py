"""Shared RTC prefix preparation contracts used by model families."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np

from harrix.common.rtc import RtcContext


@dataclasses.dataclass(frozen=True)
class PreparedActionPrefix:
    """Normalized RTC prefix before backend tensor/device conversion."""

    actions: Any
    inference_delay: int
    num_steps: int | None = None


@dataclasses.dataclass(frozen=True)
class RtcBatch:
    """Validated RTC requests that may be prepared by any model family."""

    contexts: tuple[RtcContext, ...]
    num_steps: int | None

    @property
    def inference_delays(self) -> tuple[int, ...]:
        return tuple(context.inference_delay for context in self.contexts)


def validate_rtc_batch(
    contexts: Sequence[RtcContext | None],
    *,
    require_uniform_delay: bool = False,
) -> RtcBatch | None:
    """Validate model-call invariants before family-specific RTC preparation."""

    enabled = [context is not None for context in contexts]
    if not any(enabled):
        return None
    if not all(enabled):
        raise ValueError("A model batch cannot mix RTC and non-RTC requests")

    rtc_contexts = tuple(context for context in contexts if context is not None)
    step_values = {context.num_steps for context in rtc_contexts}
    if len(step_values) != 1:
        raise ValueError("An RTC model batch requires one num_steps value")
    if (
        require_uniform_delay
        and len({context.inference_delay for context in rtc_contexts}) != 1
    ):
        raise ValueError("This RTC model batch requires one inference_delay value")
    return RtcBatch(contexts=rtc_contexts, num_steps=rtc_contexts[0].num_steps)


def prepare_minmax_action_prefix(
    context: RtcContext,
    *,
    action_min,
    action_delta,
    action_horizon: int,
    model_action_dim: int,
) -> PreparedActionPrefix:
    """Encode one raw checkpoint-layout RTC prefix with min/max stats."""

    minimum = np.asarray(action_min, dtype=np.float32)
    delta = np.asarray(action_delta, dtype=np.float32)
    raw = np.asarray(context.action_prefix, dtype=np.float32)
    width = raw.shape[-1]
    prefix = np.zeros((action_horizon, width), dtype=np.float32)
    prefix[: context.inference_delay] = raw[: context.inference_delay]
    normalized = (prefix - minimum) / delta * 2.0 - 1.0
    padded = np.zeros((action_horizon, model_action_dim), dtype=np.float32)
    padded[:, :width] = normalized
    return PreparedActionPrefix(
        actions=padded,
        inference_delay=context.inference_delay,
        num_steps=context.num_steps,
    )


def prepare_minmax_action_prefix_batch(
    batch: RtcBatch,
    *,
    action_min,
    action_delta,
    action_horizon: int,
    model_action_dim: int,
) -> list[PreparedActionPrefix]:
    """Prepare a validated RTC batch with one shared min/max model ABI."""

    return [
        prepare_minmax_action_prefix(
            context,
            action_min=action_min,
            action_delta=action_delta,
            action_horizon=action_horizon,
            model_action_dim=model_action_dim,
        )
        for context in batch.contexts
    ]


__all__ = [
    "PreparedActionPrefix",
    "RtcBatch",
    "prepare_minmax_action_prefix",
    "prepare_minmax_action_prefix_batch",
    "validate_rtc_batch",
]
