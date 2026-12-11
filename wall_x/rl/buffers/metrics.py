"""Metrics callback protocol for replay buffer operations and persistence.

ReplayBuffer emits push, sample, and priority callbacks. ReplayPersistence emits
save and load callbacks for the same buffer.

Pass a concrete implementation (e.g. a wandb / prometheus wrapper) via
``ReplayBuffer(metrics=...)`` to receive these callbacks. If no implementation
is provided, ReplayBuffer uses ``NoopMetrics`` which does nothing.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ReplayBufferMetrics(Protocol):
    """Callback hooks emitted by replay memory and persistence operations.

    Concrete implementations (e.g. WandbMetrics, PrometheusMetrics) are provided
    by the trainer; this protocol only fixes the call shape.
    """

    def on_push(self, n: int, current_size: int, max_size: int) -> None: ...

    def on_sample(
        self, batch_size: int, mean_priority: float, mean_recency: float
    ) -> None: ...

    def on_priority_update(
        self, n: int, mean_td_error: float, max_td_error: float
    ) -> None: ...

    def on_save(self, path: str, size: int) -> None: ...

    def on_load(self, path: str, size: int) -> None: ...


class NoopMetrics:
    """No-op default; safe injection when trainer hasn't wired metrics yet."""

    def on_push(self, n: int, current_size: int, max_size: int) -> None:
        return None

    def on_sample(
        self, batch_size: int, mean_priority: float, mean_recency: float
    ) -> None:
        return None

    def on_priority_update(
        self, n: int, mean_td_error: float, max_td_error: float
    ) -> None:
        return None

    def on_save(self, path: str, size: int) -> None:
        return None

    def on_load(self, path: str, size: int) -> None:
        return None
