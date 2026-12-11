"""Base environment abstraction.

One execution granularity: the driver owns the episode loop and an env exposes
chunk-level primitives -- reset, execute one chunk, finalize. The env never sees
the model.

An episode-level ``run_episode`` used to sit beside these, letting an env own
the whole loop against a predict callback. Supporting both meant the loop
existed twice, and the two copies drifted: LIBERO's override stopped calling
finalize_episode, so rollout capture was dead on the path that override existed
for. Terminating an episode is the driver's job precisely because it is the only
place that can be kept consistent across simulators.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

from harrix.e2e_infer.config import EvalConfig

logger = logging.getLogger(__name__)


class BaseEnv(ABC):

    @abstractmethod
    def __init__(self, cfg: EvalConfig, worker_id: int) -> None:
        """Perform env-specific setup."""

    @classmethod
    @abstractmethod
    def enumerate_episodes(cls, cfg: EvalConfig) -> list[tuple]:
        """Return episode ids to seed JobState before env instances are built.

        JobState treats the returned tuples as opaque ids.
        """

    @classmethod
    def encode_observation(cls, raw_obs: dict) -> dict:
        """Encode a raw env observation into the adapter payload bundle.

        Defaults to identity, for an env that already packed the bundle during
        reset/execute. Override to build it here instead.
        """
        return raw_obs

    @classmethod
    def max_infer_rounds(cls, cfg: EvalConfig) -> int:
        """Safety net on model chunks per episode.

        An episode normally ends on the ``max_steps`` budget published at reset.
        Override this so the cap cannot bind first: it is a chunk count, and how
        many simulator steps a chunk buys depends on the model's action horizon.
        """
        return 1

    # ---- chunk-level primitives ----

    @abstractmethod
    def reset_episode(self, ep_id: tuple) -> dict:
        """Start a new episode and return the first fresh observation.

        Returns {"obs": dict, "instruction": str, "task_desc": str (optional),
        "max_steps": int (optional)}.

        ``max_steps`` bounds this episode by simulator steps. Supply it when the
        simulator defines its own per-task budget; the driver already counts the
        steps each chunk reports, so it can stop on the real quantity instead of
        converting a step budget into a chunk count -- a conversion that needs
        the runtime chunk length and silently truncated episodes when it guessed
        wrong.
        """

    @abstractmethod
    def execute_chunk(self, actions: np.ndarray) -> dict:
        """Execute one action chunk with shape ``(H, action_dim)``.

        Returns {"obs": dict, "done": bool, "steps": int}.
        """

    def finalize_episode(self, success: bool) -> None:
        """Run env-specific cleanup after an episode."""

    def shutdown(self) -> None:
        """Release resources. Subclasses may override."""
