"""PI0.5 family executor and engine-neutral action decoder."""

from __future__ import annotations

import dataclasses
from typing import Any
from collections.abc import Sequence

import numpy as np

from harrix.common.robot import RobotAction
from harrix.model_executors.base import ModelExecutor
from harrix.model_executors.pi05.postprocessing import (
    Pi05ActionLayout,
    Pi05OutputPostprocessor,
    resolve_output_horizon,
)
from harrix.model_executors.pi05.preprocessing import (
    Pi05InputPreprocessor,
    Pi05ModelSpec,
)


@dataclasses.dataclass(frozen=True)
class Pi05ExecutionResult:
    """Internal PI0.5 batch output shared by base and RLT policies."""

    normalized_actions: Any
    action_contexts: list
    z_images: Any = None
    proprio: Any = None


class Pi05Executor(ModelExecutor):
    """PI0.5 lifecycle over an injected JAX or Torch engine."""

    def __init__(
        self,
        *,
        model_spec: Pi05ModelSpec,
        preprocessor: Pi05InputPreprocessor,
        postprocessor: Pi05OutputPostprocessor,
        engine,
    ):
        self.model_spec = model_spec
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.engine = engine

    def infer_batch(self, requests):
        result = self.run_engine_batch(requests)
        return self.postprocessor.decode_batch(
            result.normalized_actions,
            result.action_contexts,
        )

    def run_engine_batch(
        self,
        requests,
        *,
        return_features=False,
        proprio_dim=None,
        feature_device=None,
    ):
        if not requests:
            return Pi05ExecutionResult([], [])
        samples = self.preprocessor.prepare_batch(list(requests))
        action_contexts = [sample.action_context for sample in samples]
        if not return_features:
            return Pi05ExecutionResult(
                normalized_actions=self.engine.infer_batch(samples),
                action_contexts=action_contexts,
            )
        if proprio_dim is None:
            raise ValueError("PI0.5 RLT feature extraction requires proprio_dim")
        z_images, reference_actions, proprio = self.engine.extract_rlt_features(
            samples,
            proprio_dim=int(proprio_dim),
            device=feature_device,
        )
        return Pi05ExecutionResult(
            normalized_actions=reference_actions,
            z_images=z_images,
            proprio=proprio,
            action_contexts=action_contexts,
        )

    def reset(self):
        self.engine.reset()

    @property
    def metadata(self) -> dict:
        return {
            **self.engine.metadata,
            "model_family": "pi05",
            "action_horizon": self.model_spec.action_horizon,
            "control_mode": self.postprocessor.layout.control_mode,
        }


def create_executor(model_config):
    """Create the configured PI0.5 executor without serving-layer dependencies."""

    if not model_config.training_config_path:
        raise ValueError("family=pi05 requires model.training_config_path")
    if not model_config.checkpoint_path:
        raise ValueError("family=pi05 requires model.checkpoint_path")
    if model_config.engine == "jax":
        try:
            from harrix.model_executors.pi05.engines.jax import (
                create_executor as create_engine_executor,
            )
        except ModuleNotFoundError as exc:
            if exc.name == "harrix.model_executors.pi05.engines.jax":
                raise RuntimeError(
                    "The JAX PI0.5 engine is not included in this public "
                    "source distribution."
                ) from exc
            raise
    elif model_config.engine == "torch":
        from harrix.model_executors.pi05.engines.torch import (
            create_executor as create_engine_executor,
        )
    else:
        raise ValueError(
            "PI0.5 requires model.engine='jax' or 'torch'; "
            f"got {model_config.engine!r}"
        )
    return create_engine_executor(model_config)


__all__ = [
    "Pi05OutputPostprocessor",
    "Pi05ActionLayout",
    "Pi05ExecutionResult",
    "Pi05Executor",
    "create_executor",
    "resolve_output_horizon",
]
