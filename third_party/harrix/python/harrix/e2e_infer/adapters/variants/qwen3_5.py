"""Qwen3.5 inference adapter registration.

Unlike qwen2_5 - which still carries a second, eval-only executor next to the
serving one - this variant owns no model code at all. It builds the family's
single public executor (``harrix.model_executors.qwen3_5.create_executor``,
the same call ``serving/handlers/qwen3_5.py`` makes) and does exactly two
conversions per request, both delegated to ``adapters/env_codec``:

    env payload -> RobotExecutorRequest
    RobotAction -> the ndarray action chunk the env executes

Adding an environment therefore means adding a codec pair below, never a
second execution path.

The third job is the config projection: the eval schema and the executor
config are different vocabularies, and the family factory matches them by
attribute name, so every ``ModelSection`` field is explicitly mapped, declared
eval-only, or rejected here.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from harrix.e2e_infer.adapters.base import BaseInferAdapter
from harrix.e2e_infer.adapters.registry import register_adapter
from harrix.e2e_infer.adapters.env_codec import (
    libero_chunk,
    libero_request,
    robotwin_chunk,
    robotwin_request,
)
from harrix.e2e_infer.config import EvalConfig

logger = logging.getLogger(__name__)

# env type -> (payload encoder, action-chunk decoder)
_CODECS = {
    "libero": (libero_request, libero_chunk),
    "robotwin": (robotwin_request, robotwin_chunk),
}

# ``ModelSection`` field -> the family executor's InferConfig parameter. The
# the family factory names each field it forwards, so
# any field whose eval name differs from the executor name has to be renamed
# here or it is silently dropped - which is how model.num_inference_steps used
# to disappear instead of setting num_inference_timesteps.
_EXECUTOR_MODEL_FIELDS = {
    "checkpoint_path": "checkpoint_path",
    "train_config_path": "training_config_path",
    "norm_key": "norm_key",
    "cam_names": "cam_names",
    "action_horizon": "action_horizon",
    "num_inference_steps": "num_inference_timesteps",
    "action_dim": "action_dim",
    "delta_action": "delta_action",
    "enable_cuda_graph": "enable_cuda_graph",
}

# Consumed by the eval driver/adapter itself, never by the executor.
_EVAL_ONLY_MODEL_FIELDS = frozenset(("architecture", "action_mode", "engine"))

# Knobs the qwen3_5 executor has no destination for. Set one and the run stops
# rather than quietly ignoring it.
_UNSUPPORTED_MODEL_FIELDS = {
    "cfg_scale": (
        "qwen3_5 flow inference has no classifier-free guidance; the engine "
        "runs a single conditional denoise pass"
    ),
    "seed": (
        "qwen3_5 samples its flow noise from the process-global torch RNG, "
        "which the driver seeds from env.seed; set env.seed instead"
    ),
}


def _project_eval_model_config(model) -> SimpleNamespace:
    """Project the eval ``ModelSection`` onto the family factory's ABI.

    Every field is classified: forwarded (possibly renamed), eval-only, or
    explicitly unsupported. A ``ModelSection`` field that is none of those is a
    hard error, so adding a knob to the eval schema cannot silently do nothing
    for qwen3_5.
    """
    projected = {}
    for name, value in vars(model).items():
        target = _EXECUTOR_MODEL_FIELDS.get(name)
        if target is not None:
            projected[target] = value
            continue
        if name in _EVAL_ONLY_MODEL_FIELDS:
            continue
        reason = _UNSUPPORTED_MODEL_FIELDS.get(name)
        if reason is not None:
            if value is not None:
                raise ValueError(f"model.{name} is not supported by qwen3_5: {reason}")
            continue
        raise ValueError(
            f"model.{name} has no qwen3_5 executor destination; map it in "
            "_EXECUTOR_MODEL_FIELDS, or declare it eval-only/unsupported"
        )
    return SimpleNamespace(**projected)


@register_adapter("qwen3_5")
class Qwen3_5InferAdapter(BaseInferAdapter):
    """Evaluate the Qwen3.5 Wall-X executor."""

    def __init__(self, cfg: EvalConfig) -> None:
        if cfg.model.action_mode != "flow":
            raise NotImplementedError(
                "Qwen3_5InferAdapter only supports action_mode='flow'; got "
                f"{cfg.model.action_mode!r}"
            )
        codec = _CODECS.get(cfg.env.type)
        if codec is None:
            raise ValueError(
                f"qwen3_5 has no codec for env.type={cfg.env.type!r}; "
                f"supported={sorted(_CODECS)}"
            )
        self._encode, self._decode = codec

        from harrix.model_executors.qwen3_5 import create_executor

        self._executor = create_executor(
            _project_eval_model_config(cfg.model), engine=cfg.model.engine
        )
        config = self._executor.config
        # Typed task contract from the checkpoint: the single source of the
        # dof / agent_pos layout both codecs map onto.
        self._task = config.cfg.task
        self._chunk_horizon = int(config.action_horizon)
        self._cam_names = tuple(config.cam_names)
        self._action_mode = cfg.model.action_mode
        # Log the values the executor actually resolved, not the ones the YAML
        # asked for: delta_action decides whether an env that reads its chunk
        # from state_action executes ``state + prediction`` or the prediction
        # itself, and enable_cuda_graph silently changes the engine's shape
        # assumptions - both are worth having in the eval log.
        logger.info(
            "qwen3_5 adapter ready: env=%s delta_action=%s enable_cuda_graph=%s "
            "num_inference_timesteps=%s metadata=%s",
            cfg.env.type,
            config.delta_action,
            config.enable_cuda_graph,
            config.num_inference_timesteps,
            self._executor.metadata,
        )

    @property
    def chunk_horizon(self) -> int:
        """Action-chunk length the checkpoint emits per forward."""
        return self._chunk_horizon

    @property
    def action_mode(self) -> str:
        return self._action_mode

    def predict_batch(self, payloads: list[dict]) -> list[np.ndarray]:
        """Run one batched inference call and return one chunk per payload."""
        if any(payload.get("noise") is not None for payload in payloads):
            raise ValueError(
                "Qwen3_5InferAdapter does not consume external flow noise; the "
                "engine samples its own"
            )
        requests = [
            self._encode(
                payload["observation"],
                payload["instruction"],
                task=self._task,
                action_horizon=self._chunk_horizon,
                cam_names=self._cam_names,
            )
            for payload in payloads
        ]
        actions = self._executor.infer_batch(requests)
        return [self._decode(action, task=self._task) for action in actions]


__all__ = ["Qwen3_5InferAdapter"]
