"""Qwen2.5 inference adapter registration.

Built the same way as ``variants/qwen3_5.py``: the family's single public
executor (``harrix.model_executors.qwen2_5.create_executor``, the call
``serving/handlers/wall_x.py`` also makes) plus the two conversions per
request that ``adapters/env_codec`` owns.

It used to build ``Qwen2_5EvalExecutor``, a second executor that existed only
for evaluation and carried its own copy of the family's preprocessing: prompt
assembly, image resize, model-input construction. Two implementations of one
thing, and an evaluation number came from whichever one the eval path
happened to call.

Compared before removing one. The image resize agreed line for line -- the
landscape and portrait branches, the ``target == -1`` fallback, the argument
order into ``smart_resize``, the final resize. The prompt expanded to the same
string. ``prompt_key`` came from the same field. The one behavioural
difference is a camera outside ``CAM_NAME_MAPPING``: the eval copy substituted
a label it invented, the family preprocessor raises. An invented label is not
what the checkpoint was trained on, so raising is the correction.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np

from harrix.e2e_infer.adapters.base import BaseInferAdapter
from harrix.e2e_infer.adapters.env_codec import (
    libero_chunk,
    libero_request,
    robotwin_chunk,
    robotwin_request,
)
from harrix.e2e_infer.adapters.registry import register_adapter
from harrix.e2e_infer.config import EvalConfig

logger = logging.getLogger(__name__)

# env type -> (payload encoder, action-chunk decoder)
_CODECS = {
    "libero": (libero_request, libero_chunk),
    "robotwin": (robotwin_request, robotwin_chunk),
}

# ``ModelSection`` field -> the family executor's InferConfig parameter. The
# factory projects by name, so a field whose eval name differs has to be
# renamed here or it is silently dropped.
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

# Consumed by the eval driver or the adapter, never by the executor.
_EVAL_ONLY_MODEL_FIELDS = frozenset(("architecture", "action_mode", "engine"))

# Knobs the qwen2_5 executor has no destination for. Setting one stops the run
# rather than being quietly dropped.
_UNSUPPORTED_MODEL_FIELDS = {
    "cfg_scale": (
        "qwen2_5 flow inference has no classifier-free guidance; the engine "
        "runs a single conditional denoise pass"
    ),
    "seed": (
        "qwen2_5 samples its flow noise from the process-global torch RNG, "
        "which the driver seeds from env.seed; set env.seed instead"
    ),
}


def _project_eval_model_config(model) -> SimpleNamespace:
    """Project the eval ``ModelSection`` onto the family factory's ABI.

    Every field is forwarded, declared eval-only, or explicitly unsupported;
    anything unclassified is an error, so adding a knob to the eval schema
    cannot silently do nothing for qwen2_5.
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
                raise ValueError(f"model.{name} is not supported by qwen2_5: {reason}")
            continue
        raise ValueError(
            f"model.{name} has no qwen2_5 executor destination; map it in "
            "_EXECUTOR_MODEL_FIELDS, or declare it eval-only/unsupported"
        )
    return SimpleNamespace(**projected)


@register_adapter("qwen2_5")
class Qwen2_5InferAdapter(BaseInferAdapter):
    """Drive the qwen2_5 family executor from an evaluation environment.

    ``model.engine`` selects the track ("vanilla" follows the wall-x training
    model class, "optimized" is the harrix overlay); both are reached through
    the one family factory, so evaluation and serving execute the same code.
    """

    def __init__(self, cfg: EvalConfig) -> None:
        if cfg.model.action_mode != "flow":
            raise NotImplementedError(
                "Qwen2_5InferAdapter only supports action_mode='flow'; got "
                f"{cfg.model.action_mode!r}"
            )
        codec = _CODECS.get(cfg.env.type)
        if codec is None:
            raise ValueError(
                f"qwen2_5 has no codec for env.type={cfg.env.type!r}; "
                f"supported={sorted(_CODECS)}"
            )
        self._encode, self._decode = codec

        from harrix.model_executors.qwen2_5 import create_executor

        engine = "optimized" if cfg.model.engine is None else cfg.model.engine
        self._executor = create_executor(_project_eval_model_config(cfg.model), engine=engine)
        config = self._executor.config
        # Typed task contract from the checkpoint: the single source of the
        # dof / agent_pos layout both codecs map onto.
        self._task = config.cfg.task
        self._chunk_horizon = int(config.action_horizon)
        self._cam_names = tuple(config.cam_names)
        self._action_mode = cfg.model.action_mode
        logger.info(
            "qwen2_5 adapter ready: env=%s track=%s delta_action=%s metadata=%s",
            cfg.env.type,
            engine,
            config.delta_action,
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
                "Qwen2_5InferAdapter does not consume external flow noise; the "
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


__all__ = ["Qwen2_5InferAdapter"]
