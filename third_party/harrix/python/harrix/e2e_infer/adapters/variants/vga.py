"""VGA inference adapter registration.

Built the same way as ``variants/qwen3_5.py``: the family's single public
executor (``harrix.model_executors.vga.create_executor``, the call
``serving/handlers/vga.py`` also makes) plus two conversions per request,
delegated to ``adapters/env_codec``:

    env payload -> RobotExecutorRequest
    RobotAction -> the ndarray action chunk the env executes

The codecs are shared with qwen3_5 rather than reimplemented. They produce the
neutral request and read the neutral action, so nothing in them is specific to
a family -- which is the whole point of having a neutral form, and the reason
adding a family should not add an environment mapping.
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

# ``ModelSection`` field -> ``VGAInferConfig`` parameter, matched by name.
_EXECUTOR_MODEL_FIELDS = {
    "checkpoint_path": "checkpoint_path",
    "train_config_path": "train_config_path",
    "norm_key": "norm_key",
    "cfg_scale": "cfg_scale",
    "seed": "seed",
    "enable_cuda_graph": "enable_cuda_graph",
}

# Consumed by the eval driver or read back off the resolved spec, never sent
# to the executor. cam_names and action_horizon are in the second group: the
# checkpoint decides both, and taking them from the eval YAML instead would
# let a run disagree with the weights it loaded.
_EVAL_ONLY_MODEL_FIELDS = frozenset(
    ("architecture", "action_mode", "engine", "cam_names", "action_horizon")
)

# Knobs with no VGA destination. Setting one stops the run rather than being
# quietly dropped.
_UNSUPPORTED_MODEL_FIELDS = {
    "num_inference_steps": (
        "VGA denoises video and actions on separate schedules "
        "(video_sampling_steps / action_sampling_steps), so a single step "
        "count has no unambiguous destination; set them in the VGA inference "
        "config instead"
    ),
    "delta_action": (
        "VGA reads its action layout from the checkpoint's predict_action_keys "
        "(VGAActionLayout) and has no delta/absolute switch"
    ),
}


def _project_eval_model_config(model) -> SimpleNamespace:
    """Project the eval ``ModelSection`` onto ``VGAInferConfig``.

    Every field is classified -- forwarded, eval-only, or explicitly
    unsupported -- and anything unclassified is an error, so adding a knob to
    the eval schema cannot silently do nothing for VGA.

    One trap worth naming: ``ModelSection.action_mode`` and
    ``VGAInferConfig.action_mode`` share a name and mean different things. The
    eval field names the inference algorithm ("flow"); the VGA field names the
    action sampler ("ode" / "restart" / "consistency"). Forwarding by name
    would set the sampler to "flow" and fail somewhere far away, so
    action_mode is declared eval-only above.
    """

    projected = {}
    for name, value in vars(model).items():
        target = _EXECUTOR_MODEL_FIELDS.get(name)
        if target is not None:
            if value is not None:
                projected[target] = value
            continue
        if name in _EVAL_ONLY_MODEL_FIELDS:
            continue
        reason = _UNSUPPORTED_MODEL_FIELDS.get(name)
        if reason is not None:
            if value is not None:
                raise ValueError(f"model.{name} is not supported by vga: {reason}")
            continue
        raise ValueError(
            f"model.{name} has no vga executor destination; map it in "
            "_EXECUTOR_MODEL_FIELDS, or declare it eval-only/unsupported"
        )
    return SimpleNamespace(**projected)


@register_adapter("vga")
class VGAInferAdapter(BaseInferAdapter):
    """Drive the VGA family executor from an evaluation environment."""

    def __init__(self, cfg: EvalConfig) -> None:
        if cfg.model.action_mode != "flow":
            raise NotImplementedError(
                "VGAInferAdapter only supports action_mode='flow'; got "
                f"{cfg.model.action_mode!r}"
            )
        codec = _CODECS.get(cfg.env.type)
        if codec is None:
            raise ValueError(
                f"vga has no codec for env.type={cfg.env.type!r}; "
                f"supported={sorted(_CODECS)}"
            )
        self._encode, self._decode = codec

        from harrix.model_executors.vga import create_executor
        from harrix.model_executors.vga.config import VGAInferConfig

        projected = vars(_project_eval_model_config(cfg.model))
        self._executor = create_executor(
            VGAInferConfig(model_device="cuda", **projected),
            engine="native",
        )
        # The resolved spec is the single source for the dof / agent_pos
        # layout the codecs map onto, and for the chunk length and cameras.
        self._spec = self._executor.model_spec
        self._chunk_horizon = int(self._spec.action_horizon)
        self._cam_names = tuple(self._spec.rgb_keys)
        self._action_mode = cfg.model.action_mode
        logger.info(
            "vga adapter ready: env=%s action_horizon=%s cameras=%s metadata=%s",
            cfg.env.type,
            self._chunk_horizon,
            self._cam_names,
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
                "VGAInferAdapter does not consume external flow noise; the "
                "engine samples its own"
            )
        requests = [
            self._encode(
                payload["observation"],
                payload["instruction"],
                task=self._spec,
                action_horizon=self._chunk_horizon,
                cam_names=self._cam_names,
            )
            for payload in payloads
        ]
        actions = self._executor.infer_batch(requests)
        return [self._decode(action, task=self._spec) for action in actions]


__all__ = ["VGAInferAdapter"]
