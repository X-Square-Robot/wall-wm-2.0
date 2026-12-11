"""Engine-neutral action decoding shared by the Qwen-VLAct lineage."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from harrix.common.robot import RobotAction
from harrix.common.robot_state_action import as_relative_ee_key
from harrix.model_executors.base import OutputPostprocessor
from harrix.model_executors.qwen_vlact import (
    ACTION_SPACES,
    ACTION_SPACE_NORMALIZED,
)


def _transport_safe_debug(value):
    """Detach model diagnostics from Torch before they reach msgpack."""

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _transport_safe_debug(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_transport_safe_debug(item) for item in value)
    if isinstance(value, list):
        return [_transport_safe_debug(item) for item in value]
    return value


class QwenVLActOutputPostprocessor(OutputPostprocessor):
    """Decode model output into the canonical Qwen-VLAct lineage result.

    Converts the model's action into the checkpoint's units when, and only
    when, the engine says it has not already -- ``action_space``, declared by
    each track and wired in by the composition root.

    Both answers are wanted, for different reasons. A wall_x-lineage track
    converts inside wall_x's own model code, and following wall_x is that
    track's entire purpose: a training user who changes how their actions are
    normalized must see the change there, which they would not if harrix
    quietly recomputed it. A harrix-owned track has no such obligation and
    should not convert inside a forward pass, so it stops at the normalized
    action and this decoder finishes the job.

    Where the two disagree about the conversion itself, the parity comparison
    is what says so -- which is a thing it can only do while the tracks are
    allowed to differ here.
    """

    def __init__(
        self,
        model_spec,
        *,
        normalizers,
        action_space: str,
        delta_action: bool = False,
    ):
        """Take the checkpoint's action layout, not the caller's.

        ``predict_action_keys`` used to come off the incoming request's
        RobotStateActionData, which meant the caller decided how the model's
        own output was split into named fields. Serving and evaluation built
        that list from two different places and nothing compared them.
        """

        if action_space not in ACTION_SPACES:
            raise ValueError(
                f"unknown action_space {action_space!r}; expected one of "
                f"{list(ACTION_SPACES)}"
            )
        self.model_spec = model_spec
        self.normalizers = normalizers
        self.action_space = action_space
        self.delta_action = bool(delta_action)

    def _action_keys(self, robot_data):
        keys = self.model_spec.predict_action_keys
        if not self.delta_action:
            return list(keys)
        return [as_relative_ee_key(key) for key in keys]

    def _unnormalize(self, normalized, robot_data):
        """Normalized action -> the checkpoint's units, for one request.

        Routed through wall_x's virtual-tail helper rather than the plain
        normalizer call, because the lineage needs both behaviours: a model
        whose action tensor is wider than the dataset's dof layout carries a
        virtual tail that must not be scaled. The helper collapses to the plain
        call when the widths agree, which is the qwen3.5 case, so one call site
        serves both families instead of the two spellings wall_x grew.
        """

        import torch
        from wall_x.model.core.action.normalizer import (
            unnormalize_data_with_virtual_tail,
        )

        values = torch.as_tensor(np.asarray(normalized, dtype=np.float32))
        if values.dim() == 2:
            values = values[None]
        # On CPU, where the bundle's statistics are -- the same side
        # engine_common.compute_padding_action works on.
        values = values.cpu()
        dof_mask = getattr(robot_data, "dof_mask", None)
        if dof_mask is not None:
            dof_mask = torch.as_tensor(np.asarray(dof_mask, dtype=np.float32))
            if dof_mask.dim() == 2:
                dof_mask = dof_mask[None]
        unnormalized = unnormalize_data_with_virtual_tail(
            self.normalizers.action,
            values,
            [self.normalizers.dataset_key],
            dof_mask,
        )
        return np.asarray(unnormalized[0].detach().cpu(), dtype=np.float32)

    def decode_batch(self, model_outputs, action_contexts):
        action_contexts = list(action_contexts)
        if len(model_outputs) != len(action_contexts):
            raise ValueError(
                f"outputs length {len(model_outputs)} != contexts length "
                f"{len(action_contexts)}"
            )
        results = []
        for model_output, robot_data in zip(model_outputs, action_contexts):
            if self.action_space == ACTION_SPACE_NORMALIZED:
                predict_action = self._unnormalize(
                    model_output["predict_action_norm"], robot_data
                )
            else:
                predict_action = np.asarray(
                    model_output["predict_action"], dtype=np.float32
                )
            if predict_action.ndim != 2:
                raise ValueError(
                    "Qwen-VLAct model output must have shape [T,D]; "
                    f"got {predict_action.shape}"
                )
            robot_data.save_action_data(
                predict_action[None],
                self._action_keys(robot_data),
            )
            results.append(
                RobotAction(
                    state_action=robot_data,
                    model_action=predict_action,
                    # Everything the engine emitted, the normalized action
                    # included: it is what model_action was computed from, so
                    # a normalization question is answerable from one result.
                    debug={
                        key: _transport_safe_debug(value)
                        for key, value in model_output.items()
                    },
                )
            )
        return results


__all__ = ["QwenVLActOutputPostprocessor"]
