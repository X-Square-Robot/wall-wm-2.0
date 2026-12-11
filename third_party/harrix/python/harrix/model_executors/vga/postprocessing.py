"""VGA normalized-action decoding."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from harrix.common.robot import RobotAction
from harrix.model_executors.base import OutputPostprocessor


@dataclasses.dataclass(frozen=True)
class VGAActionLayout:
    control_mode: str
    predicted_sides: frozenset[str]

    @classmethod
    def from_keys(cls, keys):
        keys = tuple(keys)
        if not keys:
            raise ValueError("VGA action layout must not be empty")
        has_ee = any(
            "ee_cartesian_pos" in key.lower() or "ee_rotation" in key.lower()
            for key in keys
        )
        has_joint = any("joint" in key.lower() for key in keys)
        if has_ee and has_joint:
            raise ValueError("VGA action layout mixes EE and joint representations")
        if not has_ee and not has_joint:
            raise ValueError(
                "VGA action layout must declare an EE or joint representation"
            )
        predicted_sides = frozenset(
            side
            for side in ("left", "right")
            if any(side in key.lower() for key in keys)
        )
        if not predicted_sides:
            raise ValueError("VGA action layout must declare a left or right arm")
        return cls(
            control_mode="ee" if has_ee else "joint",
            predicted_sides=predicted_sides,
        )


class VGAOutputPostprocessor(OutputPostprocessor):
    def __init__(self, model_spec):
        self.model_spec = model_spec
        self.layout = VGAActionLayout.from_keys(model_spec.predict_action_keys)

    def decode_batch(self, normalized_actions, action_contexts) -> list[RobotAction]:
        action_contexts = list(action_contexts)
        if isinstance(normalized_actions, np.ndarray):
            normalized_actions = torch.from_numpy(normalized_actions)
        if not isinstance(normalized_actions, torch.Tensor):
            raise TypeError("VGA engine must return a tensor or ndarray of actions")
        if normalized_actions.ndim != 3:
            raise ValueError(
                "VGA normalized actions must have shape [B,T,D], got "
                f"{tuple(normalized_actions.shape)}"
            )
        if len(normalized_actions) != len(action_contexts):
            raise ValueError(
                f"VGA action batch {len(normalized_actions)} != contexts {len(action_contexts)}"
            )
        if normalized_actions.shape[-1] != self.model_spec.action_dim:
            raise ValueError(
                f"VGA action dim {normalized_actions.shape[-1]} != "
                f"{self.model_spec.action_dim}"
            )

        actions = self.model_spec.action_normalizer.unnormalize_data(
            normalized_actions.float().cpu(),
            dataset_names=[self.model_spec.norm_key] * len(action_contexts),
        ).numpy()
        if not np.isfinite(actions).all():
            raise FloatingPointError("VGA actions contain NaN or Inf")

        results = []
        for action, context in zip(actions, action_contexts):
            context.save_action_data(
                action,
                predict_action_keys=list(self.model_spec.predict_action_keys),
            )
            left = self._validate_arm(
                self._arm_action(context, "left", len(action)),
                "left",
                len(action),
            )
            right = self._validate_arm(
                self._arm_action(context, "right", len(action)),
                "right",
                len(action),
            )
            results.append(
                RobotAction(
                    control_mode=self.layout.control_mode,
                    left=left,
                    right=right,
                    state_action=context,
                    model_action=action,
                )
            )
        return results

    @staticmethod
    def _validate_arm(action, side, horizon):
        action = np.asarray(action, dtype=np.float32)
        if action.ndim != 2 or action.shape[0] != horizon:
            raise ValueError(
                f"VGA {side} arm action must have shape [{horizon},D], "
                f"got {action.shape}"
            )
        if not np.isfinite(action).all():
            raise FloatingPointError(f"VGA {side} arm action contains NaN or Inf")
        return action

    def _arm_action(self, context, side, horizon):
        if self.layout.control_mode == "joint":
            action = self._first(
                context,
                f"action_{side}_arm_joint_pos",
                f"action_{side}_arm_joints",
                f"action_{side}_joint",
            )
            gripper = self._first(
                context,
                f"action_{side}_joint_gripper",
                f"action_{side}_gripper",
            )
            if action is not None:
                action = np.asarray(action, dtype=np.float32)
                if gripper is not None and action.shape[-1] == 6:
                    action = np.concatenate(
                        [action, np.asarray(gripper, dtype=np.float32)], axis=-1
                    )
                return action[:horizon]
            if side in self.layout.predicted_sides:
                raise ValueError(
                    f"VGA checkpoint predicts the {side} arm but decoded no joint action"
                )
            return self._hold(context, side, horizon, mode="joint")

        position = context.data.get(f"action_{side}_ee_cartesian_pos")
        rotation = context.data.get(f"action_{side}_ee_rotation")
        gripper = context.data.get(f"action_{side}_gripper")
        if position is None or rotation is None or gripper is None:
            if side in self.layout.predicted_sides:
                missing = [
                    name
                    for name, value in (
                        ("position", position),
                        ("rotation", rotation),
                        ("gripper", gripper),
                    )
                    if value is None
                ]
                raise ValueError(
                    f"VGA checkpoint predicts the {side} arm but decoded no "
                    + "/".join(missing)
                )
            return self._hold(context, side, horizon, mode="ee")
        return np.concatenate(
            [
                np.asarray(position, dtype=np.float32),
                np.asarray(rotation, dtype=np.float32),
                np.maximum(np.asarray(gripper, dtype=np.float32), 0),
            ],
            axis=-1,
        )[:horizon]

    @staticmethod
    def _first(context, *keys):
        for key in keys:
            value = context.data.get(key)
            if value is not None:
                return value
        return None

    @staticmethod
    def _hold(context, side, horizon, *, mode):
        if mode == "joint":
            current = VGAOutputPostprocessor._first(
                context,
                f"state_{side}_arm_joint_pos",
                f"state_{side}_arm_joints",
                f"state_{side}_joint",
            )
            gripper = VGAOutputPostprocessor._first(
                context,
                f"state_{side}_joint_gripper",
                f"state_{side}_gripper",
            )
            if current is not None:
                current = np.asarray(current, dtype=np.float32).reshape(-1)
                if gripper is not None and current.size == 6:
                    current = np.concatenate(
                        [current, np.asarray(gripper, dtype=np.float32).reshape(-1)]
                    )
        else:
            parts = [
                context.data.get(f"state_{side}_ee_cartesian_pos"),
                context.data.get(f"state_{side}_ee_rotation"),
                context.data.get(f"state_{side}_gripper"),
            ]
            current = (
                np.concatenate(
                    [np.asarray(part, dtype=np.float32).reshape(-1) for part in parts]
                )
                if all(part is not None for part in parts)
                else None
            )
        if current is None:
            raise ValueError(f"VGA cannot construct a {side} arm action")
        current = np.asarray(current, dtype=np.float32).reshape(-1)
        return np.repeat(current[None, :], horizon, axis=0)


__all__ = ["VGAOutputPostprocessor", "VGAActionLayout"]
