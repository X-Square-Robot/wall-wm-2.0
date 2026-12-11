"""PI0.5 postprocessing: (3) -> (2), the mirror of preprocessing.py.

Unnormalizes the model's action chunk and rebuilds the named structure the
robot consumes, using the training dof_config. This is the reference shape
for the role -- the engine returns normalized actions and nothing here is
specific to jax or torch.

Lived in executor.py, which mixed the sequencing role with this one.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from harrix.common.robot import RobotAction
from harrix.model_executors.base import OutputPostprocessor


def resolve_output_horizon(output_horizon, model_horizon: int) -> int:
    """Resolve the robot-facing chunk length from an explicit serving value."""

    model_horizon = int(model_horizon)
    if output_horizon is None:
        return model_horizon
    output_horizon = int(output_horizon)
    if not 0 < output_horizon <= model_horizon:
        raise ValueError(
            "model.output_horizon must be in "
            f"[1, {model_horizon}], got {output_horizon}"
        )
    return output_horizon
@dataclasses.dataclass(frozen=True)
class Pi05ActionLayout:
    """Model action representation independent from an execution engine."""

    control_mode: str
    predicted_sides: frozenset[str]
    proprio_sides: frozenset[str]
    uses_rotation_6d: bool

    @classmethod
    def from_model_spec(cls, model_spec: Pi05ModelSpec) -> "Pi05ActionLayout":
        return cls.from_keys(
            model_spec.predict_action_keys,
            model_spec.obs_action_keys,
        )

    @classmethod
    def from_keys(cls, action_keys, state_keys) -> "Pi05ActionLayout":
        is_ee = any(
            "ee_cartesian_pos" in key.lower() or "ee_rotation" in key.lower()
            for key in action_keys
        )
        rotation_keys = [key for key in action_keys if "rotation" in key.lower()]
        rotation_6d = ["rotation_6d" in key.lower() for key in rotation_keys]
        if rotation_6d and not (all(rotation_6d) or not any(rotation_6d)):
            raise ValueError(
                f"PI0.5 action layout mixes rotation representations: {rotation_keys}"
            )

        def sides(keys):
            result = set()
            for key in keys:
                lowered = key.lower()
                if "left" in lowered:
                    result.add("left")
                if "right" in lowered:
                    result.add("right")
            return frozenset(result)

        return cls(
            control_mode="ee" if is_ee else "joint",
            predicted_sides=sides(action_keys),
            proprio_sides=sides(state_keys),
            uses_rotation_6d=bool(rotation_6d) and all(rotation_6d),
        )
class Pi05OutputPostprocessor(OutputPostprocessor):
    """Decode normalized PI0.5 actions into canonical robot action chunks."""

    def __init__(
        self,
        model_spec: Pi05ModelSpec,
        *,
        output_horizon: int,
        fallback_left: Sequence[float] | None = None,
        fallback_right: Sequence[float] | None = None,
        clip_gripper: bool = True,
    ):
        self.model_spec = model_spec
        self.layout = Pi05ActionLayout.from_model_spec(model_spec)
        self.action_min = np.asarray(model_spec.action_min, dtype=np.float32)
        self.action_delta = np.asarray(model_spec.action_delta, dtype=np.float32)
        self.output_horizon = int(output_horizon)
        self.clip_gripper = bool(clip_gripper)
        self.fallbacks = {
            "left": self._optional_pose(fallback_left),
            "right": self._optional_pose(fallback_right),
        }

    @staticmethod
    def _optional_pose(value):
        if value is None:
            return None
        pose = np.asarray(value, dtype=np.float32).reshape(-1)
        if pose.shape != (7,):
            raise ValueError(
                f"PI0.5 arm fallback must have shape [7], got {pose.shape}"
            )
        return pose

    def decode(self, normalized_action: np.ndarray, action_context) -> RobotAction:
        normalized = np.asarray(normalized_action, dtype=np.float32)
        raw = (normalized + 1.0) / 2.0 * self.action_delta + self.action_min
        raw = raw[: self.output_horizon]
        action_context.save_action_data(
            raw,
            predict_action_keys=list(self.model_spec.predict_action_keys),
        )
        if self.layout.control_mode == "ee":
            return self._decode_ee(action_context, len(raw))
        return self._decode_joint(action_context, len(raw))

    def _decode_joint(self, context, horizon: int) -> RobotAction:
        actions = {}
        data = context.data
        for side in ("left", "right"):
            absolute = data.get(f"action_{side}_arm_joint_pos")
            if absolute is None:
                relative = data.get(f"action_{side}_arm_joints_relative")
                gripper = data.get(f"action_{side}_gripper")
                current = data.get(f"state_{side}_arm_joint_pos")
                if relative is not None and gripper is not None and current is not None:
                    current = np.asarray(current, dtype=np.float32).reshape(-1)
                    joints = np.asarray(relative, dtype=np.float32) + current[:6]
                    absolute = np.concatenate([joints, gripper], axis=-1)
            actions[side] = self._action_or_hold(
                absolute,
                data.get(f"state_{side}_arm_joint_pos"),
                side,
                horizon,
            )
        return RobotAction("joint", actions["left"], actions["right"])

    def _decode_ee(self, context, horizon: int) -> RobotAction:
        actions = {}
        data = context.data
        for side in ("left", "right"):
            fallback = self.fallbacks[side]
            if side not in self.layout.proprio_sides and fallback is not None:
                actions[side] = np.repeat(fallback[None, :], horizon, axis=0)
                continue
            position = data.get(f"action_{side}_ee_cartesian_pos")
            rotation = data.get(f"action_{side}_ee_rotation")
            gripper = data.get(f"action_{side}_gripper")
            if position is not None and rotation is not None and gripper is not None:
                if self.clip_gripper:
                    gripper = np.clip(gripper, 0.0, 1.0)
                action = np.concatenate(
                    [position, rotation, gripper],
                    axis=-1,
                )
            else:
                state_parts = (
                    data.get(f"state_{side}_ee_cartesian_pos"),
                    data.get(f"state_{side}_ee_rotation"),
                    data.get(f"state_{side}_gripper"),
                )
                current = (
                    np.concatenate(
                        [
                            np.asarray(part, dtype=np.float32).reshape(-1)
                            for part in state_parts
                        ]
                    )
                    if all(part is not None for part in state_parts)
                    else None
                )
                action = self._action_or_hold(None, current, side, horizon)
            actions[side] = np.asarray(action, dtype=np.float32)[:horizon]
        return RobotAction("ee", actions["left"], actions["right"])

    def decode_batch(self, actions, action_contexts) -> list[RobotAction]:
        action_contexts = list(action_contexts)
        if len(actions) != len(action_contexts):
            raise ValueError(
                f"actions length {len(actions)} != contexts length "
                f"{len(action_contexts)}"
            )
        return [
            self.decode(action, context)
            for action, context in zip(actions, action_contexts)
        ]

    def _action_or_hold(self, action, current, side: str, horizon: int):
        if action is not None:
            return np.asarray(action, dtype=np.float32)[:horizon]
        hold = current if current is not None else self.fallbacks[side]
        if hold is None:
            raise RuntimeError(
                f"PI0.5 model does not predict {side} arm and no current/fallback pose exists"
            )
        hold = np.asarray(hold, dtype=np.float32).reshape(-1)[:7]
        return np.repeat(hold[None, :], horizon, axis=0)
