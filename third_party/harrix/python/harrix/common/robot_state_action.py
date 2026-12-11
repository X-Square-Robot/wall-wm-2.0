from dataclasses import dataclass, field
import re
from collections.abc import Mapping, Sequence
from typing import List, Optional

import numpy as np
import x2robot_utils.geometry as data_utils

from harrix.utils.infer_logger import InferLogger

robot_action_key_mapping = {
    "follow_left_ee_cartesian_pos": "follow_left_position",
    "follow_left_ee_rotation": "follow_left_rotation",
    "follow_left_gripper": "follow_left_gripper",
    "follow_right_ee_cartesian_pos": "follow_right_position",
    "follow_right_ee_rotation": "follow_right_rotation",
    "follow_right_gripper": "follow_right_gripper",
    "head_actions": "head_pos",
    "head_rotation": "head_pos",
    "height": "lift",
    "velocity_decomposed": "velocity_decomposed",
    "velocity_decomposed_odom": "velocity_decomposed_odom",
    "follow_left_arm_joint_cur": "follow_left_joint_cur",
    "follow_right_arm_joint_cur": "follow_right_joint_cur",
    "follow_left_gripper_cur": "follow_left_joint_cur[-1:]",
    "follow_right_gripper_cur": "follow_right_joint_cur[-1:]",
    "follow_left_arm_joints": "follow_left_joint_pos[:6]",
    "follow_right_arm_joints": "follow_right_joint_pos[:6]",
    "follow_left_arm_joint_pos": "follow_left_joint_pos",
    "follow_right_arm_joint_pos": "follow_right_joint_pos",
    "follow_left_wrench_ext_local_force": "follow1_end_effort_force",
    "follow_left_wrench_ext_local_torque": "follow1_end_effort_torque",
    "follow_right_wrench_ext_local_force": "follow2_end_effort_force",
    "follow_right_wrench_ext_local_torque": "follow2_end_effort_torque",
    "follow_left_wrench_ext_local_force_from_joint": "follow1_end_effort_force_from_joint",
    "follow_left_wrench_ext_local_torque_from_joint": "follow1_end_effort_torque_from_joint",
    "follow_right_wrench_ext_local_force_from_joint": "follow2_end_effort_force_from_joint",
    "follow_right_wrench_ext_local_torque_from_joint": "follow2_end_effort_torque_from_joint",
    "follow_left_wrench_ext_world_force": "follow1_wrench_ext_world_force",
    "follow_left_wrench_ext_world_torque": "follow1_wrench_ext_world_torque",
    "follow_left_wrench_ext_world_force_from_joint": "follow1_wrench_ext_world_force_from_joint",
    "follow_left_wrench_ext_world_torque_from_joint": "follow1_wrench_ext_world_torque_from_joint",
    "follow_right_wrench_ext_world_force": "follow2_wrench_ext_world_force",
    "follow_right_wrench_ext_world_torque": "follow2_wrench_ext_world_torque",
    "follow_right_wrench_ext_world_force_from_joint": "follow2_wrench_ext_world_force_from_joint",
    "follow_right_wrench_ext_world_torque_from_joint": "follow2_wrench_ext_world_torque_from_joint",
    "follow_left_arm_joint_dev": "follow1_joints_dev",
    "follow_right_arm_joint_dev": "follow2_joints_dev",
}

dof_dims = {
    "left_ee_cartesian_pos": 3,
    "left_ee_cartesian_pos_relative": 3,
    "left_ee_rotation": 3,
    "left_ee_rotation_relative": 3,
    "left_ee_rotation_6D": 6,
    "left_ee_rotation_6D_relative": 6,
    "left_arm_joint_pos": 7,  # 6 joint + 1 gripper
    "left_arm_joints": 6,
    "left_position": 3,
    "left_arm_joints_relative": 6,
    "left_gripper": 1,
    "left_gripper_cur": 1,
    "left_arm_joint_cur": 7,  # 1 -> 7
    "right_ee_cartesian_pos": 3,
    "right_ee_cartesian_pos_relative": 3,
    "right_ee_rotation": 3,
    "right_ee_rotation_relative": 3,
    "right_ee_rotation_6D": 6,
    "right_ee_rotation_6D_relative": 6,
    "right_arm_joint_pos": 7,  # 6 joint + 1 gripper
    "right_arm_joints": 6,
    "right_position": 3,
    "right_arm_joints_relative": 6,
    "right_gripper": 1,
    "right_gripper_cur": 1,
    "right_arm_joint_cur": 7,  # 1 -> 7
    "head_actions": 2,
    "height": 1,
    "car_pose": 3,
    "velocity_decomposed": 3,
    "velocity_decomposed_odom": 3,
    "head_rotation": 2,
    "left_joint": 6,
    "left_joint_gripper": 1,
    "right_joint": 6,
    "right_joint_gripper": 1,
    "left_rotation_quat": 4,
    "right_rotation_quat": 4,
    "left_quaternion": 4,
    "right_quaternion": 4,
    "left_wrench_ext_local_force": 3,
    "left_wrench_ext_local_torque": 3,
    "right_wrench_ext_local_force": 3,
    "right_wrench_ext_local_torque": 3,
    "left_wrench_ext_local_force_from_joint": 3,
    "left_wrench_ext_local_torque_from_joint": 3,
    "right_wrench_ext_local_force_from_joint": 3,
    "right_wrench_ext_local_torque_from_joint": 3,
    "left_wrench_ext_world_force": 3,
    "left_wrench_ext_world_torque": 3,
    "left_wrench_ext_world_force_from_joint": 3,
    "left_wrench_ext_world_torque_from_joint": 3,
    "right_wrench_ext_world_force": 3,
    "right_wrench_ext_world_torque": 3,
    "right_wrench_ext_world_force_from_joint": 3,
    "right_wrench_ext_world_torque_from_joint": 3,
    "left_arm_joint_dev": 7,
    "right_arm_joint_dev": 7,
}

DELTA_EE_SUFFIXES = (
    "_ee_cartesian_pos",
    "_ee_rotation",
    "_ee_rotation_6D",
)


def as_relative_ee_key(key: str) -> str:
    """Project an absolute EE field name onto the relative-action ABI."""

    if key.endswith("_relative"):
        return key
    if key.endswith(DELTA_EE_SUFFIXES):
        return f"{key}_relative"
    return key


class ComputedDict(dict):
    """Smart dict that registers compute rules and auto-computes None values on get."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._compute_rules = {}  # key -> compute_function

    def register_compute_rule(self, key, compute_func):
        """
        Register a compute rule.

        Args:
            key: the key to compute
            compute_func: compute function; takes self as argument and returns the computed result
        """
        self._compute_rules[key] = compute_func

    def get(self, key, default=None):
        """Override get to support auto-computation."""
        value = super().get(key, default)

        # if the value is None and a compute rule exists, try to compute
        if value is None and key in self._compute_rules:
            try:
                computed_value = self._compute_rules[key](self)
                if computed_value is not None:
                    # cache the computed result
                    self[key] = computed_value
                    return computed_value
            except Exception:
                pass  # on failure, return None or default

        return value if value is not None else default

    def __getitem__(self, key):
        """Override the [] operator to support auto-computation."""
        value = super().get(key, None)

        # if the value is None and a compute rule exists, try to compute
        if value is None and key in self._compute_rules:
            try:
                computed_value = self._compute_rules[key](self)
                if computed_value is not None:
                    # cache the computed result
                    self[key] = computed_value
                    return computed_value
            except Exception:
                pass  # on failure, raise the original KeyError or return None

        if key in self:
            return super().__getitem__(key)
        raise KeyError(key)


def _as_numpy(value):
    """Convert tensors/arrays without importing a framework runtime."""

    if isinstance(value, np.ndarray):
        return value
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach()
    cpu = getattr(value, "cpu", None)
    if cpu is not None:
        value = cpu()
    numpy = getattr(value, "numpy", None)
    return numpy() if numpy is not None else np.asarray(value)


def _compose_arm_joint_pos(state, key):
    if key == "follow_left_arm_joint_pos":
        source_key = "follow_left_joint_pos"
    elif key == "follow_right_arm_joint_pos":
        source_key = "follow_right_joint_pos"
    else:
        return None
    if source_key not in state:
        return None
    joint_pos = np.asarray(state[source_key]).reshape(-1)
    if joint_pos.shape[0] < 7:
        return None
    return joint_pos[:7]


@dataclass
class RobotStateActionData:
    dof_config: Mapping[str, int] = field(default_factory=dict)
    agent_pos_config: Mapping[str, int] = field(default_factory=dict)
    predict_action_keys: Sequence[str] | None = None
    data: ComputedDict = field(
        default_factory=lambda: ComputedDict(
            {
                # State (formerly pose) - uses the state_ prefix
                "state_left_ee_cartesian_pos": None,  # (1, 3)
                "state_left_ee_rotation": None,  # (1, 3)
                "state_left_ee_rotation_6D": None,
                "state_left_arm_joint_pos": None,
                "state_left_arm_joints": None,
                "state_left_position": None,
                "state_left_gripper": None,  # (1, 1)
                "state_left_arm_joint_cur": None,
                "state_left_gripper_cur": None,
                "state_right_ee_cartesian_pos": None,  # (1, 3)
                "state_right_ee_rotation": None,
                "state_right_ee_rotation_6D": None,  # (1, 6)
                "state_right_arm_joint_pos": None,
                "state_right_arm_joints": None,
                "state_right_position": None,
                "state_right_gripper": None,
                "state_right_gripper_cur": None,
                "state_right_arm_joint_cur": None,  # (1, 1)
                "state_head_actions": None,
                "state_head_rotation": None,
                "state_height": None,
                "state_car_pose": None,
                "state_velocity_decomposed": None,
                "state_velocity_decomposed_odom": None,
                # support joint control
                "state_left_joint": None,
                "state_left_joint_gripper": None,
                "state_right_joint": None,
                "state_right_joint_gripper": None,
                # support quaternion control
                "state_left_quaternion": None,
                "state_right_quaternion": None,
                "state_left_rotation_quat": None,
                "state_right_rotation_quat": None,
                # support wrench/force-torque observation
                "state_left_wrench_ext_local_force": None,
                "state_left_wrench_ext_local_torque": None,
                "state_right_wrench_ext_local_force": None,
                "state_right_wrench_ext_local_torque": None,
                "state_left_wrench_ext_local_force_from_joint": None,
                "state_left_wrench_ext_local_torque_from_joint": None,
                "state_right_wrench_ext_local_force_from_joint": None,
                "state_right_wrench_ext_local_torque_from_joint": None,
                "state_left_wrench_ext_world_force": None,
                "state_left_wrench_ext_world_torque": None,
                "state_left_wrench_ext_world_force_from_joint": None,
                "state_left_wrench_ext_world_torque_from_joint": None,
                "state_right_wrench_ext_world_force": None,
                "state_right_wrench_ext_world_torque": None,
                "state_right_wrench_ext_world_force_from_joint": None,
                "state_right_wrench_ext_world_torque_from_joint": None,
                # support joint deviation
                "state_left_arm_joint_dev": None,
                "state_right_arm_joint_dev": None,
                # Action - uses the action_ prefix
                "action_left_ee_cartesian_pos": None,
                "action_left_ee_cartesian_pos_relative": None,
                "action_left_ee_rotation": None,
                "action_left_ee_rotation_relative": None,
                "action_left_ee_rotation_6D": None,
                "action_left_ee_rotation_6D_relative": None,
                "action_left_gripper": None,
                "action_left_arm_joint_pos": None,
                "action_right_ee_cartesian_pos": None,
                "action_right_ee_cartesian_pos_relative": None,
                "action_right_ee_rotation": None,
                "action_right_ee_rotation_relative": None,
                "action_right_ee_rotation_6D": None,
                "action_right_ee_rotation_6D_relative": None,
                "action_right_gripper": None,
                "action_right_arm_joint_pos": None,
                "action_head_actions": None,
                "action_head_rotation": None,
                "action_height": None,
                "action_car_pose": None,
                "action_velocity_decomposed": None,
                "action_velocity_decomposed_odom": None,
                # support joint control
                "action_left_joint": None,
                "action_left_joint_gripper": None,
                "action_right_joint": None,
                "action_right_joint_gripper": None,
                # support quaternion control
                "action_left_quaternion": None,
                "action_right_quaternion": None,
                "action_left_rotation_quat": None,
                "action_right_rotation_quat": None,
            }
        )
    )
    dof_mask: np.ndarray = None
    logger = InferLogger.get_robot_logger("RobotStateActionData")

    def __post_init__(self):
        """Register compute rules."""
        # State compute rule - euler angles -> 6D rotation
        self.data.register_compute_rule(
            "state_left_ee_rotation_6D",
            lambda d: (
                data_utils.euler_to_matrix_zyx_6d_nb(d["state_left_ee_rotation"])
                if d.get("state_left_ee_rotation") is not None
                else None
            ),
        )
        self.data.register_compute_rule(
            "state_right_ee_rotation_6D",
            lambda d: (
                data_utils.euler_to_matrix_zyx_6d_nb(d["state_right_ee_rotation"])
                if d.get("state_right_ee_rotation") is not None
                else None
            ),
        )

        self.data.register_compute_rule(
            "state_left_position",
            lambda d: d.get("state_left_ee_cartesian_pos"),
        )
        self.data.register_compute_rule(
            "state_right_position",
            lambda d: d.get("state_right_ee_cartesian_pos"),
        )

        # Action compute rule - absolute position from relative + state
        self.data.register_compute_rule(
            "action_left_ee_cartesian_pos",
            lambda d: (
                d.get("state_left_ee_cartesian_pos")
                + d.get("action_left_ee_cartesian_pos_relative")
                if d.get("state_left_ee_cartesian_pos") is not None
                and d.get("action_left_ee_cartesian_pos_relative") is not None
                else None
            ),
        )
        self.data.register_compute_rule(
            "action_right_ee_cartesian_pos",
            lambda d: (
                d.get("state_right_ee_cartesian_pos")
                + d.get("action_right_ee_cartesian_pos_relative")
                if d.get("state_right_ee_cartesian_pos") is not None
                and d.get("action_right_ee_cartesian_pos_relative") is not None
                else None
            ),
        )

        # Action compute rule - obtain abs rpy
        self.data.register_compute_rule(
            "action_left_ee_rotation",
            lambda d: self._resolve_action_rotation(d, "left"),
        )
        self.data.register_compute_rule(  # delta 6D -> abs 6D
            "action_left_ee_rotation_6D",
            lambda d: (
                data_utils.compose_state_and_delta_to_abs_6d(
                    d["action_left_ee_rotation_6D_relative"],
                    d["state_left_ee_rotation_6D"][0],
                )
                if d.get("action_left_ee_rotation_6D_relative") is not None
                and d.get("state_left_ee_rotation_6D") is not None
                else None
            ),
        )

        self.data.register_compute_rule(
            "action_right_ee_rotation",
            lambda d: self._resolve_action_rotation(d, "right"),
        )
        self.data.register_compute_rule(  # delta 6D -> abs 6D
            "action_right_ee_rotation_6D",
            lambda d: (
                data_utils.compose_state_and_delta_to_abs_6d(
                    d["action_right_ee_rotation_6D_relative"],
                    d["state_right_ee_rotation_6D"][0],
                )
                if d.get("action_right_ee_rotation_6D_relative") is not None
                and d.get("state_right_ee_rotation_6D") is not None
                else None
            ),
        )

    @staticmethod
    def _resolve_action_rotation(data, side):
        rotation_6d = data.get(f"action_{side}_ee_rotation_6D")
        if rotation_6d is not None:
            return data_utils.so3_to_euler_zyx_batch_nb(rotation_6d)

        rotation_relative = data.get(f"action_{side}_ee_rotation_relative")
        state_rotation = data.get(f"state_{side}_ee_rotation")
        if rotation_relative is None or state_rotation is None:
            return None
        return data_utils.compose_state_and_delta_to_abs_rpy(
            rotation_relative,
            state_rotation[0],
        )

    def get_agent_pos(self, obs_action_keys=None, *, strict=False):
        if obs_action_keys is None:
            obs_action_keys = self.agent_pos_config.keys()

        agent_pose_data = []
        for key in obs_action_keys:
            # action_padding is a virtual key used to pad agent_pos width.
            if key == "action_padding":
                dim = self.agent_pos_config[key]
                agent_pose_data.append(np.zeros((1, dim)))
                continue

            # remove the follow_ or master_ prefix
            if key.startswith("follow_"):
                key = key.replace("follow_", "")
            elif key.startswith("master_"):
                key = key.replace("master_", "")

            # add the state_ prefix to access state data
            state_key = f"state_{key}"

            if state_key in self.data:
                # use get, which automatically computes None values
                value = self.data.get(state_key)
                if value is None:
                    if strict:
                        raise KeyError(
                            f"Required proprio field {state_key!r} is unavailable"
                        )
                    # if still None after computation, use a zero vector
                    agent_pose_data.append(np.zeros((1, dof_dims[key])))
                else:
                    agent_pose_data.append(value)
            else:
                raise ValueError(f"Key {state_key} not found in data")

        agent_pose_data = np.concatenate(agent_pose_data, axis=1)[None]  # (1, 1, D)

        return agent_pose_data

    def get_agent_pos_mask(self, obs_action_keys=None):
        if obs_action_keys is None:
            obs_action_keys = self.agent_pos_config.keys()

        agent_pos_mask_data = []
        for key in obs_action_keys:
            # action_padding carries no information and should stay masked out.
            if key == "action_padding":
                dim = self.agent_pos_config[key]
                agent_pos_mask_data.append(np.zeros((1, dim)))
                continue

            # remove the follow_ or master_ prefix
            if key.startswith("follow_"):
                key = key.replace("follow_", "")
            elif key.startswith("master_"):
                key = key.replace("master_", "")

            # add the state_ prefix to access state data
            state_key = f"state_{key}"

            if state_key in self.data:
                # use get, which automatically computes None values
                value = self.data.get(state_key)
                if value is None:
                    agent_pos_mask_data.append(np.zeros((1, dof_dims[key])))
                else:
                    agent_pos_mask_data.append(np.ones((1, value.shape[1])))
            else:
                raise ValueError(f"Key {state_key} not found in data")

        return np.concatenate(agent_pos_mask_data, axis=1)[None]  # (1, 1, D)

    def save_state_data_with_key(self, value, key, gt_dim=None):
        # remove the follow_ or master_ prefix
        key = key.replace("follow_", "")
        key = key.replace("master_", "")

        value = _as_numpy(value)

        if f"state_{key}" not in self.data:  # TODO： joint angle control
            self.logger.warning(f"{key} is not a valid state key, not recorded")
            return
        gt_dim = dof_dims[key] if gt_dim is None else gt_dim

        # validate the shape of value; expected shape is (1, D)
        if value.shape == (1, gt_dim):
            self.data[f"state_{key}"] = value
        elif value.shape == (1, 1, gt_dim):
            self.data[f"state_{key}"] = value[0]
        elif value.shape == (gt_dim,):
            self.data[f"state_{key}"] = value[None]
        else:
            self.logger.warning(
                "state value shape %s != expected (1, %s) for key %r; "
                "skipping (likely a WIDE/NARROW alias).",
                value.shape,
                gt_dim,
                key,
            )

    def save_action_data_with_key(self, value, key):
        key = key.replace("follow_", "")
        key = key.replace("master_", "")

        value = _as_numpy(value)

        if value.shape == (dof_dims[key],):
            self.data[f"action_{key}"] = value[None]
        else:
            self.data[f"action_{key}"] = value

    def save_action_data(
        self, predict_action, predict_action_keys: Optional[List[str]] = None
    ):
        if predict_action_keys is None:
            predict_action_keys = self.predict_action_keys
        if predict_action_keys is None:
            raise ValueError("predict_action_keys must be provided")

        predict_action = _as_numpy(predict_action)

        if predict_action.ndim == 3:
            predict_action = predict_action[0]

        dof_start = 0
        for action_key in predict_action_keys:
            # action_padding is a virtual key that only advances dof_start; no data is written.
            if action_key == "action_padding":
                dof_dim = self.dof_config["action_padding"]
                dof_start += dof_dim
                continue

            action_key = action_key.replace("follow_", "")
            action_key = action_key.replace("master_", "")
            dof_dim = dof_dims[action_key]
            action_key = f"action_{action_key}"
            self.data[action_key] = predict_action[:, dof_start : dof_start + dof_dim]
            dof_start += dof_dim

    # convenience property access for compatibility
    @property
    def agent_pos(self):
        return self.get_agent_pos()

    @property
    def agent_pos_mask(self):
        return self.get_agent_pos_mask()

    @property
    def action(self):
        pass  # TODO: support action access


def build_robot_state_action_data(
    state,
    *,
    dof_config,
    agent_pos_config,
    action_horizon,
    robot_type,
    predict_action_keys=None,
):
    """Adapt normalized robot state into the shared named-field container."""

    result = RobotStateActionData(
        dof_config=dof_config,
        agent_pos_config=agent_pos_config,
        predict_action_keys=predict_action_keys,
    )
    for key, source in robot_action_key_mapping.items():
        value = _compose_arm_joint_pos(state, key)
        if value is None:
            match = re.match(r"(\w+)\[(.*)\]", source)
            if match:
                base_key = match.group(1)
                if base_key not in state:
                    continue
                parts = match.group(2).split(":")
                value = state[base_key][
                    slice(*[(int(part) if part.strip() else None) for part in parts])
                ]
            elif source in state:
                value = state[source]
            else:
                continue
        result.save_state_data_with_key(np.asarray(value)[None], key)

    total_dof = sum(dof_config.values())
    dof_mask = np.ones((1, action_horizon, total_dof))
    if robot_type == "desktop":
        offset = 0
        masked = {"head_actions", "height", "velocity_decomposed"}
        for key, size in dof_config.items():
            if key in masked:
                dof_mask[:, :, offset : offset + size] = 0
            offset += size
    result.dof_mask = dof_mask
    return result
