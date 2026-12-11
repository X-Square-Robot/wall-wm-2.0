"""Action / state field name remapping + dof default sizes.

The 8 sub-mappings below translate model-side action key names (the
ones that appear in TrainConfig / processor configs) to their raw
sensor-side names (the ones that appear in trajectory_data.json).
``ACTION_KEY_FULL_MAPPING`` is the union and is the only thing most
downstream code consumes.

``dof_config`` / ``dof_list`` are wall-x model-side defaults for how
many scalars each dof field carries — overridable per-experiment via
TrainConfig.
"""

ARM_KEY_MAPPING = {
    "follow_right_arm_joint_pos": "follow_right_joint_pos",
    "follow_right_arm_joint_pos_relative": "follow_right_joint_pos",
    "follow_right_arm_joint_dev": "follow_right_joint_dev",
    "follow_right_arm_joint_cur": "follow_right_joint_cur",
    "follow_right_ee_cartesian_pos": "follow_right_position",
    "follow_right_ee_cartesian_pos_relative": "follow_right_position",
    "follow_right_ee_cartesian_quat": "follow_right_quaternion",
    "follow_right_ee_rotation": "follow_right_rotation",
    "follow_right_ee_rotation_6D": "follow_right_rotation",
    "follow_right_ee_rotation_6D_relative": "follow_right_rotation",
    "follow_right_gripper": "follow_right_gripper",
    "master_right_arm_joint_pos": "master_right_joint_pos",
    "master_right_arm_joint_pos_relative": "master_right_joint_pos",
    "master_right_arm_joint_dev": "master_right_joint_dev",
    "master_right_arm_joint_cur": "master_right_joint_cur",
    "master_right_ee_cartesian_pos": "master_right_position",
    "master_right_ee_cartesian_pos_relative": "master_right_position",
    "master_right_ee_cartesian_quat": "master_right_quaternion",
    "master_right_ee_rotation": "master_right_rotation",
    "master_right_ee_rotation_relative": "master_right_rotation",
    "master_right_ee_rotation_6D": "master_right_rotation",
    "master_right_ee_rotation_6D_relative": "master_right_rotation",
    "master_right_gripper": "master_right_gripper",
    "follow_left_arm_joint_pos": "follow_left_joint_pos",
    "follow_left_arm_joint_pos_relative": "follow_left_joint_pos",
    "follow_left_arm_joint_dev": "follow_left_joint_dev",
    "follow_left_arm_joint_cur": "follow_left_joint_cur",
    "follow_left_ee_cartesian_pos": "follow_left_position",
    "follow_left_ee_cartesian_pos_relative": "follow_left_position",
    "follow_left_ee_cartesian_quat": "follow_left_quaternion",
    "follow_left_ee_rotation": "follow_left_rotation",
    "follow_left_ee_rotation_6D": "follow_left_rotation",
    "follow_left_ee_rotation_6D_relative": "follow_left_rotation",
    "follow_left_gripper": "follow_left_gripper",
    "master_left_arm_joint_pos": "master_left_joint_pos",
    "master_left_arm_joint_pos_relative": "master_left_joint_pos",
    "master_left_arm_joint_dev": "master_left_joint_dev",
    "master_left_arm_joint_cur": "master_left_joint_cur",
    "master_left_ee_cartesian_pos": "master_left_position",
    "master_left_ee_cartesian_pos_relative": "master_left_position",
    "master_left_ee_cartesian_quat": "master_left_quaternion",
    "master_left_ee_rotation": "master_left_rotation",
    "master_left_ee_rotation_relative": "master_left_rotation",
    "master_left_ee_rotation_6D": "master_left_rotation",
    "master_left_ee_rotation_6D_relative": "master_left_rotation",
    "master_left_gripper": "master_left_gripper",
}

JAKA_MAPPING = {
    "follow_left_ee_cartesian_pos_jaka": "follow_left_position",
    "follow_right_ee_cartesian_pos_jaka": "follow_right_position",
    "follow_left_ee_rotation_jaka": "follow_left_rotation",
    "follow_right_ee_rotation_jaka": "follow_right_rotation",
    "follow_left_arm_joint_pos_jaka": "follow_left_joint_pos",
    "follow_right_arm_joint_pos_jaka": "follow_right_joint_pos",
    "follow_left_arm_joint_cur_jaka": "follow_left_joint_cur",
    "follow_right_arm_joint_cur_jaka": "follow_right_joint_cur",
}

MOBILE_PLATFORM_MAPPING = {
    "velocity_decomposed": "velocity_decomposed",
    "velocity_decomposed_odom": "velocity_decomposed_odom",
    "velocity_decomposed_relative": "velocity_decomposed",
    "car_pose": "car_pose",
    "height": "lifting_mechanism_position",
    "height_relative": "lifting_mechanism_position",
    "head_rotation": "head_rotation",
    "head_actions": "head_rotation",
    "head_actions_relative": "head_rotation",
}

HAND_MAPPING = {
    "follow_left_hand_joint_pos": "follow_left_hand_joint_pos",
    "follow_left_hand_joint_dev": "follow_left_hand_joint_dev",
    "follow_right_hand_joint_pos": "follow_right_hand_joint_pos",
    "follow_right_hand_joint_dev": "follow_right_hand_joint_dev",
}

GRIPPER_FORCE_MAPPING = {
    "follow_left_gripper_cur": "follow_left_joint_cur[-1]",
    "follow_right_gripper_cur": "follow_right_joint_cur[-1]",
}

ROBOCHALLENGE_MAPPING = {
    "follow_left_position": "follow_left_position",
    "follow_left_rotation": "follow_left_rotation",
    "follow_left_gripper": "follow_left_gripper",
    "follow_right_position": "follow_right_position",
    "follow_right_rotation": "follow_right_rotation",
    "follow_right_gripper": "follow_right_gripper",
}

SIMULATOR_MAPPING = {
    "follow_left_rotation_quat": "follow_left_rotation_quat",
    "follow_right_rotation_quat": "follow_right_rotation_quat",
    "follow_left_quaternion": "follow_left_quaternion",
    "follow_right_quaternion": "follow_right_quaternion",
    "follow_left_joint": "follow_left_joint",
    "follow_left_joint_gripper": "follow_left_joint_gripper",
    "follow_right_joint": "follow_right_joint",
    "follow_right_joint_gripper": "follow_right_joint_gripper",
    "robocasa_state": "robocasa_state",
    "robocasa_action": "robocasa_action",
}

GALAXEA_KEY_MAPPING = {"torso": "torso"}

ACTION_KEY_FULL_MAPPING = {
    **ARM_KEY_MAPPING,
    **JAKA_MAPPING,
    **MOBILE_PLATFORM_MAPPING,
    **HAND_MAPPING,
    **GRIPPER_FORCE_MAPPING,
    **ROBOCHALLENGE_MAPPING,
    **SIMULATOR_MAPPING,
    **GALAXEA_KEY_MAPPING,
}


# Wall-x model-side dof name → vector size. Overridable per-experiment
# via ``cfg.task.dof_config`` in TrainConfig.
dof_config = {
    "follow_left_ee_cartesian_pos": 3,
    "follow_left_ee_rotation": 3,
    "follow_left_arm_joint_pos": 6,
    "follow_left_gripper": 1,
    "follow_right_ee_cartesian_pos": 3,
    "follow_right_ee_rotation": 3,
    "follow_right_arm_joint_pos": 6,
    "follow_right_gripper": 1,
    "base_velocity": 2,
    "head_actions": 3,
    "base_rotation": 1,
    "tobe_defined": 33,
    "robocasa_state": 9,
    "robocasa_action": 7,
    # behavior:
    # "base_qvel": 3, "trunk_qpos": 4, "arm_left_qpos": 7, "arm_right_qpos": 7,
    # "left_gripper_width": 1, "right_gripper_width": 1
    "behavior_state": 23,
    "behavior_action": 23,
}


# Canonical ordered list of dof field names recognised by wall-x
# normalizers / heads.
dof_list = [
    "follow_left_ee_cartesian_pos",
    "follow_left_ee_rotation",
    "follow_left_arm_joint_pos",
    "follow_left_gripper",
    "follow_right_ee_cartesian_pos",
    "follow_right_ee_rotation",
    "follow_right_arm_joint_pos",
    "follow_right_gripper",
    "follow_left_arm_joint_cur",
    "follow_right_arm_joint_cur",
    "base_velocity",
    "head_actions",
    "base_rotation",
    "tobe_defined",
    "robocasa_state",
    "robocasa_action",
    # behavior
    "behavior_state",
    "behavior_action",
]


__all__ = [
    "ARM_KEY_MAPPING",
    "JAKA_MAPPING",
    "MOBILE_PLATFORM_MAPPING",
    "HAND_MAPPING",
    "GRIPPER_FORCE_MAPPING",
    "ROBOCHALLENGE_MAPPING",
    "SIMULATOR_MAPPING",
    "GALAXEA_KEY_MAPPING",
    "ACTION_KEY_FULL_MAPPING",
    "dof_config",
    "dof_list",
]
