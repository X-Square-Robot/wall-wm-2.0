"""RoboTwin observation encoding and rotation-format helpers.

The quaternion(wxyz)<->rot6d<->euler conversions live in ``envs.rotation3d``
(shared with the RoboDojo serving codec, whose ``*_ee_pose`` field is also a
wxyz quaternion) and are re-exported here under private names for this
package's callers.
"""

import numpy as np
from typing import Dict, Any

from harrix.e2e_infer.envs.rotation3d import (
    euler_xyz_to_quat_wxyz as _euler_xyz_to_quat_wxyz,
    normalize_quat_wxyz as _normalize_quat_wxyz,
    quat_wxyz_to_euler_xyz as _quat_wxyz_to_euler_xyz,
    quat_wxyz_to_rot6d as _quat_wxyz_to_rot6d,
    rot6d_to_quat_wxyz as _rot6d_to_quat_wxyz,
)


def encode_robotwin_obs(observation: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert the raw RoboTwin observation into a unified dict format.
    """
    # --- 1. Image data (H, W, C) ---
    head_cam = observation["observation"]["head_camera"]["rgb"]
    left_cam = observation["observation"]["left_camera"]["rgb"]
    right_cam = observation["observation"]["right_camera"]["rgb"]

    obs = dict(
        face_view=head_cam,
        left_wrist_view=left_cam,
        right_wrist_view=right_cam,
    )

    # --- 2. Joint data ---
    # Assumed layout: [Left_Arm(6), L_Grip(1), Right_Arm(6), R_Grip(1)] -> Total 14
    if "joint_action" in observation:
        obs["agent_pos"] = observation["joint_action"]["vector"]

    # --- 3. End-effector pose (EE Pose) ---
    # Contains 'left_endpose', 'left_gripper', 'right_endpose', 'right_gripper'
    if "endpose" in observation:
        obs["endpose"] = observation["endpose"]
    else:
        obs["endpose"] = None

    return obs
