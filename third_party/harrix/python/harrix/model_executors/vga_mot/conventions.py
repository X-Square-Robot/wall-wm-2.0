"""Action-target convention transforms for vga_mot serving (pure numpy/torch).

Training-side definitions live in x2robot_dataset_v2.processors.action.
chunk_relative_action (``FRAME_BODY``, ``apply_gripper_opening_ratio``);
this module is their exact inverse for the fixed 20D dual-arm EE layout
(``left_pos[0:3], left_rot6d[3:9], left_grip[9], right_pos[10:13],
right_rot6d[13:19], right_grip[19]``) and must never import wall_x.
"""

from __future__ import annotations

import numpy as np
import torch

ARM_SLOTS = ((slice(0, 3), slice(3, 9), 9), (slice(10, 13), slice(13, 19), 19))
GRIPPER_IDX = (9, 19)


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """Row-convention 6d (first two rows of R) -> [N, 3, 3], Gram-Schmidt."""
    rot6d = np.asarray(rot6d, dtype=np.float64).reshape(-1, 6)
    a1, a2 = rot6d[:, :3], rot6d[:, 3:]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-12)
    a2 = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=1, keepdims=True), 1e-12)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)


def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix)[:, :2, :].reshape(-1, 6)


def body_deltas_to_world(deltas: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Chunk-relative deltas expressed in the chunk-start EE frame
    (``dp_body = R_a^T (p_t - p_a)``, ``dR_body = R_a^T R_t``) -> the world
    convention harrix's compute rules compose (``p_t - p_a``, ``R_t R_a^T``).
    ``deltas`` ``[T, 20]``, ``anchor`` ``[20]`` (absolute, physical units)."""
    out = np.array(deltas, dtype=np.float64, copy=True).reshape(-1, deltas.shape[-1])
    anchor = np.asarray(anchor, dtype=np.float64).reshape(-1)
    for ps, rs, _ in ARM_SLOTS:
        Ra = rot6d_to_matrix(anchor[rs])[0]
        out[:, ps] = out[:, ps] @ Ra.T                       # R_a dp
        body = rot6d_to_matrix(out[:, rs])                   # [T, 3, 3]
        world = np.einsum("ij,tjk,lk->til", Ra, body, Ra)    # R_a dR R_a^T
        out[:, rs] = matrix_to_rot6d(world)
    return out.reshape(deltas.shape)


def gripper_raw_to_ratio(values, gripper_ratio):
    """Raw gripper units -> [0, 1] opening ratio on the two gripper slots;
    identity when ``gripper_ratio`` is None. numpy or torch, any leading shape."""
    if gripper_ratio is None:
        return values
    closed, opened = float(gripper_ratio[0]), float(gripper_ratio[1])
    idx = list(GRIPPER_IDX)
    if isinstance(values, torch.Tensor):
        out = values.clone()
        out[..., idx] = ((out[..., idx] - closed) / (opened - closed)).clamp(0.0, 1.0)
        return out
    out = np.array(values, dtype=np.float64, copy=True)
    out[..., idx] = np.clip((out[..., idx] - closed) / (opened - closed), 0.0, 1.0)
    return out


def gripper_ratio_to_raw(values, gripper_ratio):
    """Inverse of :func:`gripper_raw_to_ratio` (no clipping: a ratio slightly
    outside [0, 1] from the model maps to a raw value slightly outside the
    range, which the robot adapter clamps as it always has)."""
    if gripper_ratio is None:
        return values
    closed, opened = float(gripper_ratio[0]), float(gripper_ratio[1])
    idx = list(GRIPPER_IDX)
    if isinstance(values, torch.Tensor):
        out = values.clone()
        out[..., idx] = out[..., idx] * (opened - closed) + closed
        return out
    out = np.array(values, dtype=np.float64, copy=True)
    out[..., idx] = out[..., idx] * (opened - closed) + closed
    return out


__all__ = ["ARM_SLOTS", "GRIPPER_IDX", "rot6d_to_matrix", "matrix_to_rot6d",
           "body_deltas_to_world", "gripper_raw_to_ratio", "gripper_ratio_to_raw"]
