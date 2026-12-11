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
    convention the caller's compute rules compose (``p_t - p_a``, ``R_t R_a^T``).
    ``deltas`` ``[T, 20]``, ``anchor`` ``[20]`` (absolute, physical units)."""
    out = np.array(deltas, dtype=np.float64, copy=True).reshape(-1, deltas.shape[-1])
    anchor = np.asarray(anchor, dtype=np.float64).reshape(-1)
    for ps, rs, _ in ARM_SLOTS:
        Ra = rot6d_to_matrix(anchor[rs])[0]
        out[:, ps] = out[:, ps] @ Ra.T  # R_a dp
        body = rot6d_to_matrix(out[:, rs])  # [T, 3, 3]
        world = np.einsum("ij,tjk,lk->til", Ra, body, Ra)  # R_a dR R_a^T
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


def compose_world_rotation(delta, anchor):
    """Compose two row-6D rotations using the physical decoder's normalization order."""

    def rows(value):
        first, second = np.split(np.asarray(value).reshape(-1, 6), 2, axis=-1)
        # The first squared norm rounds at the original input precision.
        norm = np.sqrt(np.sum(first * first, axis=-1, keepdims=True)).astype(np.float64)
        first = first / (norm + 1e-12)
        second = second - np.sum(first * second, axis=-1, keepdims=True) * first
        second = second / (
            np.sqrt(np.sum(second * second, axis=-1, keepdims=True)) + 1e-12
        )
        return np.stack((first, second, np.cross(first, second)), axis=-2)

    left, right = rows(delta)[:, :2], rows(anchor)[0]
    absolute = (
        left[:, :, 0:1] * right[0]
        + left[:, :, 1:2] * right[1]
        + left[:, :, 2:3] * right[2]
    )
    return absolute.reshape(-1, 6)
