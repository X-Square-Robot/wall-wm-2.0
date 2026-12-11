"""Opt-in Wall-X rotation kernels matching x2robot_dataset v1 exactly.

The Wall-X ``x2robot_pack`` baseline uses Numba scalar kernels for Euler-to-6D
conversion and relative SO(3) actions.  Vectorised NumPy is mathematically
equivalent but differs in the last float32 bit. These kernels are loaded only
for the ``wallx_v1`` numeric compatibility policy, so the native v2 path keeps
no hard Numba dependency or import-time cost.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Tuple

import numpy as np


@lru_cache(maxsize=1)
def _kernels() -> Tuple[Any, Any]:
    try:
        from numba import jit, prange
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "numeric_compatibility='wallx_v1' requires numba because "
            "x2robot_pack uses Numba rotation kernels"
        ) from exc

    @jit(nopython=True)
    def euler_to_6d(eulers):
        n = eulers.shape[0]
        out = np.empty((n, 6), dtype=np.float64)
        for i in prange(n):
            roll = eulers[i, 0]
            pitch = eulers[i, 1]
            yaw = eulers[i, 2]
            cy, sy = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(pitch), np.sin(pitch)
            cr, sr = np.cos(roll), np.sin(roll)
            out[i, 0] = cy * cp
            out[i, 1] = cy * sp * sr - sy * cr
            out[i, 2] = cy * sp * cr + sy * sr
            out[i, 3] = sy * cp
            out[i, 4] = sy * sp * sr + cy * cr
            out[i, 5] = sy * sp * cr - cy * sr
        return out

    @jit(nopython=True)
    def euler_to_matrix(eulers):
        n = eulers.shape[0]
        out = np.empty((n, 3, 3), dtype=np.float64)
        for i in prange(n):
            roll = eulers[i, 0]
            pitch = eulers[i, 1]
            yaw = eulers[i, 2]
            cy, sy = np.cos(yaw), np.sin(yaw)
            cp, sp = np.cos(pitch), np.sin(pitch)
            cr, sr = np.cos(roll), np.sin(roll)
            out[i, 0, 0] = cy * cp
            out[i, 0, 1] = cy * sp * sr - sy * cr
            out[i, 0, 2] = cy * sp * cr + sy * sr
            out[i, 1, 0] = sy * cp
            out[i, 1, 1] = sy * sp * sr + cy * cr
            out[i, 1, 2] = sy * sp * cr - cy * sr
            out[i, 2, 0] = -sp
            out[i, 2, 1] = cp * sr
            out[i, 2, 2] = cp * cr
        return out

    @jit(nopython=True)
    def rotation_6d_to_matrix(batch):
        n = batch.shape[0]
        out = np.empty((n, 3, 3), dtype=np.float64)
        eps = 1e-12
        for i in prange(n):
            r1x, r1y, r1z = batch[i, 0], batch[i, 1], batch[i, 2]
            r2x, r2y, r2z = batch[i, 3], batch[i, 4], batch[i, 5]
            n1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z) + eps
            r1x /= n1
            r1y /= n1
            r1z /= n1
            dot12 = r1x * r2x + r1y * r2y + r1z * r2z
            r2x -= dot12 * r1x
            r2y -= dot12 * r1y
            r2z -= dot12 * r1z
            n2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z) + eps
            r2x /= n2
            r2y /= n2
            r2z /= n2
            out[i, 0, 0] = r1x
            out[i, 0, 1] = r1y
            out[i, 0, 2] = r1z
            out[i, 1, 0] = r2x
            out[i, 1, 1] = r2y
            out[i, 1, 2] = r2z
            out[i, 2, 0] = r1y * r2z - r1z * r2y
            out[i, 2, 1] = r1z * r2x - r1x * r2z
            out[i, 2, 2] = r1x * r2y - r1y * r2x
        return out

    @jit(nopython=True)
    def relative_6d(rotations, state):
        if rotations.shape[-1] == 3:
            rotation_matrices = euler_to_matrix(rotations)
        elif rotations.shape[-1] == 6:
            rotation_matrices = rotation_6d_to_matrix(rotations)
        else:
            raise ValueError("rotations must have width 3 or 6")

        if state.shape[-1] == 3:
            state_matrix = euler_to_matrix(state[np.newaxis, :])[0]
        elif state.shape[-1] == 6:
            state_matrix = rotation_6d_to_matrix(state[np.newaxis, :])[0]
        else:
            raise ValueError("state must have width 3 or 6")

        st = np.empty((3, 3), dtype=np.float64)
        for row in range(3):
            for col in range(3):
                st[row, col] = state_matrix[col, row]

        n = rotation_matrices.shape[0]
        rel = np.empty((n, 3, 3), dtype=np.float64)
        for i in prange(n):
            for row in range(3):
                for col in range(3):
                    rel[i, row, col] = (
                        rotation_matrices[i, row, 0] * st[0, col]
                        + rotation_matrices[i, row, 1] * st[1, col]
                        + rotation_matrices[i, row, 2] * st[2, col]
                    )

        out = np.empty((n, 6), dtype=np.float64)
        for i in prange(n):
            out[i, 0] = rel[i, 0, 0]
            out[i, 1] = rel[i, 0, 1]
            out[i, 2] = rel[i, 0, 2]
            out[i, 3] = rel[i, 1, 0]
            out[i, 4] = rel[i, 1, 1]
            out[i, 5] = rel[i, 1, 2]
        return out

    return euler_to_6d, relative_6d


def euler_to_rotation_6d(eulers: np.ndarray) -> np.ndarray:
    """Run the exact Wall-X Euler-to-row-6D kernel."""
    return _kernels()[0](eulers)


def compute_relative_rotation_6d(
    rotations: np.ndarray,
    state: np.ndarray,
) -> np.ndarray:
    """Run the exact Wall-X 6D relative-rotation kernel."""
    return _kernels()[1](rotations, state)


__all__ = ["euler_to_rotation_6d", "compute_relative_rotation_6d"]
