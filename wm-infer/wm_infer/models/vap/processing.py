from __future__ import annotations
from typing import Any
import numpy as np


ACTION_DIM = 20


def _array(value: Any, *, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite shape {shape}, got {result.shape}")
    return result


def _rotation_6d_to_matrix(value: Any) -> np.ndarray:
    six = _array(value, shape=(6,), name="rotation_6d")
    first = six[:3]
    first_norm = float(np.linalg.norm(first))
    if first_norm <= 1e-12:
        raise ValueError("rotation_6d first row is degenerate")
    first = first / first_norm
    second = six[3:] - float(np.dot(first, six[3:])) * first
    second_norm = float(np.linalg.norm(second))
    if second_norm <= 1e-12:
        raise ValueError("rotation_6d second row is degenerate")
    second = second / second_norm
    matrix = np.stack((first, second, np.cross(first, second)), axis=0)
    if float(np.linalg.det(matrix)) <= 0.0:
        raise ValueError("rotation_6d does not define a proper rotation")
    return matrix


def absolute20_to_relative20(reference: Any, absolute: Any) -> np.ndarray:
    reference_array = _array(reference, shape=(ACTION_DIM,), name="reference")
    absolute_array = np.asarray(absolute, dtype=np.float64)
    if (
        absolute_array.ndim != 2
        or absolute_array.shape[1] != ACTION_DIM
        or not np.isfinite(absolute_array).all()
    ):
        raise ValueError(f"absolute actions must be finite [T,{ACTION_DIM}]")
    relative = absolute_array.copy()
    for offset in (0, 10):
        relative[:, offset : offset + 3] -= reference_array[offset : offset + 3]
        reference_rotation = _rotation_6d_to_matrix(
            reference_array[offset + 3 : offset + 9]
        )
        for index in range(len(relative)):
            absolute_rotation = _rotation_6d_to_matrix(
                absolute_array[index, offset + 3 : offset + 9]
            )
            relative_rotation = absolute_rotation @ reference_rotation.T
            relative[index, offset + 3 : offset + 9] = relative_rotation[:2].reshape(6)
        relative[:, offset + 9] = absolute_array[:, offset + 9]
    return relative.astype(np.float32)


def relative20_to_absolute20(reference, relative):
    """Decode local XYZ and the first two rotation-matrix rows into world coordinates."""
    anchor = _array(reference, shape=(ACTION_DIM,), name="reference")
    relative = np.asarray(relative, dtype=np.float64)
    if relative.ndim != 2 or relative.shape[1] != ACTION_DIM or not np.isfinite(relative).all():
        raise ValueError("relative actions must be finite [T,20]")
    absolute = relative.copy()
    for offset in (0, 10):
        absolute[:, offset:offset + 3] += anchor[offset:offset + 3]
        rotation = _rotation_6d_to_matrix(anchor[offset + 3:offset + 9])
        for index, row in enumerate(relative):
            world = _rotation_6d_to_matrix(row[offset + 3:offset + 9]) @ rotation
            absolute[index, offset + 3:offset + 9] = world[:2].ravel()
        absolute[:, offset + 9] = np.clip(relative[:, offset + 9], -0.1, 4.6)
    return absolute.astype(np.float32)
