"""Action numeric/compatibility contracts.

The policy owns the handful of deliberately different behaviors between the
native v2 action path and the Wall-X v1 training contract. Keeping them here
prevents dtype, missing-DOF, normalizer, and rotation rules from becoming
independent boolean branches throughout :mod:`action_processor`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from x2robot_dataset_v2.processors.action.rotation import (
    RotationConverter,
    compute_relative_rotation_6d,
)


NATIVE_V2 = "native_v2"
WALLX_V1 = "wallx_v1"


class ActionNumericPolicy:
    """Native-v2 action tensor and rotation behavior."""

    name = NATIVE_V2
    is_wallx_v1 = False

    def prepare_normalizer_config(
        self,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        return dict(config)

    def finalize_normalized_action(
        self,
        normalized: np.ndarray,
        nan_mask: np.ndarray,
    ) -> np.ndarray:
        # Native v2 keeps missing DOFs as NaN until the epilogue derives its
        # mask.
        normalized[nan_mask] = np.nan
        return normalized

    def finalize_action_tensors(
        self,
        action: torch.Tensor,
        unnormalized: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return action.float(), unnormalized.float()

    def explicit_dof_mask(
        self,
        nan_mask: np.ndarray,
    ) -> Optional[torch.Tensor]:
        return None

    def finalize_proprioception(
        self,
        proprioception: torch.Tensor,
    ) -> torch.Tensor:
        return proprioception.float()

    def convert_rotation(
        self,
        values: np.ndarray,
        source_repr: str,
        target_repr: Optional[str],
    ) -> np.ndarray:
        return RotationConverter.convert(values, source_repr, target_repr)

    def relative_rotation(
        self,
        rotations: np.ndarray,
        state: np.ndarray,
        target_repr: Optional[str],
    ) -> np.ndarray:
        return compute_relative_rotation_6d(rotations, state)


class WallXV1NumericPolicy(ActionNumericPolicy):
    """Bit-exact Wall-X/x2robot_dataset-v1 action behavior."""

    name = WALLX_V1
    is_wallx_v1 = True

    def prepare_normalizer_config(
        self,
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        resolved = dict(config)
        resolved.setdefault("stats_dtype", "float32")
        if resolved.get("type", "min_max") == "min_max":
            # Wall-X fills a missing stats key with min=0, delta=1.
            resolved.setdefault("default_range", (0.0, 1.0))
        return resolved

    def finalize_normalized_action(
        self,
        normalized: np.ndarray,
        nan_mask: np.ndarray,
    ) -> np.ndarray:
        # Wall-X derives the mask before normalization and retains the finite
        # value produced from zero-filled input.
        return normalized

    def finalize_action_tensors(
        self,
        action: torch.Tensor,
        unnormalized: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return action, unnormalized

    def explicit_dof_mask(
        self,
        nan_mask: np.ndarray,
    ) -> Optional[torch.Tensor]:
        return torch.from_numpy((~nan_mask).astype(np.float32))

    def finalize_proprioception(
        self,
        proprioception: torch.Tensor,
    ) -> torch.Tensor:
        return proprioception

    def convert_rotation(
        self,
        values: np.ndarray,
        source_repr: str,
        target_repr: Optional[str],
    ) -> np.ndarray:
        actual_source_repr = source_repr
        if actual_source_repr == "auto":
            width = 1 if values.ndim == 1 else values.shape[-1]
            actual_source_repr = {
                3: "euler",
                4: "quaternion",
                6: "rotation_6d",
            }.get(int(width), "auto")
        if actual_source_repr == "euler" and target_repr == "rotation_6d":
            from x2robot_dataset_v2.processors.action.wallx_rotation_kernels import (
                euler_to_rotation_6d,
            )

            return euler_to_rotation_6d(values)
        return super().convert_rotation(values, source_repr, target_repr)

    def relative_rotation(
        self,
        rotations: np.ndarray,
        state: np.ndarray,
        target_repr: Optional[str],
    ) -> np.ndarray:
        if target_repr == "rotation_6d":
            from x2robot_dataset_v2.processors.action.wallx_rotation_kernels import (
                compute_relative_rotation_6d as compute_wallx_relative_rotation_6d,
            )

            return compute_wallx_relative_rotation_6d(rotations, state)
        return super().relative_rotation(rotations, state, target_repr)


_POLICIES = {
    NATIVE_V2: ActionNumericPolicy,
    WALLX_V1: WallXV1NumericPolicy,
}


def build_action_numeric_policy(name: str) -> ActionNumericPolicy:
    normalized = str(name).strip().lower()
    try:
        policy_cls = _POLICIES[normalized]
    except KeyError as exc:
        raise ValueError(
            "numeric_compatibility must be one of "
            f"{sorted(_POLICIES)}, got {name!r}"
        ) from exc
    return policy_cls()


__all__ = [
    "ActionNumericPolicy",
    "NATIVE_V2",
    "WALLX_V1",
    "WallXV1NumericPolicy",
    "build_action_numeric_policy",
]
