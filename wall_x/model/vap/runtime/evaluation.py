"""Streaming metrics for VAP open-loop action evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch


def _as_numpy(value: np.ndarray | torch.Tensor, *, dtype=None) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _mean_or_none(total: float, weight: float) -> float | None:
    return float(total / weight) if weight > 0 else None


@dataclass
class MaskedL1Accumulator:
    """Accumulate element-weighted normalized L1 without retaining episodes."""

    sum_abs_error: float = 0.0
    valid_weight: float = 0.0
    per_dim_sum: np.ndarray | None = None
    per_dim_weight: np.ndarray | None = None
    per_chunk: dict[int, list[float]] = field(default_factory=dict)

    def update(
        self,
        predicted: np.ndarray | torch.Tensor,
        target: np.ndarray | torch.Tensor,
        dof_mask: np.ndarray | torch.Tensor,
        chunk_indices: np.ndarray | torch.Tensor,
    ) -> None:
        predicted_np = _as_numpy(predicted, dtype=np.float64)
        target_np = _as_numpy(target, dtype=np.float64)
        mask_np = _as_numpy(dof_mask, dtype=np.float64)
        chunk_np = _as_numpy(chunk_indices, dtype=np.int64)
        if predicted_np.ndim != 2:
            raise ValueError(
                f"action metrics require [T,D], got {predicted_np.shape}"
            )
        if target_np.shape != predicted_np.shape or mask_np.shape != predicted_np.shape:
            raise ValueError(
                "predicted/target/dof_mask must have identical [T,D] shapes; "
                f"got {predicted_np.shape}, {target_np.shape}, {mask_np.shape}"
            )
        if chunk_np.shape != (predicted_np.shape[0],):
            raise ValueError(
                f"chunk_indices must be [T], got {chunk_np.shape} for T={predicted_np.shape[0]}"
            )
        if np.any(mask_np < 0):
            raise ValueError("dof_mask contains negative weights")
        valid = mask_np > 0
        if not np.all(np.isfinite(predicted_np[valid])):
            raise ValueError("predicted actions contain non-finite valid values")
        if not np.all(np.isfinite(target_np[valid])):
            raise ValueError("target actions contain non-finite valid values")

        weighted_error = np.abs(predicted_np - target_np) * mask_np
        dim_sum = weighted_error.sum(axis=0)
        dim_weight = mask_np.sum(axis=0)
        if self.per_dim_sum is None:
            self.per_dim_sum = np.zeros_like(dim_sum)
            self.per_dim_weight = np.zeros_like(dim_weight)
        if self.per_dim_sum.shape != dim_sum.shape:
            raise ValueError(
                f"action dimension changed from {self.per_dim_sum.size} to {dim_sum.size}"
            )
        self.sum_abs_error += float(weighted_error.sum())
        self.valid_weight += float(mask_np.sum())
        self.per_dim_sum += dim_sum
        assert self.per_dim_weight is not None
        self.per_dim_weight += dim_weight
        for chunk_index in np.unique(chunk_np):
            rows = chunk_np == chunk_index
            values = self.per_chunk.setdefault(int(chunk_index), [0.0, 0.0])
            values[0] += float(weighted_error[rows].sum())
            values[1] += float(mask_np[rows].sum())

    def merge(self, other: "MaskedL1Accumulator") -> None:
        if other.per_dim_sum is None:
            return
        if self.per_dim_sum is None:
            self.per_dim_sum = np.zeros_like(other.per_dim_sum)
            self.per_dim_weight = np.zeros_like(other.per_dim_weight)
        if self.per_dim_sum.shape != other.per_dim_sum.shape:
            raise ValueError("cannot merge accumulators with different action dimensions")
        self.sum_abs_error += other.sum_abs_error
        self.valid_weight += other.valid_weight
        self.per_dim_sum += other.per_dim_sum
        assert self.per_dim_weight is not None and other.per_dim_weight is not None
        self.per_dim_weight += other.per_dim_weight
        for chunk_index, (total, weight) in other.per_chunk.items():
            values = self.per_chunk.setdefault(int(chunk_index), [0.0, 0.0])
            values[0] += float(total)
            values[1] += float(weight)

    def state_dict(self) -> dict[str, Any]:
        return {
            "sum_abs_error": self.sum_abs_error,
            "valid_weight": self.valid_weight,
            "per_dim_sum": (
                None if self.per_dim_sum is None else self.per_dim_sum.tolist()
            ),
            "per_dim_weight": (
                None if self.per_dim_weight is None else self.per_dim_weight.tolist()
            ),
            "per_chunk": {
                str(index): {"sum_abs_error": values[0], "valid_weight": values[1]}
                for index, values in sorted(self.per_chunk.items())
            },
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "MaskedL1Accumulator":
        per_dim_sum = state.get("per_dim_sum")
        per_dim_weight = state.get("per_dim_weight")
        if (per_dim_sum is None) != (per_dim_weight is None):
            raise ValueError("incomplete per-dimension accumulator state")
        accumulator = cls(
            sum_abs_error=float(state.get("sum_abs_error", 0.0)),
            valid_weight=float(state.get("valid_weight", 0.0)),
            per_dim_sum=(
                None if per_dim_sum is None else np.asarray(per_dim_sum, dtype=np.float64)
            ),
            per_dim_weight=(
                None
                if per_dim_weight is None
                else np.asarray(per_dim_weight, dtype=np.float64)
            ),
        )
        for raw_index, values in dict(state.get("per_chunk", {})).items():
            accumulator.per_chunk[int(raw_index)] = [
                float(values["sum_abs_error"]),
                float(values["valid_weight"]),
            ]
        return accumulator

    def metrics(self, dof_config: Mapping[str, int] | None = None) -> dict[str, Any]:
        chunk0 = self.per_chunk.get(0, (0.0, 0.0))
        rollout_total = sum(v[0] for k, v in self.per_chunk.items() if k > 0)
        rollout_weight = sum(v[1] for k, v in self.per_chunk.items() if k > 0)
        result: dict[str, Any] = {
            "l1_norm": _mean_or_none(self.sum_abs_error, self.valid_weight),
            "first_a0_l1_norm": _mean_or_none(chunk0[0], chunk0[1]),
            "rollout_l1_norm": _mean_or_none(rollout_total, rollout_weight),
            "valid_values": self.valid_weight,
        }
        result["per_chunk"] = {
            str(index): {
                "l1_norm": _mean_or_none(values[0], values[1]),
                "valid_values": values[1],
            }
            for index, values in sorted(self.per_chunk.items())
        }
        if self.per_dim_sum is not None:
            assert self.per_dim_weight is not None
            result["per_dimension_l1_norm"] = [
                _mean_or_none(total, weight)
                for total, weight in zip(self.per_dim_sum, self.per_dim_weight)
            ]
        if dof_config is not None and self.per_dim_sum is not None:
            groups: dict[str, Any] = {}
            offset = 0
            for name, raw_width in dict(dof_config).items():
                width = int(raw_width)
                end = offset + width
                if end > self.per_dim_sum.size:
                    raise ValueError(
                        f"dof_config exceeds action dimension at {name}: {end}"
                    )
                total = float(self.per_dim_sum[offset:end].sum())
                weight = float(self.per_dim_weight[offset:end].sum())
                groups[name] = {
                    "l1_norm": _mean_or_none(total, weight),
                    "valid_values": weight,
                }
                offset = end
            if offset != self.per_dim_sum.size:
                raise ValueError(
                    f"dof_config width {offset} != action dimension {self.per_dim_sum.size}"
                )
            result["per_dof_group"] = groups
        return result


__all__ = ["MaskedL1Accumulator"]
