"""Shared helpers for proprioception state string formatting."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

import numpy as np


def normalize_state_string_keep_dims_by_dataset(value: Any) -> Dict[str, List[int]]:
    """Validate and normalize dataset-specific state string keep-dim config."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            "epilogue.params.state_string_keep_dims_by_dataset must be a mapping "
            f"from dataset_name to a list of dimension indices; got {value!r}"
        )

    normalized: Dict[str, List[int]] = {}
    for dataset_name, dims in value.items():
        if not isinstance(dataset_name, str):
            raise ValueError(
                "epilogue.params.state_string_keep_dims_by_dataset keys must be "
                f"dataset_name strings; got {dataset_name!r}"
            )
        if not isinstance(dims, (list, tuple)):
            raise ValueError(
                "epilogue.params.state_string_keep_dims_by_dataset values must "
                f"be lists of integer dimensions; got {dims!r} for {dataset_name!r}"
            )
        normalized_dims: List[int] = []
        for dim in dims:
            if not isinstance(dim, int):
                raise ValueError(
                    "epilogue.params.state_string_keep_dims_by_dataset values "
                    f"must contain integer dimensions; got {dim!r} for "
                    f"{dataset_name!r}"
                )
            if dim < 0:
                raise ValueError(
                    "epilogue.params.state_string_keep_dims_by_dataset dimensions "
                    f"must be non-negative; got {dim} for {dataset_name!r}"
                )
            normalized_dims.append(dim)
        normalized[dataset_name] = normalized_dims
    return normalized


def format_state_string(
    discretized_row: np.ndarray,
    valid_mask_row: np.ndarray,
    dataset_name: str,
    keep_dims_by_dataset: Mapping[str, List[int]],
) -> str:
    """Format a discretized proprioception row as a state string.

    Datasets absent from ``keep_dims_by_dataset`` keep the legacy compact
    representation: only valid dimensions are emitted.  Configured datasets
    emit the full state width, with unkept or invalid dimensions set to -1.
    """
    keep_dims = keep_dims_by_dataset.get(dataset_name)
    if keep_dims is None:
        return " ".join(str(v) for v in discretized_row[valid_mask_row])

    width = int(discretized_row.shape[0])
    invalid_dims = [dim for dim in keep_dims if dim >= width]
    if invalid_dims:
        raise ValueError(
            "state_string_keep_dims_by_dataset contains out-of-range dimensions "
            f"for dataset {dataset_name!r}: {invalid_dims}; state width is {width}"
        )

    output = np.full(width, -1, dtype=discretized_row.dtype)
    for dim in keep_dims:
        if valid_mask_row[dim]:
            output[dim] = discretized_row[dim]
    return " ".join(str(v) for v in output)
