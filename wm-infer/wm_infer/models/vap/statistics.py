from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch

from .normalizer import Normalizer


def _resolve_checkpoint_file(path: str | Path) -> Path:
    checkpoint = Path(path).expanduser().resolve()
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.safetensors"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"VAP checkpoint not found: {checkpoint}")
    return checkpoint


def _resolve_normalizer_key(normalizer: Any, requested: str | None) -> str:
    keys = list(getattr(normalizer, "delta", {}).keys())
    if not keys:
        raise KeyError("VAP action normalizer has no dataset keys")
    if requested is not None:
        if requested not in keys:
            raise KeyError(
                f"normalizer key {requested!r} is unavailable; available={keys}"
            )
        return requested
    if len(keys) != 1:
        raise KeyError(
            "VAP inference requires normalizer_key when statistics "
            f"contain multiple entries; available={keys}"
        )
    return keys[0]


def _build_action_normalizer(cfg: Any, requested_key: str | None) -> tuple[Any, str]:
    """Build the action normalizer from checkpoint statistics."""

    norm_cfg = cfg.data.normalizer_config or {}
    stats_file = norm_cfg.get("customized_action_statistic_dof")
    if not stats_file:
        raise ValueError(
            "data.normalizer_config.customized_action_statistic_dof is required"
        )
    stats_path = Path(stats_file).expanduser().resolve()
    if not stats_path.is_file():
        raise FileNotFoundError(f"action statistics not found: {stats_path}")

    normalizer_type = norm_cfg.get("type", "min_max")
    if normalizer_type not in (None, "min_max"):
        raise NotImplementedError(
            f"VAP requires min_max action normalization, got {normalizer_type!r}"
        )
    min_key = norm_cfg.get("min_key", "q001")
    delta_key = norm_cfg.get("delta_key", "delta_001")
    with stats_path.open("r") as handle:
        raw_stats = json.load(handle)
    if not isinstance(raw_stats, dict) or not raw_stats:
        raise TypeError("action statistics must be a non-empty mapping")

    # A catalog can contain datasets with different action schemas.
    # With an explicit key, parse only the matching dataset.
    if requested_key is None:
        if len(raw_stats) != 1:
            raise KeyError(
                "VAP inference requires normalizer_key "
                "when the statistics catalog has multiple datasets; "
                f"available={list(raw_stats)}"
            )
        selected_stats = list(raw_stats.items())
    else:
        root_key = requested_key.split("/", 1)[0]
        if root_key not in raw_stats:
            raise KeyError(
                f"normalizer key {requested_key!r} is unavailable; "
                f"available={list(raw_stats)}"
            )
        selected_stats = [(root_key, raw_stats[root_key])]

    min_by_key: dict[str, torch.Tensor] = {}
    delta_by_key: dict[str, torch.Tensor] = {}
    for dataset_name, dataset_stats in selected_stats:
        if not isinstance(dataset_stats, dict) or not dataset_stats:
            raise TypeError(f"stats[{dataset_name!r}] must be a non-empty mapping")

        children = list(dataset_stats.values())
        is_flat = any(
            isinstance(child, dict) and (min_key in child or delta_key in child)
            for child in children
        )
        variants = (
            [(str(dataset_name), dataset_stats)]
            if is_flat
            else [
                (f"{dataset_name}/{profile}", action_stats)
                for profile, action_stats in dataset_stats.items()
            ]
        )
        for norm_key, action_stats in variants:
            if not isinstance(action_stats, dict) or not action_stats:
                raise TypeError(f"stats[{norm_key!r}] must be a non-empty mapping")
            min_parts: list[np.ndarray] = []
            delta_parts: list[np.ndarray] = []
            for model_key, dimension in cfg.task.dof_config.items():
                candidates = [model_key]
                follow_key = model_key.replace("master_", "follow_", 1)
                if follow_key not in candidates:
                    candidates.append(follow_key)
                selected = next(
                    (
                        candidate
                        for candidate in candidates
                        if candidate in action_stats
                    ),
                    None,
                )
                if selected is None:
                    raise KeyError(
                        f"stats[{norm_key!r}] are missing action "
                        f"{model_key!r}; tried {candidates}"
                    )
                stat = action_stats[selected]
                if not isinstance(stat, dict):
                    raise TypeError(
                        f"stats[{norm_key!r}][{selected!r}] must be a mapping"
                    )
                width = int(dimension)
                min_values = stat.get(min_key)
                delta_values = stat.get(delta_key)
                parsed = []
                for field, values in (
                    (min_key, min_values),
                    (delta_key, delta_values),
                ):
                    try:
                        array = np.asarray(values, dtype=np.float64)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"stats[{norm_key!r}][{selected!r}][{field!r}] "
                            "must be numeric [D] or [T,D]"
                        ) from exc
                    if array.ndim not in (1, 2) or array.shape[-1] != width:
                        raise ValueError(
                            f"stats[{norm_key!r}][{selected!r}][{field!r}] "
                            f"shape {array.shape} must end in configured width {width}"
                        )
                    if not np.isfinite(array).all():
                        raise ValueError(
                            f"stats[{norm_key!r}][{selected!r}][{field!r}] "
                            "contains non-finite values"
                        )
                    parsed.append(array)
                min_parts.append(parsed[0])
                delta_parts.append(parsed[1])

            temporal_lengths = {
                part.shape[0]
                for part in (*min_parts, *delta_parts)
                if part.ndim == 2
            }
            if len(temporal_lengths) > 1:
                raise ValueError(
                    f"stats[{norm_key!r}] has inconsistent per-step lengths: "
                    f"{sorted(temporal_lengths)}"
                )
            if temporal_lengths:
                steps = temporal_lengths.pop()

                def per_step(part: np.ndarray) -> np.ndarray:
                    if part.ndim == 2:
                        return part
                    return np.broadcast_to(part[None, :], (steps, part.shape[0]))

                min_array = np.concatenate(
                    [per_step(part) for part in min_parts], axis=-1
                )
                delta_array = np.concatenate(
                    [per_step(part) for part in delta_parts], axis=-1
                )
            else:
                min_array = np.concatenate(min_parts, axis=-1)
                delta_array = np.concatenate(delta_parts, axis=-1)

            min_tensor = torch.as_tensor(min_array, dtype=torch.float32)
            delta_tensor = torch.as_tensor(delta_array, dtype=torch.float32)
            if not torch.isfinite(min_tensor).all():
                raise ValueError(
                    f"stats[{norm_key!r}] contain non-finite minima"
                )
            if not torch.isfinite(delta_tensor).all() or bool(
                (delta_tensor <= 0).any().item()
            ):
                raise ValueError(
                    f"stats[{norm_key!r}] require finite positive deltas"
                )
            min_by_key[norm_key] = min_tensor
            delta_by_key[norm_key] = delta_tensor

    normalizer_action = Normalizer.from_vectors(
        min_by_key,
        delta_by_key,
        clamp_normalized=bool(norm_cfg.get("clip", True)),
    )
    return normalizer_action, _resolve_normalizer_key(
        normalizer_action, requested_key
    )


def _validate_serving_normalizer_contract(
    cfg: Any, normalizer: Any, normalizer_key: str
) -> None:
    """Fail before model load when checkpoint stats cannot serve one AR chunk."""

    minimum_by_key = getattr(normalizer, "min", {})
    delta_by_key = getattr(normalizer, "delta", {})
    if normalizer_key not in minimum_by_key or normalizer_key not in delta_by_key:
        raise KeyError(f"normalizer tensors are unavailable for {normalizer_key!r}")
    minimum = minimum_by_key[normalizer_key]
    delta = delta_by_key[normalizer_key]
    if tuple(minimum.shape) != tuple(delta.shape):
        raise ValueError(
            f"normalizer min/delta shapes differ for {normalizer_key!r}: "
            f"{tuple(minimum.shape)} vs {tuple(delta.shape)}"
        )
    action_dim = sum(int(width) for width in cfg.task.dof_config.values())
    if minimum.ndim == 1:
        expected = (action_dim,)
    elif minimum.ndim == 2:
        expected = (
            int(cfg.model.num_interleave_chunks)
            * int(cfg.model.action_steps_per_chunk),
            action_dim,
        )
    else:
        raise ValueError(
            f"normalizer {normalizer_key!r} must be [D] or [T,D], "
            f"got {tuple(minimum.shape)}"
        )
    if tuple(minimum.shape) != expected:
        raise ValueError(
            f"normalizer {normalizer_key!r} shape {tuple(minimum.shape)} != "
            f"checkpoint contract {expected}"
        )
    if minimum.ndim == 2:
        chunk_steps = int(cfg.model.action_steps_per_chunk)
        chunks = int(cfg.model.num_interleave_chunks)
        minimum_chunks = minimum.reshape(chunks, chunk_steps, action_dim)
        delta_chunks = delta.reshape(chunks, chunk_steps, action_dim)
        if any(
            not torch.equal(minimum_chunks[0], minimum_chunks[index])
            or not torch.equal(delta_chunks[0], delta_chunks[index])
            for index in range(1, chunks)
        ):
            raise ValueError(
                f"normalizer {normalizer_key!r} has different per-chunk "
                "statistics; one-chunk AR serving cannot choose a training "
                "slot implicitly"
            )
    if not torch.isfinite(minimum).all() or not torch.isfinite(delta).all():
        raise ValueError(f"normalizer {normalizer_key!r} contains non-finite values")
    if bool((delta <= 0).any().item()):
        raise ValueError(f"normalizer {normalizer_key!r} contains non-positive deltas")

    norm_cfg = cfg.data.normalizer_config or {}
    expected_clip = bool(norm_cfg.get("clip", True))
    actual_clip = bool(getattr(normalizer, "clamp_normalized", True))
    if actual_clip != expected_clip:
        raise ValueError(
            "serving normalizer clamp differs from checkpoint config: "
            f"normalizer={actual_clip}, config={expected_clip}"
        )


def _load_matching_normalizer_state(
    normalizer: Any, state_path: str | Path, *, label: str
) -> None:
    """Load selected saved tensors only when they equal config statistics.

    ``load_state_dict(strict=True)`` alone only checks keys and shapes. A stale
    checkpoint normalizer with the same shape would otherwise silently replace
    the statistics named by ``config.yml``. Exact equality is intentional:
    both tensors are created from the same JSON values during training.

    A training checkpoint may contain a superset of robot-family normalizers
    from a heterogeneous catalog. Serving deliberately reconstructs only the
    explicit evaluation key. Unrelated saved keys are ignored, while every
    selected min/delta tensor must exist and match exactly.
    """

    state_path = Path(state_path).expanduser().resolve()
    if not state_path.is_file():
        raise FileNotFoundError(f"checkpoint {label} not found: {state_path}")
    saved_state = torch.load(state_path, map_location="cpu", weights_only=True)
    expected_state = normalizer.state_dict()
    missing = sorted(set(expected_state) - set(saved_state))
    if missing:
        raise RuntimeError(
            f"checkpoint {label} is missing config-derived statistics: "
            f"missing={missing}"
        )
    for key, expected in expected_state.items():
        observed = saved_state[key]
        if not isinstance(observed, torch.Tensor) or not isinstance(
            expected, torch.Tensor
        ):
            if observed != expected:
                raise RuntimeError(
                    f"checkpoint {label} value {key!r} differs from config"
                )
            continue
        if observed.shape != expected.shape or observed.dtype != expected.dtype:
            raise RuntimeError(
                f"checkpoint {label} tensor {key!r} differs from config: "
                f"saved={tuple(observed.shape)}/{observed.dtype}, "
                f"expected={tuple(expected.shape)}/{expected.dtype}"
            )
        if not torch.equal(observed.cpu(), expected.detach().cpu()):
            max_abs = float(
                (observed.float().cpu() - expected.detach().float().cpu())
                .abs()
                .max()
                .item()
            )
            raise RuntimeError(
                f"checkpoint {label} tensor {key!r} differs from the statistics "
                f"recorded by config.yml (max_abs_diff={max_abs:.9g})"
            )
    selected_state = {key: saved_state[key] for key in expected_state}
    normalizer.load_state_dict(selected_state, strict=True)
