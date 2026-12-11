"""Inference-only VGA action and proprioception normalization."""

import json
from collections.abc import Mapping

import torch
import torch.nn as nn


class Normalizer(nn.Module):
    def __init__(self, minimum, delta):
        super().__init__()
        if not isinstance(minimum, Mapping) or not isinstance(delta, Mapping):
            raise TypeError("normalizer min and delta must be mappings")
        if set(minimum) != set(delta) or not minimum:
            raise ValueError(
                "normalizer min and delta keys must match and be non-empty"
            )
        tensors = {}
        for key in minimum:
            minimum_value = torch.as_tensor(minimum[key], dtype=torch.float32)
            delta_value = torch.as_tensor(delta[key], dtype=torch.float32)
            if minimum_value.shape != delta_value.shape:
                raise ValueError(f"normalizer shape mismatch for {key!r}")
            if (
                not torch.isfinite(minimum_value).all()
                or not torch.isfinite(delta_value).all()
            ):
                raise ValueError(f"normalizer contains NaN or Inf for {key!r}")
            if torch.any(delta_value <= 0):
                raise ValueError(f"normalizer delta must be positive for {key!r}")
            tensors[key] = (minimum_value, delta_value)
        self.min = nn.ParameterDict(
            {key: nn.Parameter(values[0], False) for key, values in tensors.items()}
        )
        self.delta = nn.ParameterDict(
            {key: nn.Parameter(values[1], False) for key, values in tensors.items()}
        )

    @classmethod
    def from_ckpt(cls, path, *, dataset_name):
        if not isinstance(dataset_name, str) or not dataset_name:
            raise ValueError("normalizer dataset_name must be a non-empty string")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, Mapping):
            raise TypeError("normalizer checkpoint must contain a state dict")
        minimum_key = f"min.{dataset_name}"
        delta_key = f"delta.{dataset_name}"
        missing = [key for key in (minimum_key, delta_key) if key not in state]
        if missing:
            raise KeyError(
                f"normalizer checkpoint missing dataset {dataset_name!r}: {missing}"
            )
        return cls(
            {dataset_name: state[minimum_key]},
            {dataset_name: state[delta_key]},
        )

    def _stats(self, dataset_names):
        names = [dataset_names] if isinstance(dataset_names, str) else dataset_names
        if names is None:
            raise ValueError("dataset_names is required")
        missing = sorted(set(names) - set(self.delta))
        if missing:
            raise KeyError(
                f"normalizer keys missing: {missing}; available={list(self.delta)}"
            )
        return names

    def normalize_data(self, values, dataset_names):
        names = self._stats(dataset_names)
        if len(names) != len(values):
            raise ValueError(
                f"dataset_names count {len(names)} != batch size {len(values)}"
            )
        normalized = []
        for value, name in zip(values, names):
            value = (value - self.min[name]) / self.delta[name]
            normalized.append(torch.clamp(value * 2 - 1, -1, 1))
        return torch.stack(normalized)

    def unnormalize_data(self, values, dataset_names):
        names = self._stats(dataset_names)
        if len(names) != len(values):
            raise ValueError(
                f"dataset_names count {len(names)} != batch size {len(values)}"
            )
        return torch.stack(
            [
                (value + 1) / 2 * self.delta[name] + self.min[name]
                for value, name in zip(values, names)
            ]
        )


def _vectors(stats, key_dims, min_key, delta_key, dataset_names=None):
    minimum, delta = {}, {}
    names = list(stats) if dataset_names is None else list(dataset_names)
    missing_names = sorted(set(names) - set(stats))
    if missing_names:
        raise KeyError(f"normalizer datasets missing: {missing_names}")
    for dataset_name in names:
        dataset_stats = stats[dataset_name]
        mins, deltas = [], []
        for key, dim in key_dims.items():
            candidates = (key, key.replace("master_", "follow_", 1))
            stat = next(
                (
                    dataset_stats[candidate]
                    for candidate in candidates
                    if candidate in dataset_stats
                ),
                None,
            )
            if stat is None or min_key not in stat or delta_key not in stat:
                raise KeyError(f"normalizer stats missing: {dataset_name}.{key}")
            if len(stat[min_key]) != dim or len(stat[delta_key]) != dim:
                raise ValueError(
                    f"normalizer dim mismatch: {dataset_name}.{key} expected {dim}"
                )
            mins.extend(stat[min_key])
            deltas.extend(stat[delta_key])
        minimum[dataset_name] = mins
        delta[dataset_name] = deltas
    return minimum, delta


def create_normalizers(config, dataset_names=None):
    if not isinstance(config, Mapping):
        raise TypeError("VGA normalizer config must be a mapping")
    norm_config = config.get("normalizer_config")
    if not isinstance(norm_config, Mapping):
        raise ValueError("VGA inference requires data.normalizer_config")
    path = norm_config.get("customized_action_statistic_dof")
    if not isinstance(path, str) or not path:
        raise ValueError("VGA inference requires an explicit normalizer stats file")
    with open(path, encoding="utf-8") as file:
        stats = json.load(file)
    if not isinstance(stats, Mapping) or not stats:
        raise ValueError("VGA normalizer stats must be a non-empty mapping")
    min_key = norm_config.get("min_key", "min")
    delta_key = norm_config.get("delta_key", "delta")
    if not isinstance(min_key, str) or not min_key:
        raise ValueError("VGA normalizer min_key must be a non-empty string")
    if not isinstance(delta_key, str) or not delta_key:
        raise ValueError("VGA normalizer delta_key must be a non-empty string")
    action = _vectors(stats, config["dof_config"], min_key, delta_key, dataset_names)
    proprio = _vectors(
        stats, config["agent_pos_config"], min_key, delta_key, dataset_names
    )
    return Normalizer(*action), Normalizer(*proprio)
