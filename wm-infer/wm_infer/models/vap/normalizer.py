import torch
import torch.nn as nn


class Normalizer(nn.Module):
    @classmethod
    def from_vectors(cls, min_by_key, delta_by_key, clamp_normalized=True):
        """Build from each dataset's per-dimension [D] or per-step [T, D] minima and deltas."""
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)

        instance.min = nn.ParameterDict()
        instance.delta = nn.ParameterDict()
        instance.min_key = "min"
        instance.delta_key = "delta"
        instance.clamp_normalized = bool(clamp_normalized)

        for name, vec in min_by_key.items():
            instance.min[name] = nn.Parameter(
                torch.as_tensor(vec, dtype=torch.float32), requires_grad=False
            )
        for name, vec in delta_by_key.items():
            instance.delta[name] = nn.Parameter(
                torch.as_tensor(vec, dtype=torch.float32), requires_grad=False
            )

        return instance

    @staticmethod
    def _align_stats_to_value(stat, value, dataset_name):
        """Select per-dimension or per-step statistics for the requested action window."""

        if stat.ndim == 1:
            if value.shape[-1] != stat.shape[-1]:
                raise ValueError(
                    f"normalizer {dataset_name!r} width {stat.shape[-1]} != "
                    f"value width {value.shape[-1]}"
                )
            return stat
        if stat.ndim != 2:
            raise ValueError(
                f"normalizer {dataset_name!r} stats must be [D] or [T,D], "
                f"got {tuple(stat.shape)}"
            )
        if value.ndim < 2:
            raise ValueError(
                f"per-step normalizer {dataset_name!r} requires [...,T,D], "
                f"got {tuple(value.shape)}"
            )
        if value.shape[-1] != stat.shape[-1]:
            raise ValueError(
                f"normalizer {dataset_name!r} width {stat.shape[-1]} != "
                f"value width {value.shape[-1]}"
            )
        value_steps = int(value.shape[-2])
        stat_steps = int(stat.shape[0])
        if value_steps == stat_steps:
            return stat
        # A two-chunk checkpoint stores identical statistics for both chunks.
        if value_steps > 0 and stat_steps == 2 * value_steps:
            return stat[:value_steps]
        raise ValueError(
            f"normalizer {dataset_name!r} time length {stat_steps} cannot align "
            f"to value time length {value_steps}"
        )

    def normalize_data(self, xs, dataset_names):
        new_xs = []
        dataset_names = [name for name in dataset_names if name != "x2_multimodal"]
        for x, dataset_name in zip(xs, dataset_names):
            minimum = self._align_stats_to_value(
                self.min[dataset_name], x, dataset_name
            )
            delta = self._align_stats_to_value(
                self.delta[dataset_name], x, dataset_name
            )
            x = (x - minimum) / delta
            x = x * 2 - 1
            if getattr(self, "clamp_normalized", True):
                x = torch.clamp(x, -1, 1)
            new_xs.append(x)
        new_xs = torch.stack(new_xs)
        return new_xs

    def unnormalize_data(self, xs, dataset_names, dof_mask=None):
        new_xs = []
        dataset_names = [name for name in dataset_names if name != "x2_multimodal"]
        dof_mask = dof_mask if dof_mask is not None else [None] * len(xs)
        for x, dataset_name, mask in zip(xs, dataset_names, dof_mask):
            x = (x + 1) / 2
            action_space_delta = self._align_stats_to_value(
                self.delta[dataset_name], x, dataset_name
            )
            action_space_min = self._align_stats_to_value(
                self.min[dataset_name], x, dataset_name
            )
            if mask is not None:
                mask = mask.reshape(-1, mask.shape[-1]).bool()[0]
                action_space_delta = action_space_delta[..., mask]
                action_space_min = action_space_min[..., mask]
            x = x * action_space_delta + action_space_min
            new_xs.append(x)
        new_xs = torch.stack(new_xs)
        return new_xs

