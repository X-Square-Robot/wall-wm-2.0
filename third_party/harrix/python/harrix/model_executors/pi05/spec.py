"""What the PI0.5 checkpoint is, resolved once and shared by every role.

Lived inside preprocessing.py, which made it look like preprocessing's private
business. It is not: the engine sizes its tensors from action_horizon, the
postprocessor splits the chunk by dof_config, and the serving adapter builds
its wire codec from the same keys. One object, read by all of them, is what
keeps preprocessing and postprocessing mirror images of each other rather
than two independent readings of the same training config.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np


@dataclasses.dataclass(frozen=True)
class Pi05ModelSpec:
    """Resolved PI0.5 dataset/checkpoint ABI shared by all engines."""

    dataset_config_path: str
    stats_path: str
    predict_action_keys: tuple[str, ...]
    obs_action_keys: tuple[str, ...]
    dof_config: Mapping[str, int]
    agent_pos_config: Mapping[str, int]
    action_horizon: int
    state_min: np.ndarray
    state_delta: np.ndarray
    action_min: np.ndarray
    action_delta: np.ndarray
    epilogue_params: Mapping
    pi0_postprocess: Mapping
    proprio_slice_indices: tuple[int, ...] | None
    action_slice_indices: tuple[int, ...] | None

    @classmethod
    def load(
        cls,
        dataset_config_path: str,
        *,
        norm_key: str,
        dof_config: Mapping[str, int],
        agent_pos_config: Mapping[str, int],
    ) -> "Pi05ModelSpec":
        dataset_path = os.path.abspath(dataset_config_path)
        with open(dataset_path) as file:
            raw = yaml.safe_load(file) or {}
        dataset = raw.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError(f"{dataset_path} has no top-level dataset mapping")

        processors = dataset.get("processors", {})
        action_params = processors.get("action", {}).get("params", {})
        predict_keys = tuple(action_params.get("predict_action_keys") or ())
        obs_keys = tuple(action_params.get("obs_action_keys") or ())
        if not predict_keys or not obs_keys:
            raise ValueError(
                f"{dataset_path} must define predict_action_keys and "
                "obs_action_keys"
            )

        missing_action = [key for key in predict_keys if key not in dof_config]
        missing_obs = [key for key in obs_keys if key not in agent_pos_config]
        if missing_action or missing_obs:
            raise ValueError(
                "checkpoint keys absent from task config: "
                f"predict={missing_action}, obs={missing_obs}"
            )
        ordered_dof = {key: int(dof_config[key]) for key in predict_keys}
        ordered_state = {key: int(agent_pos_config[key]) for key in obs_keys}

        normalizer = action_params.get("normalizer_config") or {}
        stats_file = normalizer.get("stats_file")
        if not stats_file:
            raise ValueError(f"{dataset_path} has no normalizer stats_file")
        stats_path = _resolve_stats_path(stats_file, dataset_path)
        with open(stats_path) as file:
            all_stats = json.load(file)
        if norm_key in all_stats:
            stats = all_stats[norm_key]
        elif all(key in all_stats for key in (*ordered_dof, *ordered_state)):
            stats = all_stats
        else:
            raise KeyError(
                f"norm_key={norm_key!r} is absent from {stats_path}; "
                f"available={list(all_stats)}"
            )
        min_key = normalizer.get("min_key", "min")
        delta_key = normalizer.get("delta_key", "delta")
        state_min, state_delta = _ordered_state_norm_arrays(
            stats,
            ordered_state,
            min_key=min_key,
            delta_key=delta_key,
        )

        epilogue = processors.get("epilogue", {}) or {}
        if epilogue.get("type") != "pi0":
            raise ValueError(
                "PI0.5 serving requires dataset.processors.epilogue.type=pi0"
            )
        epilogue_params = dict(epilogue.get("params", {}) or {})
        pi0_postprocess = dict(dataset.get("pi0_postprocess", {}) or {})
        proprio_slice_indices = pi0_postprocess.get("propri_slice_indices")
        action_slice_indices = pi0_postprocess.get("action_slice_indices")
        action_horizon = dataset.get("window", {}).get("action_horizon")
        if not action_horizon:
            action_horizon = epilogue_params.get("action_horizon")
        if not action_horizon:
            raise ValueError(f"{dataset_path} has no action_horizon")
        action_min, action_delta = _ordered_action_norm_arrays(
            stats,
            ordered_dof,
            min_key=min_key,
            delta_key=delta_key,
            action_horizon=int(action_horizon),
        )

        return cls(
            dataset_config_path=dataset_path,
            stats_path=stats_path,
            predict_action_keys=predict_keys,
            obs_action_keys=obs_keys,
            dof_config=ordered_dof,
            agent_pos_config=ordered_state,
            action_horizon=int(action_horizon),
            state_min=state_min.astype(np.float32),
            state_delta=state_delta.astype(np.float32),
            action_min=action_min.astype(np.float32),
            action_delta=action_delta.astype(np.float32),
            epilogue_params=epilogue_params,
            pi0_postprocess=pi0_postprocess,
            proprio_slice_indices=(
                tuple(int(index) for index in proprio_slice_indices)
                if proprio_slice_indices is not None
                else None
            ),
            action_slice_indices=(
                tuple(int(index) for index in action_slice_indices)
                if action_slice_indices is not None
                else None
            ),
        )


__all__ = ["Pi05ModelSpec"]
