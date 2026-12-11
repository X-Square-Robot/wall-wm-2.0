"""Checkpoint normalizer resolution shared by the Qwen-VLAct lineage."""

from __future__ import annotations

import dataclasses
import json
import os

import torch

from wall_x.data.backends.lerobot.utils import NormStats
from wall_x.model.core.action.normalizer import (
    NORM_KEY_SEP,
    V2_DEFAULT_DELTA_KEY,
    V2_DEFAULT_MIN_KEY,
    Normalizer,
    make_norm_key,
    normalizer_is_identity,
)
from wall_x.utils.constant import action_statistic_dof as default_action_statistic_dof
from harrix.utils.config_paths import resolve_config_path


def _load_norm_stats(norm_stats_path, action_key):
    with open(norm_stats_path) as file:
        norm_stats = json.load(file)

    q01 = torch.tensor(norm_stats["norm_stats"][action_key]["q01"])
    q99 = torch.tensor(norm_stats["norm_stats"][action_key]["q99"])
    return NormStats(min=q01, max=q99, delta=q99 - q01)


@dataclasses.dataclass(frozen=True)
class NormalizerBundle:
    """Resolved checkpoint normalizers shared by prepare/runtime/decode."""

    action: Normalizer
    proprio: Normalizer
    prompt_key: str
    dataset_key: str

    @classmethod
    def load(cls, config, logger) -> "NormalizerBundle":
        action, proprio = cls._load_normalizers(config, logger)
        dataset_key = cls._resolve_dataset_key(
            config,
            action,
            proprio,
            logger,
        )
        cls._log_debug(action, proprio, dataset_key, logger)
        return cls(
            action=action,
            proprio=proprio,
            prompt_key=config.norm_key,
            dataset_key=dataset_key,
        )

    @staticmethod
    def _load_normalizers(config, logger):
        checkpoint_path = config.checkpoint_path
        norm_key = config.norm_key
        norm_stats_path = os.path.join(checkpoint_path, "norm_stats.json")
        if os.path.exists(norm_stats_path):
            logger.info(
                "从ckpt路径 %s 下加载lerobot norm stats: %s",
                checkpoint_path,
                norm_stats_path,
            )
            proprio = Normalizer.from_lerobot_norm_stats(
                _load_norm_stats(norm_stats_path, "observation.state"),
                norm_key,
            )
            action = Normalizer.from_lerobot_norm_stats(
                _load_norm_stats(norm_stats_path, "action"),
                norm_key,
            )
            return action, proprio

        statistic_dof = None

        def load_action_statistic_dof():
            nonlocal statistic_dof
            if statistic_dof is not None:
                return statistic_dof
            custom_path = config.train_config.get("customized_action_statistic_dof")
            if custom_path:
                # Resolve rather than trusting the cwd, and fail loudly: silently
                # using the built-in stats normalizes against the wrong
                # distribution and still returns a plausible number.
                custom_path = resolve_config_path(
                    custom_path,
                    what="customized_action_statistic_dof",
                    relative_to=config.train_config.get("dataset_config_path"),
                )
                with open(custom_path) as file:
                    statistic_dof = json.load(file)
            else:
                statistic_dof = default_action_statistic_dof
            return statistic_dof

        if hasattr(config, "normalizer_action_path"):
            action = Normalizer.from_ckpt(config.normalizer_action_path)
        else:
            action = Normalizer(
                load_action_statistic_dof(),
                config.train_config["dof_config"],
                min_key=config.train_config.get("min_key", "min"),
                delta_key=config.train_config.get("delta_key", "delta"),
            )
        if hasattr(config, "normalizer_propri_path"):
            proprio = Normalizer.from_ckpt(config.normalizer_propri_path)
        else:
            proprio = Normalizer(
                load_action_statistic_dof(),
                config.train_config["agent_pos_config"],
                min_key=config.train_config.get("min_key", "min"),
                delta_key=config.train_config.get("delta_key", "delta"),
            )

        train_config = config.train_config
        data_config = train_config.get("data", {}) or {}
        task_config = train_config.get("task", {}) or {}
        normalizer_config = (
            data_config.get("normalizer_config")
            or train_config.get("normalizer_config")
            or {}
        )
        dataset_type = train_config.get("dataset_type") or data_config.get(
            "dataset_type"
        )
        v2_stats = normalizer_config.get(
            "customized_action_statistic_dof"
        ) or train_config.get("customized_action_statistic_dof")
        if dataset_type == "x2robot_v2" and normalizer_is_identity(action):
            if not (v2_stats and os.path.exists(v2_stats)):
                raise RuntimeError(
                    "x2robot_v2 checkpoint has an identity normalizer (legacy "
                    ".pth) but its stats file is unreachable "
                    f"(customized_action_statistic_dof={v2_stats!r}). Serving "
                    "would apply wrong normalization. Make the v2 stats file "
                    "available on this host, or re-train so the checkpoint carries "
                    "real normalizer stats in normalizer_action.pth."
                )
            from wall_x.model.core.action.normalizer import (
                create_normalizers_from_v2_stats,
            )

            bridge_config = {
                "dof_config": train_config.get("dof_config")
                or task_config.get("dof_config"),
                "agent_pos_config": train_config.get("agent_pos_config")
                or task_config.get("agent_pos_config"),
                "stats_file": v2_stats,
                "min_key": normalizer_config.get("min_key")
                or train_config.get("min_key", V2_DEFAULT_MIN_KEY),
                "delta_key": normalizer_config.get("delta_key")
                or train_config.get("delta_key", V2_DEFAULT_DELTA_KEY),
            }
            action, proprio, _ = create_normalizers_from_v2_stats(bridge_config)
            logger.info(
                "Loaded identity x2robot_v2 normalizer from stats bridge: %s",
                v2_stats,
            )
        return action, proprio

    @staticmethod
    def _resolve_dataset_key(config, action, proprio, logger):
        available_keys = sorted(set(action.min) & set(proprio.min))
        if not available_keys:
            logger.warning("[NormDebug] no available norm keys found in normalizer")
            return config.norm_key

        end_effector_type = getattr(config, "end_effector_type", None)
        if end_effector_type:
            composite = make_norm_key(config.norm_key, end_effector_type)
            if composite in available_keys:
                return composite
            logger.warning(
                "[NormDebug] composite norm key %s not found. available_keys=%s",
                composite,
                available_keys,
            )

        if config.norm_key in available_keys:
            return config.norm_key

        composite_matches = [
            key
            for key in available_keys
            if key.startswith(f"{config.norm_key}{NORM_KEY_SEP}")
        ]
        if len(composite_matches) == 1:
            return composite_matches[0]
        if len(composite_matches) > 1:
            raise RuntimeError(
                f"norm_key={config.norm_key!r} matches multiple end_effector_types "
                f"{composite_matches}; set InferConfig.end_effector_type to "
                "disambiguate."
            )

        prefix_matches = [
            key for key in available_keys if key.startswith(f"{config.norm_key}_")
        ]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        if len(available_keys) == 1:
            return available_keys[0]

        logger.warning(
            "[NormDebug] norm_key=%s not found in normalizer. available_keys=%s",
            config.norm_key,
            available_keys,
        )
        return config.norm_key

    @staticmethod
    def _log_debug(action, proprio, norm_key, logger):
        if norm_key not in action.min or norm_key not in proprio.min:
            logger.warning("[NormDebug] norm_key=%s not found in normalizer", norm_key)
            return
        logger.debug(
            "[NormDebug] norm_key=%s action(min/delta) shape=%s/%s",
            norm_key,
            tuple(action.min[norm_key].shape),
            tuple(action.delta[norm_key].shape),
        )
        logger.debug(
            "[NormDebug] propri(min/delta) shape=%s/%s",
            tuple(proprio.min[norm_key].shape),
            tuple(proprio.delta[norm_key].shape),
        )


__all__ = ["NormalizerBundle"]
