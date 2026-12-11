"""Resolved VGA checkpoint and preprocessing contract."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from harrix.model_executors.vga.config import (
    action_horizon_for_frames,
    build_vga_data_config,
    resolve_physical_view_ids,
    validate_vga_inference_config,
)
from harrix.model_executors.vga.normalizer import Normalizer, create_normalizers
from harrix.model_executors import validation


def _resolved(config, training_defaults, name, default):
    """The one resolution rule: the infer config wins, else the training yaml.

    This lived twice -- here as ``_configured_integer`` and in the engine as
    ``_resolve_infer_param`` -- applying the same rule to different halves of
    the same config. Which half a field belonged to was not a decision anyone
    made; it followed from whether the value happened to be needed before or
    after the spec was built.
    """

    value = getattr(config, name, None)
    if value is not None:
        return value
    return training_defaults.get(name, default)


def _validate_sampling_contract(video_mode, action_mode, deployment):
    if deployment is None:
        if video_mode != "ode" or action_mode != "ode":
            raise ValueError(
                "sampling modes other than Video ODE + Action ODE require a "
                "deployment manifest"
            )
        return

    expected_video_mode = {
        "flow_match_ode": "ode",
        "rcm_trigflow_restart": "rcm_trigflow",
    }[deployment.video_sampling.method]
    expected_action_mode = {
        "flow_match_ode": "ode",
        "flow_match_restart": "restart",
        "flow_match_consistency": "consistency",
    }[deployment.action_sampling.method]
    if (video_mode, action_mode) != (expected_video_mode, expected_action_mode):
        raise ValueError(
            "sampling modes do not match the deployment manifest: "
            f"got Video {video_mode} + Action {action_mode}, expected "
            f"Video {expected_video_mode} + Action {expected_action_mode}"
        )


def _checkpoint_directory(checkpoint_path: str) -> str | None:
    first = checkpoint_path.split(",", 1)[0].strip()
    if not first:
        return None
    first = os.path.abspath(first)
    return first if os.path.isdir(first) else os.path.dirname(first)


def _load_normalizers(config, data_config, *, norm_key, logger):
    checkpoint_dir = (
        _checkpoint_directory(config.checkpoint_path)
        if config.deployment is None
        else None
    )
    if checkpoint_dir is not None:
        action_path = os.path.join(checkpoint_dir, "normalizer_action.pth")
        state_path = os.path.join(checkpoint_dir, "normalizer_propri.pth")
        available = (os.path.isfile(action_path), os.path.isfile(state_path))
        if any(available) and not all(available):
            missing = state_path if available[0] else action_path
            raise FileNotFoundError(
                f"incomplete VGA checkpoint normalizers; missing {missing}"
            )
        if all(available):
            logger.info("Loading VGA normalizers from %s", checkpoint_dir)
            return (
                Normalizer.from_ckpt(action_path, dataset_name=norm_key),
                Normalizer.from_ckpt(state_path, dataset_name=norm_key),
            )

    action, state = create_normalizers(
        data_config,
        dataset_names=[norm_key],
    )
    return action, state


def _parse_action_video_block_mapping(model_config):
    configured = model_config.get("action_video_block_mapping")
    if configured is None:
        return None
    if isinstance(configured, str):
        values = configured.split(",")
        if any(not value.strip() for value in values):
            raise ValueError("VGA action_video_block_mapping contains an empty index")
        try:
            configured = [int(value) for value in values]
        except ValueError as error:
            raise ValueError(
                "VGA action_video_block_mapping must contain integer indices"
            ) from error
    if not isinstance(configured, list) or not configured:
        raise ValueError("VGA action_video_block_mapping must be a non-empty list")
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in configured
    ):
        raise ValueError(
            "VGA action_video_block_mapping must contain non-negative integers"
        )
    return tuple(configured)


@dataclass(frozen=True)
class VGAModelSpec:
    """Everything this executor was built with, resolved once and frozen.

    The only object that outlives construction. ``VGAInferConfig`` is the
    unresolved input -- fields may be absent, meaning "use what the checkpoint
    was trained with" -- and it is consumed here rather than carried forward,
    so no consumer can read a half-resolved value.

    Two groups of fields, and the difference is worth keeping in mind even
    though both end up here:

    - what the checkpoint *is*: action_dim, dof_config, rgb_keys, the
      normalizers. Derived, not chosen; nobody can configure action_dim,
      it is the sum of the dof widths.
    - what this deployment *chose*: seed, sampling modes and step counts,
      device, cuda graph. Configurable, but resolved to a definite value
      here so that the engine never has to ask again.

    The engine used to resolve the second group itself, which is why the
    resolution rule existed twice and why config had to stay alive.
    """

    # what the checkpoint is
    # The checkpoint's model section as parsed. Which of these keys a stack
    # takes as constructor arguments is the engine's business, not the spec's:
    # this used to be pre-filtered here against the native stack's parameter
    # list, and then filtered again by the engine against the same list.
    model_options: Mapping[str, Any]
    model_root: str | None
    action_video_block_mapping: tuple[int, ...] | None
    height: int
    width: int
    num_views: int
    num_frames: int
    skip_interval: int
    action_horizon: int
    action_dim: int
    dof_config: Mapping[str, int]
    agent_pos_config: Mapping[str, int]
    predict_action_keys: tuple[str, ...]
    obs_action_keys: tuple[str, ...]
    rgb_keys: tuple[str, ...]
    physical_view_ids: Mapping[str, int]
    prompt_template: str
    norm_key: str
    action_normalizer: Normalizer
    state_normalizer: Normalizer

    # what this deployment chose
    video_mode: str
    video_sampling_steps: int
    action_mode: str
    action_sampling_steps: int
    cfg_scale: float
    seed: int
    scheduler_shift: float
    sync_action_denoising: bool
    enable_cuda_graph: bool
    action_video_condition_timestep: float | None
    deployment: Any
    deployment_profile_type: str
    model_device: str
    checkpoint_path: str
    tokenizer_path: str | None

    @classmethod
    def load(cls, config, *, logger) -> "VGAModelSpec":
        model_config = dict(config.train_config.get("model") or {})
        validate_vga_inference_config(model_config)
        model_options = dict(model_config)
        model_root = config.model_root
        if model_root is not None and (
            not isinstance(model_root, str) or not model_root
        ):
            raise ValueError("VGA model_root must be a non-empty string or None")
        action_video_block_mapping = _parse_action_video_block_mapping(model_config)
        contract = config.cfg
        training_defaults = contract.model.validation or {}
        data_config = build_vga_data_config(
            config.train_config.get("data"),
            contract.task,
        )

        height = validation.positive_integer(
            _resolved(config, training_defaults, "height", contract.model.height),
            "height",
        )
        width = validation.positive_integer(
            _resolved(config, training_defaults, "width", contract.model.width),
            "width",
        )
        num_views = contract.model.num_views
        if (
            isinstance(num_views, bool)
            or not isinstance(num_views, int)
            or num_views < 1
        ):
            raise ValueError("VGA num_views must be a positive integer")
        training_skip = data_config.get("skip_interval", 2)
        skip_interval = validation.positive_integer(
            _resolved(config, training_defaults, "skip_interval", training_skip),
            "skip_interval",
        )
        training_horizon = contract.task.action_horizon
        if (
            isinstance(training_horizon, bool)
            or not isinstance(training_horizon, int)
            or training_horizon < 1
        ):
            raise ValueError("VGA action_horizon must be a positive integer")
        default_frames, remainder = divmod(training_horizon, skip_interval)
        if remainder:
            raise ValueError("task.action_horizon must be divisible by skip_interval")
        num_frames = validation.positive_integer(
            _resolved(config, training_defaults, "num_frames", default_frames + 1),
            "num_frames",
        )
        action_horizon = action_horizon_for_frames(num_frames, skip_interval)
        if num_frames % 4 != 1:
            raise ValueError("num_frames must satisfy num_frames % 4 == 1")

        dof_config = dict(contract.task.dof_config)
        agent_pos_config = dict(contract.task.agent_pos_config)
        for name, dimensions in (
            ("dof_config", dof_config),
            ("agent_pos_config", agent_pos_config),
        ):
            if not dimensions:
                raise ValueError(f"VGA {name} must not be empty")
            if any(
                not isinstance(key, str)
                or not key
                or isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < 1
                for key, dimension in dimensions.items()
            ):
                raise ValueError(
                    f"VGA {name} must map non-empty keys to positive integers"
                )
        action_dim = sum(dof_config.values())
        state_dim = sum(agent_pos_config.values())
        if state_dim != action_dim:
            raise ValueError(
                "VGA agent_pos width must match action width: "
                f"{state_dim} != {action_dim}"
            )
        configured_rgb_keys = data_config.get("rgb_keys")
        if not isinstance(configured_rgb_keys, (list, tuple)) or any(
            not isinstance(key, str) or not key for key in configured_rgb_keys
        ):
            raise ValueError("VGA rgb_keys must be a list of non-empty strings")
        rgb_keys = tuple(configured_rgb_keys)
        if len(set(rgb_keys)) != len(rgb_keys):
            raise ValueError("VGA rgb_keys must not contain duplicates")
        if len(rgb_keys) != num_views:
            raise ValueError(f"VGA requires {num_views} rgb_keys, got {len(rgb_keys)}")
        physical_view_ids = resolve_physical_view_ids(model_config)
        missing_ids = [key for key in rgb_keys if key not in physical_view_ids]
        if missing_ids:
            raise ValueError(f"physical_view_ids missing cameras: {missing_ids}")

        prompt_template = model_config.get("prompt_template", "{instruction}")
        if not isinstance(prompt_template, str):
            raise TypeError("VGA prompt_template must be a string")
        try:
            marker = "__HARRIX_VGA_INSTRUCTION__"
            rendered_prompt = prompt_template.format(instruction=marker)
        except (IndexError, KeyError, ValueError, AttributeError) as error:
            raise ValueError(f"invalid VGA prompt_template: {error}") from error
        if marker not in rendered_prompt:
            raise ValueError("VGA prompt_template must include {instruction}")
        norm_key = config.norm_key
        if not isinstance(norm_key, str) or not norm_key:
            raise ValueError("VGA norm_key must be a non-empty string")
        action_normalizer, state_normalizer = _load_normalizers(
            config,
            data_config,
            norm_key=norm_key,
            logger=logger,
        )

        # ---- what this deployment chose ----
        # Moved here from the engine unchanged. The engine resolved these
        # itself, which meant config had to stay reachable at runtime and the
        # same fall-back rule was written a second time under another name.
        deployment = config.deployment
        default_steps = validation.positive_integer(
            training_defaults.get("num_inference_steps", 50),
            "num_inference_steps",
        )
        video_mode = _resolved(config, training_defaults, "video_mode", "ode")
        action_mode = _resolved(config, training_defaults, "action_mode", "ode")
        if not isinstance(video_mode, str) or video_mode not in {
            "ode",
            "rcm_trigflow",
        }:
            raise ValueError(f"unsupported video sampling mode: {video_mode!r}")
        if not isinstance(action_mode, str) or action_mode not in {
            "ode",
            "restart",
            "consistency",
        }:
            raise ValueError(f"unsupported action sampling mode: {action_mode!r}")
        _validate_sampling_contract(video_mode, action_mode, deployment)

        video_sampling_steps = validation.positive_integer(
            _resolved(config, training_defaults, "video_sampling_steps", default_steps),
            "video_sampling_steps",
        )
        action_sampling_steps = validation.positive_integer(
            _resolved(config, training_defaults, "action_sampling_steps", default_steps),
            "action_sampling_steps",
        )
        cfg_scale = validation.finite_number(
            _resolved(config, training_defaults, "cfg_scale", 1.0), "cfg_scale"
        )
        if cfg_scale != 1.0:
            raise NotImplementedError("cfg_scale must be 1.0")
        seed = validation.non_negative_integer(
            _resolved(config, training_defaults, "seed", 42), "seed"
        )
        scheduler_shift = validation.finite_number(
            _resolved(
                config,
                training_defaults,
                "scheduler_shift",
                model_options.get("scheduler_shift", 5.0),
            ),
            "scheduler_shift",
        )
        if scheduler_shift <= 0:
            raise ValueError("scheduler_shift must be positive")
        sync_action_denoising = validation.boolean(
            _resolved(
                config,
                training_defaults,
                "sync_action_denoising",
                model_options.get("sync_action_denoising", False),
            ),
            "sync_action_denoising",
        )
        enable_cuda_graph = validation.boolean(
            _resolved(config, training_defaults, "enable_cuda_graph", False),
            "enable_cuda_graph",
        )
        condition_timestep = getattr(config, "action_video_condition_timestep", None)
        if condition_timestep is not None:
            condition_timestep = validation.finite_number(
                condition_timestep, "action_video_condition_timestep"
            )
            if not 0 <= condition_timestep <= 1000:
                raise ValueError(
                    "action_video_condition_timestep must be within [0, 1000]"
                )
        if not isinstance(config.checkpoint_path, str) or not config.checkpoint_path:
            raise TypeError("checkpoint_path must be a non-empty string")
        if not isinstance(config.model_device, str) or not config.model_device:
            raise TypeError("model_device must be a non-empty string")
        if deployment is not None:
            deployment.validate_action_sampling_steps(action_sampling_steps)
            deployment.validate_runtime(
                num_frames=num_frames,
                skip_interval=skip_interval,
                height=height,
                width=width,
                num_views=num_views,
                cfg_scale=cfg_scale,
                sync_action_denoising=sync_action_denoising,
            )
            deployment.verify_files(full_hash=True)

        return cls(
            model_options=model_options,
            model_root=model_root,
            action_video_block_mapping=action_video_block_mapping,
            height=height,
            width=width,
            num_views=num_views,
            num_frames=num_frames,
            skip_interval=skip_interval,
            action_horizon=action_horizon,
            action_dim=action_dim,
            dof_config=dof_config,
            agent_pos_config=agent_pos_config,
            predict_action_keys=tuple(dof_config),
            obs_action_keys=tuple(agent_pos_config),
            rgb_keys=rgb_keys,
            physical_view_ids=physical_view_ids,
            prompt_template=prompt_template,
            norm_key=norm_key,
            action_normalizer=action_normalizer,
            state_normalizer=state_normalizer,
            video_mode=video_mode,
            video_sampling_steps=video_sampling_steps,
            action_mode=action_mode,
            action_sampling_steps=action_sampling_steps,
            cfg_scale=cfg_scale,
            seed=seed,
            scheduler_shift=scheduler_shift,
            sync_action_denoising=sync_action_denoising,
            enable_cuda_graph=enable_cuda_graph,
            action_video_condition_timestep=condition_timestep,
            deployment=deployment,
            deployment_profile_type=(
                "teacher_ode" if deployment is None else deployment.profile_type
            ),
            model_device=config.model_device,
            checkpoint_path=config.checkpoint_path,
            tokenizer_path=config.tokenizer_path,
        )


__all__ = ["VGAModelSpec"]
