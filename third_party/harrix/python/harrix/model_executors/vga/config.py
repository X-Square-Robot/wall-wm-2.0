"""VGA inference configuration and training contract."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from harrix.model_executors import validation

from harrix.model_executors.vga.deployment import (
    VgaDeploymentManifest,
    load_vga_deployment_manifest,
)

_check = validation.Checks("VGA inference config")


@dataclass(frozen=True)
class TaskContract:
    dof_config: dict[str, int]
    agent_pos_config: dict[str, int]
    action_horizon: int


@dataclass(frozen=True)
class ModelContract:
    height: int
    width: int
    num_views: int
    validation: dict[str, Any] | None


@dataclass(frozen=True)
class VgaTrainContract:
    task: TaskContract
    model: ModelContract


@dataclass(frozen=True)
class SamplingSpec:
    mode: str
    steps: int


@dataclass(frozen=True)
class VgaInferenceFile:
    path: str | None
    contract: VgaTrainContract
    train_config: dict[str, Any]
    checkpoint_path: str
    model_root: str
    tokenizer_path: str
    norm_key: str
    runtime: dict[str, Any]
    video_sampling: SamplingSpec
    action_sampling: SamplingSpec
    output_video: bool
    deployment: VgaDeploymentManifest | None = None


@dataclass
class VGAInferConfig:
    """Resolved checkpoint and execution settings for the VGA family."""

    config_path: str | None = None
    #: The launch config's VGA section as the nested mapping the parser reads.
    #: Set instead of config_path when the deployment's settings are written
    #: in the serving yaml rather than a file of their own.
    inference: Any | None = None
    inference_base_dir: str | None = None
    checkpoint_path: str | None = None
    train_config_path: str | None = None
    video_mode: str | None = None
    video_sampling_steps: int | None = None
    action_mode: str | None = None
    action_sampling_steps: int | None = None
    output_video: bool | None = None
    cfg_scale: float | None = None
    seed: int | None = None
    num_frames: int | None = None
    skip_interval: int | None = None
    height: int | None = None
    width: int | None = None
    scheduler_shift: float | None = None
    sync_action_denoising: bool | None = None
    enable_cuda_graph: bool | None = None
    action_video_condition_timestep: float | None = None
    norm_key: str | None = None
    model_device: str = "cuda"
    cfg: VgaTrainContract = field(init=False, repr=False)
    train_config: dict[str, Any] = field(init=False, repr=False)
    model_root: str | None = field(init=False, default=None, repr=False)
    tokenizer_path: str | None = field(init=False, default=None, repr=False)
    deployment: VgaDeploymentManifest | None = field(
        init=False, default=None, repr=False
    )

    def __post_init__(self):
        for name in ("config_path", "train_config_path", "checkpoint_path"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be a non-empty string or None")
        if self.config_path is not None and self.train_config_path is not None:
            raise ValueError("set config_path or train_config_path, not both")
        if self.inference is not None:
            if self.config_path is not None:
                raise ValueError("set inference or config_path, not both")
            self._adopt(
                parse_vga_inference_mapping(
                    self.inference, base_dir=self.inference_base_dir or "."
                )
            )
        elif self.config_path is not None:
            protected = {
                name: getattr(self, name)
                for name in (
                    "checkpoint_path",
                    "video_mode",
                    "video_sampling_steps",
                    "action_mode",
                    "action_sampling_steps",
                    "cfg_scale",
                    "scheduler_shift",
                    "action_video_condition_timestep",
                    "norm_key",
                )
                if getattr(self, name) is not None
            }
            if protected:
                raise ValueError(
                    "config_path does not allow deployment overrides: "
                    + ", ".join(sorted(protected))
                )
            parsed = load_vga_inference_config(self.config_path)
            self.config_path = parsed.path
            self._adopt(parsed)
        else:
            self.cfg, self.train_config = load_vga_train_config(self.train_config_path)
            if self.norm_key is None:
                from x2robot_utils.constants.registry import default_dataset_type

                self.norm_key = default_dataset_type()
        if self.checkpoint_path is None:
            raise ValueError("checkpoint_path is required")

    def _adopt(self, parsed) -> None:
        """Take what the parsed deployment decided, without overriding a caller.

        Reached from both sources -- a settings file named by config_path, and
        the launch config's own section -- because the merge rule is the same
        either way: an explicit value stands, anything unset is answered here,
        and the result is validated as a whole against the manifest.
        """

        self.cfg = parsed.contract
        self.train_config = parsed.train_config
        self.train_config_path = parsed.path
        self.checkpoint_path = self.checkpoint_path or parsed.checkpoint_path
        self.model_root = parsed.model_root
        self.tokenizer_path = parsed.tokenizer_path
        self.norm_key = parsed.norm_key
        self.deployment = parsed.deployment
        for key, value in parsed.runtime.items():
            if getattr(self, key, None) is None:
                setattr(self, key, value)
        sampling = {
            "video_mode": parsed.video_sampling.mode,
            "video_sampling_steps": parsed.video_sampling.steps,
            "action_mode": parsed.action_sampling.mode,
            "action_sampling_steps": parsed.action_sampling.steps,
            "output_video": parsed.output_video,
        }
        for key, value in sampling.items():
            if getattr(self, key) is None:
                setattr(self, key, value)
        if self.deployment is not None:
            self.deployment.validate_runtime(
                num_frames=self.num_frames,
                skip_interval=self.skip_interval,
                height=self.height,
                width=self.width,
                num_views=self.cfg.model.num_views,
                cfg_scale=self.cfg_scale,
                sync_action_denoising=self.sync_action_denoising,
            )


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise ValueError(f"invalid VGA config: {path}")
    return raw


def _parse_v2_inference_config(path: Path, raw: Mapping[str, Any]) -> VgaInferenceFile:
    _check.keys(
        raw,
        {"version", "deployment", "runtime", "output", "input"},
        "root",
    )
    deployment_section = _check.section(raw, "deployment")
    runtime = _check.section(raw, "runtime")
    output = _check.section(raw, "output")
    input_config = _check.section(raw, "input")
    _check.keys(deployment_section, {"manifest"}, "deployment")
    _check.keys(
        runtime,
        {
            "num_frames",
            "skip_interval",
            "height",
            "width",
            "seed",
            "action_sampling_steps",
            "sync_action_denoising",
            "enable_cuda_graph",
        },
        "runtime",
    )
    _check.keys(output, {"video"}, "output")
    _check.keys(input_config, {"views", "prompt_template"}, "input")

    manifest_value = os.environ.get("VGA_DEPLOYMENT_MANIFEST")
    if manifest_value is None:
        manifest_value = _check.text(deployment_section, "manifest", "deployment")
    elif not manifest_value:
        raise ValueError("VGA_DEPLOYMENT_MANIFEST must not be empty")
    manifest_path = validation.resolve_path(path.parent, manifest_value)
    deployment = load_vga_deployment_manifest(manifest_path)
    views = _check.integer_mapping(input_config, "views", minimum=0)
    num_views = len(views)
    action_sampling_steps = (
        _check.integer(runtime, "action_sampling_steps", "runtime")
        if "action_sampling_steps" in runtime
        else deployment.action_sampling.steps
    )
    deployment.validate_action_sampling_steps(action_sampling_steps)
    resolved_runtime = {
        "num_frames": _check.integer(runtime, "num_frames", "runtime", minimum=2),
        "skip_interval": _check.integer(runtime, "skip_interval", "runtime"),
        "height": _check.integer(runtime, "height", "runtime"),
        "width": _check.integer(runtime, "width", "runtime"),
        "seed": _check.integer(runtime, "seed", "runtime", minimum=0),
        "sync_action_denoising": _check.boolean(runtime, "sync_action_denoising", "runtime"),
        "cfg_scale": deployment.constraints.cfg_scale,
        "scheduler_shift": deployment.action_sampling.operation_points["shift"],
        "action_video_condition_timestep": deployment.action_feature["video_timestep"],
    }
    if "enable_cuda_graph" in runtime:
        resolved_runtime["enable_cuda_graph"] = _check.boolean(
            runtime,
            "enable_cuda_graph",
            "runtime",
        )
    deployment.validate_runtime(
        num_frames=resolved_runtime["num_frames"],
        skip_interval=resolved_runtime["skip_interval"],
        height=resolved_runtime["height"],
        width=resolved_runtime["width"],
        num_views=num_views,
        cfg_scale=resolved_runtime["cfg_scale"],
        sync_action_denoising=resolved_runtime["sync_action_denoising"],
    )
    if resolved_runtime["num_frames"] % 4 != 1:
        raise ValueError("runtime.num_frames must satisfy num_frames % 4 == 1")

    action_horizon = action_horizon_for_frames(
        resolved_runtime["num_frames"], resolved_runtime["skip_interval"]
    )
    prompt_template = input_config.get("prompt_template", "{instruction}")
    if not isinstance(prompt_template, str):
        raise ValueError("input.prompt_template must be a string")
    action_options = deployment.action_options
    model_config = {
        "model_id_with_origin_paths": [
            f"{deployment.model_id}:{deployment.text_encoder}",
            f"{deployment.model_id}:{deployment.vae}",
        ],
        "enable_action": True,
        "action_transformer_dim": deployment.action_transformer_dim,
        "action_pred_type": action_options["prediction_type"],
        "separate_flow_matching": action_options["separate_flow_matching"],
        "share_state_action_encoder": action_options["share_state_action_encoder"],
        "local_alignment_pe": action_options["local_alignment_pe"],
        "state_attn": action_options["state_attn"],
        "view_as_tokens": action_options["view_as_tokens"],
        "action_video_block_mapping": list(action_options["video_block_mapping"]),
        "view_attn_block_interval": deployment.view_attention_interval,
        "height": resolved_runtime["height"],
        "width": resolved_runtime["width"],
        "num_views": num_views,
        "physical_view_ids": views,
        "prompt_template": prompt_template,
        "validation": {
            key: resolved_runtime[key]
            for key in ("num_frames", "skip_interval", "cfg_scale", "seed")
        },
    }
    train_config = {
        "task": {
            "dof_config": deployment.action_output,
            "agent_pos_config": deployment.action_state,
            "action_horizon": action_horizon,
        },
        "model": model_config,
        "data": {
            "skip_interval": resolved_runtime["skip_interval"],
            "rgb_keys": list(views),
            "lowdim_keys": ["agent_pos"],
            "normalizer_config": {
                "customized_action_statistic_dof": str(deployment.normalization.path),
                "min_key": deployment.normalization.min_key,
                "delta_key": deployment.normalization.delta_key,
            },
        },
    }
    contract = VgaTrainContract(
        task=TaskContract(
            dof_config=deployment.action_output,
            agent_pos_config=deployment.action_state,
            action_horizon=action_horizon,
        ),
        model=ModelContract(
            height=resolved_runtime["height"],
            width=resolved_runtime["width"],
            num_views=num_views,
            validation=model_config["validation"],
        ),
    )
    mode_names = {
        "flow_match_ode": "ode",
        "flow_match_restart": "restart",
        "flow_match_consistency": "consistency",
        "rcm_trigflow_restart": "rcm_trigflow",
    }
    return VgaInferenceFile(
        path=str(path),
        contract=contract,
        train_config=train_config,
        checkpoint_path=",".join(map(str, deployment.checkpoint_paths)),
        model_root=str(deployment.model_root),
        tokenizer_path=str(deployment.tokenizer_path),
        norm_key=deployment.normalization.dataset,
        runtime=resolved_runtime,
        video_sampling=SamplingSpec(
            mode_names[deployment.video_sampling.method],
            deployment.video_sampling.steps,
        ),
        action_sampling=SamplingSpec(
            mode_names[deployment.action_sampling.method],
            action_sampling_steps,
        ),
        output_video=_check.boolean(output, "video", "output"),
        deployment=deployment,
    )


def _parse_vga_inference_config(path: Path, raw: Mapping[str, Any]) -> VgaInferenceFile:
    version = raw.get("version")
    if version == 2:
        return _parse_v2_inference_config(path, raw)
    raise ValueError("VGA inference config version must be 2")


def load_vga_inference_config(path) -> VgaInferenceFile:
    path = Path(path).resolve()
    return _parse_vga_inference_config(path, _read_yaml(path))


def parse_vga_inference_mapping(raw, *, base_dir) -> VgaInferenceFile:
    """The same contract, read from the launch config's model section.

    The parser resolves the manifest against the directory of the file the
    settings came from. Given a section instead of a file, that directory is
    the checkout, so a manifest named in a serving config is repo-relative.
    """

    parsed = _parse_vga_inference_config(Path(base_dir).resolve() / "model", raw)
    # There is no file: the synthetic path above exists only so the manifest
    # resolves against the checkout. Leaving it on the result would put a
    # path that opens nothing into VGAInferConfig.train_config_path.
    return replace(parsed, path=None)


def load_vga_train_config(path):
    if path is None:
        raise ValueError("VGA inference requires train_config_path")
    path = Path(path).resolve()
    raw = _read_yaml(path)
    if raw.get("version") == 2:
        parsed = _parse_vga_inference_config(path, raw)
        return parsed.contract, parsed.train_config
    task = _check.section(raw, "task")
    model = _check.section(raw, "model")
    data = _check.section(raw, "data")

    norm_config = data.get("normalizer_config")
    if norm_config is None:
        norm_config = {}
    elif not isinstance(norm_config, Mapping):
        raise ValueError(
            "VGA inference config 'data.normalizer_config' must be a mapping"
        )
    else:
        norm_config = dict(norm_config)
    stats_path = norm_config.get("customized_action_statistic_dof")
    if stats_path is not None and (not isinstance(stats_path, str) or not stats_path):
        raise ValueError(
            "data.normalizer_config.customized_action_statistic_dof "
            "must be a non-empty string"
        )
    if stats_path is not None and not Path(stats_path).is_absolute():
        norm_config["customized_action_statistic_dof"] = str(path.parent / stats_path)
        data["normalizer_config"] = norm_config

    validation = model.get("validation")
    if validation is not None:
        if not isinstance(validation, Mapping):
            raise ValueError("model.validation must be a mapping or null")
        validation = dict(validation)

    contract = VgaTrainContract(
        task=TaskContract(
            dof_config=_check.integer_mapping(task, "dof_config"),
            agent_pos_config=_check.integer_mapping(task, "agent_pos_config"),
            action_horizon=_check.integer(task, "action_horizon", "task"),
        ),
        model=ModelContract(
            height=_check.integer(model, "height", "model"),
            width=_check.integer(model, "width", "model"),
            num_views=_check.integer(model, "num_views", "model"),
            validation=validation,
        ),
    )
    raw["data"] = data
    return contract, raw


def action_horizon_for_frames(num_frames: int, skip_interval: int) -> int:
    """Return the action time steps represented by a video window."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, int):
        raise ValueError(f"num_frames must be an integer, got {num_frames!r}")
    if isinstance(skip_interval, bool) or not isinstance(skip_interval, int):
        raise ValueError(f"skip_interval must be an integer, got {skip_interval!r}")
    if num_frames < 2:
        raise ValueError(f"num_frames must be at least 2, got {num_frames}")
    if skip_interval < 1:
        raise ValueError(f"skip_interval must be positive, got {skip_interval}")
    return (num_frames - 1) * skip_interval


def validate_vga_inference_config(model_config: Mapping[str, Any]) -> None:
    unsupported = [key for key in ("use_qwen25", "use_qwen35") if model_config.get(key)]
    if unsupported:
        raise NotImplementedError(
            f"unsupported VGA model options: {', '.join(unsupported)}"
        )


def build_vga_data_config(
    config: Mapping[str, Any] | None, task: Any
) -> dict[str, Any]:
    data_config = {
        key: value for key, value in (config or {}).items() if value is not None
    }
    data_config.update(
        dof_config=task.dof_config,
        agent_pos_config=task.agent_pos_config,
    )
    return data_config


def resolve_physical_view_ids(model_config: Mapping[str, Any]) -> dict[str, int]:
    configured = model_config.get("physical_view_ids")
    if configured is not None:
        if not isinstance(configured, Mapping) or not configured:
            raise ValueError("physical_view_ids must be a non-empty mapping")
        resolved = {}
        for key, value in configured.items():
            if not isinstance(key, str) or not key:
                raise ValueError("physical_view_ids keys must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"physical_view_ids[{key!r}] must be a non-negative integer"
                )
            resolved[key] = value
        return resolved

    return {
        "face_view": 1,
        "left_wrist_view": 0,
        "right_wrist_view": 2,
        "move1_view": 3,
        "move2_view": 4,
        "wall_view": 5,
        "top_view": 6,
        "third_view": 7,
        "side_view": 8,
        "left_side_view": 9,
        "right_side_view": 10,
        "camera_left_wrist": 11,
        "camera_right_wrist": 12,
        "global_view": 1,
        "multi_modal": 1,
    }
