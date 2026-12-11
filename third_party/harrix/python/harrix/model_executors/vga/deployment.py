"""Strict deployment contracts for VGA checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from harrix.model_executors import validation

from harrix.model_executors.vga.contract import resolve_action_prediction_type


_check = validation.Checks("VGA deployment manifest")


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sampling_paths(
    value: Mapping[str, Any], key: str, name: str
) -> dict[int, dict[str, tuple[float, ...]]]:
    raw = _check.mapping(value, key, name)
    result = {}
    for raw_steps, raw_path in raw.items():
        if isinstance(raw_steps, bool):
            raise ValueError(f"{name}.{key} keys must be positive integers")
        try:
            steps = int(raw_steps)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}.{key} keys must be positive integers") from error
        if steps < 1 or str(steps) != str(raw_steps):
            raise ValueError(f"{name}.{key} keys must be positive integers")
        if steps in result:
            raise ValueError(f"{name}.{key} contains duplicate step {steps}")
        if not isinstance(raw_path, Mapping):
            raise ValueError(f"{name}.{key}.{steps} must be a mapping")
        raw_path = dict(raw_path)
        path_name = f"{name}.{key}.{steps}"
        _check.keys(raw_path, {"timesteps", "sigmas"}, path_name)
        timesteps = _check.number_list(raw_path, "timesteps", path_name)
        sigmas = _check.number_list(raw_path, "sigmas", path_name)
        if len(timesteps) != steps or len(sigmas) != steps:
            raise ValueError(f"{path_name} must contain {steps} points")
        if not all(math.isfinite(item) for item in (*timesteps, *sigmas)):
            raise ValueError(f"{path_name} contains non-finite values")
        if any(left <= right for left, right in zip(timesteps, timesteps[1:])):
            raise ValueError(f"{path_name}.timesteps must be strictly decreasing")
        if any(left <= right for left, right in zip(sigmas, sigmas[1:])):
            raise ValueError(f"{path_name}.sigmas must be strictly decreasing")
        if not math.isclose(sigmas[0], 1.0) or not all(
            0.0 < sigma <= 1.0 for sigma in sigmas
        ):
            raise ValueError(f"{path_name}.sigmas must start at 1 and stay in (0, 1]")
        result[steps] = {"timesteps": timesteps, "sigmas": sigmas}
    if not result:
        raise ValueError(f"{name}.{key} must not be empty")
    return dict(sorted(result.items()))


@dataclass(frozen=True)
class DeploymentArtifact:
    role: str
    path: Path
    size_bytes: int
    sha256: str
    required_prefix: str

    def verify(self, *, full_hash: bool) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"VGA deployment artifact not found: {self.path}")
        actual_size = self.path.stat().st_size
        if actual_size != self.size_bytes:
            raise ValueError(
                f"VGA artifact size mismatch for {self.path}: "
                f"{actual_size} != {self.size_bytes}"
            )
        if not _has_safetensors_prefix(self.path, self.required_prefix):
            raise ValueError(
                f"VGA artifact {self.path} has no '{self.required_prefix}' tensors"
            )
        if full_hash:
            actual_hash = _file_sha256(self.path)
            if actual_hash != self.sha256:
                raise ValueError(
                    f"VGA artifact SHA-256 mismatch for {self.path}: "
                    f"{actual_hash} != {self.sha256}"
                )


@dataclass(frozen=True)
class NormalizationArtifact:
    path: Path
    dataset: str
    min_key: str
    delta_key: str
    size_bytes: int
    sha256: str

    def verify(self, *, full_hash: bool) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"VGA normalization file not found: {self.path}")
        actual_size = self.path.stat().st_size
        if actual_size != self.size_bytes:
            raise ValueError(
                f"VGA normalization size mismatch for {self.path}: "
                f"{actual_size} != {self.size_bytes}"
            )
        if full_hash:
            actual_hash = _file_sha256(self.path)
            if actual_hash != self.sha256:
                raise ValueError(
                    f"VGA normalization SHA-256 mismatch for {self.path}: "
                    f"{actual_hash} != {self.sha256}"
                )


@dataclass(frozen=True)
class DeploymentSampling:
    method: str
    prediction_type: str
    operation_points: dict[str, Any]

    @property
    def steps(self) -> int:
        return int(self.operation_points["steps"])

    @property
    def allowed_steps(self) -> tuple[int, ...]:
        if "paths" in self.operation_points:
            return tuple(self.operation_points["paths"])
        return tuple(self.operation_points.get("allowed_steps", (self.steps,)))

    def path_for_steps(self, steps: int) -> dict[str, tuple[float, ...]]:
        paths = self.operation_points.get("paths")
        if paths is None or steps not in paths:
            raise ValueError(f"{self.method} has no {steps}-step path")
        return paths[steps]


@dataclass(frozen=True)
class DeploymentConstraints:
    num_frames: tuple[int, ...]
    skip_interval: int
    height: int
    width: int
    num_views: int
    max_batch_size: int
    cfg_scale: float
    sync_action_denoising: tuple[bool, ...]


@dataclass(frozen=True)
class VgaDeploymentManifest:
    path: Path
    profile_id: str
    profile_type: str
    model_id: str
    model_root: Path
    text_encoder: str
    vae: str
    tokenizer: str
    conditioning: str
    view_attention_interval: int
    action_transformer_dim: int
    action_output: dict[str, int]
    action_state: dict[str, int]
    action_options: dict[str, Any]
    checkpoints: dict[str, DeploymentArtifact]
    normalization: NormalizationArtifact
    video_sampling: DeploymentSampling
    action_sampling: DeploymentSampling
    action_feature: dict[str, Any]
    constraints: DeploymentConstraints

    @property
    def text_encoder_path(self) -> Path:
        return self.model_root / self.model_id / self.text_encoder

    @property
    def vae_path(self) -> Path:
        return self.model_root / self.model_id / self.vae

    @property
    def tokenizer_path(self) -> Path:
        return validation.resolve_path(self.model_root, self.tokenizer)

    @property
    def checkpoint_paths(self) -> tuple[Path, ...]:
        names = (
            ("video", "action")
            if self.profile_type == "teacher_ode"
            else ("video_student", "video_teacher", "action")
        )
        return tuple(self.checkpoints[name].path for name in names)

    def validate_runtime(
        self,
        *,
        num_frames: int,
        skip_interval: int,
        height: int,
        width: int,
        num_views: int,
        batch_size: int = 1,
        cfg_scale: float,
        sync_action_denoising: bool,
    ) -> None:
        checks = {
            "num_frames": (num_frames, self.constraints.num_frames),
            "skip_interval": (skip_interval, (self.constraints.skip_interval,)),
            "height": (height, (self.constraints.height,)),
            "width": (width, (self.constraints.width,)),
            "num_views": (num_views, (self.constraints.num_views,)),
            "sync_action_denoising": (
                sync_action_denoising,
                self.constraints.sync_action_denoising,
            ),
        }
        for name, (actual, supported) in checks.items():
            if actual not in supported:
                raise ValueError(
                    f"{name}={actual!r} is not supported by deployment "
                    f"{self.profile_id}; expected one of {list(supported)}"
                )
        if batch_size > self.constraints.max_batch_size:
            raise ValueError(
                f"batch_size={batch_size} exceeds deployment limit "
                f"{self.constraints.max_batch_size}"
            )
        if cfg_scale != self.constraints.cfg_scale:
            raise ValueError(
                f"cfg_scale={cfg_scale} does not match deployment contract "
                f"{self.constraints.cfg_scale}"
            )

    def validate_action_sampling_steps(self, steps: int) -> None:
        if steps not in self.action_sampling.allowed_steps:
            raise ValueError(
                f"action_sampling_steps={steps} is not supported by deployment "
                f"{self.profile_id}; expected one of "
                f"{list(self.action_sampling.allowed_steps)}"
            )

    def verify_files(self, *, full_hash: bool = True) -> None:
        for path in (self.text_encoder_path, self.vae_path):
            if not path.is_file():
                raise FileNotFoundError(f"VGA base-model artifact not found: {path}")
        if not self.tokenizer_path.is_dir():
            raise FileNotFoundError(
                f"VGA tokenizer directory not found: {self.tokenizer_path}"
            )
        for artifact in self.checkpoints.values():
            artifact.verify(full_hash=full_hash)
        self.normalization.verify(full_hash=full_hash)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_safetensors_prefix(path: Path, prefix: str) -> bool:
    with path.open("rb") as file:
        header_size = int.from_bytes(file.read(8), "little")
        if not 0 < header_size <= 256 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header size in {path}")
        header = json.loads(file.read(header_size))
    return any(key != "__metadata__" and key.startswith(prefix) for key in header)


def _artifact(
    manifest_dir: Path, raw: Mapping[str, Any], name: str
) -> DeploymentArtifact:
    _check.keys(
        raw,
        {"role", "path", "format", "required_prefix", "size_bytes", "sha256"},
        name,
    )
    if _check.text(raw, "format", name) != "safetensors":
        raise ValueError(f"{name}.format must be 'safetensors'")
    sha256 = _check.text(raw, "sha256", name)
    if not _SHA256.fullmatch(sha256):
        raise ValueError(f"{name}.sha256 must be 64 lowercase hex characters")
    return DeploymentArtifact(
        role=_check.text(raw, "role", name),
        path=validation.resolve_path(manifest_dir, _check.text(raw, "path", name)),
        size_bytes=_check.integer(raw, "size_bytes", name),
        sha256=sha256,
        required_prefix=_check.text(raw, "required_prefix", name),
    )


def _sampling(raw: Mapping[str, Any], name: str) -> DeploymentSampling:
    _check.keys(raw, {"method", "prediction_type", "operation_points"}, name)
    method = _check.text(raw, "method", name)
    prediction_type = _check.text(raw, "prediction_type", name)
    points = _check.mapping(raw, "operation_points", name)
    if method == "flow_match_ode":
        _check.keys(
            points,
            {
                "type",
                "steps",
                "num_train_timesteps",
                "sigma_min",
                "sigma_max",
                "shift",
                "extra_one_step",
            },
            f"{name}.operation_points",
        )
        if _check.text(points, "type", f"{name}.operation_points") != "scheduler_grid":
            raise ValueError(f"{name}.operation_points.type must be scheduler_grid")
        parsed = {
            "type": "scheduler_grid",
            "steps": _check.integer(points, "steps", f"{name}.operation_points"),
            "num_train_timesteps": _check.integer(
                points, "num_train_timesteps", f"{name}.operation_points"
            ),
            "sigma_min": _check.number(points, "sigma_min", f"{name}.operation_points"),
            "sigma_max": _check.number(points, "sigma_max", f"{name}.operation_points"),
            "shift": _check.number(points, "shift", f"{name}.operation_points"),
            "extra_one_step": _check.boolean(
                points, "extra_one_step", f"{name}.operation_points"
            ),
        }
    elif method == "rcm_trigflow_restart":
        _check.keys(
            points,
            {
                "type",
                "steps",
                "sigma_max",
                "mid_t",
                "sigma_data",
                "timestep_scale",
                "restart_seed_offset",
            },
            f"{name}.operation_points",
        )
        if _check.text(points, "type", f"{name}.operation_points") != "trigflow_schedule":
            raise ValueError(f"{name}.operation_points.type must be trigflow_schedule")
        steps = _check.integer(points, "steps", f"{name}.operation_points")
        mid_t = _check.number_list(points, "mid_t", f"{name}.operation_points")
        if len(mid_t) != steps - 1:
            raise ValueError(
                f"{name}.operation_points.mid_t must have steps - 1 values"
            )
        parsed = {
            "type": "trigflow_schedule",
            "steps": steps,
            "sigma_max": _check.number(points, "sigma_max", f"{name}.operation_points"),
            "mid_t": mid_t,
            "sigma_data": _check.number(points, "sigma_data", f"{name}.operation_points"),
            "timestep_scale": _check.number(
                points, "timestep_scale", f"{name}.operation_points"
            ),
            "restart_seed_offset": _check.integer(
                points,
                "restart_seed_offset",
                f"{name}.operation_points",
                minimum=0,
            ),
        }
    elif method == "flow_match_restart":
        _check.keys(
            points,
            {
                "type",
                "steps",
                "allowed_steps",
                "timesteps",
                "num_train_timesteps",
                "sigma_min",
                "sigma_max",
                "shift",
                "extra_one_step",
                "restart_seed_offset",
            },
            f"{name}.operation_points",
        )
        if _check.text(points, "type", f"{name}.operation_points") != "restart_schedule":
            raise ValueError(f"{name}.operation_points.type must be restart_schedule")
        steps = _check.integer(points, "steps", f"{name}.operation_points")
        allowed_steps = _check.integer_list(
            points, "allowed_steps", f"{name}.operation_points"
        )
        timesteps = _check.number_list(points, "timesteps", f"{name}.operation_points")
        if tuple(sorted(allowed_steps)) != allowed_steps:
            raise ValueError(
                f"{name}.operation_points.allowed_steps must be increasing"
            )
        if steps not in allowed_steps or max(allowed_steps) > len(timesteps):
            raise ValueError(
                f"{name}.operation_points steps are outside the restart schedule"
            )
        if any(left <= right for left, right in zip(timesteps, timesteps[1:])):
            raise ValueError(
                f"{name}.operation_points.timesteps must be strictly decreasing"
            )
        parsed = {
            "type": "restart_schedule",
            "steps": steps,
            "allowed_steps": allowed_steps,
            "timesteps": timesteps,
            "num_train_timesteps": _check.integer(
                points, "num_train_timesteps", f"{name}.operation_points"
            ),
            "sigma_min": _check.number(points, "sigma_min", f"{name}.operation_points"),
            "sigma_max": _check.number(points, "sigma_max", f"{name}.operation_points"),
            "shift": _check.number(points, "shift", f"{name}.operation_points"),
            "extra_one_step": _check.boolean(
                points, "extra_one_step", f"{name}.operation_points"
            ),
            "restart_seed_offset": _check.integer(
                points,
                "restart_seed_offset",
                f"{name}.operation_points",
                minimum=0,
            ),
        }
    elif method == "flow_match_consistency":
        _check.keys(
            points,
            {
                "type",
                "steps",
                "paths",
                "num_train_timesteps",
                "sigma_min",
                "sigma_max",
                "shift",
                "extra_one_step",
                "renoise_seed_offset",
                "time_grid_sha256",
            },
            f"{name}.operation_points",
        )
        if _check.text(points, "type", f"{name}.operation_points") != "consistency_paths":
            raise ValueError(f"{name}.operation_points.type must be consistency_paths")
        steps = _check.integer(points, "steps", f"{name}.operation_points")
        paths = _sampling_paths(points, "paths", f"{name}.operation_points")
        if steps not in paths:
            raise ValueError(
                f"{name}.operation_points.steps must select a declared path"
            )
        num_train_timesteps = _check.integer(
            points, "num_train_timesteps", f"{name}.operation_points"
        )
        for path in paths.values():
            if not math.isclose(path["timesteps"][0], num_train_timesteps):
                raise ValueError(
                    f"{name}.operation_points paths must start at num_train_timesteps"
                )
            if not all(
                0.0 < timestep <= num_train_timesteps for timestep in path["timesteps"]
            ):
                raise ValueError(
                    f"{name}.operation_points timesteps are outside the training grid"
                )
        time_grid_sha256 = _check.text(points, "time_grid_sha256", f"{name}.operation_points")
        if not _SHA256.fullmatch(time_grid_sha256):
            raise ValueError(
                f"{name}.operation_points.time_grid_sha256 must be "
                "64 lowercase hex characters"
            )
        parsed = {
            "type": "consistency_paths",
            "steps": steps,
            "paths": paths,
            "num_train_timesteps": num_train_timesteps,
            "sigma_min": _check.number(points, "sigma_min", f"{name}.operation_points"),
            "sigma_max": _check.number(points, "sigma_max", f"{name}.operation_points"),
            "shift": _check.number(points, "shift", f"{name}.operation_points"),
            "extra_one_step": _check.boolean(
                points, "extra_one_step", f"{name}.operation_points"
            ),
            "renoise_seed_offset": _check.integer(
                points,
                "renoise_seed_offset",
                f"{name}.operation_points",
                minimum=0,
            ),
            "time_grid_sha256": time_grid_sha256,
        }
    else:
        raise ValueError(f"unsupported {name}.method: {method!r}")
    return DeploymentSampling(method, prediction_type, parsed)


def load_vga_deployment_manifest(path) -> VgaDeploymentManifest:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, Mapping):
        raise ValueError(f"invalid VGA deployment manifest: {path}")
    raw = dict(raw)
    _check.keys(
        raw,
        {
            "schema",
            "schema_version",
            "profile",
            "model",
            "action",
            "checkpoints",
            "normalization",
            "sampling",
            "coupling",
            "constraints",
            "provenance",
        },
        "root",
    )
    if raw.get("schema") != "harrix.vga.deployment" or raw.get("schema_version") != 1:
        raise ValueError("unsupported VGA deployment schema")

    profile = _check.mapping(raw, "profile", "root")
    _check.keys(profile, {"id", "type", "task"}, "profile")
    profile_type = _check.text(profile, "type", "profile")
    expected_checkpoints = {
        "teacher_ode": {"video", "action"},
        "video_rcm_trigflow_action_ode": {
            "video_student",
            "video_teacher",
            "action",
        },
        "video_rcm_trigflow_action_restart": {
            "video_student",
            "video_teacher",
            "action",
        },
        "video_rcm_trigflow_action_consistency": {
            "video_student",
            "video_teacher",
            "action",
        },
    }
    if profile_type not in expected_checkpoints:
        raise ValueError(f"unsupported VGA deployment profile: {profile_type!r}")
    if _check.text(profile, "task", "profile") != "vga_openloop":
        raise ValueError("profile.task must be 'vga_openloop'")

    model = _check.mapping(raw, "model", "root")
    _check.keys(
        model,
        {
            "architecture",
            "base_model",
            "root",
            "text_encoder",
            "vae",
            "tokenizer",
            "conditioning",
            "view_attention_interval",
            "action_transformer_dim",
        },
        "model",
    )
    if _check.text(model, "architecture", "model") != "wan":
        raise ValueError("model.architecture must be 'wan'")
    if _check.text(model, "conditioning", "model") != "fused_first_frame":
        raise ValueError("only fused_first_frame conditioning is supported")
    model_root_value = os.environ.get("HARRIX_MODEL_ROOT")
    if model_root_value is None:
        model_root_value = _check.text(model, "root", "model")
    elif not model_root_value:
        raise ValueError("HARRIX_MODEL_ROOT must not be empty")
    model_root = Path(model_root_value).resolve()

    action = _check.mapping(raw, "action", "root")
    _check.keys(
        action,
        {
            "output",
            "state",
            "prediction_type",
            "separate_flow_matching",
            "share_state_action_encoder",
            "local_alignment_pe",
            "state_attn",
            "view_as_tokens",
            "video_block_mapping",
        },
        "action",
    )
    action_output = _check.integer_map(action, "output", "action")
    action_state = _check.integer_map(action, "state", "action")
    action_prediction_type = _check.text(action, "prediction_type", "action")
    resolve_action_prediction_type(action_prediction_type)
    action_options = {
        "prediction_type": action_prediction_type,
        "separate_flow_matching": _check.boolean(action, "separate_flow_matching", "action"),
        "share_state_action_encoder": _check.boolean(
            action, "share_state_action_encoder", "action"
        ),
        "local_alignment_pe": _check.boolean(action, "local_alignment_pe", "action"),
        "state_attn": _check.boolean(action, "state_attn", "action"),
        "view_as_tokens": _check.boolean(action, "view_as_tokens", "action"),
        "video_block_mapping": _check.integer_list(
            action, "video_block_mapping", "action", minimum=0
        ),
    }

    checkpoints = _check.mapping(raw, "checkpoints", "root")
    _check.keys(checkpoints, expected_checkpoints[profile_type], "checkpoints")
    if set(checkpoints) != expected_checkpoints[profile_type]:
        missing = sorted(expected_checkpoints[profile_type] - set(checkpoints))
        raise ValueError(f"missing VGA deployment checkpoints: {missing}")
    parsed_checkpoints = {
        name: _artifact(path.parent, section, f"checkpoints.{name}")
        for name, section in checkpoints.items()
        if isinstance(section, Mapping)
    }
    if len(parsed_checkpoints) != len(checkpoints):
        raise ValueError("VGA deployment checkpoint entries must be mappings")

    normalization = _check.mapping(raw, "normalization", "root")
    _check.keys(
        normalization,
        {"path", "dataset", "min_key", "delta_key", "size_bytes", "sha256"},
        "normalization",
    )
    normalization_sha = _check.text(normalization, "sha256", "normalization")
    if not _SHA256.fullmatch(normalization_sha):
        raise ValueError("normalization.sha256 must be 64 lowercase hex characters")
    parsed_normalization = NormalizationArtifact(
        path=validation.resolve_path(path.parent, _check.text(normalization, "path", "normalization")),
        dataset=_check.text(normalization, "dataset", "normalization"),
        min_key=_check.text(normalization, "min_key", "normalization"),
        delta_key=_check.text(normalization, "delta_key", "normalization"),
        size_bytes=_check.integer(normalization, "size_bytes", "normalization"),
        sha256=normalization_sha,
    )

    sampling = _check.mapping(raw, "sampling", "root")
    _check.keys(sampling, {"video", "action"}, "sampling")
    video_sampling = _sampling(
        _check.mapping(sampling, "video", "sampling"), "sampling.video"
    )
    action_sampling = _sampling(
        _check.mapping(sampling, "action", "sampling"), "sampling.action"
    )
    expected_video_method = (
        "flow_match_ode" if profile_type == "teacher_ode" else "rcm_trigflow_restart"
    )
    if video_sampling.method != expected_video_method:
        raise ValueError(
            f"profile {profile_type} requires video method {expected_video_method}"
        )
    expected_action_method = {
        "teacher_ode": "flow_match_ode",
        "video_rcm_trigflow_action_ode": "flow_match_ode",
        "video_rcm_trigflow_action_restart": "flow_match_restart",
        "video_rcm_trigflow_action_consistency": "flow_match_consistency",
    }[profile_type]
    if action_sampling.method != expected_action_method:
        raise ValueError(
            f"profile {profile_type} requires Action method {expected_action_method}"
        )
    expected_video_prediction = (
        "v_pred" if profile_type == "teacher_ode" else "rcm_preconditioned"
    )
    if video_sampling.prediction_type != expected_video_prediction:
        raise ValueError(
            f"profile {profile_type} requires Video prediction type "
            f"{expected_video_prediction}"
        )
    if action_sampling.prediction_type != action_options["prediction_type"]:
        raise ValueError(
            "sampling.action.prediction_type must match action.prediction_type"
        )
    flow_samplers = [("sampling.action", action_sampling)]
    if profile_type == "teacher_ode":
        flow_samplers.append(("sampling.video", video_sampling))
    for name, spec in flow_samplers:
        points = spec.operation_points
        expected = {
            "num_train_timesteps": 1000,
            "sigma_min": 0.0,
            "sigma_max": 1.0,
            "extra_one_step": True,
        }
        mismatched = {
            key: (points[key], value)
            for key, value in expected.items()
            if points[key] != value
        }
        if mismatched:
            raise ValueError(f"unsupported {name} scheduler grid: {mismatched}")
    if (
        profile_type == "teacher_ode"
        and video_sampling.operation_points["shift"]
        != action_sampling.operation_points["shift"]
    ):
        raise ValueError("Video and Action ODE scheduler shifts must match")
    if (
        video_sampling.steps != action_sampling.steps
        and not action_options["separate_flow_matching"]
    ):
        raise ValueError(
            "different Video and Action samplers require separate_flow_matching"
        )

    coupling = _check.mapping(raw, "coupling", "root")
    _check.keys(coupling, {"action_video_feature"}, "coupling")
    action_feature = _check.mapping(coupling, "action_video_feature", "coupling")
    _check.keys(
        action_feature,
        {
            "source",
            "policy",
            "video_ode_steps",
            "video_step_index",
            "video_timestep",
        },
        "coupling.action_video_feature",
    )
    parsed_feature = {
        "source": _check.text(action_feature, "source", "coupling.action_video_feature"),
        "policy": _check.text(action_feature, "policy", "coupling.action_video_feature"),
        "video_step_index": _check.integer(
            action_feature,
            "video_step_index",
            "coupling.action_video_feature",
            minimum=0,
        ),
        "video_timestep": _check.number(
            action_feature, "video_timestep", "coupling.action_video_feature"
        ),
    }
    if "video_ode_steps" in action_feature:
        parsed_feature["video_ode_steps"] = _check.integer(
            action_feature,
            "video_ode_steps",
            "coupling.action_video_feature",
        )
    expected_source, expected_policy = {
        "teacher_ode": ("video", "fixed_ode_anchor"),
        "video_rcm_trigflow_action_ode": (
            "video_teacher",
            "renoise_x0_to_fixed_ode_anchor",
        ),
        "video_rcm_trigflow_action_restart": (
            "video_teacher",
            "teacher_ode_to_fixed_anchor",
        ),
        "video_rcm_trigflow_action_consistency": (
            "video_teacher",
            "renoise_x0_to_fixed_ode_anchor",
        ),
    }[profile_type]
    if (
        parsed_feature["source"] != expected_source
        or parsed_feature["policy"] != expected_policy
    ):
        raise ValueError(f"invalid Action feature coupling for {profile_type}")
    anchor_points = (
        video_sampling.operation_points
        if profile_type == "teacher_ode"
        else action_sampling.operation_points
    )
    anchor_index = parsed_feature["video_step_index"]
    anchor_steps = parsed_feature.get("video_ode_steps", anchor_points["steps"])
    if profile_type in {
        "video_rcm_trigflow_action_restart",
        "video_rcm_trigflow_action_consistency",
    }:
        if "video_ode_steps" not in parsed_feature:
            raise ValueError("few-step Action coupling requires video_ode_steps")
    elif profile_type == "teacher_ode" and "video_ode_steps" in parsed_feature:
        raise ValueError(f"profile {profile_type} does not accept video_ode_steps")
    if anchor_index >= anchor_steps:
        raise ValueError("Action Video anchor is outside its scheduler grid")
    count = anchor_steps + int(anchor_points["extra_one_step"])
    sigma = anchor_points["sigma_max"] + (
        anchor_points["sigma_min"] - anchor_points["sigma_max"]
    ) * anchor_index / (count - 1)
    shift = anchor_points["shift"]
    sigma = shift * sigma / (1.0 + (shift - 1.0) * sigma)
    expected_timestep = sigma * anchor_points["num_train_timesteps"]
    if not math.isclose(
        parsed_feature["video_timestep"],
        expected_timestep,
        rel_tol=0.0,
        abs_tol=1e-3,
    ):
        raise ValueError(
            "coupling.action_video_feature.video_timestep does not match "
            "video_step_index"
        )

    constraints = _check.mapping(raw, "constraints", "root")
    _check.keys(
        constraints,
        {
            "num_frames",
            "skip_interval",
            "height",
            "width",
            "num_views",
            "max_batch_size",
            "cfg_scale",
            "sync_action_denoising",
        },
        "constraints",
    )
    sync_values = _check.required(constraints, "sync_action_denoising", "constraints")
    if (
        not isinstance(sync_values, list)
        or not sync_values
        or any(not isinstance(value, bool) for value in sync_values)
    ):
        raise ValueError("constraints.sync_action_denoising must be a boolean list")
    parsed_constraints = DeploymentConstraints(
        num_frames=_check.integer_list(constraints, "num_frames", "constraints"),
        skip_interval=_check.integer(constraints, "skip_interval", "constraints"),
        height=_check.integer(constraints, "height", "constraints"),
        width=_check.integer(constraints, "width", "constraints"),
        num_views=_check.integer(constraints, "num_views", "constraints"),
        max_batch_size=_check.integer(constraints, "max_batch_size", "constraints"),
        cfg_scale=_check.number(constraints, "cfg_scale", "constraints"),
        sync_action_denoising=tuple(sync_values),
    )
    if profile_type.startswith("video_rcm_trigflow_action_"):
        if parsed_constraints.max_batch_size != 1:
            raise ValueError("RCM multi-view deployment requires max_batch_size=1")
        if parsed_constraints.sync_action_denoising != (False,):
            raise ValueError("RCM deployment does not support synchronous Action")

    provenance = raw.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("VGA deployment manifest requires 'provenance'")

    return VgaDeploymentManifest(
        path=path,
        profile_id=_check.text(profile, "id", "profile"),
        profile_type=profile_type,
        model_id=_check.text(model, "base_model", "model"),
        model_root=model_root,
        text_encoder=_check.text(model, "text_encoder", "model"),
        vae=_check.text(model, "vae", "model"),
        tokenizer=_check.text(model, "tokenizer", "model"),
        conditioning=_check.text(model, "conditioning", "model"),
        view_attention_interval=_check.integer(model, "view_attention_interval", "model"),
        action_transformer_dim=_check.integer(model, "action_transformer_dim", "model"),
        action_output=action_output,
        action_state=action_state,
        action_options=action_options,
        checkpoints=parsed_checkpoints,
        normalization=parsed_normalization,
        video_sampling=video_sampling,
        action_sampling=action_sampling,
        action_feature=parsed_feature,
        constraints=parsed_constraints,
    )
