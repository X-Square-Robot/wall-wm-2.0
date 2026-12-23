"""Versioned inference recipes. Validation is independent of the GPU environment."""
from dataclasses import asdict, dataclass, fields
import os
from pathlib import Path
from typing import Optional, Union, get_args, get_origin, get_type_hints

import yaml


@dataclass(frozen=True)
class ModelConfig:
    config_version: int = 1
    model_type: str = ""
    weights: Optional[str] = None
    asset_dir: Optional[str] = None
    device: str = "auto"
    seed: int = 42


@dataclass(frozen=True)
class UniConfig(ModelConfig):
    model_type: str = "uni"
    mode: str = "ti2va"
    model_config: Optional[str] = None
    steps: int = 10
    engine: str = "auto"
    ordered_kernels: Optional[bool] = None
    tiled: bool = False
    execution_profile: str = "default"

    def validate(self):
        if self.mode not in ("ti2a", "ti2v", "ti2va", "tia2v", "tiv2a", "tiav", "tiva"):
            raise ValueError(f"mode: unknown Uni task {self.mode!r}")
        if self.steps < 1:
            raise ValueError("steps: expected a positive integer")
        if self.engine not in ("auto", "eager", "cached", "graph", "fused", "graph_fused"):
            raise ValueError(f"engine: unknown Uni engine {self.engine!r}")
        if self.ordered_kernels and self.engine not in ("auto", "graph_fused"):
            raise ValueError("ordered_kernels: requires auto or graph_fused")
        if self.execution_profile not in ("default", "uni"):
            raise ValueError(f"unknown Uni execution_profile: {self.execution_profile!r}")
        if self.execution_profile == "uni" and (
            self.mode != "ti2va" or self.steps != 10 or self.seed != 42 or self.tiled
        ):
            raise ValueError("The Uni preset requires TI2VA, 10 steps, seed 42 and untiled inference")


@dataclass(frozen=True)
class VAPConfig(ModelConfig):
    model_type: str = "vap"
    mode: str = "single_frame"
    engine: str = "exact"
    steps: int = 8
    qwen_dir: Optional[str] = None
    stats_file: Optional[str] = None
    normalizer_key: Optional[str] = None
    use_kv_cache: bool = True
    tiled: bool = False

    def validate(self):
        if self.mode not in ("single_frame", "ar"):
            raise ValueError("mode: expected single_frame or ar")
        if self.steps <= 0:
            raise ValueError("steps: expected a positive integer")
        if self.engine not in ("off", "graph", "exact") or (self.engine != "off" and not self.use_kv_cache):
            raise ValueError("engine: graph/exact requires the action prefix cache")


@dataclass(frozen=True)
class VGAConfig(ModelConfig):
    model_type: str = "vga"
    mode: str = "teacher"
    steps: int = 20
    video_steps: int = 20
    ema_dir: Optional[str] = None
    ema_step: Optional[int] = None
    kv_source: str = "student"
    kv_reads: Optional[list[int]] = None
    execution_steps: int = 24
    chunks_per_plan: int = 3
    dataset_type: Optional[str] = None
    engine: str = "auto"
    cpu_offload: bool = False

    def validate(self):
        if self.mode not in ("teacher", "rcm") or self.steps != 20:
            raise ValueError("VGA requires teacher or rcm mode and 20 action steps")
        if self.dataset_type == "":
            raise ValueError("dataset_type must be nonempty when set")
        if self.engine not in ("auto", "eager", "sdpa", "fa4"):
            raise ValueError("engine: expected auto, eager, sdpa or fa4")
        if not 0 < self.execution_steps <= 32 or not 1 <= self.chunks_per_plan <= 4:
            raise ValueError("invalid execution_steps or chunks_per_plan")
        if self.mode == "teacher":
            if self.video_steps != 20 or self.ema_dir or self.kv_reads is not None or self.ema_step is not None or self.kv_source != "student":
                raise ValueError("teacher requires its own 20-step video schedule")
        else:
            if self.cpu_offload:
                raise ValueError("cpu_offload requires the VGA teacher")
            if self.video_steps != 6 or self.ema_step != 3000 or self.kv_source not in ("student", "teacher"):
                raise ValueError("rcm requires the six-step rCM EMA and student or teacher KV")
            if self.kv_reads is not None and (len(self.kv_reads) != 6 or min(self.kv_reads) < 0 or sum(self.kv_reads) != self.steps):
                raise ValueError("kv_reads requires six nonnegative counts summing to 20")


@dataclass(frozen=True)
class VGA35BConfig(ModelConfig):
    model_type: str = "vga_35b"
    seed: int = 1
    frames: int = 64
    video_steps: int = 10
    steps: int = 50
    action_seed: int = 2
    dataset_type: Optional[str] = None
    stats_file: Optional[str] = None

    def validate(self):
        if not 13 <= self.frames <= 158 or self.video_steps < 1 or self.steps < 1:
            raise ValueError("VGA-35B requires 13 to 158 frames and positive step counts")
        if self.dataset_type not in (None, "x2_gripper_h", "x2ex_gripper_h", "x2ex_gripper_g"):
            raise ValueError(f"dataset_type: unknown VGA-35B embodiment {self.dataset_type!r}")


MODEL_TYPES = {"uni": UniConfig, "vap": VAPConfig, "vga": VGAConfig, "vga_35b": VGA35BConfig}
DEFAULT_RECIPES = {"uni": "inference", "vga": "teacher", "vga_35b": "inference"}
ALIASES = {"native_flow": "uni", "mllm": "uni", "vapv2": "vap", "wan": "vga"}
PATH_FIELDS = {"weights", "asset_dir", "model_config", "stats_file", "qwen_dir", "ema_dir"}
OPTIMIZATION_FIELDS = {"uni": ("tiled", "ordered_kernels"), "vap": ("tiled", "use_kv_cache"),
                       "vga": ("cpu_offload",)}


def _matches(value, kind):
    if get_origin(kind) is Union:
        return any(_matches(value, option) for option in get_args(kind))
    if get_origin(kind) is list:
        return type(value) is list and all(_matches(item, get_args(kind)[0]) for item in value)
    return type(value) is kind


def _paths(values, directory):
    values = dict(values)
    for name in PATH_FIELDS.intersection(values):
        if isinstance(values[name], (str, Path)):
            path = Path(values[name]).expanduser()
            values[name] = str((directory / path).resolve())
    return values


def _flatten_optimizations(values, model_type):
    if "model" not in values:
        return
    model = values.pop("model")
    if not isinstance(model, dict) or model.keys() - {"optimizations"}:
        raise ValueError("config.model: expected an optimizations mapping")
    optimizations = model.get("optimizations", {})
    if not isinstance(optimizations, dict):
        raise ValueError("config.model.optimizations: expected a mapping")
    for key in optimizations:
        if key not in OPTIMIZATION_FIELDS.get(model_type, ()):
            raise ValueError(f"config.model.optimizations.{key}: unknown field for {model_type}")
    values.update(optimizations)


def relative_paths(value, start=None, keys=None):
    """Format file paths for a report. In a config, select its path fields by name."""
    if isinstance(value, dict):
        return {key: relative_paths(item, start, None if keys is None or key in keys else keys)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [relative_paths(item, start, keys) for item in value]
    if keys is None and isinstance(value, (str, Path)):
        return os.path.relpath(value, start) if os.path.isabs(value) else str(value)
    return value


def read_config(source, **overrides):
    if isinstance(source, ModelConfig):
        values = _paths(asdict(source), Path.cwd())
    elif isinstance(source, dict):
        values = _paths(source, Path.cwd())
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            # Named recipes always resolve inside the installed package.
            if len(path.parts) == 1 and path.name in DEFAULT_RECIPES:
                path /= DEFAULT_RECIPES[path.name]
            parts = path.parts
            if len(parts) != 2 or any(p in (".", "..") for p in parts):
                raise FileNotFoundError(source)
            path = Path(__file__).parent / "configs" / "models" / ALIASES.get(parts[0], parts[0]) / (parts[1] + ".yaml")
        with path.open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
        if not isinstance(values, dict):
            raise ValueError("config: expected a YAML mapping")
        values = _paths(values, path.parent)
    overrides = _paths(overrides, Path.cwd())
    version = overrides.get("config_version", values.get("config_version", 1))
    if type(version) is not int or version != 1:
        raise ValueError("config_version: expected 1")
    name = overrides.get("model_type", values.get("model_type"))
    if not isinstance(name, str):
        raise ValueError("model_type: expected a model name")
    name = ALIASES.get(name, name)
    if name not in MODEL_TYPES:
        raise ValueError(f"model_type: unknown model {name!r}")
    if not isinstance(source, ModelConfig):
        for key in OPTIMIZATION_FIELDS.get(name, ()):
            if key in values and key not in ("tiled", "ordered_kernels", "use_kv_cache"):
                raise ValueError(f"config.{key}: use model.optimizations.{key}")
    _flatten_optimizations(values, name)
    _flatten_optimizations(overrides, name)
    values.update(overrides, model_type=name)
    config_type = MODEL_TYPES[name]
    allowed = {field.name for field in fields(config_type)}
    for key in values:
        if key not in allowed:
            raise ValueError(f"config.{key}: unknown field for {name}")
    for key, kind in get_type_hints(config_type).items():
        if key in values and not _matches(values[key], kind):
            raise ValueError(f"config.{key}: invalid value {values[key]!r}")
    config = config_type(**values)
    config.validate()
    return config
