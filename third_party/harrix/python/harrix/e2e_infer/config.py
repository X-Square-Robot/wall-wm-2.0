"""Typed YAML-driven configuration for inference and evaluation.

The driver, model handle, and environment workers share one ``EvalConfig`` so
configuration is parsed once and then passed through explicitly.

YAML schema:
    model:
      checkpoint_path: <required>     # checkpoint directory
      train_config_path: null         # null = <ckpt>/config.yml
      norm_key: libero_all
      cam_names: [face_view, right_wrist_view]
      action_horizon: null            # null = read data.action_horizon_flow
      action_dim: null                # null = read the checkpoint's action layout
      architecture: qwen2_5           # adapter registry key
      action_mode: flow               # flow / ar / dllm / vqa / subtask
      engine: null                    # use the model family's default engine
      delta_action: true              # checkpoint action space: delta (true) / absolute
      enable_cuda_graph: false        # optimized track: capture the denoise loop
    env:
      type: libero                    # env registry key, validated at load
      seed: 42
      libero:                         # <sim>: params owned by envs/<sim>/params.py
        task_suite_name: libero_spatial
        initial_states_path: DEFAULT
        num_trials_per_task: 50
        task_indices: null            # null = all tasks
        max_infer_times: 22
        skip_intermediate_render: true
        force_render_task_indices: null   # e.g. [5] always render that task
        rebuild_env_per_episode: false
    runtime:
      num_workers: 1
      max_batch_size: 1
      log_dir: /tmp/wallx_v5_log
      inline_env: false
    debug:
      deterministic_model: false

Driver flow:
    cfg = load_eval_config(yaml_path)
    cfg = autofill_from_checkpoint(cfg)

Unknown YAML fields are rejected to avoid silent typos.

This module owns the shared sections only. Each simulator owns its own
``env.<sim>`` subsection dataclass in ``envs/<sim>/params.py`` and registers it,
so adding a simulator adds no field here.
"""

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Optional

import yaml

from harrix.utils.config_paths import resolve_config_path


@dataclass
class ModelSection:
    checkpoint_path: str = ""
    train_config_path: Optional[str] = None
    norm_key: str = "libero_all"
    action_horizon: Optional[int] = None
    action_dim: Optional[int] = None
    num_inference_steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    seed: Optional[int] = None
    cam_names: list = field(
        default_factory=lambda: ["face_view", "right_wrist_view"]
    )
    # Adapter implementation key in harrix.e2e_infer.adapters.registry.ADAPTER_REGISTRY.
    architecture: str = "qwen2_5"
    # Inference algorithm. Each adapter validates its supported subset.
    action_mode: str = "flow"
    # Each family selects its default when no engine is set.
    engine: Optional[str] = None
    # Action space the checkpoint was trained on, mirroring the serving-side
    # ModelServingConfig.delta_action. True = the model emits end-effector
    # deltas that the decoder composes with the observed state; False = the
    # model emits absolute poses that are executed as-is. An env that reads its
    # chunk back from the decoded state_action (RoboTwin) executes
    # ``state + prediction`` when this is wrong, so it has to be settable from
    # the eval YAML rather than pinned to the executor default.
    delta_action: bool = True
    # "optimized" track only: capture the flow denoise loop in a CUDA graph.
    # Off by default because capture costs a warmup and pins shapes.
    enable_cuda_graph: bool = False


# The env registry lives under ``envs/``, whose ``base.py`` imports this module:
# importing it at module scope would close the cycle. Every entry point below is
# called at config *build* time, long after both modules are loaded, so a
# function-local import (the established pattern in this repo) is enough.
def _env_params_class(name):
    from harrix.e2e_infer.envs.registry import env_params_class

    return env_params_class(name)


def _registered_env_params():
    from harrix.e2e_infer.envs.registry import registered_env_params

    return registered_env_params()


def _known_env_names():
    from harrix.e2e_infer.envs.registry import known_env_names

    return known_env_names()


@dataclass
class EnvSection:
    """Shared env settings plus one params subsection per simulator.

    The per-simulator params dataclasses are owned by the simulator packages
    (``envs/<sim>/params.py``) and resolved through the env registry, so adding
    a simulator does not touch this module. ``params`` is keyed by env registry
    name; ``cfg.env.<sim>`` reads through to it (defaulting to that
    simulator's dataclass defaults) so call sites are unchanged.
    """

    # Env implementation key in harrix.e2e_infer.envs.registry.
    type: str = "libero"
    seed: int = 42
    params: dict = field(default_factory=dict)

    # No __post_init__: constructing an EvalConfig must not import the env
    # layer. Defaults for every registered simulator are filled by _from_raw,
    # which is the YAML path that consults the registry anyway.

    @classmethod
    def _from_raw(cls, raw: dict) -> "EnvSection":
        """Build from the ``env:`` YAML mapping, resolving sims via the registry.

        ``_build_dataclass`` delegates here because the accepted key set is not
        the field list: every key that is not a shared setting must name a
        registered simulator.
        """
        shared = {f.name for f in dataclasses.fields(cls)} - {"params"}
        known = _known_env_names()
        unknown = sorted(
            k for k in raw if k not in shared and _env_params_class(k) is None
        )
        if unknown:
            raise ValueError(
                f"Unknown field(s) {unknown} in {cls.__name__}; "
                f"expected one of {sorted(shared | set(known))}"
            )
        built = {k: v for k, v in raw.items() if k in shared}
        params = {
            k: _build_dataclass(_env_params_class(k), v)
            for k, v in raw.items()
            if k not in shared
        }
        # Carry one entry per registered simulator whatever the YAML mentioned:
        # the shape the hardcoded per-sim fields used to guarantee, and what
        # keeps two sections built from the same YAML compare-equal.
        for name in known:
            params.setdefault(name, _env_params_class(name)())
        return cls(params=params, **built)

    def __getattr__(self, name: str):
        # Only reached when normal lookup fails, i.e. never for the declared
        # fields; guard the dunder/private space so copy/pickle protocols and a
        # params dict that is not built yet cannot recurse in here.
        if name.startswith("_"):
            raise AttributeError(name)
        params = self.__dict__.get("params")
        if params is None:
            raise AttributeError(name)
        if name in params:
            return params[name]

        params_cls = _env_params_class(name)
        if params_cls is None:
            raise AttributeError(
                f"env has no params subsection {name!r}; registered: "
                f"{_registered_env_params()}"
            )
        # Registered after this section was built (a plugin, or a test).
        # Returned without caching: a read must not mutate the section, or two
        # sections built from the same YAML could stop comparing equal
        # depending on which attributes happened to be read.
        return params_cls()


@dataclass
class RuntimeSection:
    num_workers: int = 1
    max_batch_size: int = 1
    log_dir: str = "/tmp/wallx_v5_log"
    # Run each env inline in the driver process (DirectEnvHandle) instead of a
    # spawned subprocess (SubprocEnvHandle). Required by simulators whose
    # teardown does not survive a process boundary.
    inline_env: bool = False


@dataclass
class DebugSection:
    # Enable deterministic torch backend options for variance debugging.
    deterministic_model: bool = False


@dataclass
class EvalConfig:
    model: ModelSection = field(default_factory=ModelSection)
    env: EnvSection = field(default_factory=EnvSection)
    runtime: RuntimeSection = field(default_factory=RuntimeSection)
    debug: DebugSection = field(default_factory=DebugSection)


def _build_dataclass(cls, raw):
    """Build a dataclass from a dict and reject unknown fields."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected dict for {cls.__name__}, got {type(raw).__name__}"
        )
    field_names = {f.name for f in dataclasses.fields(cls)}
    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    unknown = set(raw.keys()) - field_names
    if unknown:
        raise ValueError(
            f"Unknown field(s) {sorted(unknown)} in {cls.__name__}; "
            f"expected one of {sorted(field_names)}"
        )
    built = {}
    for k, v in raw.items():
        ft = field_types[k]
        if (
            isinstance(ft, type)
            and dataclasses.is_dataclass(ft)
            and isinstance(v, dict)
        ):
            # A section whose accepted keys are not its field list (EnvSection,
            # which resolves per-simulator subsections through the registry)
            # builds itself.
            from_raw = getattr(ft, "_from_raw", None)
            built[k] = from_raw(v) if from_raw is not None else _build_dataclass(ft, v)
        else:
            built[k] = v
    return cls(**built)


def load_eval_config(yaml_path: str) -> EvalConfig:
    """Load ``EvalConfig`` from YAML and validate env.type and checkpoint_path."""
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raise ValueError(f"Empty YAML: {yaml_path}")

    cfg = _build_dataclass(EvalConfig, raw)

    # Before the checkpoint checks: an env.type typo used to survive the whole
    # load and only blow up after the (slow) checkpoint load, at build_env.
    # Validated against every *known* simulator, not the importable ones: a host
    # missing one simulator's deps still registers its params, and must stay able
    # to parse that simulator's YAML. This catches typos, not missing installs.
    known = _known_env_names()
    if cfg.env.type not in known:
        raise ValueError(
            f"unknown env.type={cfg.env.type!r} in {yaml_path}; "
            f"registered: {known}"
        )

    if not cfg.model.checkpoint_path:
        raise ValueError(f"model.checkpoint_path is required in {yaml_path}")
    if not _checkpoint_path_exists(cfg.model.checkpoint_path):
        raise FileNotFoundError(
            f"model.checkpoint_path does not exist: {cfg.model.checkpoint_path}"
        )

    # Absolutize here, while the cwd is still the launcher's. The train config is
    # opened again during model construction (cwd = log_dir) and once more inside
    # RobotwinEnv (cwd = the RoboTwin checkout), so a value left relative would
    # load once and then fail mid-run.
    if cfg.model.train_config_path:
        cfg.model.train_config_path = resolve_config_path(
            cfg.model.train_config_path,
            what="model.train_config_path",
            relative_to=yaml_path,
        )

    return cfg


def _checkpoint_path_exists(path: str) -> bool:
    parts = [p.strip() for p in path.split(",")] if "," in path else [path]
    return all(os.path.exists(p) for p in parts)


def autofill_from_checkpoint(cfg: EvalConfig) -> EvalConfig:
    """Fill omitted model fields from the checkpoint-side train config.

    This resolves ``model.train_config_path`` and ``model.action_horizon``.
    """
    if cfg.model.train_config_path is None:
        if "," in cfg.model.checkpoint_path or not os.path.isdir(
            cfg.model.checkpoint_path
        ):
            raise FileNotFoundError(
                "model.train_config_path is required when checkpoint_path is not a checkpoint directory"
            )
        for fname in ("config.yml", "config.yaml"):
            cand = os.path.join(cfg.model.checkpoint_path, fname)
            if os.path.exists(cand):
                cfg.model.train_config_path = cand
                break
        else:
            raise FileNotFoundError(
                f"No config.yml/config.yaml in {cfg.model.checkpoint_path}; "
                "set model.train_config_path explicitly in YAML"
            )

    if cfg.model.action_horizon is None:
        # Typed task contract: VGA emits task.action_horizon steps per
        # chunk; the qwen flow path uses task.action_horizon_flow.
        from wall_x.config.loader import load_train_config_from_checkpoint

        train_cfg = load_train_config_from_checkpoint(
            cfg.model.checkpoint_path, cfg.model.train_config_path
        )
        if cfg.model.architecture == "vga":
            cfg.model.action_horizon = int(train_cfg.task.action_horizon)
        else:
            cfg.model.action_horizon = int(train_cfg.task.action_horizon_flow)

    return cfg
