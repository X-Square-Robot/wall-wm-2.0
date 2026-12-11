#!/usr/bin/env python3
"""RLT training entry point.

Launch with torchrun:
    torchrun --nproc_per_node=8 --master_port=29500 \\
        wall_x/rl/trainer/train_rl.py --config X.yaml

Dispatch:
- SL + model_type=rlt → RLTEncoderWarmupTrainer
- TD3 + model_type=rlt → OffPolicyTrainer
- ``distributed.backend`` independently selects the execution strategy
"""

import os

# RLT JAX one-GPU-per-rank isolation — MUST run before ``import torch`` and
# before any CUDA context is created. Under ``torchrun --nproc_per_node=N`` every
# rank sees all N GPUs; the frozen JAX base policy (JaxPi0Extractor) grabs
# ``jax.devices("cuda")[0]`` and JaxPi0Policy builds a Mesh over ALL devices, so
# every rank's JAX collides on GPU 0 and the mesh fights DDP. Gating on
# ``RLT_JAX_ONE_GPU_PER_RANK=1`` we pin each rank to its own physical GPU so each
# process sees exactly 1 GPU as cuda:0 (for BOTH torch and JAX). When the flag is
# unset this block is a no-op and the torch path is byte-identical. See
# effective_device_index() in fsdp_trainer/base_trainer.py for the matching torch
# device mapping.
#
# We COMPOSE with any pre-existing CUDA_VISIBLE_DEVICES the launcher set
# (e.g. GPU_IDS="2,3" -> CUDA_VISIBLE_DEVICES="2,3"): rank i takes the i-th entry
# of that visible list, so rank 0 -> physical GPU 2, rank 1 -> physical GPU 3.
# If CUDA_VISIBLE_DEVICES is unset, the visible list is all GPUs and rank i picks
# physical GPU i.
if os.environ.get("RLT_JAX_ONE_GPU_PER_RANK") == "1" and "LOCAL_RANK" in os.environ:
    _local_rank = int(os.environ["LOCAL_RANK"])
    _visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if _visible:
        _ids = [d for d in _visible.split(",") if d != ""]
        os.environ["CUDA_VISIBLE_DEVICES"] = _ids[_local_rank]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(_local_rank)

import argparse
import dataclasses
import json
import sys
import torch
from datetime import datetime
from pathlib import Path
from wall_x.config.loader import load_config as load_typed_config
from wall_x.trainer.fsdp_trainer.base_trainer import (
    cleanup_distributed,
    is_main_process,
    setup_distributed,
)
import wandb


class TeeOutput:
    def __init__(self, file_path, mode="w"):
        self.terminal = sys.stdout
        self.log = open(file_path, mode)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def parse_args():
    parser = argparse.ArgumentParser(description="DDP Training Script")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to training config YAML file"
    )
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--wandb_offline", type=str, default=None)
    parser.add_argument("--visualize", action="store_true", default=False)
    parser.add_argument("--log_to_file", action="store_true", default=False)
    return parser.parse_args()


def load_config(config_path, cli_args=None):
    return load_typed_config(config_path, cli_args=cli_args)


def setup_logger(cfg):
    log = cfg.logging
    if log.use_wandb and is_main_process():
        print(f"rank {torch.distributed.get_rank()} initializing wandb")
        logger = wandb.init(
            project=log.log_project,
            name=log.log_name,
            entity=log.log_entity,
            config=dataclasses.asdict(cfg),
            save_code=False,
            force=False,
            mode="offline" if log.wandb_offline else "online",
        )
        print("Wandb Initialized")
        return logger
    return None


def _resolve_rl_action_processor_config(cfg, repo_root=None):
    """Parse the SERVED base ckpt's own dataset_config into the kwargs for the
    RL-ingest ActionProcessor + the RLDataSource cam_mapping/episode_type.

    Single source of truth: the RL ingest path must derive proprio/action in the
    exact space the served base policy was trained with. For the torch backend that
    space is determined by the ckpt the policy was trained from — reachable via
    ``cfg.model.pi0_checkpoint_path`` (a ``.safetensors`` file) → sibling
    ``config.yml`` → ``data.dataset_config_path`` → the v2 dataset config. For the
    JAX backend, ``pi0_checkpoint_path`` is intentionally absent; the champion train
    config's ``v2_dataset_config_path`` is the source of truth.

    Returns a dict with: normalizer_config, predict_action_keys, obs_action_keys,
    action_key_mapping, action_horizon, low_dim_obs_horizon, cam_mapping, episode_type.
    """
    import yaml

    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    repo_root = Path(repo_root)

    def _resolve(p):
        p = Path(p)
        return p if p.is_absolute() else (repo_root / p).resolve()

    if getattr(cfg.model, "base_policy_backend", "torch") == "jax":
        train_config_path = Path(cfg.model.jax_pi0.train_config_path)
        with open(train_config_path) as f:
            train_cfg = yaml.safe_load(f)
        ds_cfg_path = _resolve(train_cfg["v2_dataset_config_path"])
    else:
        ckpt_path = Path(cfg.model.pi0_checkpoint_path)
        # pi0_checkpoint_path points at the weights file (model.safetensors); its sibling
        # config.yml carries the dataset_config the base policy was trained with.
        ckpt_dir = ckpt_path.parent if ckpt_path.suffix else ckpt_path
        ckpt_config_yml = ckpt_dir / "config.yml"
        if not ckpt_config_yml.is_file():
            raise FileNotFoundError(
                f"Served base ckpt config.yml not found at {ckpt_config_yml} "
                f"(from cfg.model.pi0_checkpoint_path={cfg.model.pi0_checkpoint_path!r}); "
                "RL ingest needs it to build the ActionProcessor in the base policy's space."
            )
        with open(ckpt_config_yml) as f:
            # The ckpt config.yml is trainer-dumped via yaml.dump (checkpoint_io.py), so it
            # carries python tags (e.g. optimizer.betas as !!python/tuple) that safe_load
            # rejects. FullLoader handles them — same loader wall-x uses elsewhere to read
            # ckpt configs (config/loader.py).
            ckpt_cfg = yaml.load(f, Loader=yaml.FullLoader)
        ds_cfg_path = _resolve(ckpt_cfg["data"]["dataset_config_path"])
    with open(ds_cfg_path) as f:
        # The dataset config is hand-written YAML (no python tags) — safe_load, matching
        # the v2-config loading convention (data/backends/x2robot_v2/build.py).
        ds = yaml.safe_load(f)["dataset"]

    action_params = ds["processors"]["action"]["params"]
    window = ds["window"]
    sources = ds["sources"]

    # action_key_mapping / cam_mapping / episode_type live per-source. Training is
    # single-task, so every source must agree — one ingest ActionProcessor cannot
    # faithfully represent multiple preprocessing spaces. Fail loud rather than
    # silently picking sources[0].
    first = sources[0]
    for key in ("action_key_mapping", "cam_mapping", "episode_type"):
        for s in sources[1:]:
            if s.get(key) != first.get(key):
                raise ValueError(
                    f"RL ActionProcessor build: dataset config sources disagree on "
                    f"{key!r} ({first['name']!r} vs {s['name']!r}); a single ingest "
                    "ActionProcessor cannot represent multiple preprocessing spaces."
                )

    normalizer_config = dict(action_params.get("normalizer_config") or {})
    # RLT owns an explicit final action-support bound. Disable the dataset
    # normalizer's legacy [-1, 1] clamp so normalized behavior in (1, limit]
    # reaches replay; RLTTD3Adapter then clips only at action_output_limit.
    action_output_limit = float(
        getattr(getattr(cfg.model, "actor", None), "action_output_limit", 0.0) or 0.0
    )
    if action_output_limit > 0.0:
        normalizer_config["clip"] = False
    if normalizer_config.get("stats_file"):
        normalizer_config["stats_file"] = str(_resolve(normalizer_config["stats_file"]))

    return {
        "normalizer_config": normalizer_config or None,
        "predict_action_keys": list(action_params["predict_action_keys"]),
        "obs_action_keys": list(action_params["obs_action_keys"]),
        "action_key_mapping": dict(first["action_key_mapping"]),
        # Rotation handling MUST mirror the champion's SL pipeline: without these,
        # the AP defaults to rotation_repr=None → relative keys fall to element-wise
        # subtraction (master_6d - follow_6d ≈ 0 for aligned poses) instead of the
        # SO(3) relative R_abs @ R_state^T → executed rotation collapses to ≈0 and
        # diverges from the champion's identity-6D ref (wrist tilt). EE configs set
        # rotation_repr=rotation_6d / rotation_source_repr=rotation_6d_col.
        "rotation_repr": action_params.get("rotation_repr"),
        "rotation_source_repr": action_params.get("rotation_source_repr") or "euler",
        "rotation_keys": list(action_params.get("rotation_keys") or []),
        "self_relative_keys": list(action_params.get("self_relative_keys") or []),
        # window block is the horizon single-source-of-truth: the SL pipeline injects a
        # WindowStrategy built from it that overrides action.params at AP construction.
        "action_horizon": int(window["action_horizon"]),
        "low_dim_obs_horizon": int(window.get("obs_horizon", 1)),
        "cam_mapping": dict(first["cam_mapping"]),
        "episode_type": first["episode_type"],
    }


def _build_rl_action_processor(cfg, repo_root=None):
    """Build the RL-ingest ActionProcessor + cam_mapping + episode_type from the
    served base ckpt's own dataset_config. Returns
    ``(action_processor, cam_mapping, episode_type)``.

    Constructed explicitly (not via ActionProcessor.from_config): from_config's
    globals-injection has nothing to inject here (the dataset config's ``globals`` is
    null) and the per-source ``action_key_mapping`` is not in the action block.
    RLDataSource.read_episode_raw builds Episodes WITHOUT a per-episode mapping, so the
    AP must carry action_key_mapping as its own default — it is the fallback in
    ActionProcessor._load_actions (``episode.action_key_mapping or self.action_key_mapping``).
    """
    from x2robot_dataset_v2.processors.action import RLActionProcessor

    parsed = _resolve_rl_action_processor_config(cfg, repo_root=repo_root)
    action_processor = RLActionProcessor(
        normalizer_config=parsed["normalizer_config"],
        predict_action_keys=parsed["predict_action_keys"],
        obs_action_keys=parsed["obs_action_keys"],
        action_key_mapping=parsed["action_key_mapping"],
        action_horizon=parsed["action_horizon"],
        low_dim_obs_horizon=parsed["low_dim_obs_horizon"],
        rotation_repr=parsed["rotation_repr"],
        rotation_source_repr=parsed["rotation_source_repr"],
        rotation_keys=parsed["rotation_keys"],
        self_relative_keys=parsed["self_relative_keys"],
    )
    return action_processor, parsed["cam_mapping"], parsed["episode_type"]


def _base_ckpt_path(cfg):
    """Frozen base checkpoint of the active backend: a torch ``.safetensors``
    file (``pi0_checkpoint_path``) or a JAX orbax dir (``jax_pi0.checkpoint_dir``).
    """
    if getattr(cfg.model, "base_policy_backend", "torch") == "jax":
        return cfg.model.jax_pi0.checkpoint_dir
    return cfg.model.pi0_checkpoint_path


def _compute_distributed_ckpt_model_hash(path: str) -> str:
    """Hash checkpoint content once on rank 0 and share it with all DDP ranks."""
    from wall_x.rl.checkpoint_utils import compute_ckpt_model_hash

    if (
        not torch.distributed.is_initialized()
        or torch.distributed.get_world_size() == 1
    ):
        return compute_ckpt_model_hash(path)

    payload = [None]
    if torch.distributed.get_rank() == 0:
        try:
            payload[0] = {"model_hash": compute_ckpt_model_hash(path), "error": None}
        except Exception as exc:
            payload[0] = {
                "model_hash": None,
                "error": f"{exc.__class__.__name__}: {exc}",
            }
    torch.distributed.broadcast_object_list(payload, src=0)
    result = payload[0]
    if not isinstance(result, dict) or result.get("error"):
        error = result.get("error") if isinstance(result, dict) else result
        raise RuntimeError(f"rank-0 checkpoint hash failed: {error}")
    model_hash = result.get("model_hash")
    if not isinstance(model_hash, str) or len(model_hash) != 64:
        raise RuntimeError(
            f"rank-0 checkpoint hash returned invalid digest: {model_hash!r}"
        )
    return model_hash


def _read_yaml(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def _resolve_base_policy_instruction(cfg) -> str:
    """Resolve the exact default instruction used by the JAX base policy config."""
    if getattr(cfg.model, "base_policy_backend", "torch") != "jax":
        return ""
    configured = (getattr(cfg.rl, "default_instruction", "") or "").strip()
    train_config_path = cfg.model.jax_pi0.train_config_path
    raw = _read_yaml(train_config_path)
    for instr_path in (raw.get("data", {}) or {}).get("instruction_path", []) or []:
        if "{" in str(instr_path):
            continue
        try:
            with open(instr_path) as f:
                payload = json.load(f)
        except OSError:
            continue
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed base-policy instruction JSON: {instr_path}"
            ) from exc
        if isinstance(payload, dict) and payload.get("instruction"):
            return str(payload["instruction"])
    if configured:
        return configured
    raise ValueError(
        f"Could not resolve base-policy instruction from {train_config_path}; "
        "offline RL warmup must use the same prompt as the base policy."
    )


def _expand_offline_episode_sources(cfg) -> list[dict]:
    """Expand config offline sources, including BC dirs from JAX base policy config."""
    sources = [dict(s) for s in (cfg.rl.offline_episode_sources or [])]
    expanded: list[dict] = []
    for source in sources:
        if source.pop("from_jax_base_policy_config", False):
            if getattr(cfg.model, "base_policy_backend", "torch") != "jax":
                raise ValueError(
                    "from_jax_base_policy_config requires model.base_policy_backend=jax"
                )
            train_raw = _read_yaml(cfg.model.jax_pi0.train_config_path)
            v2_path = train_raw.get("v2_dataset_config_path")
            if not v2_path:
                raise ValueError(
                    "JAX base policy train config has no v2_dataset_config_path"
                )
            v2_raw = _read_yaml(v2_path)
            dataset_sources = (v2_raw.get("dataset", {}) or {}).get("sources", [])
            max_total = int(source.pop("max_episodes", 0) or 0)
            paths: list[dict] = []
            for ds in dataset_sources:
                for p in ds.get("paths", []) or []:
                    path = p.get("path") if isinstance(p, dict) else p
                    if path:
                        paths.append({**source, "path": path})
            if max_total > 0 and paths:
                per_path = max_total // len(paths)
                remainder = max_total % len(paths)
                capped_paths = []
                for i, item in enumerate(paths):
                    quota = per_path + (1 if i < remainder else 0)
                    if quota <= 0:
                        continue
                    capped_paths.append({**item, "max_episodes": quota})
                paths = capped_paths
            expanded.extend(paths)
        else:
            expanded.append(source)
    return expanded


def _build_trainer(cfg, wandb_run=None):
    """RLT algorithm dispatch (按 cfg.hyperparams.algorithm × cfg.model_type):
    - algorithm=sl  + rlt → RLTEncoderWarmupTrainer
    - algorithm=td3 + rlt → OffPolicyTrainer
    """
    if cfg.hyperparams.algorithm == "sl" and cfg.model_type == "rlt":
        from wall_x.rl.trainer.encoder_warmup_trainer import (
            RLTEncoderWarmupTrainer,
        )

        return RLTEncoderWarmupTrainer(train_config=cfg, wandb_run=wandb_run)

    if cfg.hyperparams.algorithm == "td3" and cfg.model_type == "rlt":
        # Runtime inputs live under cfg.rl; cfg.serving.model is only the
        # trainer -> model-service actor-weight push endpoint.
        # plus cfg.checkpoint.weight_version_persistence_path (pusher dedupe log).
        from wall_x.rl.trainer.off_policy_trainer import OffPolicyTrainer
        from wall_x.rl.adapters.rlt_td3 import RLTTD3Adapter
        from x2robot_dataset_v2.rl_sources import (
            OfflineEpisodeDataSource,
            RLDataSource,
        )
        from wall_x.rl.buffers import ReplayBuffer
        from x2robot_dataset_v2.rl_sources.episode_transition_builder import (
            EpisodeTransitionBuilder,
        )
        from wall_x.rl.ckpt_pusher import CkptPusher

        # Compute the content identity before any rank restores the frozen JAX
        # policy. Otherwise rank 0's full checkpoint scan competes with the
        # per-rank restores on CPFS, and early ranks block in the broadcast while
        # the remaining ranks are starved on I/O.
        _gate_pi0_hash = _compute_distributed_ckpt_model_hash(_base_ckpt_path(cfg))

        adapter = RLTTD3Adapter(cfg=cfg)
        rls = cfg.rl
        data_service = cfg.serving.data
        # F2.5: RLDataSource needs an ActionProcessor (+ cam_mapping/episode_type)
        # built from the served base ckpt's own dataset_config so RL ingest derives
        # proprio/action in the exact SL/serving space. Derived from
        # cfg.model.pi0_checkpoint_path, not from RLConfig.
        action_processor, cam_mapping, episode_type = _build_rl_action_processor(cfg)
        common_source_kwargs = dict(
            data_service_url=data_service.data_service_url,
            tag=data_service.tag,
            trainer_encoder_version=data_service.trainer_encoder_version,
            trainer_pi0_model_hash=_gate_pi0_hash,
            trainer_data_pipeline_version=data_service.trainer_data_pipeline_version,
            task_id=rls.task_id or None,
            camera_decode_workers=rls.camera_decode_workers,
            action_processor=action_processor,
            cam_mapping=cam_mapping,
            episode_type=episode_type,
            default_instruction=_resolve_base_policy_instruction(cfg),
        )
        offline_sources = _expand_offline_episode_sources(cfg)
        if offline_sources:
            data_source = OfflineEpisodeDataSource(
                episode_sources=offline_sources,
                shuffle_seed=getattr(cfg.hyperparams, "seed", 10233),
                **common_source_kwargs,
            )
        else:
            data_source = RLDataSource(**common_source_kwargs)
        buffer = ReplayBuffer(adapter.transition_schema())
        ckpt_pusher = CkptPusher(
            endpoint_url=cfg.serving.model.model_service_url + "/weights/update-actor",
            max_retries=cfg.serving.model.push_max_retries,
            persistence_path=cfg.checkpoint.weight_version_persistence_path,
        )
        builder = EpisodeTransitionBuilder(
            action_horizon=cfg.model.actor.action_horizon,
            chunk_size=cfg.model.actor.rl_chunk_size,
            stride=getattr(cfg.hyperparams, "transition_stride", 1),
        )
        return OffPolicyTrainer(
            train_config=cfg,
            adapter=adapter,
            data_source=data_source,
            replay_buffer=buffer,
            ckpt_pusher=ckpt_pusher,
            builder=builder,
            wandb_run=wandb_run,
        )

    raise ValueError(
        f"RLT entry only supports (hyperparams.algorithm, model_type) ∈ "
        f"{{(sl, rlt), (td3, rlt)}}; got "
        f"({cfg.hyperparams.algorithm!r}, {cfg.model_type!r}). "
        f"Use fsdp_trainer/train_fsdp.py for VLA / pi05 SL training."
    )


def main():
    args = parse_args()

    if args.log_to_file:
        import yaml as _yaml

        with open(args.config) as f:
            _tmp = _yaml.safe_load(f)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = _tmp.get("save_path") or _tmp.get("checkpoint", {}).get(
            "save_path", "./ckpt"
        )
        if args.debug:
            log_dir = "./ckpt/debug"
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"training_log_{timestamp}.log")
        sys.stdout = TeeOutput(log_file, mode="w")
        sys.stderr = TeeOutput(log_file.replace(".log", "_stderr.log"), mode="w")
        print(f"\n{'='*80}\nLOG TO FILE: {log_file}\n{'='*80}\n")

    torch.cuda.init()
    # 复用 distributed_trainer.setup_distributed (含 WALLX_DIST_TIMEOUT_MINUTES env 覆盖,
    # 与 fsdp_trainer 入口形态一致; 不要 inline torch.distributed.init_process_group
    # 以免 silently drop timeout override).
    setup_distributed()
    cfg = load_config(args.config, cli_args=args)
    wandb_run = setup_logger(cfg)

    try:
        trainer = _build_trainer(cfg, wandb_run=wandb_run)
        trainer.fit()
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback

        traceback.print_exc()
        raise
    finally:
        cleanup_distributed()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
