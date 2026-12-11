"""OffPolicyTrainer — strategy-backed off-policy RL trainer.

TD3 owns the replay/ingest/actor-critic loop. Model wrapping and gradient
coordination are delegated to the shared ``DistributionStrategy`` selected by
``distributed.backend``. The current RLT actor/critic recipe uses DDP because
the trainable modules are small.

当前 ingest/durability 契约以本文件实现为准。

## 仍 deferred 的 skeleton invariants

- AMP / grad_scaler / per-key `optimizer_step(opt_key)` — 本骨架直接 `optimizers[k].step()`
  绕过 base_trainer 的 grad_scaler 路径; phase 1 RLT 无 AMP 故 OK, phase 2 引入 AMP 需补.

## 当前 ingest / durability 流程

- 全局 discovery 只由 rank 0 按 committed cursor 请求，再广播候选；cursor 只在
  整页 queue 被所有 rank 排空后提交并进入 checkpoint。崩溃最多重读未提交页，
  不会跳过页内候选。
- owner rank 先做 gate、raw read 和 deferred transition build；可选 ingest filter
  在 frame materialization 前执行。随后按 transition/唯一 source-frame 成本跨 rank
  重平衡，再做 decode、base/encoder forward 和 `adapter.ingest_step`。
- 每个 rank 把自己的 transition 分片 push 到本地 ReplayBuffer，并原子写 replay
  delta/WAL。全部 rank 持久成功后汇总 pending IDs，仅 rank 0 批量
  `mark_consumed`；可重试错误保持全 rank lockstep，WAL 始终保留。
- 空 buffer 或 data-paced budget 耗尽时，所有 rank 进入 collective wait gate，按
  `empty_buffer_poll_seconds` 轮询 ingest；不会直接对空 buffer 调 `sample()`。
- 每轮日志包含 union/local transition、decode/forward、delta save、consumed commit
  和总耗时，可直接判断 ingest 进度与尾部 rank。

骨架职责:
- __init__: 持有 adapter / data_source / replay_buffer / ckpt_pusher / builder + cursor / rank / world_size
- _setup(): 据 adapter 三类 module specs 创建 models + optimizers
- _wrap_model(): config-selected distributed wrap
- _polyak_step(): tau soft update target ← source
- _compute_per_beta(): PER β linear anneal
- train_loop(): data-paced ingest/wait gate + 内层 G-step + checkpoint/可选 ckpt-push
- fit(): thin wrapper for entry-point parity with既有 FSDPTrainer.fit()
"""

import copy
import dataclasses
import math
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from wall_x.rl.adapters.off_policy_base import OffPolicyAdapter
from wall_x.rl.buffers.replay_persistence import ReplayPersistence
from wall_x.rl.checkpoint_utils import atomic_torch_save, load_frozen_state_dict
from wall_x.rl.ckpt_pusher import CkptPushFailed
from wall_x.trainer.fsdp_trainer.base_trainer import DistributedTrainer, barrier
from wall_x.trainer.fsdp_trainer.distribution_strategy import build_strategy

# Internal scheduling granularity, not an experiment hyperparameter. The planner
# also caps this at ceil(total_rows / world_size), so short episodes still use all
# ranks while contiguous chunks preserve obs/next source-frame reuse.
_PREDECODE_TRANSITION_CHUNK_SIZE = 128


class OffPolicyTrainer(DistributedTrainer):
    """Off-policy trainer; algorithm details are delegated to the adapter."""

    def __init__(
        self,
        train_config,
        adapter: OffPolicyAdapter,
        data_source,
        replay_buffer,
        ckpt_pusher,
        builder,
        wandb_run: Optional[Any] = None,
    ):
        super().__init__(train_config, wandb_run=wandb_run)
        self.adapter = adapter
        self.data_source = data_source
        self.replay_buffer = replay_buffer
        self.ckpt_pusher = ckpt_pusher
        self.builder = builder
        self.models: Dict[str, nn.Module] = {}
        self.optimizers: Dict[str, torch.optim.Optimizer] = {}
        self.strategy = build_strategy(
            dataclasses.asdict(self.cfg.distributed),
            device=self.device,
            local_rank=self.device.index,
            optimizer_type=self.cfg.hyperparams.optimizer.optimizer_type,
        )
        self.starting_step = 0
        # The committed cursor always points before any queued/in-flight candidate.
        # A fetched page has a separate pending cursor which becomes committed only
        # after every rank drains its page-local queue following durable ingest.
        # Checkpoints persist only the committed cursor, so crash recovery may replay
        # a page but can never jump over an unconsumed candidate.
        self.cursor: Optional[str] = None
        self._pending_discovery_cursor: Optional[str] = None
        self._has_pending_discovery_cursor = False
        self._discovery_candidates: List[Any] = []
        self._discovery_skipped: List[str] = []
        # Rank/world_size for trainer-side episode sharding. In distributed runs,
        # global rank 0 discovers once, broadcasts the ordered response, and each
        # rank owns response[rank::world_size].
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.replay_persistence = ReplayPersistence(
            replay_buffer,
            save_root=self.cfg.checkpoint.save_path,
            load_path=getattr(self.cfg.rl, "buffer_cache_load_path", None),
            rank=self.rank,
            world_size=self.world_size,
            logger=self.logger,
        )
        # Data-paced update budget (data-paced throttle): each rescan grants
        # (union_new / world_size) * update_to_data_ratio credits (one credit = one
        # global training step); each G-step consumes one. When it hits 0 the loop
        # blocks for new data. This enforces the TRUE update-to-data ratio online —
        # without it the loop trains at GPU speed on whatever's buffered, massively
        # over-training on sparse online data (actor drift / wrist tilt). Union count
        # is identical across ranks so the budget stays DDP-lockstep-consistent.
        self._update_budget = 0.0
        # H1 read-prefetch: rank-0 discovery + broadcast runs at a main-thread
        # collective point, then a 1-worker pool reads/builds this rank's NEXT
        # episode while the current champion forward + training steps run. Depth 1
        # means this rank holds at most two episodes' frames in host RAM.
        self._prefetch_pool = None
        self._prefetch_future = None
        # Episodes that deterministically fail this trainer's gate/read/build are
        # quarantined locally. They must not be reported as consumed because no
        # transition was durably accepted into a replay buffer, but without a local
        # quarantine the pull loop would rediscover the same invalid row forever.
        self._rejected_episode_ids: set[str] = set()
        # IDs are staged by _ingest_collect and committed only after every target
        # replay shard has accepted the gathered transition rows.
        self._pending_consumed_ids: List[str] = []
        self._has_recovered_pending_consumed_ids = False
        self._restored_update_budget: Optional[float] = None

    # -------- subclass-required abstract stubs (real impl: 后续 task) --------
    def val_loop(self):
        """Off-policy 训练通常不需要单独 val loop; 留 stub 满足 ABC."""
        return None

    def save_checkpoint(self, epoch: int, step: int = 0):
        """Save the off-policy multi-model/multi-optimizer training state.

        Output: <save_path>/epoch_<epoch>_step_<step>/ with two files:
            checkpoint.pt — training state:
                {"models": {"actor": ..., "critic": ..., "target_actor": ..., "target_critic": ...},
                 "optimizers": {"actor": ..., "critic": ...},
                 "global_step": ..., "epoch": ...}
            actor.pt — serving hot-swap package ({"actor": sd, "meta": {...}}, the
                format policy_factory.load_actor accepts directly).

        Frozen modules (adapter.frozen_module_specs(): encoder) are NOT
        serialized: they are loaded from an external ckpt path in _setup()
        (config model.encoder_checkpoint_path) and nothing ever reads them back
        from checkpoint.pt — dumping them only bloated every save. (The base
        policy is no longer a trainer-owned frozen module; the adapter's
        BasePolicyExtractor owns it privately.)

        Non-rank-zero ranks barrier-and-return. The trailing barrier lives in
        ``finally`` so a checkpoint failure cannot strand peers in NCCL.
        """
        import gc
        import os

        if not self.is_rank_zero:
            barrier()
            return
        try:
            save_dir = os.path.join(
                self.cfg.checkpoint.save_path, f"epoch_{epoch}_step_{step}"
            )
            os.makedirs(save_dir, exist_ok=True)

            def _unwrap(m):
                return m.module if isinstance(m, DDP) else m

            frozen_keys = set(self.adapter.frozen_module_specs().keys())
            models_state = {
                k: _unwrap(m).state_dict()
                for k, m in self.models.items()
                if k not in frozen_keys
            }
            optimizers_state = {
                k: opt.state_dict() for k, opt in self.optimizers.items()
            }
            actor_squash_output = bool(
                getattr(self.cfg.model.actor, "squash_output", False)
            )
            actor_forward_mode = str(
                getattr(self.cfg.model.actor, "forward_mode", "direct")
            )
            actor_residual_scale = float(
                getattr(self.cfg.model.actor, "residual_scale", 0.1)
            )
            actor_action_output_limit = float(
                getattr(self.cfg.model.actor, "action_output_limit", 0.0) or 0.0
            )
            projection_cfg = self.cfg.model.feature_projection
            checkpoint_meta = {
                "actor_squash_output": actor_squash_output,
                "actor_forward_mode": actor_forward_mode,
                "actor_residual_scale": actor_residual_scale,
                "actor_action_output_limit": actor_action_output_limit,
                "actor_use_feature_projections": bool(
                    projection_cfg.use_feature_projections
                ),
                "actor_z_proj_dim": int(projection_cfg.z_proj_dim),
                "actor_proprio_proj_dim": int(projection_cfg.proprio_proj_dim),
                "actor_action_proj_dim": int(projection_cfg.action_proj_dim),
            }
            state = {
                "models": models_state,
                "optimizers": optimizers_state,
                "global_step": step,
                "epoch": epoch,
                "update_budget": float(self._update_budget),
                "data_cursor": self.cursor,
                "meta": checkpoint_meta,
            }
            ckpt_path = os.path.join(save_dir, "checkpoint.pt")
            atomic_torch_save(state, ckpt_path)
            self.logger.info(f"[OffPolicyTrainer] saved checkpoint → {ckpt_path}")

            # Serving hot-swap package: actor-only, in the exact format
            # policy_factory.load_actor consumes — saves the manual
            # extract-actor-from-checkpoint step before a Stage-5 hot swap.
            actor_path = os.path.join(save_dir, "actor.pt")
            atomic_torch_save(
                {
                    "actor": models_state["actor"],
                    "meta": {
                        "global_step": step,
                        "epoch": epoch,
                        **checkpoint_meta,
                    },
                },
                actor_path,
            )
            self.logger.info(f"[OffPolicyTrainer] saved actor package → {actor_path}")
            del state
            gc.collect()
            torch.cuda.empty_cache()

            # Replay compaction is invoked by train_loop on every rank after this
            # rank-0 model/actor checkpoint barrier. Ingest itself writes only an
            # immutable delta before the source episode is marked consumed.
        finally:
            barrier()

    def load_model(self):
        """Off-policy trainer 不直接 load 单一 model; 模型创建走 _setup() + adapter specs.
        ABC stub."""
        return None

    def load_dataset(self):
        """Off-policy 训练 dataset = ReplayBuffer (注入式), 无 SL dataset load.
        ABC stub."""
        return None

    def backward(self, loss: torch.Tensor):
        """简化 backward; AMP / grad scaler 由后续 task 验证后补."""
        loss.backward()

    def clip_grad_norm(self, max_norm: float) -> torch.Tensor:
        """ABC compat — off-policy 多模型场景下用 _clip_one(model_key) 更精确,
        此处仅满足 base_trainer 抽象方法签名, 实际裁剪走 train_loop 内 _clip_one."""
        return torch.tensor(0.0)

    def _log_step_metrics(self, metrics: Dict[str, float], global_step: int) -> None:
        """Per-step metrics → wandb (no-op when wandb_run is None, e.g. non-rank-0
        or use_wandb=False). Merge critic + actor metrics into one log call to
        keep wandb step counter monotonic.

        Also injects global_step as a metric so wandb's x-axis is meaningful
        across train_loop / fit / resume cycles. Use wandb_run.log step kwarg
        (not just metric) so wandb's internal step counter matches our global_step.
        """
        interval = max(1, int(getattr(self.cfg.logging, "log_interval", 1)))
        if self.is_rank_zero and global_step % interval == 0:
            rendered = " ".join(
                f"{key}={float(value):.6g}" for key, value in sorted(metrics.items())
            )
            self.logger.info(f"[train-metrics] step={global_step} {rendered}")
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=global_step)

    def _collective_health_guard(
        self,
        component: str,
        loss: torch.Tensor,
        metrics: Dict[str, float],
        global_step: int,
    ) -> None:
        """Abort all DDP ranks together when Q/action numerics leave safe bounds."""
        h = self.cfg.hyperparams
        values = [float(loss.detach().abs().item())]
        values.extend(float(v) for v in metrics.values())
        nonfinite = any(not math.isfinite(v) for v in values)

        q_abs = max(
            float(metrics.get("q_abs_max", 0.0)),
            float(metrics.get("q_target_abs_max", 0.0)),
            float(metrics.get("actor_q_abs_max", 0.0)),
        )
        actor_abs = float(metrics.get("actor_action_abs_max", 0.0))
        q_limit = float(getattr(h, "max_abs_q_value", 0.0) or 0.0)
        actor_limit = float(getattr(h, "max_abs_actor_action", 0.0) or 0.0)
        local_bad = (
            (bool(getattr(h, "abort_on_nonfinite", True)) and nonfinite)
            or (q_limit > 0.0 and q_abs > q_limit)
            or (actor_limit > 0.0 and actor_abs > actor_limit)
        )

        status = torch.tensor(
            [
                float(local_bad),
                q_abs if math.isfinite(q_abs) else float("inf"),
                actor_abs if math.isfinite(actor_abs) else float("inf"),
            ],
            dtype=torch.float64,
            device=self.device,
        )
        if dist.is_initialized():
            dist.all_reduce(status, op=dist.ReduceOp.MAX)
        if status[0].item() > 0.5:
            message = (
                f"training health guard tripped at step={global_step} "
                f"component={component}: global_q_abs_max={status[1].item():.6g} "
                f"(limit={q_limit or 'disabled'}) "
                f"global_actor_abs_max={status[2].item():.6g} "
                f"(limit={actor_limit or 'disabled'}) nonfinite_local={nonfinite}"
            )
            self.logger.error(message)
            raise RuntimeError(message)

    def _has_global_critic_supervision(self, sample: Dict[str, Any]) -> bool:
        """Return whether any DDP rank sampled a reward-supervised row.

        Every rank must make the same optimizer-step decision. In particular,
        an all-BC batch has a connected zero critic loss; stepping AdamW on it
        would still decay critic weights despite having no critic target.
        """
        critic_mask = sample.get("critic_mask")
        if critic_mask is None:
            local_trusted = torch.tensor(1, dtype=torch.int64)
        else:
            local_trusted = (critic_mask > 0.5).sum().to(dtype=torch.int64)
        if dist.is_initialized():
            local_trusted = local_trusted.to(self.device)
            dist.all_reduce(local_trusted, op=dist.ReduceOp.SUM)
        return bool(local_trusted.item() > 0)

    def _clip_one(self, model_key: str, max_norm: float) -> torch.Tensor:
        """Clip one trainable module through the configured strategy."""
        return self.strategy.clip_grad_norm(
            self.models[model_key],
            max_norm,
            optimizer=self.optimizers[model_key],
        )

    # -------- properties --------
    @property
    def is_rank_zero(self) -> bool:
        return (not dist.is_initialized()) or (dist.get_rank() == 0)

    def _maybe_push_weights(self, global_step: int) -> None:
        """Periodic HTTP ckpt push (rank-0 guarded, sync R strategy).

        ``weight_push_interval <= 0`` disables HTTP push entirely (and avoids the
        ``global_step % 0`` ZeroDivisionError). Without an HTTP weight-management
        receiver, the trained actor reaches serving over the shared filesystem: the
        router reads the new actor ckpt server-side via the drain-gated ``/weights``
        transaction, driven by ``serving/tools/auto_swap_watcher.py`` instead. A push failure is
        non-fatal: log and continue rather than crashing the RL loop.
        """
        interval = self.cfg.hyperparams.weight_push_interval
        if interval <= 0 or global_step % interval != 0:
            return
        if self.is_rank_zero:
            blob, headers = self.adapter.build_push_payload(self.models)
            try:
                self.ckpt_pusher.push_blocking(blob, headers)
            except CkptPushFailed as e:
                self.logger.warning(
                    "[OffPolicyTrainer] ckpt push failed at step %d (non-fatal, "
                    "continuing; in-band WS hot-swap is the phase-1 loop-close path): %s",
                    global_step,
                    e,
                )
        if dist.is_initialized():
            dist.barrier()

    # -------- public entry --------
    def fit(self):
        """Entry-point parity with既有 FSDPTrainer.fit() (train_fsdp.py main 调它).
        真实 loop logic 在 train_loop()."""
        try:
            return self.train_loop()
        finally:
            self.replay_persistence.shutdown()

    # -------- setup / wiring --------
    def _setup(self):
        """据 adapter 三类 module specs wire 起 models + optimizers."""
        trainable = self.adapter.trainable_module_specs()
        target = self.adapter.target_module_specs()
        frozen = self.adapter.frozen_module_specs()

        # === assertions per ModuleSpec docstring 约束 ===
        for k, spec in trainable.items():
            assert (
                spec.optimizer_cfg is not None
            ), f"trainable {k!r} must have optimizer_cfg"
        for k, src_key in target.items():
            assert (
                src_key in trainable
            ), f"target {k!r} source {src_key!r} not in trainable_module_specs"
        for k, spec in frozen.items():
            assert (
                spec.optimizer_cfg is None
            ), f"frozen {k!r} must not have optimizer_cfg"
            assert (
                spec.load_ckpt_path is not None
            ), f"frozen {k!r} must have load_ckpt_path"

        # === trainable: factory → unconditional strategy wrap → optimizer ===
        # ModuleSpec.fsdp_wrap_policy is a legacy field and must not decide
        # whether distributed wrapping happens. The configured strategy always
        # wraps every trainable module.
        for k, spec in trainable.items():
            m = spec.factory()
            m = self._wrap_model(m)
            self.models[k] = m
            self.optimizers[k] = self._create_optimizer_from_cfg(m, spec.optimizer_cfg)

        # === target: deep copy from source; no optimizer; freeze grads ===
        for k, src_key in target.items():
            self.models[k] = copy.deepcopy(self.models[src_key])
            for p in self.models[k].parameters():
                p.requires_grad_(False)

        # === frozen: factory → load ckpt (strict=False) → eval + no_grad ===
        # File-extension dispatch: ``torch.load`` cannot read `.safetensors`
        # (returns no usable state dict, then ``load_state_dict(strict=False)``
        # silently no-ops → frozen module ends up random-init, e.g. Pi 0.5 base
        # is silently NOT loaded). Use checkpoint_utils.load_frozen_state_dict.
        for k, spec in frozen.items():
            m = spec.factory()
            state = load_frozen_state_dict(spec.load_ckpt_path)
            missing, unexpected = m.load_state_dict(state, strict=False)
            if missing or unexpected:
                # Surface load mismatches loudly — base policy / encoder ckpts
                # with name-mismatched keys would silently produce a random
                # frozen module otherwise.
                self.logger.warning(
                    f"[{self.__class__.__name__}._setup] frozen {k!r} load: "
                    f"{len(missing)} missing / {len(unexpected)} unexpected keys"
                )
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()
            m = m.to(
                self.device
            )  # frozen modules also need to be on GPU (CPU bf16 layer_norm unsupported)
            self.models[k] = m

        # === (a) online warmstart: resume trainable actor/critic(+targets)+optim from
        # <save_path>/checkpoint.pt. The trainable modules built above are factory-fresh
        # (random init); the frozen champion/encoder are loaded separately and are NOT in
        # checkpoint.pt. Without this, the ONLINE phase would learn from scratch on sparse
        # online data. Seed = the published warmup actor's checkpoint.pt (actor + twin
        # critic + targets + optim). Saved sub-dir ckpts live in epoch_*/ , so this
        # top-level seed is only the warmstart, never a self-overwrite.
        import os as _os_resume

        _resume_path = self._resolve_trainable_resume_path()
        if _os_resume.path.isfile(_resume_path):
            _ckpt = torch.load(_resume_path, map_location=self.device)
            _resume_meta = _ckpt.get("meta") or {}
            _expected_action_output_limit = float(
                getattr(self.cfg.model.actor, "action_output_limit", 0.0) or 0.0
            )
            _resume_action_output_limit = _resume_meta.get("actor_action_output_limit")
            if (
                _expected_action_output_limit > 0.0
                and _resume_action_output_limit is None
            ):
                raise ValueError(
                    "trainable checkpoint is missing actor_action_output_limit "
                    f"metadata required by config={_expected_action_output_limit}: "
                    f"{_resume_path}"
                )
            if _resume_action_output_limit is not None and not math.isclose(
                float(_resume_action_output_limit),
                _expected_action_output_limit,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "trainable checkpoint/config action ABI mismatch: "
                    f"actor_action_output_limit={_resume_action_output_limit} in "
                    f"{_resume_path}, config={_expected_action_output_limit}"
                )
            _frozen_keys = set(self.adapter.frozen_module_specs().keys())

            def _unwrap_resume(m):
                return m.module if isinstance(m, DDP) else m

            _loaded = []
            for _k, _sd in _ckpt.get("models", {}).items():
                if _k in _frozen_keys or _k not in self.models:
                    continue
                _unwrap_resume(self.models[_k]).load_state_dict(_sd, strict=True)
                _loaded.append(_k)
            for _k, _osd in _ckpt.get("optimizers", {}).items():
                if _k in self.optimizers:
                    self._load_optimizer_state(_k, _osd)
            self.starting_step = int(_ckpt.get("global_step", 0))
            _is_regular_save = _os_resume.path.abspath(
                _os_resume.path.dirname(_resume_path)
            ) != _os_resume.path.abspath(self.cfg.checkpoint.save_path)
            if _is_regular_save and "update_budget" in _ckpt:
                self._restored_update_budget = float(_ckpt["update_budget"])
            if _is_regular_save and "data_cursor" in _ckpt:
                restored_cursor = _ckpt["data_cursor"]
                if restored_cursor is not None and not isinstance(restored_cursor, str):
                    raise ValueError(
                        "checkpoint data_cursor must be a string or None, got "
                        f"{type(restored_cursor).__name__}"
                    )
                self.cursor = restored_cursor
            self.logger.info(
                f"[OffPolicyTrainer._setup] (a) resumed trainable state from "
                f"{_resume_path}: models={_loaded} "
                f"optimizers={list(_ckpt.get('optimizers', {}).keys())} "
                f"starting_step={self.starting_step} data_cursor={self.cursor!r}"
            )

        # Replay state is independent from trainable-state resume. In particular,
        # a new experiment may intentionally initialize fresh actor/critic weights
        # while reusing expensive z_rl/ref_action shards from a prior ingest.
        recovery = self.replay_persistence.restore()
        self._pending_consumed_ids = list(
            dict.fromkeys(
                self._pending_consumed_ids + list(recovery.pending_consumed_ids)
            )
        )
        self._has_recovered_pending_consumed_ids = bool(recovery.pending_consumed_ids)

    def _load_optimizer_state(self, key: str, state_dict: dict) -> None:
        """Restore optimizer moments while honoring the current configured LR."""
        optimizer = self.optimizers[key]
        configured_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(state_dict)
        restored_lrs = [group["lr"] for group in optimizer.param_groups]
        if len(restored_lrs) != len(configured_lrs):
            raise ValueError(
                f"optimizer {key!r} checkpoint has {len(restored_lrs)} parameter "
                f"groups, but the current config creates {len(configured_lrs)}"
            )
        for group, configured_lr in zip(optimizer.param_groups, configured_lrs):
            group["lr"] = configured_lr
        self.logger.info(
            f"[OffPolicyTrainer._setup] restored optimizer {key!r} state; "
            f"checkpoint_lrs={restored_lrs} configured_lrs={configured_lrs}"
        )

    def _resolve_trainable_resume_path(self) -> str:
        """Resolve actor/critic resume checkpoint for crash restart.

        A top-level ``checkpoint.pt`` is the explicit warmstart seed. Once this
        run has produced a regular save under ``epoch_*_step_*``, the newest
        regular save supersedes the seed so crash recovery cannot roll the model
        and optimizer back while loading a newer replay shard.
        """
        import glob as _glob
        import os as _os
        import re as _re

        save_path = self.cfg.checkpoint.save_path
        top_level = _os.path.join(save_path, "checkpoint.pt")
        candidates = _glob.glob(
            _os.path.join(save_path, "epoch_*_step_*", "checkpoint.pt")
        )

        def _step(path: str) -> int:
            m = _re.search(r"_step_(\d+)(?:/|$)", path)
            return int(m.group(1)) if m else -1

        if candidates:
            return max(candidates, key=_step)
        return top_level

    def _min_buffer_len(self) -> int:
        """Global MIN of local replay-buffer length across all ranks.

        The collective wait-for-data gate keys off this: training may only start
        once EVERY rank has enough data, otherwise a rank that fills first enters
        the G-step and blocks on the first DDP all-reduce (in backward) waiting for
        ranks still ingesting → NCCL watchdog timeout. Single-rank → plain len.
        """
        n = len(self.replay_buffer)
        if dist.is_initialized() and self.world_size > 1:
            t = torch.tensor([n], device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            return int(t.item())
        return n

    def _finite_source_has_no_producible_data(self, union_n: int) -> bool:
        """Return a globally consistent exhaustion decision for finite sources.

        ``_ingest_and_redistribute`` returns the all-rank union size, so ``union_n``
        is identical on every rank.  For a finite source (identified by its
        ``is_exhausted`` capability), an empty union means every rank completed a
        discovery pass without producing replay rows.  This includes episodes that
        were deliberately quarantined in ``_rejected_episode_ids`` and therefore
        were not falsely marked consumed.

        Do not call ``is_exhausted(rank, world_size)`` here: its answer is rank-local
        and only accounts for consumed IDs.  If bad episodes belong to a subset of
        ranks, branching on that local answer desynchronizes the DDP collective
        sequence and eventually triggers the NCCL watchdog.
        """
        is_exhausted = getattr(self.data_source, "is_exhausted", None)
        return union_n == 0 and callable(is_exhausted)

    @staticmethod
    def _transition_rows(d: Dict[str, "np.ndarray"]) -> int:
        """Leading-dim row count of a transition dict ({} → 0)."""
        if not d:
            return 0
        return int(next(iter(d.values())).shape[0])

    @staticmethod
    def _concat_transition_dicts(
        dicts: List[Dict[str, "np.ndarray"]],
    ) -> Dict[str, "np.ndarray"]:
        """Concatenate a list of per-source transition dicts along the row axis.

        Empty / falsy dicts are skipped. Field order is taken from the first
        non-empty dict; all non-empty dicts must share the same schema keys. The
        input list order is preserved, so callers that pass rank-ordered gathered
        dicts get a deterministic, identical-on-every-rank union.
        """
        import numpy as _np

        nonempty = [d for d in dicts if d]
        if not nonempty:
            return {}
        keys = list(nonempty[0].keys())
        return {k: _np.concatenate([d[k] for d in nonempty], axis=0) for k in keys}

    def _uses_predecode_transition_rebalance(self) -> bool:
        """Whether this run can redistribute metadata-only transitions safely."""
        source_materializer = getattr(
            type(self.data_source),
            "materialize_transition_frames_from_source",
            None,
        )
        return bool(
            dist.is_initialized()
            and self.world_size > 1
            and callable(source_materializer)
        )

    @staticmethod
    def _transition_source_frame_ids(
        transitions: List[Dict[str, Any]],
    ) -> set[int]:
        """Unique source-MP4 frames required by a transition collection."""
        frame_ids: set[int] = set()
        for transition in transitions:
            try:
                frame_ids.add(int(transition["source_frame_idx"]))
                frame_ids.add(int(transition["next_source_frame_idx"]))
            except KeyError as exc:
                raise RuntimeError(
                    "pre-decode transition rebalance requires source frame "
                    "coordinates from EpisodeTransitionBuilder"
                ) from exc
        return frame_ids

    @classmethod
    def _plan_predecode_transition_chunks(
        cls,
        produced_by_rank: List[Any],
        *,
        world_size: int,
        max_chunk_size: int,
    ) -> tuple[List[List[Dict[str, Any]]], List[int], List[int], int]:
        """Split episodes contiguously and greedily balance unique decode work.

        The planner operates only on low-dimensional transition descriptors. A
        chunk remains contiguous in episode time, preserving most obs/next frame
        reuse. Assignment cost is the incremental number of unique source frames
        the target rank must decode, not just transition count.
        """
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        if max_chunk_size < 1:
            raise ValueError("max_chunk_size must be >= 1")

        episodes = []
        total_rows = 0
        for owner_rank, produced in enumerate(produced_by_rank):
            if not produced:
                continue
            ep, transitions, _skipped, _read_s = produced
            if ep is None or not transitions:
                continue
            episode_id = str(ep.episode_id)
            rows = list(transitions)
            episodes.append((owner_rank, episode_id, ep, rows))
            total_rows += len(rows)

        assignments: List[List[Dict[str, Any]]] = [[] for _ in range(world_size)]
        if total_rows == 0:
            return assignments, [0] * world_size, [0] * world_size, 0

        effective_chunk_size = min(
            max_chunk_size,
            max(1, math.ceil(total_rows / world_size)),
        )
        chunks: List[Dict[str, Any]] = []
        for owner_rank, episode_id, ep, transitions in episodes:
            for start in range(0, len(transitions), effective_chunk_size):
                chunk_transitions = transitions[start : start + effective_chunk_size]
                frame_ids = cls._transition_source_frame_ids(chunk_transitions)
                chunks.append(
                    {
                        "owner_rank": owner_rank,
                        "episode_id": episode_id,
                        "episode": ep,
                        "start": start,
                        "transitions": chunk_transitions,
                        "frame_ids": frame_ids,
                    }
                )

        chunks.sort(
            key=lambda chunk: (
                -len(chunk["frame_ids"]),
                -len(chunk["transitions"]),
                chunk["owner_rank"],
                chunk["episode_id"],
                chunk["start"],
            )
        )
        frame_loads = [0] * world_size
        row_loads = [0] * world_size
        rank_episode_frames: List[Dict[tuple[int, str], set[int]]] = [
            {} for _ in range(world_size)
        ]
        for chunk in chunks:
            episode_key = (chunk["owner_rank"], chunk["episode_id"])
            target_costs = []
            for rank in range(world_size):
                existing = rank_episode_frames[rank].get(episode_key, set())
                incremental_frames = len(chunk["frame_ids"] - existing)
                target_costs.append(
                    (
                        frame_loads[rank] + incremental_frames,
                        row_loads[rank] + len(chunk["transitions"]),
                        len(assignments[rank]),
                        rank,
                    )
                )
            target_rank = min(range(world_size), key=target_costs.__getitem__)
            existing = rank_episode_frames[target_rank].setdefault(episode_key, set())
            new_frames = chunk["frame_ids"] - existing
            existing.update(chunk["frame_ids"])
            frame_loads[target_rank] += len(new_frames)
            row_loads[target_rank] += len(chunk["transitions"])
            assignments[target_rank].append(chunk)

        return assignments, frame_loads, row_loads, effective_chunk_size

    def _wrap_model(self, model: nn.Module) -> nn.Module:
        """Wrap a trainable module with ``distributed.backend``."""
        return self.strategy.wrap(model)

    def _create_optimizer_from_cfg(self, model: nn.Module, opt_cfg: dict):
        """从 optimizer_cfg dict 创建 optimizer.

        opt_cfg 形如 {'name': 'AdamW', 'lr': 1e-4}.
        当前仅支持 AdamW / SGD; 后续算法需要更多类型时扩展本路由.
        """
        name = opt_cfg.get("name", "AdamW")
        lr = opt_cfg["lr"]
        if name == "AdamW":
            return torch.optim.AdamW(model.parameters(), lr=lr)
        if name == "SGD":
            return torch.optim.SGD(model.parameters(), lr=lr)
        raise ValueError(f"Unknown optimizer name: {name!r}")

    # -------- training-time helpers --------
    def _polyak_step(self):
        """Soft update: target ← (1 - τ) target + τ source for each target spec."""
        tau = self.cfg.hyperparams.tau
        for tgt_key, src_key in self.adapter.target_module_specs().items():
            with torch.no_grad():
                for tgt_p, src_p in zip(
                    self.models[tgt_key].parameters(),
                    self.models[src_key].parameters(),
                ):
                    tgt_p.data.mul_(1.0 - tau).add_(src_p.data, alpha=tau)

    def _compute_per_beta(self, global_step: int) -> float:
        """Linear anneal: start → end over per_beta_anneal_steps."""
        h = self.cfg.hyperparams
        if global_step >= h.per_beta_anneal_steps:
            return h.per_beta_end
        ratio = global_step / max(1, h.per_beta_anneal_steps)
        return h.per_beta_start + ratio * (h.per_beta_end - h.per_beta_start)

    def _uses_shared_discovery_cursor(self) -> bool:
        """Whether all ranks scan one globally ordered Data Service stream."""
        return bool(getattr(self.data_source, "discovery_is_globally_shared", False))

    def _all_discovery_queues_drained(self) -> bool:
        """Return true only when no rank still owns a candidate from the fetched page."""
        local_has_candidates = bool(self._discovery_candidates)
        if (
            self._uses_shared_discovery_cursor()
            and dist.is_initialized()
            and self.world_size > 1
        ):
            any_candidates = torch.tensor(
                [1 if local_has_candidates else 0],
                dtype=torch.int32,
                device=self.device,
            )
            dist.all_reduce(any_candidates, op=dist.ReduceOp.MAX)
            return not bool(any_candidates.item())
        return not local_has_candidates

    def _commit_pending_discovery_cursor(self) -> None:
        """Commit a fetched page boundary after every candidate queue is drained."""
        if not self._has_pending_discovery_cursor:
            return
        self.cursor = self._pending_discovery_cursor
        self._pending_discovery_cursor = None
        self._has_pending_discovery_cursor = False

    # -------- main loop --------
    def _discover_episode_candidates(self):
        """Discover once on rank 0 and return this rank's valid cost-bucketed shard.

        Object broadcast runs on the main thread, outside the read-prefetch worker,
        so it cannot race DDP gradient collectives. Pagination continues until every
        rank has a gate-valid candidate or the server cursor is exhausted. In DDP,
        consistency filtering happens before sharding, then valid rows are ordered by
        descending archive size. Round-robin over that order groups similarly sized
        episodes into the same ingest wave, reducing tail-rank wait at all_gather.
        """
        import os as _os

        _kw: Dict[str, Any] = {}
        _lim = _os.environ.get("RLT_INGEST_DISCOVER_LIMIT")
        if _lim:
            _kw["limit"] = int(_lim)

        shared_discovery = self._uses_shared_discovery_cursor()
        distributed = dist.is_initialized() and self.world_size > 1 and shared_discovery
        candidates = []
        skipped: List[str] = []
        scan_cursor = self.cursor
        visited_cursors: set[str | None] = set()
        distributed_valid_offset = 0
        saw_page = False
        page_start_cursor = scan_cursor
        next_cursor = scan_cursor
        while scan_cursor not in visited_cursors:
            visited_cursors.add(scan_cursor)
            page_start_cursor = scan_cursor
            source_exc = None
            if distributed:
                response: List[Optional[Dict[str, Any]]] = [None]
                if self.rank == 0:
                    try:
                        eps, next_cursor = self.data_source.discover_new(
                            last_cursor=scan_cursor,
                            rank=0,
                            world_size=1,
                            **_kw,
                        )
                        valid_eps = []
                        rejected_eps = []
                        for ep in eps:
                            if ep.episode_id in self._rejected_episode_ids:
                                continue
                            gate = self.data_source.consistency_gate(ep)
                            if gate.pass_:
                                valid_eps.append(ep)
                            else:
                                rejected_eps.append((ep.episode_id, gate.reason))

                        # Data Service's compressed archive size is a cheap,
                        # stable proxy for frame decode/build work. Stable sorting
                        # preserves server order when the hint is unavailable.
                        valid_eps.sort(
                            key=lambda ep: int(getattr(ep, "tar_size", 0) or 0),
                            reverse=True,
                        )
                        response[0] = {
                            "status": "ok",
                            "episodes": valid_eps,
                            "rejected": rejected_eps,
                            "next_cursor": next_cursor,
                        }
                    except Exception as exc:
                        source_exc = exc
                        response[0] = {
                            "status": (
                                "retry"
                                if exc.__class__.__name__ == "RLDataSourceError"
                                else "fatal"
                            ),
                            "error_type": exc.__class__.__name__,
                            "error": str(exc),
                        }
                dist.broadcast_object_list(response, src=0, device=self.device)
                result = response[0]
                if not isinstance(result, dict):
                    raise RuntimeError("rank-0 discovery broadcast returned no payload")
                if result["status"] == "retry":
                    if self.rank == 0:
                        self.logger.warning(
                            "[OffPolicyTrainer] data-source discovery unavailable; "
                            "skipping this ingest round and retrying later: %s",
                            result["error"],
                        )
                    return [], skipped
                if result["status"] == "fatal":
                    if self.rank == 0 and source_exc is not None:
                        raise source_exc
                    raise RuntimeError(
                        "rank-0 data-source discovery failed: "
                        f"{result['error_type']}: {result['error']}"
                    )
                for episode_id, reason in result.get("rejected", []):
                    self._rejected_episode_ids.add(episode_id)
                    skipped.append(episode_id)
                    if self.rank == 0:
                        self.logger.warning(
                            "[OffPolicyTrainer] locally rejecting episode %s: "
                            "consistency gate failed: %s",
                            episode_id,
                            reason,
                        )
                valid_eps = result["episodes"]
                eps = [
                    ep
                    for index, ep in enumerate(valid_eps)
                    if (distributed_valid_offset + index) % self.world_size == self.rank
                ]
                distributed_valid_offset += len(valid_eps)
                next_cursor = result["next_cursor"]
            else:
                try:
                    eps, next_cursor = self.data_source.discover_new(
                        last_cursor=scan_cursor,
                        rank=self.rank,
                        world_size=self.world_size,
                        **_kw,
                    )
                except Exception as exc:
                    if exc.__class__.__name__ != "RLDataSourceError":
                        raise
                    self.logger.warning(
                        "[OffPolicyTrainer] data-source discovery unavailable; "
                        "skipping this ingest round and retrying later: %s",
                        exc,
                    )
                    return [], skipped

            if distributed:
                candidates.extend(eps)
            else:
                for ep in eps:
                    if ep.episode_id in self._rejected_episode_ids:
                        continue
                    gate = self.data_source.consistency_gate(ep)
                    if gate.pass_:
                        candidates.append(ep)
                        continue
                    self._rejected_episode_ids.add(ep.episode_id)
                    skipped.append(ep.episode_id)
                    self.logger.warning(
                        "[OffPolicyTrainer] locally rejecting episode %s: "
                        "consistency gate failed: %s",
                        ep.episode_id,
                        gate.reason,
                    )

            saw_page = True

            if distributed:
                all_have_candidate = torch.tensor(
                    [1 if candidates else 0], dtype=torch.int32, device=self.device
                )
                dist.all_reduce(all_have_candidate, op=dist.ReduceOp.MIN)
                all_have_candidate = bool(all_have_candidate.item())
            else:
                all_have_candidate = bool(candidates)
            if all_have_candidate or next_cursor is None or next_cursor == scan_cursor:
                break
            scan_cursor = next_cursor

        if shared_discovery and saw_page:
            # Data Service uses a keyset cursor over (updated_at, episode_id).
            # A non-null next_cursor is the boundary after the fetched page. At the
            # tail the API returns null, so retain that final page's start cursor as
            # a polling anchor; resetting to None would rescan the entire history.
            # The boundary remains pending until every queued candidate is durably
            # processed, which prevents page-local candidates from being skipped.
            self._pending_discovery_cursor = (
                next_cursor if next_cursor is not None else page_start_cursor
            )
            self._has_pending_discovery_cursor = True
        return candidates, skipped

    def _produce_episode(self, candidates=None, skipped=None):
        """Read and build one valid episode from this rank's candidates.

        Discovery normally runs synchronously before this method is submitted to
        the prefetch worker. A direct call performs discovery itself for cold start.

        Returns (ep, transitions, skipped_ids, read_build_s); ep/transitions are None
        when the shard has no valid episode. Rejected IDs are quarantined only in this
        process; they are deliberately NOT reported consumed because no replay row was
        durably written. Does NOT forward or mark_consumed - the main thread commits
        consumption only after replay-buffer push succeeds."""
        import time as _time

        if candidates is None:
            candidates, skipped = self._discover_episode_candidates()
        else:
            skipped = list(skipped or [])
        for ep in candidates:
            _t0 = _time.time()
            built_transition_count = 0
            try:
                materialize_frames = getattr(
                    type(self.data_source),
                    "materialize_transition_frames",
                    None,
                )
                deferred_decode = callable(materialize_frames)
                if deferred_decode:
                    raw = self.data_source.read_episode_raw(ep, decode_frames=False)
                else:
                    raw = self.data_source.read_episode_raw(ep)
                transitions = self.builder.build(raw)
                built_transition_count = len(transitions)
                transitions = self.adapter.filter_ingest_transitions(transitions)
                if (
                    transitions
                    and deferred_decode
                    and not self._uses_predecode_transition_rebalance()
                ):
                    self.data_source.materialize_transition_frames(raw, transitions)
            except Exception as exc:
                if exc.__class__.__name__ != "RLDataSourceError":
                    raise
                self.logger.warning(
                    "[OffPolicyTrainer] locally rejecting episode %s after "
                    "data-source read/build error: %s",
                    ep.episode_id,
                    exc,
                )
                self._rejected_episode_ids.add(ep.episode_id)
                skipped.append(ep.episode_id)
                continue
            t_read = _time.time() - _t0
            if built_transition_count == 0:
                # A valid episode filtered to zero rows is returned and consumed
                # once; only a genuinely empty builder result is quarantined.
                self._rejected_episode_ids.add(ep.episode_id)
                skipped.append(ep.episode_id)
                self.logger.warning(
                    "[OffPolicyTrainer] locally rejecting episode %s: "
                    "transition builder returned no rows",
                    ep.episode_id,
                )
                continue
            return ep, transitions, skipped, t_read
        return None, None, skipped, 0.0

    def _produce_queued_episode(self, skipped=None):
        """Consume at most one usable episode while preserving the rest of the page."""
        skipped = list(skipped or [])
        while self._discovery_candidates:
            candidate = self._discovery_candidates.pop(0)
            produced = self._produce_episode([candidate], skipped)
            if produced[0] is not None:
                return produced
            skipped = produced[2]
        return None, None, skipped, 0.0

    def _start_prefetch(self):
        """Prefetch one queued episode, discovering only after all page queues drain.

        This method must be called only after the current round's replay push and
        mark-consumed commit. Cursor advancement therefore cannot overtake an
        episode whose replay delta is not durable yet.
        """
        import concurrent.futures as _cf

        if self._prefetch_future is not None:
            raise RuntimeError(
                "cannot start ingest prefetch while one is already active"
            )
        if self._prefetch_pool is None:
            self._prefetch_pool = _cf.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rlt-ingest-prefetch"
            )

        if self._all_discovery_queues_drained():
            self._commit_pending_discovery_cursor()
            candidates, skipped = self._discover_episode_candidates()
            self._discovery_candidates.extend(candidates)
            self._discovery_skipped.extend(skipped)

        skipped = self._discovery_skipped
        self._discovery_skipped = []
        self._prefetch_future = self._prefetch_pool.submit(
            self._produce_queued_episode, skipped
        )

    def _take_produced(self):
        """Return the prefetched episode (blocking on the in-flight bg read), or
        start the same queued path on cold start (first rescan)."""
        if self._prefetch_future is None:
            self._start_prefetch()
        fut = self._prefetch_future
        self._prefetch_future = None
        return fut.result()

    def _ingest_collect(self) -> Dict[str, "np.ndarray"]:
        """Prepare ONE prefetched episode: champion forward, then stage its ID.

        read+build ran on the prefetch thread, overlapping this
        round's forward and the prior round's training steps (H1). At most one episode's
        transitions per call per rank, so all_gather_object stays in lockstep exactly
        as before — prefetch only moves the READ earlier, never the forward.

        Discovery is sharded per rank so the costly forward runs in parallel across
        ranks with no duplicated compute. Produced transitions are NOT pushed here —
        the caller (_ingest_and_redistribute) all-gathers and pushes an even disjoint
        slice. The source ID is marked consumed only after those pushes succeed."""
        import time as _time

        if self._pending_consumed_ids:
            raise RuntimeError(
                "cannot collect a new episode while consumed IDs are still uncommitted: "
                f"{self._pending_consumed_ids}"
            )
        ep, transitions, skipped, t_read = self._take_produced()
        per_ep: List[Dict[str, "np.ndarray"]] = []
        ingested_id = None
        n_tr = 0
        t_ingest = 0.0
        if ep is not None:
            if transitions:
                # Wrap ingest_step in autocast_context: Pi 0.5 + encoder frozen modules are
                # bf16 (cast in _setup); input images arrive fp32 -> without autocast SigLIP
                # LayerNorm raises "expected Float but found BFloat16". Needs yaml
                # distributed.use_amp=true for autocast to fire; else nullcontext + crash.
                _t1 = _time.time()
                with self.autocast_context():
                    buf_ready = self.adapter.ingest_step(transitions, self.models)
                t_ingest = _time.time() - _t1
                if buf_ready:
                    # normalize torch -> CPU numpy so the dict is cheaply picklable for
                    # all_gather_object in _ingest_and_redistribute.
                    per_ep.append(
                        {
                            k: (
                                v.detach().cpu().numpy()
                                if torch.is_tensor(v)
                                else np.asarray(v)
                            )
                            for k, v in buf_ready.items()
                        }
                    )
                    self._pending_consumed_ids.append(ep.episode_id)
                    ingested_id = ep.episode_id
                    n_tr = len(transitions)
            else:
                # The episode was valid but no row passed the configured gate.
                # Stage its ID at the normal commit point to avoid rediscovery.
                self._pending_consumed_ids.append(ep.episode_id)
                ingested_id = ep.episode_id
        # The next prefetch is kicked by _ingest_and_redistribute only after buffer
        # push and consumed commit. It drains the current discovery page before
        # committing that page's cursor and discovering another page.
        if ingested_id is not None:
            # DistributedLogger records every rank in rank_N.log while keeping
            # stdout rank-0-only. read_build_s ran on the prefetch thread and
            # overlapped with the prior round's forward + training.
            self.logger.info(
                f"[ingest-timing] rank={self.rank} ep={ingested_id} "
                f"n_transitions={n_tr} read_build_s={t_read:.1f}(prefetched) "
                f"ingest_forward_s={t_ingest:.1f} "
                f"s_per_1k_tr={(t_ingest / max(n_tr, 1) * 1000):.2f} "
                f"skipped_invalid={len(skipped)}"
            )
        return self._concat_transition_dicts(per_ep)

    def _sync_consumed_state_locally(self, ids: List[str]) -> None:
        """Mirror committed IDs into a rank-local data-source cache, if it has one."""
        if not ids:
            return
        sync = getattr(type(self.data_source), "sync_consumed", None)
        if callable(sync):
            sync(self.data_source, ids)
            return
        consumed = getattr(self.data_source, "_consumed", None)
        if isinstance(consumed, set):
            consumed.update(ids)

    def _commit_pending_consumed(self) -> None:
        """Commit staged IDs after their transitions are durable in shard caches."""
        if not self._pending_consumed_ids:
            return
        ids = list(self._pending_consumed_ids)
        self._commit_consumed_ids(ids)
        self._sync_consumed_state_locally(ids)
        self._pending_consumed_ids.clear()

    def _commit_consumed_ids(self, ids: List[str]) -> None:
        """Commit one already-durable batch and validate the full DS ack."""
        if not ids:
            return
        result = self.data_source.mark_consumed(ids)
        not_found = list(getattr(result, "not_found", []) or [])
        if not_found:
            raise RuntimeError(
                "data service could not mark replay-durable episode(s) consumed: "
                f"not_found={not_found} requested={ids}"
            )
        acknowledged = set(getattr(result, "marked", []) or []) | set(
            getattr(result, "already_consumed", []) or []
        )
        missing_ack = [
            episode_id for episode_id in ids if episode_id not in acknowledged
        ]
        if missing_ack:
            raise RuntimeError(
                "data service returned an incomplete mark-consumed acknowledgement: "
                f"missing={missing_ack} requested={ids}"
            )

    @staticmethod
    def _is_retryable_consumed_commit_error(exc: Exception) -> bool:
        """Return whether a transport/server-pressure failure is safe to retry."""
        message = str(exc).lower()
        retryable_markers = (
            "timed out",
            "timeout",
            "connection",
            "temporarily unavailable",
            "remote disconnected",
            "too many requests",
            "408 client error",
            "429 client error",
            "500 server error",
            "502 server error",
            "503 server error",
            "504 server error",
        )
        return any(marker in message for marker in retryable_markers)

    def _commit_pending_consumed_retrying(self) -> None:
        """Retry a single-rank transient DS commit without dropping durable WAL."""
        max_retries = int(
            getattr(self.cfg.hyperparams, "consumed_commit_max_retries", 15)
        )
        if max_retries < 0:
            raise ValueError("consumed_commit_max_retries must be >= 0")
        retries = 0
        while self._pending_consumed_ids:
            try:
                self._commit_pending_consumed()
                return
            except Exception as exc:
                if not self._is_retryable_consumed_commit_error(exc):
                    raise
                if retries >= max_retries:
                    raise RuntimeError(
                        "consumed commit exhausted "
                        f"{max_retries} retries; replay WAL is durable and "
                        "pending episode IDs were preserved for restart"
                    ) from exc
                delay_s = min(2.0 * (2**retries), 60.0)
                self.logger.warning(
                    "[consumed-commit] transient DS failure; WAL is durable and "
                    "training will wait %.1fs before retry %d/%d: %s",
                    delay_s,
                    retries + 1,
                    max_retries,
                    exc,
                )
                time.sleep(delay_s)
                retries += 1

    def _commit_pending_consumed_distributed(self) -> None:
        """Commit every rank's durable IDs through one coordinated rank-0 POST."""
        if not (dist.is_initialized() and self.world_size > 1):
            self._commit_pending_consumed_retrying()
            return

        pending_by_rank: List[Optional[List[str]]] = [None] * self.world_size
        dist.all_gather_object(pending_by_rank, list(self._pending_consumed_ids))
        all_ids = list(
            dict.fromkeys(
                episode_id
                for rank_ids in pending_by_rank
                for episode_id in (rank_ids or [])
            )
        )
        if not all_ids:
            self._pending_consumed_ids.clear()
            return

        max_retries = int(
            getattr(self.cfg.hyperparams, "consumed_commit_max_retries", 15)
        )
        if max_retries < 0:
            raise ValueError("consumed_commit_max_retries must be >= 0")
        retries = 0
        while True:
            outcome: List[Optional[Dict[str, Any]]] = [None]
            if self.rank == 0:
                try:
                    self._commit_consumed_ids(all_ids)
                    outcome[0] = {"status": "ok"}
                except Exception as exc:
                    outcome[0] = {
                        "status": (
                            "retry"
                            if self._is_retryable_consumed_commit_error(exc)
                            else "fatal"
                        ),
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
            dist.broadcast_object_list(outcome, src=0)
            result = outcome[0] or {
                "status": "fatal",
                "error": "rank 0 broadcast an empty consumed-commit outcome",
            }
            if result["status"] == "ok":
                self._sync_consumed_state_locally(all_ids)
                self._pending_consumed_ids.clear()
                if self.rank == 0:
                    self.logger.info(
                        "[consumed-commit] rank0 bulk-marked %d episode(s) "
                        "for %d ranks",
                        len(all_ids),
                        self.world_size,
                    )
                return
            if result["status"] != "retry":
                raise RuntimeError(
                    "centralized consumed commit failed without retry: "
                    f"{result.get('error', 'unknown error')}"
                )

            if retries >= max_retries:
                raise RuntimeError(
                    "centralized consumed commit exhausted "
                    f"{max_retries} retries; replay WAL is durable on every "
                    "rank and pending episode IDs were preserved for restart: "
                    f"{result.get('error', 'unknown error')}"
                )
            delay_s = min(2.0 * (2**retries), 60.0)
            if self.rank == 0:
                self.logger.warning(
                    "[consumed-commit] transient rank0 bulk POST failure; all "
                    "ranks keep WAL and wait %.1fs before retry %d/%d: %s",
                    delay_s,
                    retries + 1,
                    max_retries,
                    result.get("error", "unknown error"),
                )
            time.sleep(delay_s)
            retries += 1

    def _ingest_predecode_rebalanced(self) -> int:
        """Redistribute filtered descriptors before decode and frozen forwards."""
        import time as _time_ingest

        if self._pending_consumed_ids:
            raise RuntimeError(
                "cannot collect a new episode while consumed IDs are still "
                f"uncommitted: {self._pending_consumed_ids}"
            )

        round_started = _time_ingest.perf_counter()
        local_produced = self._take_produced()
        collect_done = _time_ingest.perf_counter()

        produced_by_rank: List[Any] = [None] * self.world_size
        dist.all_gather_object(produced_by_rank, local_produced)
        descriptor_gather_done = _time_ingest.perf_counter()

        local_ep, _local_transitions, _local_skipped, local_read_s = local_produced
        if local_ep is not None:
            self._pending_consumed_ids.append(local_ep.episode_id)

        # A read/build failure is discovered by only one owner rank. Share that
        # quarantine so rank 0 does not broadcast the same bad episode forever.
        globally_skipped = {
            episode_id
            for produced in produced_by_rank
            if produced
            for episode_id in (produced[2] or [])
        }
        self._rejected_episode_ids.update(globally_skipped)

        assignments, frame_loads, row_loads, chunk_size = (
            self._plan_predecode_transition_chunks(
                produced_by_rank,
                world_size=self.world_size,
                max_chunk_size=_PREDECODE_TRANSITION_CHUNK_SIZE,
            )
        )

        # Multiple chunks from one episode may land on a rank. Recombine them
        # before decode/forward so overlapping boundary frames are decoded once
        # and ingest_step still receives a single instruction/frame namespace.
        local_groups: Dict[tuple[int, str], Dict[str, Any]] = {}
        for chunk in assignments[self.rank]:
            key = (chunk["owner_rank"], chunk["episode_id"])
            group = local_groups.setdefault(
                key,
                {"episode": chunk["episode"], "transitions": []},
            )
            group["transitions"].extend(chunk["transitions"])

        prepared_groups: List[tuple[tuple[int, str], Dict[str, "np.ndarray"]]] = []
        locally_rejected: List[tuple[tuple[int, str], str]] = []
        local_fatal_error: Optional[str] = None
        decode_s = 0.0
        forward_s = 0.0
        for key in sorted(local_groups):
            group = local_groups[key]
            transitions = sorted(
                group["transitions"],
                key=lambda transition: (
                    int(transition["frame_idx"]),
                    int(transition["next_frame_idx"]),
                ),
            )
            decode_started = _time_ingest.perf_counter()
            try:
                self.data_source.materialize_transition_frames_from_source(
                    group["episode"], transitions
                )
            except Exception as exc:
                decode_s += _time_ingest.perf_counter() - decode_started
                if exc.__class__.__name__ == "RLDataSourceError":
                    locally_rejected.append((key, str(exc)))
                    continue
                local_fatal_error = (
                    f"rank={self.rank} episode={key[1]} "
                    f"{exc.__class__.__name__}: {exc}"
                )
                break
            decode_s += _time_ingest.perf_counter() - decode_started

            forward_started = _time_ingest.perf_counter()
            try:
                with self.autocast_context():
                    buf_ready = self.adapter.ingest_step(transitions, self.models)
                if not buf_ready:
                    raise RuntimeError(
                        f"ingest_step returned no rows for {len(transitions)} "
                        f"transitions from episode {key[1]}"
                    )
                normalized = {
                    field: (
                        value.detach().cpu().numpy()
                        if torch.is_tensor(value)
                        else np.asarray(value)
                    )
                    for field, value in buf_ready.items()
                }
                output_rows = self._transition_rows(normalized)
                if output_rows != len(transitions):
                    raise RuntimeError(
                        f"ingest_step row mismatch for episode {key[1]}: "
                        f"expected={len(transitions)} actual={output_rows}"
                    )
                prepared_groups.append((key, normalized))
            except Exception as exc:
                local_fatal_error = (
                    f"rank={self.rank} episode={key[1]} "
                    f"{exc.__class__.__name__}: {exc}"
                )
                break
            finally:
                forward_s += _time_ingest.perf_counter() - forward_started

        local_status = {
            "rejected": locally_rejected,
            "fatal": local_fatal_error,
        }
        statuses: List[Optional[Dict[str, Any]]] = [None] * self.world_size
        dist.all_gather_object(statuses, local_status)
        status_gather_done = _time_ingest.perf_counter()

        fatal_errors = [
            status["fatal"] for status in statuses if status and status["fatal"]
        ]
        if fatal_errors:
            raise RuntimeError(
                "distributed pre-decode ingest failed before replay push: "
                + " | ".join(fatal_errors)
            )

        rejected_keys = {
            tuple(key)
            for status in statuses
            if status
            for key, _reason in status["rejected"]
        }
        rejected_reasons = {
            tuple(key): reason
            for status in statuses
            if status
            for key, reason in status["rejected"]
        }
        rejected_ids = {episode_id for _owner, episode_id in rejected_keys}
        if rejected_ids:
            self._rejected_episode_ids.update(rejected_ids)
            self._pending_consumed_ids = [
                episode_id
                for episode_id in self._pending_consumed_ids
                if episode_id not in rejected_ids
            ]
            if self.rank == 0:
                for key in sorted(rejected_keys):
                    self.logger.warning(
                        "[OffPolicyTrainer] locally rejecting redistributed "
                        "episode %s after frame materialization error: %s",
                        key[1],
                        rejected_reasons[key],
                    )

        local = self._concat_transition_dicts(
            [batch for key, batch in prepared_groups if key not in rejected_keys]
        )
        local_n = self._transition_rows(local)
        union_count = torch.tensor([local_n], dtype=torch.int64, device=self.device)
        dist.all_reduce(union_count, op=dist.ReduceOp.SUM)
        union_n = int(union_count.item())
        expected_union_n = sum(
            len(produced[1])
            for owner_rank, produced in enumerate(produced_by_rank)
            if produced
            and produced[0] is not None
            and produced[1]
            and (owner_rank, str(produced[0].episode_id)) not in rejected_keys
        )
        if union_n != expected_union_n:
            raise RuntimeError(
                "pre-decode transition partition lost or duplicated rows: "
                f"expected={expected_union_n} actual={union_n}"
            )

        push_error = None
        try:
            if local_n > 0:
                self.replay_buffer.push_batch(**local)
        except Exception as exc:
            push_error = f"rank={self.rank} {exc.__class__.__name__}: {exc}"
        push_errors: List[Optional[str]] = [None] * self.world_size
        dist.all_gather_object(push_errors, push_error)
        push_done = _time_ingest.perf_counter()
        failed_pushes = [error for error in push_errors if error]
        if failed_pushes:
            raise RuntimeError(
                "distributed replay push failed; episodes remain unconsumed: "
                + " | ".join(failed_pushes)
            )

        cache_error = None
        if union_n > 0 or self._pending_consumed_ids:
            try:
                self.replay_persistence.write_delta(
                    local,
                    local_rows=local_n,
                    union_rows=union_n,
                    pending_consumed_ids=self._pending_consumed_ids,
                )
            except Exception as exc:
                cache_error = f"rank={self.rank} {exc.__class__.__name__}: {exc}"
        cache_errors: List[Optional[str]] = [None] * self.world_size
        dist.all_gather_object(cache_errors, cache_error)
        cache_done = _time_ingest.perf_counter()
        failed_caches = [error for error in cache_errors if error]
        if failed_caches:
            raise RuntimeError(
                "distributed replay cache save failed; episodes remain "
                "unconsumed: " + " | ".join(failed_caches)
            )

        dist.barrier()
        self._commit_pending_consumed_distributed()
        dist.barrier()
        self._start_prefetch()
        round_done = _time_ingest.perf_counter()

        local_frame_count = sum(
            len(self._transition_source_frame_ids(group["transitions"]))
            for group in local_groups.values()
        )
        self.logger.info(
            f"[ingest-predecode-balance] rank={self.rank} "
            f"local_rows={local_n} union_transitions={union_n} "
            f"chunks={len(assignments[self.rank])} chunk_size={chunk_size} "
            f"planned_rows={row_loads[self.rank]} "
            f"planned_unique_frames={frame_loads[self.rank]} "
            f"local_unique_frames={local_frame_count} "
            f"all_row_loads={row_loads} all_frame_loads={frame_loads} "
            f"read_build_s={local_read_s:.1f}(prefetched) "
            f"collect_wait_s={collect_done - round_started:.1f} "
            f"descriptor_gather_s={descriptor_gather_done - collect_done:.1f} "
            f"decode_s={decode_s:.1f} forward_s={forward_s:.1f} "
            f"status_sync_s={status_gather_done - descriptor_gather_done - decode_s - forward_s:.1f} "
            f"push_s={push_done - status_gather_done:.1f} "
            f"delta_save_s={cache_done - push_done:.1f} "
            f"commit_s={round_done - cache_done:.1f} "
            f"total_s={round_done - round_started:.1f}"
        )
        return union_n

    def _ingest_and_redistribute(self) -> int:
        """Sharded ingest + even-split rebalance; returns global union row count.

        1. _ingest_collect(): this rank ingests its episode shard (parallel forward).
        2. all_gather_object: every rank's fresh transitions are gathered in rank
           order → identical, deterministic union on every rank.
        3. Each rank pushes union[rank::world_size] — a disjoint even slice — into
           its LOCAL buffer. Because slices are disjoint, PER priorities updated by
           update_priorities() stay rank-local and consistent (no cross-rank drift,
           unlike full replication). Union order is identical everywhere so the
           slices form a clean partition with no gaps or overlaps.

        Single-rank (world_size == 1) → push all local transitions directly.

        Returns the UNION transition count (total newly ingested across ALL ranks
        this rescan) — a globally-consistent quantity (identical on every rank),
        so callers can drive DDP-lockstep decisions off it (update budget, shard
        save). Returns 0 when nothing new was ingested.
        """
        import time as _time_ingest

        # A crash can happen after the replay delta is durable but before Data
        # Service acknowledges consumed. Recommit IDs restored from that delta
        # before discovering another episode; the existing strict failure policy
        # remains unchanged if this call cannot be acknowledged.
        recovered_any = self._has_recovered_pending_consumed_ids
        if dist.is_initialized() and self.world_size > 1:
            recovered_by_rank: List[Optional[bool]] = [None] * self.world_size
            dist.all_gather_object(
                recovered_by_rank, self._has_recovered_pending_consumed_ids
            )
            recovered_any = any(bool(value) for value in recovered_by_rank)
        if recovered_any:
            self._commit_pending_consumed_distributed()
            self._has_recovered_pending_consumed_ids = False

        if self._uses_predecode_transition_rebalance():
            return self._ingest_predecode_rebalanced()

        _round_started = _time_ingest.perf_counter()
        local = self._ingest_collect()
        _collect_done = _time_ingest.perf_counter()
        if not (dist.is_initialized() and self.world_size > 1):
            n = self._transition_rows(local)
            _push_started = _time_ingest.perf_counter()
            if n > 0:
                self.replay_buffer.push_batch(**local)
            _push_done = _time_ingest.perf_counter()
            if n > 0 or self._pending_consumed_ids:
                self.replay_persistence.write_delta(
                    local,
                    local_rows=n,
                    union_rows=n,
                    pending_consumed_ids=self._pending_consumed_ids,
                )
            _cache_done = _time_ingest.perf_counter()
            self._commit_pending_consumed_retrying()
            # single rank: buffer push + consumed commit are durable, so prefetch the
            # next episode's read/decode now (overlaps training steps).
            self._start_prefetch()
            _round_done = _time_ingest.perf_counter()
            self.logger.info(
                f"[ingest-round-timing] rank={self.rank} union_transitions={n} "
                f"collect_s={_collect_done - _round_started:.1f} "
                f"gather_s=0.0 "
                f"redistribute_s={_push_done - _push_started:.1f} "
                f"delta_save_s={_cache_done - _push_done:.1f} "
                f"commit_s={_round_done - _cache_done:.1f} "
                f"total_s={_round_done - _round_started:.1f}"
            )
            return n

        # Infrequent (rescan cadence) and payload is embeddings, not raw frames,
        # so all_gather_object's pickle path is acceptable. Every rank MUST call
        # this collectively — guaranteed because ingest sites run in global-step
        # lockstep and the wait gate iterates a collective (all_reduce) condition.
        gathered: List[Optional[Dict[str, "np.ndarray"]]] = [None] * self.world_size
        dist.all_gather_object(gathered, local)
        _gather_done = _time_ingest.perf_counter()
        union = self._concat_transition_dicts([g for g in gathered if g])
        union_n = self._transition_rows(union)
        my_slice: Dict[str, "np.ndarray"] = {}
        if union_n > 0:
            my_slice = {k: v[self.rank :: self.world_size] for k, v in union.items()}
            if self._transition_rows(my_slice) > 0:
                self.replay_buffer.push_batch(**my_slice)
        _redistribute_done = _time_ingest.perf_counter()
        delta_error = None
        if union_n > 0 or self._pending_consumed_ids:
            try:
                self.replay_persistence.write_delta(
                    my_slice,
                    local_rows=self._transition_rows(my_slice),
                    union_rows=union_n,
                    pending_consumed_ids=self._pending_consumed_ids,
                )
            except Exception as exc:
                delta_error = f"rank={self.rank} {exc.__class__.__name__}: {exc}"
        delta_errors: List[Optional[str]] = [None] * self.world_size
        dist.all_gather_object(delta_errors, delta_error)
        _cache_done = _time_ingest.perf_counter()
        failed_deltas = [error for error in delta_errors if error]
        if failed_deltas:
            raise RuntimeError(
                "distributed replay delta save failed; episodes remain "
                "unconsumed: " + " | ".join(failed_deltas)
            )

        # No source episode may become consumed until every rank has persisted its
        # replay shard. The first barrier closes the cache-write phase; the second
        # closes per-owner consumed commits before any rank starts next discovery.
        dist.barrier()
        self._commit_pending_consumed_distributed()
        dist.barrier()
        self._start_prefetch()
        _round_done = _time_ingest.perf_counter()
        self.logger.info(
            f"[ingest-round-timing] rank={self.rank} "
            f"union_transitions={union_n} "
            f"collect_s={_collect_done - _round_started:.1f} "
            f"gather_s={_gather_done - _collect_done:.1f} "
            f"redistribute_s={_redistribute_done - _gather_done:.1f} "
            f"delta_save_s={_cache_done - _redistribute_done:.1f} "
            f"commit_s={_round_done - _cache_done:.1f} "
            f"total_s={_round_done - _round_started:.1f}"
        )
        return union_n

    def train_loop(self):
        """Outer-ingest (sync P) + inner G-step + ckpt push (sync R + rank 0 guard)."""
        self._setup()
        global_step = self.starting_step
        h = self.cfg.hyperparams
        save_interval = max(
            0, int(getattr(self.cfg.checkpoint, "save_interval", 0) or 0)
        )
        last_saved_step = -1

        # Seed the data-paced update budget from any PRE-LOADED buffer (warmstart
        # merged cache or online shard resume) so training can run on it immediately:
        # UTD passes over the global-MIN per-rank buffer. Uses _min_buffer_len
        # (all_reduce) so the seed is identical across ranks (DDP lockstep). Fresh
        # online start (empty buffer) seeds 0 → the wait gate below does the first
        # ingest. Without this a warmstart/offline run (static buffer) would block
        # forever at the budget gate despite holding a full buffer.
        _init_min = self._min_buffer_len()
        if self._restored_update_budget is not None:
            self._update_budget = self._restored_update_budget
            self.logger.info(
                "[OffPolicyTrainer] restored data-paced update_budget=%s "
                "from regular online checkpoint",
                self._update_budget,
            )
        elif getattr(h, "seed_update_budget_from_warmstart", True):
            self._update_budget = float(_init_min) * h.update_to_data_ratio
            if _init_min > 0:
                self.logger.info(
                    f"[OffPolicyTrainer] starting with pre-loaded buffer "
                    f"(local={len(self.replay_buffer)} transitions); seeded "
                    f"update_budget={self._update_budget:.0f}"
                )
        else:
            self._update_budget = 0.0
            self.logger.info(
                f"[OffPolicyTrainer] data-paced from start: pre-loaded buffer "
                f"(local={len(self.replay_buffer)} transitions) is a sampling "
                f"anchor only; update_budget=0 until fresh online data arrives"
            )

        while global_step < h.total_training_steps:
            # === ingest is DATA-PACED, not step-cadence ===
            # Ingest happens ONLY inside the wait gate below, triggered when the update
            # budget runs low (or the buffer is too small at bring-up). A fixed
            # rescan_interval cadence is WRONG here: one champion-forward ingest costs
            # ~150-500s while 100 training steps cost seconds, so ingesting every N
            # steps starves training (observed: ~100 steps per ~9-min
            # ingest → ~4 rescans in 47 min, no ckpt). Budget-driven re-fetch happens
            # only after the current data's UTD budget is spent (~thousands of steps),
            # so training dominates wall-clock and the budget stays bounded (true UTD).

            # === (b) collective wait gate: enough buffer to sample AND update budget ===
            # Two conditions, both replenished by ingest, both globally consistent so
            # every rank loops the SAME number of times (DDP lockstep, never desyncs):
            #   • buffer gate (_min_buffer_len >= batch): can't sample too-small buffers,
            #     and prevents a filled rank hitting the first backward all-reduce while
            #     another still ingests → NCCL watchdog hang.
            #   • budget gate (_update_budget >= 1): data-paced throttle — never train
            #     faster than UTD × data, else sparse online data is over-trained and the
            #     actor drifts (wrist tilt). Granted on ingest, one consumed per G-step.
            need = h.batch_size_per_gpu
            if self._min_buffer_len() < need or self._update_budget < 1:
                import time as _time_wait

                _poll_s = getattr(h, "empty_buffer_poll_seconds", 15)
                self.logger.info(
                    f"[OffPolicyTrainer] step {global_step}: waiting for data "
                    f"(local={len(self.replay_buffer)}, need={need}, "
                    f"update_budget={self._update_budget:.1f}); poll every {_poll_s}s"
                )
                while (
                    self._min_buffer_len() < need or self._update_budget < 1
                ) and global_step < h.total_training_steps:
                    _time_wait.sleep(_poll_s)
                    union_n = self._ingest_and_redistribute()
                    if self._finite_source_has_no_producible_data(union_n):
                        if self._min_buffer_len() >= need:
                            remaining = max(0, h.total_training_steps - global_step)
                            self._update_budget = max(
                                self._update_budget, float(remaining)
                            )
                            self.logger.info(
                                "[OffPolicyTrainer] finite offline source exhausted; "
                                f"continuing on static replay buffer with "
                                f"update_budget={self._update_budget:.0f}"
                            )
                            break
                        msg = (
                            "[OffPolicyTrainer] finite offline source exhausted "
                            "before buffer reached batch size "
                            f"(local={len(self.replay_buffer)}, need={need})"
                        )
                        self.logger.error(msg)
                        raise RuntimeError(msg)
                    # Budget = UTD epochs over the newly-ingested data (NOT the
                    # textbook per-transition UTD): divide by batch_size_per_gpu so a
                    # large single ingest cannot trigger a burst of thousands of
                    # gradient steps on the small ring (Q-collapse guard).
                    self._update_budget += (
                        union_n / self.world_size / h.batch_size_per_gpu
                    ) * h.update_to_data_ratio
                if self._min_buffer_len() < need or self._update_budget < 1:
                    break  # total_training_steps reached while still waiting for data
                self.logger.info(
                    f"[OffPolicyTrainer] resuming training (local={len(self.replay_buffer)}, "
                    f"update_budget={self._update_budget:.1f})"
                )

            # === 内层 G 步 (critic-then-actor 顺序固定) ===
            # 不可 iterate losses dict (旧版 bug): TD3 同步含 critic+actor losses 时
            # critic.step() 修改 critic params in-place, 后续 actor_loss.backward() 因 graph
            # 引用 critic params 触发 autograd RuntimeError. 修法: critic 完整 backward+step,
            # 然后 actor fresh recompute → backward → step.
            #
            # Consume update budget: at most update_to_data_ratio steps per outer
            # iteration, and never more than the data-paced budget allows. The gate
            # above guarantees budget >= 1 here, so n_steps >= 1. int(budget) is
            # identical across ranks (budget is globally consistent) → DDP lockstep.
            n_steps = min(h.update_to_data_ratio, int(self._update_budget))
            for _ in range(n_steps):
                # ReplayBuffer.sample returns a SINGLE Dict[str, Tensor] (not a tuple).
                # Per its docstring it always emits "indices" for update_priorities.
                sample = self.replay_buffer.sample(
                    batch_size=h.batch_size_per_gpu,
                    per_alpha=h.per_alpha,
                    per_beta=self._compute_per_beta(global_step),
                    recency_half_life=getattr(h, "replay_recency_half_life", 0),
                )
                indices = sample["indices"]
                # ReplayBuffer.sample returns CPU tensors (npz-backed); critic/actor
                # models are on cuda:0 (or local_rank GPU). Without explicit cast,
                # tgt_actor(sample["z_rl_next"], ...) raises
                # "Expected all tensors to be on the same device, ... cuda:0 and cpu!"
                # Generic cast every tensor leaf to self.device (non-blocking;
                # leaves non-tensor entries like 'indices' numpy array untouched).
                sample = {
                    k: (
                        v.to(self.device, non_blocking=True)
                        if torch.is_tensor(v)
                        else v
                    )
                    for k, v in sample.items()
                }

                # Critic update (每步)
                critic_result = self.adapter.compute_critic_loss(
                    sample,
                    self.models,
                    global_step,
                )
                has_critic_supervision = self._has_global_critic_supervision(sample)
                critic_result.metrics["critic_update_skipped"] = float(
                    not has_critic_supervision
                )
                if has_critic_supervision:
                    self._collective_health_guard(
                        "critic",
                        critic_result.loss,
                        critic_result.metrics,
                        global_step,
                    )
                    self.optimizers["critic"].zero_grad()
                    self.backward(critic_result.loss)
                    self._clip_one("critic", h.grad_clip_max_norm)
                    self.optimizers["critic"].step()
                if critic_result.td_errors is not None:
                    self.replay_buffer.update_priorities(
                        indices,
                        critic_result.td_errors.detach().cpu().numpy(),
                    )

                # Actor update (adapter-gated; None = skip)
                actor_result = self.adapter.compute_actor_loss(
                    sample,
                    self.models,
                    global_step,
                )
                if actor_result is not None:
                    self._collective_health_guard(
                        "actor",
                        actor_result.loss,
                        actor_result.metrics,
                        global_step,
                    )
                    self.optimizers["actor"].zero_grad()
                    self.backward(actor_result.loss)
                    self._clip_one("actor", h.grad_clip_max_norm)
                    self.optimizers["actor"].step()
                    # Polyak soft-update target ← source gated on actor update,
                    # per TD3 paper (Fujimoto et al. 2018). actor_update_interval=2
                    # → target nets update every 2 critic steps, not every step.
                    self._polyak_step()
                step_metrics = dict(critic_result.metrics)
                if actor_result is not None:
                    step_metrics.update(actor_result.metrics)
                self._log_step_metrics(step_metrics, global_step)
                global_step += 1
                self._update_budget -= 1  # consume one data-paced update credit
                if save_interval > 0 and global_step % save_interval == 0:
                    self.save_checkpoint(epoch=0, step=global_step)
                    self.replay_persistence.compact(global_step)
                    last_saved_step = global_step

            # === 周期性 ckpt push (rank 0 guard; disabled when weight_push_interval<=0,
            # push failure non-fatal — see _maybe_push_weights) ===
            self._maybe_push_weights(global_step)

        # After outer while exits — final save (ensures step=total_training_steps ckpt always lands)
        if global_step != last_saved_step:
            self.save_checkpoint(epoch=0, step=global_step)
            self.replay_persistence.compact(global_step)


# Temporary import compatibility for downstream callers. New code should use
# ``OffPolicyTrainer``; distributed behavior is selected by config.
OffPolicyDDPTrainer = OffPolicyTrainer
