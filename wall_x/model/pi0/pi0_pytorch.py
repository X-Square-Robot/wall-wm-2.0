"""PI0 PyTorch model implementation (from openpi, adapted for wall-x, no JAX dependency)."""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F

from wall_x.model.pi0.dmuon_utils import (
    is_pi0_dmuon_target_param,
    is_pi0_dmuon_trainable_param,
    pi0_pure_dmuon_route_hint,
)
from wall_x.model.pi0.gemma_config import get_config
from wall_x.model.pi0.gemma_pytorch import (
    PaliGemmaWithExpertModel,
    build_fa2_varlen_meta,
)
from wall_x.utils.profile_zones import zone, Z
from wall_x.model.pi0.preprocessing_pytorch import (
    preprocess_observation_pytorch,
)

logger = logging.getLogger(__name__)


def _attach_ddp_grad_allreduce(module: nn.Module, pg) -> int:
    """给 module 下所有 require_grad 的 param 装 post-accumulate hook，
    backward 后把 grad 在 process group 内 all_reduce 求均（DDP 等价行为）。

    用于 convert_to_fsdp(replicate_non_layer_modules=True)：non-layer module
    （vision_tower / embed_tokens / multi_modal_projector / suffix adapter /
    final norms）走 DDP 全副本，跟 FSDP2 18 个 joint layer 的 reduce_scatter
    在同一 backward 内共存（两条 reduction 走不同 NCCL collective queue）。

    返回 hook 实际安装的 param 数；world_size <= 1 时直接 no-op 返 0。
    """
    import torch.distributed as dist

    if not dist.is_initialized():
        return 0
    world_size = dist.get_world_size(pg)
    if world_size <= 1:
        return 0

    count = 0
    for p in module.parameters():
        if not p.requires_grad:
            continue

        def _hook(
            param: torch.Tensor,
            _pg=pg,
            _ws: int = world_size,
        ) -> None:
            if param.grad is None:
                return
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=_pg)
            param.grad.div_(_ws)

        p.register_post_accumulate_grad_hook(_hook)
        count += 1
    return count


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor,
    dimension: int,
    min_period: float,
    max_period: float,
    device="cpu",
) -> Tensor:
    """Computes sine-cosine positional embedding vectors.

    Accepts [b] (scalar per batch) or [b, ah] (per-token, for training-time RTC).
    Output shape: [b, dimension] or [b, ah, dimension] respectively.
    """
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim not in (1, 2):
        raise ValueError(
            f"time tensor must be [b] or [b, ah], got shape {tuple(time.shape)}"
        )

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi  # [dimension // 2]

    flat_time = time.reshape(-1)  # [b] or [b * ah]
    sin_input = scaling_factor[None, :] * flat_time[:, None]
    emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)  # [N, dim]
    return emb.reshape(*time.shape, dimension)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def build_training_rtc_inputs(
    actions: Tensor,
    noise: Tensor,
    time: Tensor,
    delay: Tensor,
    *,
    validate_delay: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build the clean prefix and per-token time used by PI0 training RTC.

    ``delay[b]`` is the number of leading action tokens pinned to clean ground
    truth. The returned tuple is ``(prefix_mask, per_token_time, noisy_actions)``.
    This helper is intentionally pure so the training contract can be tested
    without constructing the full PI0 model.
    """
    if actions.shape != noise.shape:
        raise ValueError(
            f"actions shape {tuple(actions.shape)} != noise shape {tuple(noise.shape)}"
        )
    if actions.ndim != 3:
        raise ValueError(f"actions must be [b, ah, ad], got {tuple(actions.shape)}")

    batch_size, action_horizon = actions.shape[:2]
    if time.shape != (batch_size,):
        raise ValueError(f"time must be [{batch_size}], got {tuple(time.shape)}")
    if delay.shape != (batch_size,):
        raise ValueError(f"delay must be [{batch_size}], got {tuple(delay.shape)}")

    delay = delay.to(device=actions.device, dtype=torch.long)
    if validate_delay and bool(((delay < 0) | (delay > action_horizon)).any()):
        raise ValueError(
            f"delay must be in [0, {action_horizon}], got {delay.detach().cpu().tolist()}"
        )

    prefix_mask = (
        torch.arange(action_horizon, device=actions.device)[None, :] < delay[:, None]
    )
    per_token_time = torch.where(
        prefix_mask,
        torch.zeros_like(time)[:, None],
        time[:, None],
    )
    time_expanded = per_token_time.unsqueeze(-1)
    noisy_actions = time_expanded * noise + (1 - time_expanded) * actions
    return prefix_mask, per_token_time, noisy_actions


def reduce_training_rtc_loss(
    loss: Tensor,
    prefix_mask: Tensor,
    action_valid_mask: Tensor | None = None,
) -> Tensor:
    """Reduce per-dimension flow loss over the RTC postfix of each sample."""
    if loss.ndim != 3:
        raise ValueError(f"loss must be [b, ah, ad], got {tuple(loss.shape)}")
    if prefix_mask.shape != loss.shape[:2]:
        raise ValueError(
            f"prefix_mask shape {tuple(prefix_mask.shape)} != {tuple(loss.shape[:2])}"
        )

    effective_mask = ~prefix_mask.bool()
    if action_valid_mask is not None:
        if action_valid_mask.shape != loss.shape[:2]:
            raise ValueError(
                "action_valid_mask shape "
                f"{tuple(action_valid_mask.shape)} != {tuple(loss.shape[:2])}"
            )
        effective_mask &= action_valid_mask.to(device=loss.device).bool()

    loss_per_token = loss.mean(dim=-1)
    effective_mask_f = effective_mask.to(dtype=loss_per_token.dtype)
    return (loss_per_token * effective_mask_f).sum(-1) / (
        effective_mask_f.sum(-1) + 1e-8
    )


def make_att_2d_masks(pad_masks, att_masks):
    """Create 2D attention masks from padding and attention masks.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class StaticKVCache:
    """Pre-allocated KV buffer for CUDA graph compatible inference.

    Single contiguous buffer serves both prefill and denoise stages:
    - Prefill: update() implements HF Cache interface, writes from position 0
    - Denoise: write_suffix_and_get_full() appends suffix after prefix
    """

    def __init__(
        self,
        num_layers,
        max_batch_size,
        max_seq_len,
        num_kv_heads,
        head_dim,
        device,
        dtype,
    ):
        # Buffer layout: [2(k/v), num_layers, max_bs, num_kv_heads, max_seq, head_dim]
        self.buffer = torch.zeros(
            [2, num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim],
            device=device,
            dtype=dtype,
        ).contiguous()
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.prefix_len = 0

    # ── HF Cache interface (used by GemmaAttention during prefill) ────
    def get_seq_length(self, layer_idx=0):
        return self.prefix_len

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        """In-place .copy_() write from position 0. CUDA graph safe."""
        bs, nh, sl, hd = key_states.shape
        self.buffer[0, layer_idx, :bs, :, :sl, :].copy_(key_states)
        self.buffer[1, layer_idx, :bs, :, :sl, :].copy_(value_states)
        self.prefix_len = sl
        return (
            self.buffer[0, layer_idx, :bs, :, :sl, :],
            self.buffer[1, layer_idx, :bs, :, :sl, :],
        )

    # ── Denoise interface ─────────────────────────────────────────────
    def write_suffix_and_get_full(self, layer_idx, suffix_k, suffix_v):
        """Write suffix KV after prefix, return [prefix+suffix] view."""
        bs = suffix_k.shape[0]
        sl = suffix_k.shape[2]
        pl = self.prefix_len
        self.buffer[0, layer_idx, :bs, :, pl : pl + sl, :].copy_(suffix_k)
        self.buffer[1, layer_idx, :bs, :, pl : pl + sl, :].copy_(suffix_v)
        return (
            self.buffer[0, layer_idx, :bs, :, : pl + sl, :],
            self.buffer[1, layer_idx, :bs, :, : pl + sl, :],
        )


class PI0Pytorch(nn.Module):
    """PI0 PyTorch model for vision-language-action flow matching."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pi05 = config.pi05

        paligemma_config = get_config(config.paligemma_variant)
        action_expert_config = get_config(config.action_expert_variant)

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
            keep_prefix_params_float32=config.keep_prefix_params_float32,
            attn_implementation=config.attn_implementation,
            use_fused_projections=config.use_fused_projections,
            sdpa_force_flash_attn=config.sdpa_force_flash_attn,
            sdpa_enable_gqa=config.sdpa_enable_gqa,
            rope_backend=config.rope_backend,
            use_fused_rmsnorm=config.use_fused_rmsnorm,
            use_xcompute_adarms=config.use_xcompute_adarms,
            use_fused_layernorm=config.use_fused_layernorm,
            use_fused_geglu=config.use_fused_geglu,
        )

        # Action projection layers (fixed to 32 for compatibility)
        # Action projection layers - use max_action_dim from config
        self.action_in_proj = nn.Linear(
            config.max_action_dim, action_expert_config.width
        )
        self.action_out_proj = nn.Linear(
            action_expert_config.width, config.max_action_dim
        )

        if self.pi05:
            self.time_mlp_in = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
            self.time_mlp_out = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )
        else:
            self.state_proj = nn.Linear(
                config.max_state_dim, action_expert_config.width
            )
            self.action_time_mlp_in = nn.Linear(
                2 * action_expert_config.width, action_expert_config.width
            )
            self.action_time_mlp_out = nn.Linear(
                action_expert_config.width, action_expert_config.width
            )

        torch.set_float32_matmul_precision("high")
        # Note: torch.compile may cause issues, comment out if needed
        # self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        # CUDA graph acceleration for denoise loop
        if getattr(config, "use_cuda_graph", False):
            from wall_x.model.pi0.gemma_config import get_config as get_gemma_config

            expert_config = get_gemma_config(config.action_expert_variant)
            self._static_kv_cache = StaticKVCache(
                num_layers=expert_config.depth,
                max_batch_size=128,
                max_seq_len=1024,
                num_kv_heads=expert_config.num_kv_heads,
                head_dim=expert_config.head_dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            self._denoise_graph_wrapper = None  # lazy init
            self._prefill_graph_wrapper = None  # lazy init
            self._prefill_cache_position = None  # lazy init
        else:
            self._static_kv_cache = None
            self._denoise_graph_wrapper = None
            self._prefill_graph_wrapper = None

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False
        # FSDP2 MixedPrecision compute dtype. Set in ``convert_to_fsdp`` from
        # ``mp_policy.param_dtype``; ``_linear_compute_dtype`` reads this and
        # falls back to ``weight.dtype`` when None (eager / FSDP1 / no wrap).
        self._fsdp_compute_dtype = None
        # DMuon execution boundaries for the suffix adapter projections and the
        # final action_out_proj. ``nn.Identity`` modules so DMuon can hook
        # ``_pre_forward`` / ``_post_forward`` at the start/end of those code
        # paths without needing a real Module wrapper. These are no-ops unless
        # ``use_dmuon=True`` in convert_to_fsdp.
        self._dmuon_suffix_adapter_boundary = nn.Identity()
        self._dmuon_action_out_boundary = nn.Identity()

    # ---- FSDP / DDP support ----

    def _linear_compute_dtype(self, module: nn.Module) -> torch.dtype:
        """Pick the compute dtype for a Linear projection.

        Under FSDP2 MixedPrecision the parameters are DTensors whose dtype may
        not match the actual compute dtype — ``convert_to_fsdp`` records the
        ``mp_policy.param_dtype`` here. Without FSDP2 wrap we fall back to
        ``weight.dtype`` which is the same as the parameter storage dtype.
        """
        if self._fsdp_compute_dtype is not None:
            return self._fsdp_compute_dtype
        return module.weight.dtype

    @staticmethod
    def _layer_index_from_name(name: str) -> int | None:
        """Extract numeric ``layers.<N>.`` index from a param name."""
        parts = name.split(".")
        for idx, part in enumerate(parts):
            if part == "layers" and idx + 1 < len(parts):
                try:
                    return int(parts[idx + 1])
                except ValueError:
                    return None
        return None

    def _pi0_dmuon_hook_boundary(
        self, name: str, _param: nn.Parameter
    ) -> nn.Module | None:
        """Map a param name to the nn.Module DMuon should attach hooks to.

        Replaces the old ``hook_boundary_predicate=isinstance(m, nn.Linear)``
        approach. With FSDP2 per-joint-layer wrap, DMuon needs each param to
        map to one specific execution boundary (vision_tower / joint_layer
        i / suffix_adapter / action_out_proj) so its dedicated unshard / reshard
        hooks fire at the right point in forward.
        """
        if ".vision_tower." in name:
            return self.paligemma_with_expert.paligemma.vision_tower
        if ".multi_modal_projector." in name:
            return self.paligemma_with_expert.paligemma.multi_modal_projector
        if (
            ".paligemma.language_model.layers." in name
            or ".paligemma.model.language_model.layers." in name
            or ".gemma_expert.model.layers." in name
        ):
            layer_idx = self._layer_index_from_name(name)
            if layer_idx is None:
                return None
            return self.paligemma_with_expert.dmuon_joint_layer_boundary(layer_idx)
        if name.startswith(
            (
                "state_proj.",
                "action_in_proj.",
                "time_mlp_in.",
                "time_mlp_out.",
                "action_time_mlp_in.",
                "action_time_mlp_out.",
            )
        ):
            return self._dmuon_suffix_adapter_boundary
        if name.startswith("action_out_proj."):
            return self._dmuon_action_out_boundary
        return None

    def _pi0_dmuon_assignment_group_key(
        self, name: str, _param: nn.Parameter
    ) -> str | None:
        """Group params for DMuon so each boundary gets one assignment unit."""
        if ".vision_tower." in name:
            layer_idx = self._layer_index_from_name(name)
            if layer_idx is not None:
                return f"pi0.vision_tower.layer.{layer_idx}"
            return "pi0.vision_tower"
        if ".multi_modal_projector." in name:
            return "pi0.multi_modal_projector"
        if (
            ".paligemma.language_model.layers." in name
            or ".paligemma.model.language_model.layers." in name
            or ".gemma_expert.model.layers." in name
        ):
            layer_idx = self._layer_index_from_name(name)
            return f"pi0.joint_layer.{layer_idx}" if layer_idx is not None else None
        if name.startswith(
            (
                "state_proj.",
                "action_in_proj.",
                "time_mlp_in.",
                "time_mlp_out.",
                "action_time_mlp_in.",
                "action_time_mlp_out.",
            )
        ):
            return "pi0.suffix_adapter"
        if name.startswith("action_out_proj."):
            return "pi0.action_out"
        return None

    def _order_pi0_dmuon_states(self) -> None:
        """Reorder DMuon comm states in forward execution order.

        Without explicit ordering, DMuon's all_states list is in param
        discovery order which does not match forward — the unshard / reshard
        comm pipeline then mismatches with compute, increasing memory peak.
        """
        comm_ctx = getattr(self, "_dedicated_comm_ctx", None)
        if comm_ctx is None:
            return

        boundaries = [
            self.paligemma_with_expert.paligemma.vision_tower,
            self.paligemma_with_expert.paligemma.multi_modal_projector,
            self._dmuon_suffix_adapter_boundary,
            *self.paligemma_with_expert.dmuon_joint_layer_wrappers(),
            self._dmuon_action_out_boundary,
        ]
        ordered = []
        seen = set()
        for boundary in boundaries:
            state = getattr(boundary, "_dedicated_state", None)
            if state is None or id(state) in seen:
                continue
            ordered.append(state)
            seen.add(id(state))
        for state in comm_ctx.all_states:
            if id(state) in seen:
                continue
            ordered.append(state)
            seen.add(id(state))
        for idx, state in enumerate(ordered):
            state._next_group = (
                ordered[idx + 1].group if idx + 1 < len(ordered) else None
            )
        comm_ctx.all_states[:] = ordered

    @staticmethod
    def _manual_dmuon_pre(boundary: nn.Module, args: tuple) -> tuple:
        """Fire DMuon's ``_pre_forward`` hook at a manual call site.

        ``embed_suffix`` and the ``action_out_proj`` call site are not direct
        ``boundary.forward(args)`` invocations, so DMuon's auto-attached
        pre/post forward hooks don't fire there. We trigger them by hand.
        No-op when DMuon is off (``_dedicated_state`` attribute missing).
        """
        dmuon_state = getattr(boundary, "_dedicated_state", None)
        if dmuon_state is None:
            return args
        args, _kwargs = dmuon_state._pre_forward(dmuon_state.module, args, {})
        return args

    @staticmethod
    def _manual_dmuon_post(boundary: nn.Module, args: tuple, output):
        """Fire DMuon's ``_post_forward`` hook at a manual call site."""
        dmuon_state = getattr(boundary, "_dedicated_state", None)
        if dmuon_state is None:
            return output
        return dmuon_state._post_forward(dmuon_state.module, args, output)

    def convert_to_mix_precision(self):
        """Convert all parameters to a uniform dtype for FSDP compatibility.

        FSDP requires all parameters within a flat-param group to share the
        same dtype.  Instead of keeping selected params in fp32 (which breaks
        FSDP flatten), we convert everything to bf16 and rely on FSDP's
        MixedPrecision policy to up-cast during compute where needed.
        """
        self._fsdp_compute_dtype = None
        self.paligemma_with_expert._linear_compute_dtype_override = None
        if self.config.dtype == "bfloat16":
            self.to(dtype=torch.bfloat16)
        else:
            self.to(dtype=torch.float32)

    def convert_to_fsdp(
        self,
        *,
        mesh,
        mp_policy,
        offload_policy=None,
        reshard_after_forward: bool = True,
        use_dmuon: bool = False,
        replicate_non_layer_modules: bool = False,
        fsdp_forward_prefetch_joint0_with_vision: bool = True,
        dmuon_owner_kwargs=None,
    ):
        """Wrap with FSDP2: vision_tower + joint Gemma layers + root.

        Wrap layout (replaces older per-SiglipEncoderLayer + root layout):
          - whole vision_tower as one FSDP unit
          - 18 Pi0JointGemmaLayer boundaries (VLM layer i + Expert layer i)
          - root, with ``ignored_params`` excluding the nested wraps above

        Pi0JointGemmaLayer exists precisely to give FSDP2 / DMuon a real
        per-layer boundary; the old closure form bypassed unshard hooks by
        cross-module submodule access. The root unit now only holds the
        suffix adapter (state_proj / action_in_proj / time_mlp_* /
        action_time_mlp_*), the final action_out_proj, the language_model
        embed_tokens, the multi_modal_projector, and the final norms.

        DMuon attaches dedicated hooks at the same boundaries via
        ``hook_boundary_resolver`` (vision_tower / joint_layer i /
        suffix_adapter / action_out_proj), instead of the old per-Linear
        attachment that relied on root-level unshard. ``use_dmuon=
        False`` short-circuits all DMuon code paths.

        ``mesh`` and ``mp_policy`` are required (produced by
        ``FSDPStrategy._build_fsdp2_layout``).

        Returns ``self`` (FSDP2 modifies in place).
        """
        from torch.distributed.fsdp import fully_shard

        tag = "FSDP2 + DMuon" if use_dmuon else "FSDP2"

        # Record the MixedPrecision compute dtype so embed_suffix /
        # sample_actions / Pi0JointGemmaLayer can pick the right cast target.
        self._fsdp_compute_dtype = getattr(mp_policy, "param_dtype", None) or (
            torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float32
        )
        self.paligemma_with_expert._linear_compute_dtype_override = (
            self._fsdp_compute_dtype
        )

        if use_dmuon:
            import dmuon
            from wall_x.trainer.optimizer.dmuon.utils import dmuon_dedicate_mesh_args

            # DMuon keeps fp32 master weights for dedicated params.
            for param in self.parameters():
                if param.requires_grad and param.dtype != torch.float32:
                    param.data = param.data.float()

            dmuon_mesh, dmuon_mesh_kwargs = dmuon_dedicate_mesh_args(mesh)
            assignment = dmuon.dedicate_params(
                self,
                dmuon_mesh,
                predicate=is_pi0_dmuon_target_param,
                hook_boundary_strict=True,
                hook_boundary_resolver=self._pi0_dmuon_hook_boundary,
                assignment_group_key_fn=self._pi0_dmuon_assignment_group_key,
                compute_dtype=torch.bfloat16,
                reshard_after_forward=reshard_after_forward,
                **dmuon_mesh_kwargs,
                **(dmuon_owner_kwargs or {}),
            )
            logger.info(
                "[Pi0 %s] dedicate_params: %d params assigned",
                tag,
                len(assignment),
            )
            self._order_pi0_dmuon_states()

        shard_kwargs = dict(
            mesh=mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
        )
        if offload_policy is not None:
            shard_kwargs["offload_policy"] = offload_policy

        nested_fsdp_modules: list[nn.Module] = []
        replicate_modules: list[nn.Module] = []

        vision_tower = self.paligemma_with_expert.paligemma.vision_tower
        if vision_tower is not None:
            if replicate_non_layer_modules:
                replicate_modules.append(vision_tower)
                logger.info("[%s] replicate vision_tower (DDP-style, no shard)", tag)
            else:
                nested_fsdp_modules.append(vision_tower)
                fully_shard(vision_tower, **shard_kwargs)
                logger.info(
                    "[%s] fully_shard vision_tower " "(bf16, reshard_after_forward=%s)",
                    tag,
                    reshard_after_forward,
                )

        joint_layers = tuple(self.paligemma_with_expert.dmuon_joint_layer_wrappers())
        nested_fsdp_modules.extend(joint_layers)
        for joint_layer in joint_layers:
            fully_shard(joint_layer, **shard_kwargs)
        logger.info(
            "[%s] fully_shard joint Gemma layers x%s "
            "(bf16, reshard_after_forward=%s)",
            tag,
            len(joint_layers),
            reshard_after_forward,
        )

        # 显式 prefetch：vision_tower pre_forward 时同时发 joint_layer[0] 的
        # all_gather。FSDP2 默认 chain 是 joint_layer.i → i+1，joint_layer[0]
        # 没有上游，trace 上能看到 vision_tower 完才发它的 all_gather，
        # joint_layer[0] compute 干等一个 NCCL window。把 prefetch 提到
        # vision_tower forward 期间，two streams 并行掉这段 gap。
        if (
            fsdp_forward_prefetch_joint0_with_vision
            and vision_tower is not None
            and joint_layers
            and not replicate_non_layer_modules
            and hasattr(vision_tower, "set_modules_to_forward_prefetch")
        ):
            vision_tower.set_modules_to_forward_prefetch([joint_layers[0]])
            logger.info(
                "[%s] forward_prefetch joint_layer[0] in vision_tower pre_forward",
                tag,
            )

        # 当开启 replicate_non_layer_modules：把 root 上的小 module 全收集到
        # replicate_modules，走 DDP-style grad all_reduce（每 rank 全副本
        # params + grad + optimizer state；无 ZeRO-1）。这些 module 在 step
        # 开头会触发 FSDP root unshard 的多次小 all_gather，搬到 DDP 后从
        # NCCL schedule 上消失。
        if replicate_non_layer_modules:
            paligemma = self.paligemma_with_expert.paligemma
            expert = self.paligemma_with_expert.gemma_expert
            # 嵌入 + 投影 + final norm
            replicate_modules.append(paligemma.language_model.embed_tokens)
            replicate_modules.append(paligemma.multi_modal_projector)
            if hasattr(paligemma.language_model, "norm"):
                replicate_modules.append(paligemma.language_model.norm)
            if hasattr(expert.model, "norm"):
                replicate_modules.append(expert.model.norm)
            # PI0Pytorch 顶层 suffix adapter
            replicate_modules.append(self.action_in_proj)
            replicate_modules.append(self.action_out_proj)
            if getattr(self.config, "pi05", False):
                replicate_modules.append(self.time_mlp_in)
                replicate_modules.append(self.time_mlp_out)
            else:
                replicate_modules.append(self.state_proj)
                replicate_modules.append(self.action_time_mlp_in)
                replicate_modules.append(self.action_time_mlp_out)

            import torch.distributed as dist

            replicate_pg = dist.group.WORLD if dist.is_initialized() else None
            total_hooks = 0
            for m in replicate_modules:
                total_hooks += _attach_ddp_grad_allreduce(m, replicate_pg)
            total_replicate_params = sum(
                sum(p.numel() for p in m.parameters()) for m in replicate_modules
            )
            ws = dist.get_world_size(replicate_pg) if replicate_pg is not None else 1
            logger.info(
                "[%s] replicate %d non-layer modules "
                "(DDP-style grad all-reduce on %d params, %.1f M params total, world=%d)",
                tag,
                len(replicate_modules),
                total_hooks,
                total_replicate_params / 1e6,
                ws,
            )

        # Root holds whatever params are not covered by nested fully_shard
        # or replicate. Pass ``ignored_params`` so root does not double-wrap
        # them. Requires PT 2.7+ (the kwarg was added in 2.7).
        root_shard_kwargs = dict(shard_kwargs)
        nested_fsdp_params: set[nn.Parameter] = set()
        for module in nested_fsdp_modules:
            nested_fsdp_params.update(module.parameters())
        replicate_params: set[nn.Parameter] = set()
        for module in replicate_modules:
            replicate_params.update(module.parameters())
        ignored = nested_fsdp_params | replicate_params
        if ignored:
            root_shard_kwargs["ignored_params"] = ignored
        logger.info(
            "[%s] fully_shard root (bf16, ignored=%d params)", tag, len(ignored)
        )
        fully_shard(self, **root_shard_kwargs)
        self._dp_mesh = mesh
        # hybrid_shard 下 mesh.ndim==2 (("replicate","shard")), full_shard 下 ndim==1 (("dp",)).
        # 裸 mesh.get_group() 在 ndim>1 时报错，要求显式 mesh_dim。
        # 跟 distribution_strategy.py:170-176 的命名约定对齐；模式参考 modeling_wan_act.py:293-299。
        mesh_dim_names = tuple(mesh.mesh_dim_names or ())
        if mesh_dim_names == ("replicate", "shard"):
            self._fsdp2_pg = mesh.get_group("shard")
        else:
            self._fsdp2_pg = mesh.get_group()
        return self

    def convert_to_dmuon(
        self, *, mesh, reshard_after_forward: bool = False, dmuon_owner_kwargs=None
    ):
        """Install pure DMuon ownership without FSDP2 ``fully_shard``."""
        import dmuon
        from wall_x.trainer.optimizer.dmuon.utils import dmuon_dedicate_mesh_args

        trainable_count = sum(1 for _, p in self.named_parameters() if p.requires_grad)

        # DMuon keeps fp32 master weights for dedicated params.
        for param in self.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

        def pure_dmuon_hook_boundary(param_fqn: str, param: nn.Parameter):
            if param_fqn.endswith(".patch_embedding.weight") and param.ndim > 2:
                module_path = param_fqn[: -len(".patch_embedding.weight")]
            else:
                module_path = param_fqn.rsplit(".", 1)[0]
            try:
                return self.get_submodule(module_path)
            except AttributeError:
                return None

        dmuon_mesh, dmuon_mesh_kwargs = dmuon_dedicate_mesh_args(mesh)
        assignment = dmuon.dedicate_params(
            self,
            dmuon_mesh,
            predicate=is_pi0_dmuon_trainable_param,
            route_hint_fn=pi0_pure_dmuon_route_hint,
            hook_boundary_resolver=pure_dmuon_hook_boundary,
            hook_boundary_strict=False,
            compute_dtype=torch.bfloat16,
            reshard_after_forward=reshard_after_forward,
            **dmuon_mesh_kwargs,
            **(dmuon_owner_kwargs or {}),
        )
        logger.info(
            "[Pi0 Pure DMuon] dedicate_params: %d/%d trainable params assigned "
            "(reshard_after_forward=%s)",
            len(assignment),
            trainable_count,
            reshard_after_forward,
        )
        if len(assignment) != trainable_count:
            logger.warning(
                "[Pi0 Pure DMuon] only %d/%d trainable params were assigned",
                len(assignment),
                trainable_count,
            )
        return self

    def gradient_checkpointing_enable(self, num_layers=None, ckpt_vision_tower=True):
        """Enable gradient checkpointing for memory optimization.

        Args:
            num_layers: Number of leading transformer layers in the fused
                paligemma+expert stack to checkpoint. ``None`` (default) =
                checkpoint all layers (legacy behavior). Integer N =
                checkpoint only the first N layers; the rest keep their
                activations resident in HBM. Read by
                ``PaliGemmaWithExpertModel.forward`` in gemma_pytorch.py.
            ckpt_vision_tower: When True (default, legacy), the SigLIP forward
                in ``embed_suffix`` is wrapped in torch.utils.checkpoint and
                recomputes during backward. False keeps the SigLIP activation
                resident in HBM, removing the vision_tower recompute block
                from the backward timeline at the cost of ~1-2 GiB per rank.
        """
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = (
            True
        )
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        self.paligemma_with_expert.gradient_checkpoint_num_layers = num_layers
        self._ckpt_vision_tower = ckpt_vision_tower

        logger.info(
            "Enabled gradient checkpointing for PI0Pytorch model (num_layers=%s, ckpt_vision_tower=%s)",
            num_layers if num_layers is not None else "all",
            ckpt_vision_tower,
        )

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = (
            False
        )
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        self.paligemma_with_expert.gradient_checkpoint_num_layers = None
        self._ckpt_vision_tower = True

        logger.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _attn_weight_dtype(self, *, model_attr: str):
        """Return weight dtype of layer-0 attention projection.

        ``model_attr`` is "paligemma" or "gemma_expert". Probes whichever projection
        exists — fused ``qkv_proj`` when use_fused_projections=True, otherwise the
        legacy split ``q_proj``.
        """
        if model_attr == "paligemma":
            attn = self.paligemma_with_expert.paligemma.language_model.layers[
                0
            ].self_attn
        elif model_attr == "gemma_expert":
            attn = self.paligemma_with_expert.gemma_expert.model.layers[0].self_attn
        else:
            raise ValueError(model_attr)
        return (
            attn.qkv_proj if hasattr(attn, "qkv_proj") else attn.q_proj
        ).weight.dtype

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled.

        Non-reentrant checkpointing is used for the current FSDP2 nested
        fully_shard wrap layout; the shared default in
        wall_x/utils/checkpoint.py follows the same policy.
        """
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _apply_checkpoint_vision(self, func, *args, **kwargs):
        """Vision-tower variant: respects ``_ckpt_vision_tower`` toggle.

        When False, force-disables checkpointing for this call site even if
        ``gradient_checkpointing_enabled`` is set globally — keeps the SigLIP
        forward activation resident in HBM, eliminating the dominant
        ``paligemma.vision_tower`` recompute block from the backward timeline.
        """
        if not getattr(self, "_ckpt_vision_tower", True):
            return func(*args, **kwargs)
        return self._apply_checkpoint(func, *args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Build 4D additive attention mask: 0 on valid positions, -inf on masked.

        Output dtype matches ``paligemma_with_expert.compute_dtype`` (the query
        dtype used in compute_layer_complete). SDPA requires attn_mask.dtype ==
        query.dtype — a naive ``torch.where(..., 0.0, -2.38e38)`` would yield
        fp32, mismatching bf16 queries and raising in the SDPA path.
        """
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        target_dtype = self.paligemma_with_expert.compute_dtype
        device = att_2d_masks.device
        zero = torch.zeros((), dtype=target_dtype, device=device)
        neg_inf = torch.full((), -2.3819763e38, dtype=target_dtype, device=device)
        return torch.where(att_2d_masks_4d, zero, neg_inf)

    def _preprocess_observation(self, observation):
        """Helper method to preprocess observation.

        Image augmentation lives upstream in the dataset_v2 epilogue
        (``Pi0EpilogueProcessor._apply_cam_augmentation``); this only resizes,
        builds masks, and repackages.
        """
        observation = preprocess_observation_pytorch(
            observation,
            image_keys=self.config.image_keys,
        )
        return (
            list(observation.images.values()),
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def _record_training_rtc_diagnostic(
        self,
        *,
        noise: Tensor,
        time: Tensor,
        delay: Tensor,
        prefix_mask: Tensor,
    ) -> None:
        """Optionally record the first RTC random draws from the real train path."""
        output_dir = os.environ.get("RTC_DIAGNOSTIC_DIR")
        if not output_dir:
            return
        limit = int(os.environ.get("RTC_DIAGNOSTIC_RECORDS", "2"))
        count = getattr(self, "_rtc_diagnostic_count", 0)
        if count >= limit:
            return

        def tensor_sha256(value: Tensor) -> str:
            raw = value.detach().contiguous().cpu().numpy().tobytes()
            return hashlib.sha256(raw).hexdigest()

        rank = int(os.environ.get("RANK", "0"))
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        payload = {
            "record": count,
            "rank": rank,
            "delay": delay.detach().cpu().tolist(),
            "delay_sha256": tensor_sha256(delay),
            "noise_sha256": tensor_sha256(noise),
            "time_sha256": tensor_sha256(time),
            "prefix_tokens": prefix_mask.sum(dim=-1).detach().cpu().tolist(),
        }
        with (path / f"rank_{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(payload, sort_keys=True) + "\n")
        self._rtc_diagnostic_count = count + 1

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Vision encoder: batched (single SigLIP fwd over all N cams) vs per-cam
        # (N separate fwds). Math-equivalent in theory (SigLIP uses LayerNorm,
        # batch dim decoupled, dropout=0), but bf16 cuBLAS dispatches different
        # kernels for M=N*B vs M=B, so the two paths are not bit-equal. Per-cam
        # is required for byte-equal alignment vs. a per-camera reference;
        # batched is the performance default.
        if len(images) > 0 and getattr(self.config, "use_batched_vision_encoder", True):
            batched_imgs = torch.cat(images, dim=0)  # [N*batch, C, H, W]
            batched_embs = self._apply_checkpoint_vision(
                self.paligemma_with_expert.embed_image, batched_imgs
            )
            bsize = images[0].shape[0]
            num_img_embs = batched_embs.shape[1]
            img_emb_list = batched_embs.split(bsize, dim=0)  # N × [batch, seq, dim]

            for img_emb, img_mask in zip(img_emb_list, img_masks, strict=True):
                embs.append(img_emb)
                pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
                # Image tokens attend to each other within the prefix.
                att_masks += [0] * num_img_embs
        else:
            for img, img_mask in zip(images, img_masks, strict=True):

                def image_embed_func(img):
                    return self.paligemma_with_expert.embed_image(img)

                img_emb = self._apply_checkpoint_vision(image_embed_func, img)
                bsize, num_img_embs = img_emb.shape[:2]
                embs.append(img_emb)
                pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
                att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing.

        Args:
            timestep: [b] (scalar per batch) or [b, ah] (per-token, for training-time RTC).
        """
        # Fire DMuon pre-forward hook for the suffix adapter at this manual
        # call site (no-op when DMuon is off).
        dmuon_args = self._manual_dmuon_pre(
            self._dmuon_suffix_adapter_boundary, (state, noisy_actions, timestep)
        )
        state, noisy_actions, timestep = dmuon_args

        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            state = state.to(dtype=self._linear_compute_dtype(self.state_proj))

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=timestep.device,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        noisy_actions = noisy_actions.to(
            dtype=self._linear_compute_dtype(self.action_in_proj)
        )

        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb.to(dtype=action_emb.dtype)
            if time_emb.ndim == 2:
                # [b, emb] scalar-per-batch → broadcast over horizon
                time_emb = time_emb[:, None, :].expand_as(action_emb)
            # else: [b, ah, emb] already per-token (training-time RTC)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)
            action_time_emb = action_time_emb.to(
                dtype=self._linear_compute_dtype(self.action_time_mlp_in)
            )

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            time_emb = time_emb.to(dtype=self._linear_compute_dtype(self.time_mlp_in))

            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(
            bsize, action_time_dim, dtype=torch.bool, device=timestep.device
        )
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        # bool: cumsum / `&` in make_att_2d_masks is dtype-agnostic for the result,
        # and bool sidesteps bf16-cumsum precision concerns for longer suffixes.
        # Mirrors embed_prefix above (already bool).
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return self._manual_dmuon_post(
            self._dmuon_suffix_adapter_boundary,
            dmuon_args,
            (embs, pad_masks, att_masks, adarms_cond),
        )

    def forward(
        self,
        observation,
        actions,
        noise=None,
        time=None,
        max_delay: int = 0,
        action_valid_mask: Tensor | None = None,
        delay: Tensor | None = None,
    ) -> Tensor:
        """Do a full training forward pass and compute the loss.

        Args:
            max_delay: Training-time RTC. When > 0, sample per-sample
                delay ~ U[0, max_delay); prefix positions (first `delay` actions)
                are pinned to t=0 (GT) and excluded from the loss. Mirrors
                openpi Pi0.compute_loss(..., max_delay=...).
            action_valid_mask: [b, ah] bool/float. When provided, padded
                action timesteps (False) are excluded from loss via per-sample
                ``sum / valid_count`` reduction. dataset v2 ActionProcessor
                emits this; pi0_model_adapter forwards it. When None, all
                timesteps count equally.
            delay: optional [b] int tensor. When max_delay > 0 and delay is
                provided, use it as-is instead of internally sampling via
                ``torch.randint``. For align_forward tests where we need
                bit-equal delay across torch / JAX impls.

        Returns:
            - action_valid_mask is None and max_delay == 0:
                per-token MSE, shape [b, ah, ad] (preserves old behavior;
                adapter mean()'s it).
            - Otherwise: per-sample masked MSE, shape [b].
        """
        with zone(Z.PI0_PREPROCESS_OBSERVATION):
            images, img_masks, lang_tokens, lang_masks, state = (
                self._preprocess_observation(observation)
            )

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        # Optional: zero noise on action dims beyond real DoF — `actions` is
        # right-padded in those dims (GT == 0), so any non-zero noise there
        # leaks into the action embedding and biases the flow target.
        # Gated by PI0Config.zero_padded_noise (default False). sample_actions
        # paths are not gated yet — TODO before inference parity.
        if self.config.zero_padded_noise:
            action_dim = self.config.action_dim
            noise[:, :, action_dim:] = 0.0

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        bsize, ah = actions.shape[:2]
        if max_delay < 0 or max_delay > ah:
            raise ValueError(
                f"max_delay must be in [0, action_horizon={ah}], got {max_delay}"
            )
        if max_delay > 0:
            # Training-time RTC: per-sample delay; prefix positions get t=0.
            # OpenPI convention: t=0 clean (GT), t=1 noise.
            delay_was_provided = delay is not None
            if delay is None:
                delay = torch.randint(0, max_delay, (bsize,), device=actions.device)
            else:
                delay = delay.to(device=actions.device, dtype=torch.long)
            if delay_was_provided and (
                delay.shape != (bsize,)
                or bool(((delay < 0) | (delay >= max_delay)).any())
            ):
                raise ValueError(
                    f"delay must be [{bsize}] with values in [0, {max_delay}), "
                    f"got shape={tuple(delay.shape)} values={delay.detach().cpu().tolist()}"
                )
            action_prefix_mask, time, x_t = build_training_rtc_inputs(
                actions, noise, time, delay, validate_delay=False
            )
            self._record_training_rtc_diagnostic(
                noise=noise,
                time=time,
                delay=delay,
                prefix_mask=action_prefix_mask,
            )
        else:
            if delay is not None:
                raise ValueError("delay requires max_delay > 0")
            action_prefix_mask = None
            time_expanded = time[:, None, None]  # [b, 1, 1]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        with zone(Z.PI0_EMBED_PREFIX):
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
        with zone(Z.PI0_EMBED_SUFFIX):
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
                self.embed_suffix(state, x_t, time)
            )
        if self._attn_weight_dtype(model_attr="paligemma") == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention context: fa2_varlen 传 packing 元数据（18 层复用，
        # 不再物化 [B,1,S,S] additive mask）；其余路径维持 4D mask tensor。
        # Pi0JointGemmaLayer 按收到的类型分流。
        if self.paligemma_with_expert.attn_implementation == "fa2_varlen":
            att_2d_masks_4d = build_fa2_varlen_meta(pad_masks, att_masks)
        else:
            att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
            att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Gradient checkpointing for the fused 18-layer transformer is done
        # per-layer inside ``PaliGemmaWithExpertModel.forward`` via
        # ``gradient_checkpoint_num_layers`` (Megatron block-style). Wrapping
        # the whole forward in an outer ``torch.utils.checkpoint`` here would
        # shadow that partial scheme — backward would trigger a single outer
        # recompute over all 18 layers in forward order, making N a no-op.
        with zone(Z.PI0_PALIGEMMA_FORWARD):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )

        suffix_out = suffix_out[:, -self.config.action_horizon :]

        # Apply gradient checkpointing to final action projection if enabled.
        # Fire DMuon pre/post-forward hooks at this manual call site (no-op
        # when DMuon is off — _manual_dmuon_pre/post short-circuit on missing
        # _dedicated_state attribute).
        def action_out_proj_func(suffix_out):
            dmuon_args = self._manual_dmuon_pre(
                self._dmuon_action_out_boundary, (suffix_out,)
            )
            (suffix_out,) = dmuon_args
            output = self.action_out_proj(
                suffix_out.to(dtype=self._linear_compute_dtype(self.action_out_proj))
            )
            return self._manual_dmuon_post(
                self._dmuon_action_out_boundary, dmuon_args, output
            )

        with zone(Z.PI0_ACTION_OUT_PROJ):
            v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        # Compute loss in fp32 for numerical stability.
        # include_padded_action_in_loss=True 时不 slice action_dim，对全 max_action_dim
        # 维 mean，跟 JAX openpi pi0.py:251 axis=-1 等价（详见 PI0Config 注释）。
        with zone(Z.PI0_FLOW_LOSS):
            if self.config.include_padded_action_in_loss:
                loss = F.mse_loss(
                    u_t.float(),
                    v_t.float(),
                    reduction="none",
                )  # [b, ah, max_action_dim]
            else:
                loss = F.mse_loss(
                    u_t[:, :, : self.config.action_dim].float(),
                    v_t[:, :, : self.config.action_dim].float(),
                    reduction="none",
                )  # [b, ah, action_dim]

            # Build effective per-timestep mask from RTC postfix and valid mask.
            # Fast path: no mask + no RTC → keep old [b, ah, ad] shape (the adapter
            # would .mean() it; we preserve that for any callers that depend on it).
            if max_delay == 0 and action_valid_mask is None:
                return loss

            if max_delay > 0:
                return reduce_training_rtc_loss(
                    loss, action_prefix_mask, action_valid_mask
                )

            loss_per_token = loss.mean(dim=-1)  # [b, ah]
            valid_mask = action_valid_mask.to(device=loss_per_token.device).bool()
            valid_mask_f = valid_mask.to(dtype=loss_per_token.dtype)
            return (loss_per_token * valid_mask_f).sum(-1) / (
                valid_mask_f.sum(-1) + 1e-8
            )  # [b]

    @torch.no_grad()
    def extract_image_token_trunk_output(self, observation) -> torch.Tensor:
        """Frozen forward: vision tower + multimodal projector + Gemma trunk (prefix only),
        return Gemma final-layer hidden states *at image token positions*.

        Returns: (B, n_image_tokens, hidden_dim) — image tokens occupy the leading positions
        of the prefix sequence (前 n_image_tokens), lang tokens follow.

        实现: 用 paligemma_with_expert.forward(inputs_embeds=[prefix_embs, None]) 触发
        prefix-only branch, 返回 (prefix_last_hidden_state, None), past_kv.
        """
        # 1. Preprocess observation (train=False ⇒ no aug)
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(
                observation,
                train=False,
            )
        )

        # 2. embed_prefix — gives (prefix_embs, prefix_pad_masks, prefix_att_masks)
        #    prefix is [image tokens..., lang tokens...]
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
        )

        # 3. Run prefix-only trunk forward via paligemma_with_expert.
        #    inputs_embeds = [prefix_embs, None] triggers the prefix-only branch
        #    (gemma_pytorch.py:146-157). Mirrors sample_actions:658-664 pattern.
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)

        (prefix_output, _suffix_output), _past_kv = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=False,
        )
        # prefix_output: (B, n_image_tokens + n_lang_tokens, hidden_dim) — last_hidden_state.

        # 4. Slice out image-token positions (前 n_image_tokens 行; lang 在后, see embed_prefix:374).
        n_lang_tokens = lang_tokens.shape[1]
        n_image_tokens = prefix_embs.shape[1] - n_lang_tokens
        z_images = prefix_output[:, :n_image_tokens, :]
        return z_images

    def extract_and_sample(
        self,
        observation,
        *,
        sample_seed: Optional[int] = None,
        num_denoise_steps: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """Run ONE prefix forward, share its outputs for z_images + denoise.

        Returns ``{"z_images": (B, n_image_tokens, hidden_dim),
                   "ref_actions": (B, action_horizon, max_action_dim)}``.

        Optimization: a naive implementation would call
        ``sample_actions`` (which runs the prefix internally) and then
        ``extract_image_token_trunk_output`` (which re-runs the SAME
        prefix just to slice z_images). The prefix forward is the
        heavyweight part (paligemma vision tower + Gemma trunk on
        image + text tokens). Folding both into one prefix forward halves
        the wall-time of the RLT actor branch.

        CUDA graph: when ``use_cuda_graph=True`` this reuses the SAME
        prefill and denoise graphs as ``sample_actions`` (the prefill graph
        also returns the prefix hidden states, so z_images is read from the
        captured output). Eager fallback when CUDA graph is disabled.
        """

        device = observation.state.device
        bsize = observation.state.shape[0]

        # 1. Sample initial noise.
        actions_shape = (
            bsize,
            self.config.action_horizon,
            self.config.max_action_dim,
        )
        if sample_seed is not None:
            gen = torch.Generator(device=device).manual_seed(sample_seed)
            noise = torch.randn(
                actions_shape,
                generator=gen,
                device=device,
                dtype=torch.float32,
            )
        else:
            noise = self.sample_noise(actions_shape, device)

        # 2. Preprocess observation + build prefix embeddings.
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = (
            "sdpa"  # noqa: SLF001
        )

        # 3. z_images slice bounds (image tokens lead, lang tokens follow).
        n_lang_tokens = lang_tokens.shape[1]
        n_image_tokens = prefix_embs.shape[1] - n_lang_tokens

        # 4. Prefix forward + denoise. CUDA-graph path reuses the SAME
        #    prefill + denoise graphs as sample_actions; the prefill graph
        #    returns the prefix hidden states so z_images is read from it.
        if self._static_kv_cache is not None:
            from wall_x.utils.cudagraph_wrapper import CUDAGraph_Wrapper

            if self._prefill_cache_position is None:
                seq_len = prefix_embs.shape[1]
                self._prefill_cache_position = torch.arange(seq_len, device=device)
            if self._prefill_graph_wrapper is None:
                self._prefill_graph_wrapper = CUDAGraph_Wrapper(
                    self._prefill_for_graph,
                    warm_up_times=3,
                    enable=True,
                    batch_size_key="prefix_embs",
                )
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, cache_enabled=False
            ):
                prefix_output = self._prefill_graph_wrapper.forward(
                    prefix_embs=prefix_embs,
                    prefix_att_masks_4d=prefix_att_2d_masks_4d,
                    prefix_position_ids=prefix_position_ids,
                )
            # Clone: prefix_output is a view into the graph's static output
            # buffer, overwritten by the next prefill replay.
            z_images = prefix_output[:, :n_image_tokens, :].clone()
            ref_actions = self._denoise_with_cuda_graph(
                device, state, prefix_pad_masks, noise, num_denoise_steps
            )
            return {"z_images": z_images, "ref_actions": ref_actions}

        # Eager fallback (use_cuda_graph disabled).
        prefix_and_suffix, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        if isinstance(prefix_and_suffix, (tuple, list)):
            prefix_output = prefix_and_suffix[0]
        else:
            prefix_output = prefix_and_suffix
        z_images = prefix_output[:, :n_image_tokens, :]

        dt = torch.tensor(-1.0 / num_denoise_steps, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        for _ in range(num_denoise_steps):
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )
            x_t = x_t + dt * v_t
            time += dt
        return {"z_images": z_images, "ref_actions": x_t}

    @torch.no_grad()
    def sample_actions(
        self,
        device,
        observation,
        noise=None,
        num_steps=10,
        action_prefix: Tensor | None = None,
        delay: int | Tensor | None = None,
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors).

        Args:
            action_prefix: For training-time RTC. [b, ah, ad] with the first
                `delay` positions filled with prior-chunk actions (rest may be
                arbitrary — masked out). Mirrors openpi Pi0.sample_actions.
            delay: Number of valid prefix actions (int or [b]). Required if
                action_prefix is provided.
        """
        bsize = observation.state.shape[0]
        ah = self.config.action_horizon
        if noise is None:
            actions_shape = (
                bsize,
                ah,
                self.config.max_action_dim,
            )
            noise = self.sample_noise(actions_shape, device)

        # Training-time RTC: precompute prefix mask
        if action_prefix is not None and delay is not None:
            if not isinstance(delay, Tensor):
                delay = torch.as_tensor(delay, device=device)
            delay = delay.reshape(-1)  # [b] or [1]
            rtc_prefix_mask = (
                torch.arange(ah, device=device)[None, :] < delay[:, None]
            )  # [b, ah] (broadcasts if delay is [1])
            rtc_prefix_mask_3d = rtc_prefix_mask.unsqueeze(-1)  # [b, ah, 1]
            action_prefix = action_prefix.to(dtype=noise.dtype, device=device)
        else:
            rtc_prefix_mask = None
            rtc_prefix_mask_3d = None

        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation)
        )

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = (
            "sdpa"  # noqa: SLF001
        )

        # CUDA graph path doesn't support per-token timestep / action_prefix yet —
        # fall through to eager loop when RTC is active.
        if self._static_kv_cache is not None and rtc_prefix_mask is None:
            from wall_x.utils.cudagraph_wrapper import CUDAGraph_Wrapper

            # Lazy init cache_position
            if self._prefill_cache_position is None:
                seq_len = prefix_embs.shape[1]
                self._prefill_cache_position = torch.arange(seq_len, device=device)

            # Lazy init CUDAGraph_Wrapper for prefill
            if self._prefill_graph_wrapper is None:
                self._prefill_graph_wrapper = CUDAGraph_Wrapper(
                    self._prefill_for_graph,
                    warm_up_times=3,
                    enable=True,
                    batch_size_key="prefix_embs",
                )

            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, cache_enabled=False
            ):
                self._prefill_graph_wrapper.forward(
                    prefix_embs=prefix_embs,
                    prefix_att_masks_4d=prefix_att_2d_masks_4d,
                    prefix_position_ids=prefix_position_ids,
                )

            return self._denoise_with_cuda_graph(
                device,
                state,
                prefix_pad_masks,
                noise,
                num_steps,
            )

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        # Denoise loop (fallback path, no CUDA graph). `torch.linspace` gives
        # exact 1.0 → 0.0 division — avoids fp32 accumulation drift from
        # iterative `time += dt`, matches JAX openpi step schedule.
        dt = -1.0 / num_steps
        x_t = noise
        times = torch.linspace(
            1.0, 0.0, num_steps + 1, dtype=torch.float32, device=device
        )[:-1]
        for t in times:
            if rtc_prefix_mask is not None:
                # RTC: overwrite prefix positions with GT; per-token time = 0 at prefix.
                x_t = torch.where(rtc_prefix_mask_3d, action_prefix, x_t)
                expanded_time = torch.where(
                    rtc_prefix_mask,
                    torch.zeros((), dtype=t.dtype, device=device),
                    t.expand(bsize, ah),
                )  # [b, ah]
            else:
                expanded_time = t.expand(bsize)  # [b]

            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            x_t = x_t + dt * v_t

        if rtc_prefix_mask is not None:
            # Restore prefix to exact GT — Euler steps nudge prefix positions too.
            x_t = torch.where(rtc_prefix_mask_3d, action_prefix, x_t)

        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(state, x_t, timestep)
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "sdpa"  # noqa: SLF001
        )

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        return self.action_out_proj(
            suffix_out.to(dtype=self._linear_compute_dtype(self.action_out_proj))
        )

    def _prefill_for_graph(self, prefix_embs, prefix_att_masks_4d, prefix_position_ids):
        """CUDA graph safe prefix transformer forward. KV written to self._static_kv_cache."""
        self.paligemma_with_expert.forward(
            attention_mask=prefix_att_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=self._static_kv_cache,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
            cache_position=self._prefill_cache_position,
        )
        # Return a dummy tensor for CUDAGraph_Wrapper output capture
        return self._static_kv_cache.buffer[
            0, 0, : prefix_embs.shape[0], :, :1, :1
        ].contiguous()

    def _precompute_denoise_inputs(self, state, prefix_pad_masks):
        """Compute all tensors that are constant across denoise steps."""
        bsize = state.shape[0]
        suffix_len = self.config.action_horizon + 1  # 1 state + N action tokens

        state_emb = self.state_proj(
            state.to(dtype=self._linear_compute_dtype(self.state_proj))
        )[:, None, :]

        # Attention masks (same logic as denoise_step / embed_suffix)
        suffix_pad_masks = torch.ones(
            bsize, suffix_len, dtype=torch.bool, device=state.device
        )
        att_list = [1] + [1] + [0] * (self.config.action_horizon - 1)
        suffix_att_masks = torch.tensor(
            att_list, dtype=torch.bool, device=state.device
        )[None].expand(bsize, -1)

        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(
            bsize, suffix_len, prefix_len
        )
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        attn_mask = self._prepare_attention_masks_4d(full_att_2d)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        return {
            "state_emb": state_emb,
            "attn_mask": attn_mask,
            "position_ids": position_ids,
        }

    def _denoise_step_for_graph(
        self, suffix_inputs_embeds, timestep, state_emb, attn_mask, position_ids
    ):
        """CUDA graph compatible denoise step.

        All varying inputs are passed as arguments (managed by CUDAGraph_Wrapper).
        Static KV cache is accessed via self (fixed buffer address).
        """
        # Embed timestep
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=timestep.device,
        ).to(timestep.dtype)

        # Embed actions + fuse with timestep
        action_emb = self.action_in_proj(
            suffix_inputs_embeds.to(
                dtype=self._linear_compute_dtype(self.action_in_proj)
            )
        )
        time_emb_exp = time_emb[:, None, :].expand_as(action_emb)
        action_time_input = torch.cat([action_emb, time_emb_exp], dim=2).to(
            dtype=self._linear_compute_dtype(self.action_time_mlp_in)
        )
        fused = self.action_time_mlp_in(action_time_input)
        action_time_emb = self.action_time_mlp_out(F.silu(fused))

        # Concat state + action_time embeddings
        suffix_embs = torch.cat([state_emb, action_time_emb], dim=1)
        if self._attn_weight_dtype(model_attr="gemma_expert") == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)

        # Expert forward with static KV cache
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "sdpa"
        )
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=attn_mask,
            position_ids=position_ids,
            past_key_values=self._static_kv_cache,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, None],
        )

        suffix_out = outputs_embeds[1][:, -self.config.action_horizon :]
        return self.action_out_proj(
            suffix_out.to(dtype=self._linear_compute_dtype(self.action_out_proj))
        )

    def _denoise_with_cuda_graph(
        self,
        device,
        state,
        prefix_pad_masks,
        noise,
        num_steps,
    ):
        """Denoise loop accelerated with CUDA graph. Prefix KV must already be in _static_kv_cache."""
        from wall_x.utils.cudagraph_wrapper import CUDAGraph_Wrapper

        bsize = state.shape[0]

        # 1. Precompute invariants
        precomputed = self._precompute_denoise_inputs(state, prefix_pad_masks)

        # 2. Lazy init CUDAGraph_Wrapper
        if self._denoise_graph_wrapper is None:
            self._denoise_graph_wrapper = CUDAGraph_Wrapper(
                self._denoise_step_for_graph,
                warm_up_times=3,
                enable=True,
                batch_size_key="suffix_inputs_embeds",
            )

        # 3. Denoising loop with CUDA graph
        # IMPORTANT: cache_enabled=False prevents autocast from caching weight casts.
        # Without this, CUDA graph captures references to cached weight tensors that
        # get freed when the autocast context exits between sample_actions() calls,
        # causing NaN on subsequent graph replays.
        x_t = noise.clone()
        dt = -1.0 / num_steps
        times = torch.linspace(
            1.0, 0.0, num_steps + 1, dtype=torch.float32, device=device
        )[:-1]
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, cache_enabled=False
        ):
            for t in times:
                timestep = t.expand(bsize)
                v_t = self._denoise_graph_wrapper.forward(
                    suffix_inputs_embeds=x_t,
                    timestep=timestep,
                    state_emb=precomputed["state_emb"],
                    attn_mask=precomputed["attn_mask"],
                    position_ids=precomputed["position_ids"],
                )
                x_t = x_t + dt * v_t

        return x_t
