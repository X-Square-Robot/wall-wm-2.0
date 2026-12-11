"""MoT training loss: composes the schedulers, ``mot_wan_forward``, and the
pad-masking/weighting primitives into one total loss -- video/action
diffusion loss with per-scheduler weighting, pad masking, the video
history K/V prefix (including the ragged/short-history case), and min-over-K
noise-candidate selection for the action loss. Deliberately narrow in scope
otherwise: no packed training path, no SOAR, no chunk-KV editor / obs-KV
dropout, no chunk-lag misalignment augmentation, no event-caption text
tower, and no previous-chunk teacher forcing.

``action_loss_noise_candidates`` (K): ``K<=1`` (default 0) takes the
EXACT original single-noise-draw code path, unchanged (still routed through
``mot_wan_forward``). ``K>=2`` draws K i.i.d. action-noise candidates per
sample at the SAME ``timestep_action``, ranks them PER SAMPLE (never across
the batch) under ``torch.no_grad()``, then re-runs -- WITH grad -- on the
per-sample winning noise, so gradient reaches only the argmin candidate
(``action_loss_noise_select='chunk'``: the argmin is taken per CHUNK and the
winner noise is assembled chunk by chunk -- valid under chunk-causal action
attention, where no chunk reads another chunk's noise):
the K ranking passes never build an autograd graph, so there is nothing
for backward to reach on the other K-1 candidates. This is mode-seeking
(the demonstration distribution is bimodal; averaging the loss over noise
is mode-covering and flattens that into a drift that neither dwells nor
moves fast).

The K>1 branch splits the video tower out of the K ranking passes:
``forward.mot_prefill_video_tokens_and_editor_cache`` runs the video tower
through every layer exactly ONCE (its output cannot depend on which action
noise was drawn -- video self-attention never reads the action tower), then
``forward.mot_action_only_forward`` runs the action tower alone: ONCE for
all K ranking candidates together (under ``no_grad``, the candidates folded
along the action sequence axis and sharing the sample's cached video/obs
K/V through the attention mask -- ``num_candidates=K``, never a K-fold copy
of the cache) plus once more for the per-sample winner (with grad), against
the SAME cached video K/V window. Both primitives trigger their per-layer
FSDP2 layer-group unshare through ``dit.blocks[i]``'s own ``__call__``
(never ``action_tower.blocks[i]``'s -- see ``forward.py``'s module
docstring and ``mot_prefill_video_tokens_and_editor_cache``'s own
docstring for why), so this split saves the video tower's own FLOPs, not
the layer-group's per-call unshare/reshard communication. The split is
equivalent to a joint forward (same outputs AND parameter gradients, for
the same noise draws).

Takes already-built tensors (video/history latents, action, text context),
the same boundary ``wan_video.py``'s own (non-MoT) ``training_loss`` draws at
-- VAE encoding and any other sample-to-latent preprocessing is a data-
pipeline concern upstream of this function.

``synchronous_denoising=True`` selects the action tower's video-KV window
(``resolve_action_video_kv_window``) and nothing else. It ties the two
towers' denoising STEP, never their noise LEVEL, so the two timesteps stay
independently drawn -- ``action_train_timestep_mode`` alone decides shared
vs per-chunk.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from wall_x.model.vga.modeling.wan_dit import WanModel

from .action_chunk_geometry import sample_action_training_u
from .action_tower import ActionTower
from .action_video_kv_window import resolve_action_video_kv_window
from .attention import dense_video_self_attention_mask
from .forward import (
    action_rope_anchor_from_window_ids,
    mot_action_only_forward,
    mot_prefill_video_tokens_and_editor_cache,
    mot_wan_forward,
    prefill_clean_obs_kv_cache,
    prefill_video_history_kv_cache,
)
from .history import (
    build_history_video_frame_mask,
    build_main_video_history_prefix_mask,
    effective_history_frames,
    expand_frame_mask_to_token_mask,
    resolve_video_history_valid_len,
)
from .text_tower import MotTextTower, TextBatch
from .video_loss_pad_mask import (
    compute_video_loss_per_sample,
    compute_weighted_action_loss,
    compute_weighted_action_loss_per_sample,
    compute_weighted_action_loss_per_chunk,
    image_pad_to_video_latent_pad,
)

logger = logging.getLogger(__name__)
# The [HistorySync] warning fires once per process, not once per step.
_HISTORY_SYNC_WARNED = {"done": False}


def _video_tokens_per_frame(dit: WanModel, input_latents: torch.Tensor) -> int:
    patch_h, patch_w = dit.patch_size[1], dit.patch_size[2]
    return (int(input_latents.shape[3]) // patch_h) * (
        int(input_latents.shape[4]) // patch_w
    )


def _rank_candidates_looped(
    run_action_only: Any,
    *,
    action_scheduler: Any,
    action: torch.Tensor,
    timestep_action: torch.Tensor,
    candidate_noises: List[torch.Tensor],
    candidate_targets: List[torch.Tensor],
    action_weight: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
    action_dof_mask: Optional[torch.Tensor] = None,
    action_loss_dim_weights: Optional[torch.Tensor] = None,
) -> List[torch.Tensor]:
    """One action-only forward per candidate -- the pre-fold ranking loop,
    kept for the action tower's folded attention path
    (``shared_video_kv_attention=False``), which the candidate fold does not
    cover. Same per-sample losses as the folded ranking, computed K times
    slower. Caller holds ``torch.no_grad()``."""
    losses = []
    for noise, target in zip(candidate_noises, candidate_targets):
        noisy = action_scheduler.add_noise(action, noise, timestep_action)
        output = run_action_only(noisy, timestep_action, use_gc=False)["action_output"]
        losses.append(
            compute_weighted_action_loss_per_sample(
                output,
                target,
                action_weight,
                action_is_pad,
                action_dof_mask,
                action_loss_dim_weights,
            )
        )
    return losses



@dataclass(frozen=True)
class RollingMemory:
    """What the rolling context gives one forward: the planner's history
    K/V + the ``[B, Sv, Shist + Sv]`` self-attention mask (pad plan frames
    already out of the keys), the per-chunk action read, and the metrics."""

    history_kv_cache: Any
    history_attention_mask: torch.Tensor
    action_memory: Any
    history_len: torch.Tensor
    dropped_fraction: torch.Tensor
    plan_pad_fraction: Optional[torch.Tensor]
    #: text tower v3 ``history_read`` (``prepare_rolling_memory(text_tower=...)``):
    #: the planner clip's per-text-layer (k, v) and its ``[B, Shist]`` key mask,
    #: for ``MotTextTower.attach_history``; None otherwise
    history_text_kv: Any = None
    history_text_key_mask: Optional[torch.Tensor] = None


def prepare_rolling_memory(
    dit,
    action_tower,
    *,
    rolling_context_inputs: Dict[str, Any],
    context: torch.Tensor,
    input_latents: torch.Tensor,
    image_is_pad: Optional[torch.Tensor],
    vae_temporal_downsample_factor: int,
    video_attention_mask_mode: str,
    action_branch_embedding: Optional[torch.Tensor],
    use_gradient_checkpointing: bool = False,
    text_tower=None,
) -> RollingMemory:
    """One past-context construction queried at two strides
    (rolling_context.py): the planner's context with gradient, the N per-chunk
    action contexts as one no-grad batch -- same clips through the same
    weights. Shared by the training loss and the open-loop rollout
    (visualize.py), so both read the memory the same way."""
    from .rolling_context import encode_contexts, read_contexts

    batch_size = int(input_latents.shape[0])
    device = input_latents.device
    rc = rolling_context_inputs
    num_contexts = int(rc["num_chunks"])
    shared = dict(
        context=context,
        chunk_size=int(rc["chunk_size"]),
        steps_per_latent=int(rc.get("steps_per_latent", rc["chunk_size"])),
        action_rope_anchor=rc["action_rope_anchor"],
        action_branch_embedding=action_branch_embedding,
    )
    batched_history = False
    if batched_history:
        from .rolling_context import encode_planner_and_contexts

        planner_memory, context_memory = encode_planner_and_contexts(
            dit,
            action_tower,
            rolling_context_inputs=rc,
            use_gradient_checkpointing=use_gradient_checkpointing,
            text_tower=(
                text_tower
                if text_tower is not None and text_tower.spec.history_read
                else None
            ),
            **shared,
        )
    else:
        planner_memory = encode_contexts(
            dit,
            action_tower,
            latents=rc["planner_latents"],
            i2v_clip_feature=rc.get("planner_i2v_clip_feature"),
            valid=rc["planner_valid"],
            position_ids=rc["planner_position_ids"],
            observation_steps=rc.get("planner_observation_steps"),
            actions=rc.get("planner_actions"),
            action_valid=rc.get("planner_action_valid"),
            use_gradient_checkpointing=use_gradient_checkpointing,
            text_tower=(
                text_tower
                if text_tower is not None and text_tower.spec.history_read
                else None
            ),
            **shared,
        )
    plan_tokens = input_latents.shape[2] * planner_memory.tokens_per_frame
    origin = torch.zeros(batch_size, dtype=torch.long, device=device)
    history_kv_cache, history_attention_mask = planner_memory.planner_inputs(
        origin, plan_tokens
    )
    history_attention_mask[..., -plan_tokens:] = dense_video_self_attention_mask(
        num_frames=input_latents.shape[2],
        tokens_per_frame=planner_memory.tokens_per_frame,
        video_attention_mask_mode=video_attention_mask_mode,
        device=device,
    ).to(device)
    # A window shorter than the horizon (event_chunk_window: the event ends
    # before max_chunks) pads its tail latents with the last real frame
    # repeated. They are already outside the loss (image_is_pad /
    # action_is_pad); here they also stop being KEYS -- for the planner's
    # own self-attention and for every action chunk's read of the plan --
    # so a real frame never attends to padding. A pad frame's query keeps
    # frame 0, the real frames and the context, so no row is empty. A
    # window with no padding is byte-identical to before.
    plan_key_valid = None
    plan_pad_fraction = None
    if image_is_pad is not None:
        latent_is_pad = image_pad_to_video_latent_pad(
            image_is_pad.to(device=device, dtype=torch.bool),
            vae_temporal_downsample_factor=vae_temporal_downsample_factor,
            include_initial_video_step=True,
        )
        if latent_is_pad.shape[1] != input_latents.shape[2]:
            raise ValueError(
                "image_is_pad folds to "
                f"{latent_is_pad.shape[1]} latent steps but input_latents has "
                f"{input_latents.shape[2]}"
            )
        if latent_is_pad[:, 0].any():
            raise ValueError("frame 0 (the current observation) can never be pad")
        plan_pad_fraction = latent_is_pad[:, 1:].float().mean().detach()
        if bool(latent_is_pad.any()):
            plan_key_valid = (~latent_is_pad).repeat_interleave(
                planner_memory.tokens_per_frame, dim=1
            )  # [B, plan_tokens]
            history_attention_mask[..., -plan_tokens:] &= plan_key_valid[:, None, :]
    if not batched_history:
        with torch.no_grad():
            context_memory = encode_contexts(
                dit,
                action_tower,
                export_content_keys=action_tower.uses_content_memory,
                latents=rc["context_latents"],
                i2v_clip_feature=rc.get("context_i2v_clip_feature"),
                valid=rc["context_valid"],
                position_ids=rc["context_position_ids"],
                actions=rc.get("context_actions"),
                action_valid=rc.get("context_action_valid"),
                chunk_offsets=torch.arange(num_contexts, device=device).repeat(
                    batch_size
                ),
                **{
                    **shared,
                    "context": context.repeat_interleave(num_contexts, 0),
                },
            )
    with torch.no_grad():
        action_memory = read_contexts(
            context_memory,
            batch=batch_size,
            plan_tokens=plan_tokens,
            plan_key_valid=plan_key_valid,
        )
    return RollingMemory(
        history_kv_cache=history_kv_cache,
        history_attention_mask=history_attention_mask,
        action_memory=action_memory,
        history_len=rc["planner_valid"].sum(1).float().mean().detach(),
        dropped_fraction=rc["dropped_fraction"].detach(),
        plan_pad_fraction=plan_pad_fraction,
        history_text_kv=planner_memory.text_layers,
        history_text_key_mask=(
            planner_memory.text_key_mask(origin) if planner_memory.text_layers is not None else None
        ),
    )


def mot_training_loss(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    video_scheduler: Any,
    action_scheduler: Any,
    input_latents: torch.Tensor,
    context: torch.Tensor,
    action: torch.Tensor,
    i2v_condition: Optional[Dict[str, torch.Tensor]] = None,
    action_chunk_size: int,
    action_train_timestep_mode: str = "per_chunk",
    synchronous_denoising: bool = False,
    video_attention_mask_mode: str = "bidirectional",
    action_text_context: Optional[torch.Tensor] = None,
    context_mask: Optional[torch.Tensor] = None,
    proprio_context: Optional[torch.Tensor] = None,
    proprio_mask: Optional[torch.Tensor] = None,
    proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    image_is_pad: Optional[torch.Tensor] = None,
    action_is_pad: Optional[torch.Tensor] = None,
    action_dof_mask: Optional[torch.Tensor] = None,
    video_spatial_valid: Optional[torch.Tensor] = None,
    video_clean_prefix_mask: Optional[torch.Tensor] = None,
    vae_temporal_downsample_factor: int = 4,
    num_history_frames: int = 0,
    history_latents: Optional[torch.Tensor] = None,
    history_temporal_position_ids: Optional[torch.Tensor] = None,
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    video_history_valid_len: Optional[torch.Tensor] = None,
    detach_history_kv: bool = True,
    action_obs_kv_raw_latents: Optional[torch.Tensor] = None,
    action_obs_kv_latent_frame_indices: Optional[torch.Tensor] = None,
    loss_lambda_video: float = 1.0,
    loss_lambda_action: float = 1.0,
    use_gradient_checkpointing: bool = False,
    action_loss_noise_candidates: int = 0,
    action_loss_noise_select: str = "sample",
    action_loss_dim_weights: Optional[torch.Tensor] = None,
    action_loss_time_weight: str = "bump",
    video_loss_time_weight: str = "bump",
    video_pure_noise_prob: float = 0.0,
    action_continuity: Optional[Dict[str, Any]] = None,
    normalize_action_supervision: bool = False,
    action_chunk_causal: bool = False,
    clean_obs_context: bool = False,
    joint_history_inputs: Optional[Dict[str, Any]] = None,
    joint_history_robust_copy: bool = False,
    joint_history_noise_prob: float = 0.0,
    joint_history_noise_std: float = 0.0,
    joint_history_chunk_dropout: float = 0.0,
    joint_history_noise_warmup_steps: int = 0,
    joint_history_noise_exclude_dims: Tuple[int, ...] = (),
    joint_history_onpolicy_prob: float = 0.0,
    joint_history_onpolicy_max_sigma: float = 0.5,
    joint_history_action_reads: str = "memory",
    rolling_context_inputs: Optional[Dict[str, Any]] = None,
    text_tower: Optional[MotTextTower] = None,
    text_batch: Optional[TextBatch] = None,
    global_step: int = 0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """``input_latents``: ``[B, C, F, H, W]``, frame 0 the clean observed
    anchor. ``action``: ``[B, action_horizon, action_dim]``. ``proprio_
    context``, if given: ``[B, num_chunks, text_dim]``, one already-encoded
    proprioception token per action chunk -- the model-level
    ``proprio_encoder`` (not a module of the action expert) runs upstream of
    this function, mirroring how ``context`` itself arrives pre-embedded.
    Fed to the action tower's cross-attention unconditionally, like
    ``action_obs_kv_raw_latents`` above, but through a different mechanism
    (see ``action_tower.py``'s module docstring). ``context_mask``/
    ``proprio_mask``, if given, must be all-True: neither this port's video
    path nor its action cross-attention has per-token masking capability
    (`CrossAttention` takes none), so both are validated fail-closed rather
    than silently ignored. Returns ``(loss_total, metrics)`` -- ``metrics``
    values are detached (still-tensor, so cross-rank reduction stays exact)
    scalars, already lambda-weighted. ``action_branch_embedding``: ``[2,
    action_tower.hidden_dim]``, row 1 added to every action token before the
    block loop -- see ``mot_wan_forward``. ``action_loss_noise_candidates``
    (K): ``K<=1`` (default 0) is the untouched original code path; ``K>=2``
    is min-over-K noise-candidate selection for the action loss only -- see
    this module's own docstring. ``text_tower``/``text_batch`` (given
    together or not at all; ``wall_x/model/vga/mot/text_tower.py``): the
    event-caption text tower rides along the video forward (joint or
    prefill), and its masked-token cross-entropy, weighted by
    ``text_tower.spec.loss_weight``, is added to ``loss_total`` under
    ``metrics["loss_text"]``; ``global_step`` drives its text->video edge
    schedule. Both ``None`` (the default) is the untouched original path."""
    if context_mask is not None and not bool(context_mask.all()):
        raise ValueError(
            "`context_mask` must be all-True: this port's cross-attention "
            "context has no per-token masking capability, matching vga's "
            "existing (pre-MoT) convention of pre-masked/fixed-length context."
        )
    if action_loss_noise_candidates < 0:
        raise ValueError(
            "`action_loss_noise_candidates` must be >= 0, got "
            f"{action_loss_noise_candidates}."
        )
    if action_loss_noise_select not in ("sample", "chunk"):
        raise ValueError(
            "`action_loss_noise_select` must be 'sample' or 'chunk', got "
            f"{action_loss_noise_select!r}."
        )
    if action_loss_noise_select == "chunk" and not action_chunk_causal:
        # Per-chunk selection composes the winner from different candidates'
        # chunks: only valid when a chunk's prediction cannot depend on the
        # noise of another chunk (chunk-causal: isolated chunks under the
        # rolling memory, a clean GT prefix otherwise).
        raise ValueError(
            "`action_loss_noise_select='chunk'` requires `action_chunk_causal=True`."
        )
    batch_size = int(input_latents.shape[0])
    device = input_latents.device
    from .action_continuity import validate_continuity, continuity_per_chunk, reduce_chunks, ramp
    validate_continuity(action_continuity)
    continuity_scale = ramp(action_continuity, int(global_step)) if action_continuity else 0.
    if action_continuity and action_loss_noise_candidates > 1 and not getattr(action_tower, "shared_video_kv_attention", True):
        raise ValueError("continuity with min-over-K requires folded shared-video candidate ranking")

    def continuity(noisy, prediction):
        sigma = action_scheduler.sigma_from_timestep(timestep_action).to(device=device)
        broadcast = sigma[:, None, None] if sigma.ndim == 1 else sigma[..., None]
        x0 = noisy.float() - broadcast * prediction.float()
        scores, counts, components = continuity_per_chunk(
            x0, action, sigma, action_is_pad, action_dof_mask, action_chunk_size, action_continuity
        )
        return scores * continuity_scale, counts, components
    action_text_context = (
        action_text_context if action_text_context is not None else context
    )

    # --- video noise ---
    noise_video = torch.randn_like(input_latents)
    video_u = torch.rand((batch_size,), device=device, dtype=torch.float32)
    if not 0.0 <= video_pure_noise_prob <= 1.0:
        raise ValueError("video_pure_noise_prob must be in [0, 1]")
    if video_loss_time_weight not in ("bump", "constant"):
        raise ValueError("video_loss_time_weight must be bump or constant")
    # A single independent video draw implements the mixture without changing
    # the number/order of RNG draws seen by action noise and per-chunk sigma.
    pure_noise = video_u < video_pure_noise_prob
    if video_pure_noise_prob > 0.0:
        video_u = torch.where(
            pure_noise, torch.ones_like(video_u),
            (video_u - video_pure_noise_prob) / max(1.0 - video_pure_noise_prob, 1e-10),
        )
    timestep_video = video_scheduler.timestep_from_u(video_u, dtype=input_latents.dtype)
    latents = video_scheduler.add_noise(input_latents, noise_video, timestep_video)
    target_video = video_scheduler.training_target(
        input_latents, noise_video, timestep_video
    )
    latents[:, :, 0:1] = input_latents[:, :, 0:1]
    if video_clean_prefix_mask is not None:
        # A recovery window keeps its executed prefix clean on both towers: the
        # prefix chunks' actions are given (chunk-causal teacher forcing) and every
        # chunk must condition on a clean observation of its own start -- the clean
        # obs context (mot_clean_obs_context) or the rolling context, whose per-chunk
        # clips are encoded at t=0 from the clean frames (rolling_context.py).
        if not action_chunk_causal or not (
            clean_obs_context or rolling_context_inputs is not None
        ):
            raise ValueError(
                "recovery clean prefix requires chunk-causal actions and a clean "
                "per-chunk observation context (mot_clean_obs_context or "
                "mot_rolling_context)"
            )
        if tuple(video_clean_prefix_mask.shape) != (batch_size, input_latents.shape[2]):
            raise ValueError("video_clean_prefix_mask must match [B, latent frames]")
        latents = torch.where(
            video_clean_prefix_mask[:, None, :, None, None], input_latents, latents
        )

    if action_loss_noise_candidates <= 1:
        # --- action noise/timestep: the single-draw path, RNG draw order
        # noise before `action_u`'s own `torch.rand` draw inside
        # `sample_action_training_u` -- this order is part of the K<=1
        # path's fixed-seed reproducibility contract. ---
        noise_action = torch.randn_like(action)
        action_u = sample_action_training_u(
            batch_size=batch_size,
            action_horizon=int(action.shape[1]),
            action_chunk_size=action_chunk_size,
            mode=action_train_timestep_mode,
            device=device,
        )
        timestep_action = action_scheduler.timestep_from_u(action_u, dtype=action.dtype)
        noisy_action = action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = action_scheduler.training_target(
            action, noise_action, timestep_action
        )
    else:
        # --- action timestep only, shared across every noise candidate the
        # ranking loop below draws (see this module's own docstring). ---
        action_u = sample_action_training_u(
            batch_size=batch_size,
            action_horizon=int(action.shape[1]),
            action_chunk_size=action_chunk_size,
            mode=action_train_timestep_mode,
            device=device,
        )
        timestep_action = action_scheduler.timestep_from_u(action_u, dtype=action.dtype)
    action_weight = action_scheduler.training_weight(timestep_action)
    if action_loss_time_weight == "constant":
        # model.mot_action_loss_time_weight: every action sigma weighs 1 (the
        # bump above is Wan's video weight, ~1/30 at sigma 0.01 of its peak);
        # the video term keeps its own bump. Shared by the loss and the
        # min-over-K ranking below.
        action_weight = torch.ones_like(action_weight)
    elif action_loss_time_weight != "bump":
        raise ValueError(
            f"action_loss_time_weight must be 'bump' or 'constant', got {action_loss_time_weight!r}"
        )

    # --- history K/V prefix ---
    history_kv_cache = None
    history_attention_mask = None
    history_len_metric = torch.zeros((), device=device)
    history_corruption_metrics = {
        "history_noise_fraction": torch.zeros((), device=device),
        "history_dropped_chunks": torch.zeros((), device=device),
        "history_onpolicy_chunks": torch.zeros((), device=device),
        "history_onpolicy_rms": torch.zeros((), device=device),
        "context_dropped_fraction": torch.zeros((), device=device),
        # fraction of the window's non-first latents that are padding (an
        # event window shorter than the horizon); 0 for fixed windows
        "plan_pad_fraction": torch.zeros((), device=device),
    }
    joint_memory_args: Dict[str, Any] = {}
    if (
        num_history_frames > 0
        and joint_history_inputs is None
        and rolling_context_inputs is None
    ):
        valid_history_len = resolve_video_history_valid_len(
            video_history_valid_len,
            batch_size=batch_size,
            num_history_frames=num_history_frames,
            device=device,
        )
        history_len_metric = valid_history_len.float().mean().detach()
        eff_hist = effective_history_frames(valid_history_len)
        # `eff_hist` is rank-local (this rank's own `valid_history_len.
        # max()`) and gates an extra full pass through every `dit.blocks[i]`
        # below (`prefill_video_history_kv_cache`), each issuing its own
        # FSDP2 all_gather/reduce_scatter for that layer group. The decision
        # must be synchronized ACROSS ranks: if one rank's minibatch has
        # `eff_hist == 0` while another's is `> 0` in the same step, the
        # ranks issue different collective counts and the job hangs on NCCL
        # until the watchdog fires -- mirrors wan_video.py's
        # non-MoT `training_loss`'s own `_has_actions` sync for the same
        # FSDP2-collective hazard, just the opposite reduction direction:
        # MAX, not MIN -- any rank with real history means EVERY rank must
        # run the prefill pass so the collective counts match; MIN would
        # instead make ranks that DO have history skip it, a correctness
        # bug rather than a hang. A rank pulled into the branch this way
        # runs prefill on an all-padding window for every one of its own
        # samples -- safe: `build_main_video_history_prefix_mask` already
        # excludes an all-invalid sample's history from the main window's
        # own attention (every history key masked False for it), and that
        # sample's `history_kv_cache` stays finite rather than NaN (PyTorch's
        # SDPA returns exactly 0, not NaN, for a fully-masked query row), so
        # the masked-out contribution is a genuine no-op, not a NaN leak.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            _eff_hist_flag = torch.tensor([eff_hist], device=device, dtype=torch.int64)
            torch.distributed.all_reduce(
                _eff_hist_flag, op=torch.distributed.ReduceOp.MAX
            )
            eff_hist_global = int(_eff_hist_flag.item())
            if eff_hist_global != eff_hist and not _HISTORY_SYNC_WARNED["done"]:
                _HISTORY_SYNC_WARNED["done"] = True
                logger.warning(
                    "[HistorySync] rank=%d local_eff_hist=%d global_eff_hist=%d "
                    "-> history prefill runs on an all-padding window this "
                    "rank wouldn't otherwise process, to keep FSDP2 collective "
                    "counts in sync across ranks.",
                    torch.distributed.get_rank(),
                    eff_hist,
                    eff_hist_global,
                )
            eff_hist = eff_hist_global
        if eff_hist > 0:
            if history_latents is None or history_temporal_position_ids is None:
                raise ValueError(
                    "`history_latents`/`history_temporal_position_ids` are "
                    f"required when `num_history_frames`={num_history_frames}."
                )
            tokens_per_frame = _video_tokens_per_frame(dit, input_latents)
            hist_latents = history_latents[:, :, -eff_hist:]
            # `history_temporal_position_ids` is 1D `[N]` (shared -- the
            # `arange` scheme) or 2D `[B, N]` (per-row -- `event_zero_rope`,
            # see `forward.build_video_window_rope_freqs`). Slicing the LAST
            # axis with `...` trims the trailing (batch-shared) axis either
            # way.
            hist_temporal_ids = history_temporal_position_ids[..., -eff_hist:]
            frame_mask = build_history_video_frame_mask(
                num_history_frames=eff_hist,
                valid_history_len=valid_history_len,
                device=device,
            )
            history_self_mask = expand_frame_mask_to_token_mask(
                frame_mask, tokens_per_frame
            )
            with torch.no_grad():
                history_kv_cache = prefill_video_history_kv_cache(
                    dit,
                    history_latents=hist_latents,
                    history_temporal_position_ids=hist_temporal_ids,
                    context=context,
                    history_self_attention_mask=history_self_mask,
                )
            if detach_history_kv:
                history_kv_cache = [
                    (k.detach(), v.detach()) for k, v in history_kv_cache
                ]

            video_seq_len_q = int(input_latents.shape[2]) * tokens_per_frame
            prefix_mask = build_main_video_history_prefix_mask(
                valid_history_len=valid_history_len,
                num_history_frames=eff_hist,
                video_tokens_per_frame=tokens_per_frame,
                video_seq_len_q=video_seq_len_q,
                device=device,
            )
            window_self_mask = (
                dense_video_self_attention_mask(
                    num_frames=int(input_latents.shape[2]),
                    tokens_per_frame=tokens_per_frame,
                    video_attention_mask_mode=video_attention_mask_mode,
                    device=device,
                )
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )
            history_attention_mask = torch.cat([prefix_mask, window_self_mask], dim=2)

    if (text_tower is None) != (text_batch is None):
        raise ValueError("`text_tower` and `text_batch` must be given together.")
    text_state = None
    if text_tower is not None:
        # v2 coupling (text_tower.py): the row's video noise level drives the
        # canvas mask ratio under mot_text_mask_schedule != independent.
        text_state = text_tower.begin(
            text_batch,
            num_video_tokens=int(input_latents.shape[2])
            * _video_tokens_per_frame(dit, input_latents),
            device=device,
            global_step=int(global_step),
            video_sigma=(
                timestep_video.detach().float() / float(video_scheduler.num_train_timesteps)
            ),
        )

    # `clean_obs_context` (model.mot_clean_obs_context): the chunk-start obs
    # latents go through the video tower once at timestep 0, frame-causal,
    # and their per-layer K/V replace the raw obs K/V route -- chunk n then
    # reads the contextualized blocks of chunks <= n (ActionTower.visual_
    # obs_causal). Built once per step and shared by the joint forward and
    # every K-candidate action-only call; no grad, like the history prefix
    # (the video tower is trained by its own loss, not through this route).
    obs_kv_cache = None
    action_memory = None
    if rolling_context_inputs is not None:
        if joint_history_inputs is not None:
            raise ValueError("rolling context replaces the joint history memory")
        if not action_chunk_causal or not synchronous_denoising:
            raise ValueError("rolling context requires synchronous chunk-causal MoT")
        # With a text tower the window's self-attention reads [contexts | window | text]
        # (forward._video_self_attention_with_text takes history_kv + the text columns);
        # the context encodes below stay video-only, like the planner's clip in training.
        rolling = prepare_rolling_memory(
            dit,
            action_tower,
            rolling_context_inputs=rolling_context_inputs,
            context=context,
            input_latents=input_latents,
            image_is_pad=image_is_pad,
            vae_temporal_downsample_factor=vae_temporal_downsample_factor,
            video_attention_mask_mode=video_attention_mask_mode,
            action_branch_embedding=action_branch_embedding,
            use_gradient_checkpointing=use_gradient_checkpointing,
            text_tower=text_tower,
        )
        history_kv_cache = rolling.history_kv_cache
        history_attention_mask = rolling.history_attention_mask
        action_memory = rolling.action_memory
        if text_state is not None and rolling.history_text_kv is not None:
            # v3 history_read: the text layers get the planner clip's columns
            text_state = text_tower.attach_history(
                text_state, rolling.history_text_kv, rolling.history_text_key_mask
            )
        action_obs_kv_raw_latents = action_obs_kv_latent_frame_indices = None
        history_len_metric = rolling.history_len
        history_corruption_metrics["context_dropped_fraction"] = rolling.dropped_fraction
        # Always present (0 on a window without image_is_pad): the trainer issues one
        # all_reduce per metric KEY, so a key that only some ranks emit deadlocks the
        # step (observed with the text-tower accuracies).
        history_corruption_metrics["plan_pad_fraction"] = (
            rolling.plan_pad_fraction
            if rolling.plan_pad_fraction is not None
            else torch.zeros((), device=device)
        )
    elif joint_history_inputs is not None:
        from .joint_history import ActionHistoryRead, prefill_joint_history

        if (
            not action_chunk_causal
            or not synchronous_denoising
            or text_tower is not None
        ):
            raise ValueError(
                "joint history requires synchronous chunk-causal MoT without a text tower"
            )
        memory_args = dict(joint_history_inputs)
        query_steps = memory_args.pop("query_steps")
        if joint_history_robust_copy:
            # VAP robust-A0 analogue: the noisy window reads a corrupted copy
            # of the history actions; the planner keeps the clean copy.
            from .joint_history import corrupt_history_actions

            layout = memory_args["layout"]
            layout = dict(layout) if isinstance(layout, dict) else dict(vars(layout))
            robust_actions, robust_valid, history_corruption_metrics = (
                corrupt_history_actions(
                    memory_args["actions"],
                    layout["action_valid"],
                    chunk_size=int(layout["chunk_size"]),
                    noise_prob=joint_history_noise_prob,
                    noise_std=joint_history_noise_std,
                    chunk_dropout=joint_history_chunk_dropout,
                    exclude_dims=tuple(joint_history_noise_exclude_dims),
                    active=bool(dit.training)
                    and int(global_step) >= int(joint_history_noise_warmup_steps),
                )
            )
            layout["robust_action_valid"] = robust_valid
            memory_args["layout"] = layout
            memory_args["robust_actions"] = robust_actions
        if joint_history_action_reads == "own_obs" and joint_history_robust_copy:
            raise ValueError(
                "joint_history_action_reads='own_obs' never reads the history "
                "actions; the robust copy would be dead"
            )
        memory_args["action_reads"] = joint_history_action_reads
        joint_memory_args = memory_args
        memory = prefill_joint_history(
            dit,
            action_tower,
            **memory_args,
            context=context,
            action_branch_embedding=action_branch_embedding,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        plan_tokens = input_latents.shape[2] * memory.tokens_per_frame
        history_kv_cache, history_attention_mask = memory.planner_inputs(
            query_steps[:, 0], plan_tokens
        )
        own = dense_video_self_attention_mask(
            num_frames=input_latents.shape[2],
            tokens_per_frame=memory.tokens_per_frame,
            video_attention_mask_mode=video_attention_mask_mode,
            device=device,
        ).to(device)
        history_attention_mask[..., -plan_tokens:] = own
        action_memory = ActionHistoryRead(memory, query_steps, plan_tokens)
        action_obs_kv_raw_latents = action_obs_kv_latent_frame_indices = None
        history_len_metric = (
            memory.layout.observation_valid.sum(1).float().mean().detach()
        )
    elif clean_obs_context:
        if action_obs_kv_raw_latents is None:
            raise ValueError(
                "`clean_obs_context=True` requires `action_obs_kv_raw_latents`/"
                "`action_obs_kv_latent_frame_indices` (the obs latents it "
                "contextualizes); the batch has none."
            )
        with torch.no_grad():
            obs_kv_cache = prefill_clean_obs_kv_cache(
                dit,
                obs_latents_raw=action_obs_kv_raw_latents,
                obs_temporal_position_ids=action_obs_kv_latent_frame_indices,
                context=context,
            )
        action_obs_kv_raw_latents = action_obs_kv_latent_frame_indices = None

    def _run_mot_forward(
        action_tokens_in: torch.Tensor,
        action_timestep_in: torch.Tensor,
        *,
        use_gc: bool,
    ) -> Dict[str, Any]:
        # `latents`/`timestep_video`/`history_kv_cache`/`history_attention_
        # mask` are all closed over from the enclosing scope, unchanged
        # across every call this function makes -- the video tower's own
        # self-attention never reads the action tower (see mot/forward.py's
        # module docstring), so its output is candidate-independent and this
        # is the only place `mot_wan_forward` is ever called.
        return mot_wan_forward(
            dit,
            action_tower,
            i2v_condition=i2v_condition,
            video_clean_prefix_mask=video_clean_prefix_mask,
            latents=latents,
            timestep=timestep_video,
            context=context,
            action_tokens=action_tokens_in,
            action_timestep=action_timestep_in,
            action_text_context=action_text_context,
            action_video_kv_window=resolve_action_video_kv_window(
                synchronous_denoising
            ),
            video_attention_mask_mode=video_attention_mask_mode,
            action_obs_latents_raw=action_obs_kv_raw_latents,
            action_obs_chunk_video_frame_indices=action_obs_kv_latent_frame_indices,
            action_proprio_context=proprio_context,
            action_proprio_mask=proprio_mask,
            action_proprio_add=proprio_add,
            action_branch_embedding=action_branch_embedding,
            action_clean_prefix=(
                action if action_chunk_causal and action_memory is None else None
            ),
            action_chunk_causal=action_chunk_causal,
            action_memory=action_memory,
            main_video_temporal_position_ids=main_video_temporal_position_ids,
            history_video_kv_cache=history_kv_cache,
            history_video_attention_mask=history_attention_mask,
            use_gradient_checkpointing=use_gc,
            text_tower=text_tower,
            text_state=text_state,
            obs_kv_cache=obs_kv_cache,
        )

    text_self_conditioned = None
    if (
        text_state is not None
        and float(text_tower.spec.self_condition_prob) > 0.0
        and torch.is_grad_enabled()
    ):
        # Self-conditioning (text_tower.py module docstring): a no-grad video +
        # text pass on the ALL-MASK canvas (serving's start) gives the model's
        # own caption guess at this noise level; on self_condition_prob of the
        # captioned rows the graded pass below then conditions the video on
        # those tokens instead of the ground-truth ones. The prefill primitive
        # is the K>1 video half (video tower + text tower, no action tokens),
        # so this costs one extra video forward, no backward.
        with torch.no_grad():
            pass1 = mot_prefill_video_tokens_and_editor_cache(
                dit,
                action_tower,
                i2v_condition=i2v_condition,
                video_clean_prefix_mask=video_clean_prefix_mask,
                latents=latents,
                timestep=timestep_video,
                context=context,
                action_video_kv_window=resolve_action_video_kv_window(
                    synchronous_denoising
                ),
                video_attention_mask_mode=video_attention_mask_mode,
                main_video_temporal_position_ids=main_video_temporal_position_ids,
                history_video_kv_cache=history_kv_cache,
                history_video_attention_mask=history_attention_mask,
                action_obs_latents_raw=action_obs_kv_raw_latents,
                action_obs_chunk_video_frame_indices=action_obs_kv_latent_frame_indices,
                use_gradient_checkpointing=False,
                text_tower=text_tower,
                text_state=text_tower.allmask_state(text_state),
                obs_kv_cache=obs_kv_cache,
            )
        text_state, text_self_conditioned = text_tower.self_condition(
            text_state, pass1["text_logits"]
        )
        pass1_text_logits = pass1["text_logits"].detach()
        del pass1
    else:
        pass1_text_logits = None
    if text_state is not None and float(text_tower.spec.perturb_max) > 0.0 and torch.is_grad_enabled():
        # v3 (text_tower.py module docstring): corrupt a coupled share of the
        # KNOWN caption tokens -- the model's own wrong guesses when the
        # all-mask pass ran, random tokens otherwise -- so the graded pass
        # learns to correct a draft and the video learns to read one.
        text_state = text_tower.perturb(text_state, pass1_text_logits)

    if action_loss_noise_candidates <= 1:
        result = _run_mot_forward(
            noisy_action, timestep_action, use_gc=use_gradient_checkpointing
        )
    else:
        # --- min-over-K action-noise candidates (see this module's own
        # docstring): the video tower is candidate-independent, so it runs
        # exactly once (`mot_prefill_video_tokens_and_editor_cache`); K i.i.d.
        # noise draws per sample, at the SAME timestep_action, are then
        # ranked under no_grad via action-only forwards
        # (`mot_action_only_forward`) against that one cached video K/V
        # window, and the per-sample winner is re-run once more, with grad,
        # through the same action-only primitive. ---
        action_video_kv_window_resolved = resolve_action_video_kv_window(
            synchronous_denoising
        )
        # The visual-obs K/V is candidate-independent too (it is a function of
        # the obs latents and each layer's own K/V weights only), so the
        # prefill builds it once per layer alongside the video K/V window and
        # every action-only call below reads it back (`obs_kv_cache`) instead
        # of re-projecting the obs tokens K+1 times.
        prefill = mot_prefill_video_tokens_and_editor_cache(
            dit,
            action_tower,
            i2v_condition=i2v_condition,
            video_clean_prefix_mask=video_clean_prefix_mask,
            latents=latents,
            timestep=timestep_video,
            context=context,
            action_video_kv_window=action_video_kv_window_resolved,
            video_attention_mask_mode=video_attention_mask_mode,
            main_video_temporal_position_ids=main_video_temporal_position_ids,
            history_video_kv_cache=history_kv_cache,
            history_video_attention_mask=history_attention_mask,
            action_obs_latents_raw=action_obs_kv_raw_latents,
            action_obs_chunk_video_frame_indices=action_obs_kv_latent_frame_indices,
            use_gradient_checkpointing=use_gradient_checkpointing,
            text_tower=text_tower,
            text_state=text_state,
            obs_kv_cache=obs_kv_cache,
        )
        editor_cache = prefill["editor_cache"]
        obs_kv_cache = prefill["obs_kv_cache"]

        def _run_action_only(
            action_tokens_in: torch.Tensor,
            action_timestep_in: torch.Tensor,
            *,
            use_gc: bool,
            num_candidates: int = 1,
        ) -> Dict[str, Any]:
            # `editor_cache`/`obs_kv_cache` are closed over from the enclosing
            # scope, unchanged across every call this function makes -- NOT
            # detached, so the winner's with-grad call still lets gradient
            # from the action loss reach the video tower's own parameters and
            # the obs projection (see `mot_prefill_video_tokens_and_editor_
            # cache`'s docstring).
            return mot_action_only_forward(
                dit,
                action_tower,
                editor_cache=editor_cache,
                obs_kv_cache=obs_kv_cache,
                action_tokens=action_tokens_in,
                action_timestep=action_timestep_in,
                action_text_context=action_text_context,
                action_video_kv_window=action_video_kv_window_resolved,
                action_proprio_context=proprio_context,
                action_proprio_mask=proprio_mask,
                action_proprio_add=proprio_add,
                action_branch_embedding=action_branch_embedding,
                use_gradient_checkpointing=use_gc,
                num_candidates=num_candidates,
                action_clean_prefix=(
                    action if action_chunk_causal and action_memory is None else None
                ),
                action_chunk_causal=action_chunk_causal,
                action_memory=action_memory,
                action_rope_anchor=action_rope_anchor_from_window_ids(
                    action_tower, main_video_temporal_position_ids
                ),
            )

        num_candidates = action_loss_noise_candidates
        # The K ranking passes never build an autograd graph (`no_grad`), so
        # the K candidates of a sample are ranked in ONE action-only forward
        # with the candidates folded along the action sequence axis, sharing
        # the sample's cached video/obs K/V through the attention mask
        # (`mot_action_only_forward(num_candidates=K)`) -- one launch instead
        # of K small ones. The noise draws keep the sequential `randn_like`
        # order, so the candidates (and the winner) are the same as a
        # one-call-per-candidate loop for the same RNG state.
        # `_rank_candidates_looped` is that loop, kept for the attention
        # path the fold does not cover.
        with torch.no_grad():
            candidate_noises = [torch.randn_like(action) for _ in range(num_candidates)]
            candidate_targets = [
                action_scheduler.training_target(action, noise, timestep_action)
                for noise in candidate_noises
            ]
            if getattr(action_tower, "shared_video_kv_attention", True):
                candidate_noisy = torch.stack(
                    [
                        action_scheduler.add_noise(action, noise, timestep_action)
                        for noise in candidate_noises
                    ],
                    dim=1,
                )  # [B, K, T, action_dim]
                candidate_outputs = _run_action_only(
                    candidate_noisy,
                    timestep_action,
                    use_gc=False,
                    num_candidates=num_candidates,
                )[
                    "action_output"
                ]  # [B, K, T, action_dim]
                candidate_losses = [
                    compute_weighted_action_loss_per_sample(
                        candidate_outputs[:, k],
                        candidate_targets[k],
                        action_weight,
                        action_is_pad,
                        action_dof_mask,
                        action_loss_dim_weights,
                    )
                    for k in range(num_candidates)
                ]
                if action_loss_noise_select == "chunk":
                    candidate_chunk_losses = [
                        compute_weighted_action_loss_per_chunk(
                            candidate_outputs[:, k],
                            candidate_targets[k],
                            action_weight,
                            action_is_pad,
                            action_dof_mask,
                            action_loss_dim_weights,
                            chunk_size=action_chunk_size,
                        )
                        for k in range(num_candidates)
                    ]
                if continuity_scale > 0:
                    candidate_continuity = [
                        continuity(candidate_noisy[:, k], candidate_outputs[:, k])
                        for k in range(num_candidates)
                    ]
                    if action_loss_noise_select == "chunk":
                        candidate_chunk_losses = [
                            base + reg[0] for base, reg in zip(candidate_chunk_losses, candidate_continuity)
                        ]
            else:
                if action_loss_noise_select == "chunk":
                    raise ValueError(
                        "`action_loss_noise_select='chunk'` needs the folded "
                        "candidate ranking (shared_video_kv_attention)."
                    )
                candidate_losses = _rank_candidates_looped(
                    _run_action_only,
                    action_scheduler=action_scheduler,
                    action=action,
                    timestep_action=timestep_action,
                    candidate_noises=candidate_noises,
                    candidate_targets=candidate_targets,
                    action_weight=action_weight,
                    action_is_pad=action_is_pad,
                    action_dof_mask=action_dof_mask,
                    action_loss_dim_weights=action_loss_dim_weights,
                )
        # [K, B] per-sample ranking losses -> [B] per-sample argmin: the min
        # is taken along dim=0 (the candidate axis) independently for every
        # batch row, never across rows -- a batch-level min would instead
        # be `losses.view(-1).argmin()`, a different (wrong) algorithm.
        losses = torch.stack(candidate_losses, dim=0)
        selection_losses = losses
        if continuity_scale > 0:
            selection_losses = losses + torch.stack([
                reduce_chunks(reg[0], reg[1]) for reg in candidate_continuity
            ])
        if (
            action_memory is not None
            and joint_history_onpolicy_prob > 0.0
            and bool(dit.training)
            and int(global_step) >= int(joint_history_noise_warmup_steps)
            and "robust_actions" in joint_memory_args
            and getattr(action_tower, "shared_video_kv_attention", True)
        ):
            # On-policy history: the noisy window's copy of the window GT
            # prefix is replaced, chunk by chunk, with the model's own one-step
            # clean estimate x0_hat = x_t - sigma * v_hat from the candidate
            # pass (a random candidate per chunk, only where sigma is small
            # enough for the estimate to be meaningful). The planner keeps the
            # clean copy; the memory is rebuilt so the winner forward below
            # conditions on model-like predecessors, as serving does.
            with torch.no_grad():
                sigma_steps = action_scheduler.sigma_from_timestep(timestep_action).to(
                    device=action.device, dtype=action.dtype
                )
                if sigma_steps.ndim == 1:
                    sigma_steps = sigma_steps[:, None].expand(-1, action.shape[1])
                x0_hat = (
                    candidate_noisy
                    - sigma_steps[None, :, :, None].transpose(0, 1) * candidate_outputs
                )  # [B, K, T, D]
                chunks = action.shape[1] // action_chunk_size
                pick = torch.randint(
                    num_candidates, (batch_size, chunks), device=device
                )
                pick_steps = pick.repeat_interleave(action_chunk_size, 1)
                chosen = x0_hat.gather(
                    1,
                    pick_steps[:, None, :, None].expand(-1, 1, -1, action.shape[-1]),
                )[
                    :, 0
                ]  # [B, T, D]
                eligible = (
                    torch.rand(batch_size, chunks, device=device)
                    < float(joint_history_onpolicy_prob)
                ) & (
                    sigma_steps[:, ::action_chunk_size]
                    <= float(joint_history_onpolicy_max_sigma)
                )
                sub_steps = eligible.repeat_interleave(action_chunk_size, 1)[..., None]
                history_size = joint_memory_args["actions"].shape[1] - action.shape[1]
                robust_actions = joint_memory_args["robust_actions"].clone()
                window = robust_actions[:, history_size:]
                robust_actions[:, history_size:] = torch.where(
                    sub_steps, chosen.to(window.dtype), window
                )
                history_corruption_metrics["history_onpolicy_chunks"] = (
                    eligible.float().sum(1).mean()
                )
                history_corruption_metrics["history_onpolicy_rms"] = (
                    (chosen - action)
                    .float()
                    .square()
                    .mean(-1)[sub_steps[..., 0]]
                    .mean()
                    .sqrt()
                    if bool(sub_steps.any())
                    else torch.zeros((), device=device)
                )
            memory = prefill_joint_history(
                dit,
                action_tower,
                **{**joint_memory_args, "robust_actions": robust_actions},
                context=context,
                action_branch_embedding=action_branch_embedding,
                use_gradient_checkpointing=use_gradient_checkpointing,
            )
            action_memory = ActionHistoryRead(memory, query_steps, plan_tokens)
        stacked_noise = torch.stack(candidate_noises, dim=0)
        if action_loss_noise_select == "chunk":
            # [K, B, C] -> [B, C]: every chunk keeps its own best candidate
            # (the chunks are isolated -- see the validation at the top)
            chunk_winner = torch.stack(candidate_chunk_losses, dim=0).argmin(dim=0)
            step_winner = chunk_winner.repeat_interleave(action_chunk_size, dim=1)
            noise_action = stacked_noise.gather(
                0,
                step_winner[None, :, :, None].expand(1, -1, -1, action.shape[-1]),
            )[0]
        else:
            winner = selection_losses.argmin(dim=0)
            batch_index = torch.arange(batch_size, device=stacked_noise.device)
            noise_action = stacked_noise[winner, batch_index]
        noisy_action = action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = action_scheduler.training_target(
            action, noise_action, timestep_action
        )
        winner_result = _run_action_only(
            noisy_action, timestep_action, use_gc=use_gradient_checkpointing
        )
        result = {
            "video_output": prefill["video_output"],
            "action_output": winner_result["action_output"],
        }
        if text_state is not None:
            result["text_logits"] = prefill["text_logits"]
            if "task_state_predictions" in prefill:
                result["task_state_predictions"] = prefill["task_state_predictions"]
    pred_video_full = result["video_output"]
    pred_action = result["action_output"]

    pred_video = pred_video_full[:, :, 1:]
    target_video_no_first = target_video[:, :, 1:]
    loss_video_per_sample = compute_video_loss_per_sample(
        pred_video,
        target_video_no_first,
        image_is_pad,
        vae_temporal_downsample_factor=vae_temporal_downsample_factor,
        include_initial_video_step=False,
        spatial_valid=video_spatial_valid,
    )
    video_weight = video_scheduler.training_weight(timestep_video).to(
        loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
    )
    if video_loss_time_weight == "constant":
        video_weight = torch.ones_like(video_weight)
    loss_video = (loss_video_per_sample * video_weight).mean()

    # `action_weight` is computed once, above (shared across every noise
    # candidate, if any) -- not recomputed here.
    loss_action = compute_weighted_action_loss(
        pred_action,
        target_action,
        action_weight,
        action_is_pad,
        action_dof_mask,
        action_loss_dim_weights,
    )
    # The same winner without the per-dim coefficients: comparable across runs
    # that weight the dims differently (diagnostic only, no gradient).
    with torch.no_grad():
        loss_action_unweighted = (
            loss_action.detach()
            if action_loss_dim_weights is None
            else compute_weighted_action_loss(
                pred_action.detach(),
                target_action,
                action_weight,
                action_is_pad,
                action_dof_mask,
            )
        )

    supervision_scale = loss_action.new_ones(())
    supervised_fraction = loss_action.new_ones(())
    if normalize_action_supervision:
        from .supervision_reduction import action_supervision_scale
        supervision_scale, supervised_fraction = action_supervision_scale(action_is_pad, action_dof_mask, pred_action)
        loss_action = loss_action * supervision_scale
        loss_action_unweighted = loss_action_unweighted * supervision_scale
    loss_total = loss_lambda_video * loss_video + loss_lambda_action * loss_action
    continuity_metrics = {}
    if action_continuity is not None:
        if continuity_scale > 0:
            reg, counts, components = continuity(noisy_action, pred_action)
            loss_continuity = reduce_chunks(reg, counts).mean() * supervision_scale
            loss_total = loss_total + loss_lambda_action * loss_continuity
            continuity_metrics = {
                name: (reduce_chunks(value, counts).mean() * supervision_scale).detach()
                for name, value in components.items()
            }
        else:
            loss_continuity = loss_action.new_zeros(())
        continuity_metrics["loss_action_continuity"] = loss_lambda_action * loss_continuity.detach()
        continuity_metrics["continuity_ramp"] = loss_action.new_tensor(continuity_scale)

    text_metrics: Dict[str, torch.Tensor] = {}
    if text_state is not None:
        loss_text, text_metrics = text_tower.loss(result["text_logits"], text_state)
        text_weight = float(text_tower.spec.loss_weight)
        loss_total = loss_total + text_weight * loss_text
        if text_tower.task_state is not None:
            state_loss, state_metrics = text_tower.task_loss(result["task_state_predictions"], text_batch)
            loss_total = loss_total + text_tower.spec.task_state_loss_weight * state_loss
            text_metrics.update(state_metrics)
        text_metrics = {**text_metrics, "loss_text": text_weight * loss_text.detach()}
        if text_self_conditioned is not None:
            text_metrics["text_self_conditioned_frac"] = (
                text_self_conditioned.float().mean().detach()
            )

    # Diagnostic-only, does not feed `loss_total`: "loss_action" above is the
    # batch mean of the per-sample ARGMIN candidate whenever K>1 (mode-
    # seeking, by this module's own design -- see the module docstring), so
    # a curve of it alone is not comparable to a K<=1 run's single-draw
    # action loss. `action_loss_mean_over_k` is the mean (not min) over the
    # same K candidate draws -- the unbiased single-draw expectation --
    # computed from `losses`, the `[K, B]` per-sample candidate-loss stack:
    # every tensor it stacks was produced inside the `torch.no_grad()` block
    # above, so it carries no grad_fn regardless of where the stack call
    # itself sits, and `.mean()` over it cannot affect `loss_total` or any
    # parameter's gradient. When K<=1 there is no candidate stack to average
    # over, so this is defined to equal `loss_action` itself -- the K<=1 and
    # K>1 curves stay directly comparable, which is the point of this metric.
    if action_loss_noise_candidates <= 1:
        action_loss_mean_over_k = loss_action.detach()
    else:
        action_loss_mean_over_k = losses.mean() * supervision_scale

    metrics: Dict[str, torch.Tensor] = {
        "loss_video": loss_lambda_video * loss_video.detach(),
        "video_pure_noise_fraction": pure_noise.float().mean().detach(),
        "video_sigma_mean": video_scheduler.sigma_from_timestep(timestep_video).mean().detach(),
        "loss_action": loss_lambda_action * loss_action.detach(),
        # no loss_lambda_action either: the plain action MSE, comparable across
        # runs that put the action magnitude in the dim weights or in the lambda
        "action_loss_unweighted": loss_action_unweighted,
        "action_loss_mean_over_k": loss_lambda_action * action_loss_mean_over_k,
        "action_loss_min_over_k_gap": loss_lambda_action
        * (action_loss_mean_over_k - loss_action.detach()),
        "history_len": history_len_metric,
        **history_corruption_metrics,
    }
    metrics.update(text_metrics)
    metrics.update(continuity_metrics)
    if normalize_action_supervision:
        metrics["action_supervised_fraction"] = supervised_fraction.detach()
    if video_clean_prefix_mask is not None:
        metrics["recovery_window_fraction"] = (
            video_clean_prefix_mask[:, 1:].any(dim=1).float().mean().detach()
        )
        metrics["recovery_clean_video_frames"] = (
            video_clean_prefix_mask[:, 1:].float().sum(dim=1).mean().detach()
        )
    return loss_total, metrics


__all__ = ["mot_training_loss"]
