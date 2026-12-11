"""Causal interaction memory shared by the planner and action expert."""

import os
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch

from .rope_fast import rope_interleave

KV = Tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class HistoryLayout:
    observation_steps: torch.Tensor
    observation_valid: torch.Tensor
    action_steps: torch.Tensor
    action_valid: torch.Tensor
    chunk_size: int
    chunk_bounds: torch.Tensor | None = None
    # Validity of a second, corrupted copy of the history actions (VAP's
    # robust-A0 idea): the noisy window reads ONLY that copy, while the
    # planner and the clean action chain keep reading the clean copy, so
    # training-time corruption never leaks into the video teacher-forcing
    # chain. None (default, and serving) is the single clean copy.
    robust_action_valid: torch.Tensor | None = None

    def __post_init__(self):
        if self.chunk_size <= 0:
            raise ValueError("history chunk_size must be positive")
        if self.robust_action_valid is not None and (
            self.robust_action_valid.shape != self.action_valid.shape
            or self.robust_action_valid.dtype != torch.bool
        ):
            raise ValueError(
                "robust_action_valid must be a boolean [B,T] like action_valid"
            )
        for steps, valid in (
            (self.observation_steps, self.observation_valid),
            (self.action_steps, self.action_valid),
        ):
            if (
                steps.ndim != 2
                or steps.shape != valid.shape
                or valid.dtype != torch.bool
            ):
                raise ValueError(
                    "history steps and boolean validity must be matching [B,T]"
                )
        if self.action_steps.shape[1] % self.chunk_size:
            raise ValueError("history actions must contain complete chunks")
        if self.action_steps.shape[0] != self.observation_steps.shape[0]:
            raise ValueError("history batch sizes differ")
        if self.chunk_bounds is not None and self.chunk_bounds.shape != (
            self.action_steps.shape[0],
            self.action_steps.shape[1] // self.chunk_size,
            2,
        ):
            raise ValueError("history chunk bounds must be [B,C,2]")

    @property
    def has_robust(self) -> bool:
        return self.robust_action_valid is not None

    @property
    def action_starts(self):
        if self.chunk_bounds is not None:
            return self.chunk_bounds[..., 0].repeat_interleave(self.chunk_size, 1)
        return self.action_steps[:, :: self.chunk_size].repeat_interleave(
            self.chunk_size, 1
        )

    @property
    def action_ends(self):
        if self.chunk_bounds is not None:
            return self.chunk_bounds[..., 1].repeat_interleave(self.chunk_size, 1)
        ends = self.action_steps[:, self.chunk_size - 1 :: self.chunk_size] + 1
        return ends.repeat_interleave(self.chunk_size, 1)

    def masks(self, tokens_per_frame):
        obs = self.observation_steps.repeat_interleave(tokens_per_frame, 1)
        valid_obs = self.observation_valid.repeat_interleave(tokens_per_frame, 1)
        starts, ends = self.action_starts, self.action_ends
        vv = obs[:, :, None] >= obs[:, None, :]
        va = obs[:, :, None] >= ends[:, None, :]
        av = starts[:, :, None] >= obs[:, None, :]
        aa = starts[:, :, None] >= starts[:, None, :]
        clean = self.action_valid[:, None]
        if not self.has_robust:
            video = torch.cat((va & clean, vv & valid_obs[:, None]), -1)
            action = torch.cat((av & valid_obs[:, None], aa & clean), -1)
            # An INVALID token's row can come out empty (an episode's first
            # step: every history latent but the last is invalid and sees no
            # valid key), and a fully masked row is NaN under SDPA's math
            # kernel. Let such a token see itself: nobody reads an invalid
            # token, so no valid token's output changes.
            num_actions = va.shape[-1]
            diagonal = torch.eye(vv.shape[-1], dtype=torch.bool, device=vv.device)
            video[..., num_actions:] |= diagonal & ~valid_obs[:, :, None]
            num_obs = av.shape[-1]
            diagonal = torch.eye(aa.shape[-1], dtype=torch.bool, device=aa.device)
            action[..., num_obs:] |= diagonal & ~self.action_valid[:, :, None]
            return video[:, None], action[:, None]
        # Action tokens are packed [clean copy | robust copy]. Video tokens
        # read the clean copy only; each copy reads the observations and its
        # own chain, never the other copy.
        robust = self.robust_action_valid[:, None]
        none = torch.zeros_like(aa)
        video = torch.cat(
            (va & clean, torch.zeros_like(va), vv & valid_obs[:, None]), -1
        )
        action = torch.cat(
            (
                torch.cat((av & valid_obs[:, None], aa & clean, none), -1),
                torch.cat((av & valid_obs[:, None], none, aa & robust), -1),
            ),
            1,
        )
        return video[:, None], action[:, None]

    def visibility(self, query_steps, tokens_per_frame, reader="action"):
        """Per-query visibility over the memory columns ``[video | clean
        actions (| robust actions)]``. ``reader``: ``"planner"`` (the video
        window's snapshot) sees the clean copy; ``"action"`` (the noisy window
        chunks) sees the robust copy when there is one, else the clean copy;
        ``"action_own_obs"`` (``mot_action_reads='own_obs'``) sees only the
        observation at the query's own chunk start -- ``query_steps`` carry
        each token's chunk-start step -- and no action column at all."""
        obs = self.observation_steps.repeat_interleave(tokens_per_frame, 1)
        valid_obs = self.observation_valid.repeat_interleave(tokens_per_frame, 1)
        if reader == "action_own_obs":
            own_obs = (query_steps[:, :, None] == obs[:, None]) & valid_obs[:, None]
            none = torch.zeros(
                *own_obs.shape[:2],
                self.action_steps.shape[1] * (2 if self.has_robust else 1),
                device=own_obs.device,
                dtype=torch.bool,
            )
            return torch.cat((own_obs, none), -1)
        obs_visible = (query_steps[:, :, None] >= obs[:, None]) & valid_obs[:, None]
        ended = query_steps[:, :, None] >= self.action_ends[:, None]
        if not self.has_robust:
            return torch.cat((obs_visible, ended & self.action_valid[:, None]), -1)
        if reader == "planner":
            return torch.cat(
                (
                    obs_visible,
                    ended & self.action_valid[:, None],
                    torch.zeros_like(ended),
                ),
                -1,
            )
        if reader == "action":
            return torch.cat(
                (
                    obs_visible,
                    torch.zeros_like(ended),
                    ended & self.robust_action_valid[:, None],
                ),
                -1,
            )
        raise ValueError(f"unknown history reader {reader!r}")


def corrupt_history_actions(
    actions,
    action_valid,
    *,
    chunk_size,
    noise_prob=0.0,
    noise_std=0.0,
    chunk_dropout=0.0,
    exclude_dims=(),
    active=True,
    generator=None,
):
    """Build the robust (corrupted) copy of the history actions for training.

    Per sample with probability ``noise_prob``, Gaussian noise of ``noise_std``
    (the actions' own z-scored units) is added to every valid step except the
    ``exclude_dims`` columns (grippers); independently, each history chunk is
    hidden from the copy with probability ``chunk_dropout`` (its validity
    cleared, so the noisy window must fall back to the observations).
    Returns ``(robust_actions, robust_valid, metrics)``; ``active=False`` (eval,
    warm-up) returns an untouched copy so the layout stays identical.
    """
    robust = actions.clone()
    valid = action_valid.clone()
    batch, steps, dim = actions.shape
    if steps % chunk_size:
        raise ValueError("history actions must contain complete chunks")
    device = actions.device
    noised = torch.zeros((), device=device)
    dropped = torch.zeros((), device=device)
    if not active or (noise_prob <= 0.0 and chunk_dropout <= 0.0):
        return (
            robust,
            valid,
            {"history_noise_fraction": noised, "history_dropped_chunks": dropped},
        )
    if noise_prob > 0.0 and noise_std > 0.0:
        selected = torch.rand(batch, device=device, generator=generator) < float(
            noise_prob
        )
        dim_mask = torch.ones(dim, dtype=torch.bool, device=device)
        if exclude_dims:
            dim_mask[list(exclude_dims)] = False
        eligible = selected[:, None, None] & valid[:, :, None] & dim_mask[None, None, :]
        noise = torch.randn(
            actions.shape, device=device, dtype=actions.dtype, generator=generator
        )
        robust = torch.where(eligible, robust + noise * float(noise_std), robust)
        noised = selected.float().mean()
    if chunk_dropout > 0.0:
        chunks = steps // chunk_size
        drop = torch.rand(batch, chunks, device=device, generator=generator) < float(
            chunk_dropout
        )
        drop_steps = drop.repeat_interleave(chunk_size, 1)
        dropped = (drop & valid[:, ::chunk_size]).float().sum(1).mean()
        valid = valid & ~drop_steps
    return (
        robust,
        valid,
        {"history_noise_fraction": noised, "history_dropped_chunks": dropped},
    )


@dataclass(frozen=True)
class JointHistoryMemory:
    layers: Tuple[KV, ...]
    layout: HistoryLayout
    tokens_per_frame: int
    action_position_origin: int
    #: what the noisy window's action tokens read (``mot_action_reads``)
    action_reads: str = "memory"
    #: text tower v3 ``history_read``: the clip's per-layer inputs projected by the
    #: text tower (one entry per TEXT layer, un-RoPE'd (k, v) or None), built by
    #: ``prefill_joint_history(text_tower=...)``; None when no text tower reads it
    text_layers: Optional[Tuple[Optional[KV], ...]] = None
    key_mode: str = "rotated"
    rotated_layers: Optional[Tuple[KV, ...]] = None

    def text_key_mask(self, origin_steps):
        """``[B, Shist]`` bool: the clip tokens a text query may read -- the
        same visibility the planner's window tokens get (``planner_inputs``)."""
        return self.layout.visibility(
            origin_steps[:, None], self.tokens_per_frame, reader="planner"
        )[:, 0, :]

    def planner_inputs(self, origin_steps, num_video_tokens):
        if self.key_mode != "rotated":
            raise ValueError("planner requires rotated history keys, not content keys")
        visible = self.layout.visibility(
            origin_steps[:, None], self.tokens_per_frame, reader="planner"
        )
        prefix = visible.expand(-1, num_video_tokens, -1)
        own = torch.ones(
            prefix.shape[0],
            num_video_tokens,
            num_video_tokens,
            device=prefix.device,
            dtype=torch.bool,
        )
        return self.layers, torch.cat((prefix, own), -1)

    def action_mask(self, query_steps, num_plan_tokens, num_candidates=1):
        query_steps = query_steps.repeat(1, num_candidates)
        prefix = self.layout.visibility(
            query_steps,
            self.tokens_per_frame,
            reader="action_own_obs" if self.action_reads == "own_obs" else "action",
        )
        count = query_steps.shape[1]
        groups = (
            torch.arange(count, device=query_steps.device) // self.layout.chunk_size
        )
        own = (groups[:, None] == groups[None, :])[None].expand(prefix.shape[0], -1, -1)
        plan = torch.ones(
            prefix.shape[0],
            count,
            num_plan_tokens,
            device=prefix.device,
            dtype=torch.bool,
        )
        return torch.cat((plan, prefix, own), -1)[:, None]


@dataclass(frozen=True)
class ActionHistoryRead:
    memory: JointHistoryMemory
    query_steps: torch.Tensor
    plan_tokens: int

    def attention_mask(self, num_candidates):
        return self.memory.action_mask(
            self.query_steps, self.plan_tokens, num_candidates
        )


def prefill_joint_history(
    dit,
    action_tower,
    *,
    observation_latents,
    actions,
    layout,
    observation_position_ids,
    action_position_ids,
    context,
    action_branch_embedding=None,
    action_position_origin=0,
    use_gradient_checkpointing=False,
    action_rope_anchor=None,
    robust_actions=None,
    action_reads="memory",
    text_tower=None,
    export_content_keys=False,
    i2v_clip_feature=None,
    capture_rotated_keys=False,
):
    """Encode observations + history actions jointly at t=0 into per-layer
    K/V. With ``layout.robust_action_valid`` set, ``robust_actions`` (the
    corrupted copy, same shape as ``actions``) is packed after the clean copy
    and only the noisy window reads it (see ``HistoryLayout``)."""
    if capture_rotated_keys and actions is not None and actions.shape[1] != 0:
        raise ValueError("capture_rotated_keys currently requires vision-only history")
    from .forward import (
        _checkpoint_layer_enabled,
        _build_mot_action_context,
        _build_mot_video_context,
        _prepare_action_attention,
        _action_block_step,
        _video_block_step,
        _maybe_checkpoint,
        _validate_mot_cross_tower_shapes,
    )

    from .i2v_conditioning import clean_history_condition
    i2v_condition = (clean_history_condition(observation_latents, i2v_clip_feature)
                     if dit.has_image_input else None)
    if action_tower is not None:
        _validate_mot_cross_tower_shapes(dit, action_tower)
    if isinstance(layout, dict):
        layout = HistoryLayout(**layout)
    if action_reads not in ("memory", "own_obs"):
        raise ValueError(f"unknown action_reads {action_reads!r}")
    if actions is None or actions.shape[1] == 0:
        # Vision-only memory: no action timeline, for either reader. Only the
        # video tower runs (t=0, step-causal over the valid observations).
        if layout.action_steps.shape[1] != 0:
            raise ValueError("a vision-only memory needs an empty action timeline")
        if robust_actions is not None or layout.has_robust:
            raise ValueError("a vision-only memory has no action copy to corrupt")
        zero = observation_latents.new_zeros(observation_latents.shape[0])
        video_ctx, video_x, *_ = _build_mot_video_context(
            dit,
            latents=observation_latents,
            timestep=zero,
            context=context,
            i2v_condition=i2v_condition,
            main_video_temporal_position_ids=observation_position_ids,
        )
        video_mask, _ = layout.masks(video_ctx.tokens_per_frame)
        video_ctx = replace(
            video_ctx,
            export_content_keys=export_content_keys,
            history_kv=None,
            history_attention_mask=None,
            self_attention_mask=video_mask,
        )
        layers = []
        rotated_layers = [] if capture_rotated_keys else None
        text_layers = [None] * len(text_tower.layers) if text_tower is not None else None
        for index, video_block in enumerate(dit.blocks):
            if text_tower is not None:
                # v3 history read: the text layer mapped here reads this block's
                # INPUT, projected by its own v2t_k/v2t_v (text_tower.history_kv)
                projected = text_tower.history_kv(index, video_x)
                if projected is not None:
                    text_layers[text_tower.layer_map[index]] = projected

            def run(vx, vb=video_block, layer=index):
                def step(block, value):
                    return _video_block_step(block, value, video_ctx, layer)

                return vb(vx, step_fn=step)

            video_x, keys, values = _maybe_checkpoint(
                run,
                video_x,
                use_gc=_checkpoint_layer_enabled(dit, index, bool(dit.training and use_gradient_checkpointing)),
                offload=False,
            )
            layers.append((keys, values))
            if capture_rotated_keys:
                if export_content_keys:
                    cos, sin = video_ctx.freqs
                    heads = keys.reshape(
                        keys.shape[0], keys.shape[1], video_block.num_heads, -1
                    )
                    _, rotated_vk = rope_interleave(
                        None, heads, cos, sin, out_shape=heads.shape
                    )
                    rotated_vk = rotated_vk.reshape_as(keys)
                else:
                    rotated_vk = keys
                rotated_layers.append((rotated_vk, values))
        return JointHistoryMemory(
            tuple(layers),
            layout,
            video_ctx.tokens_per_frame,
            action_position_origin,
            action_reads=action_reads,
            text_layers=None if text_layers is None else tuple(text_layers),
            key_mode="content" if export_content_keys else "rotated",
            rotated_layers=None if rotated_layers is None else tuple(rotated_layers),
        )
    if action_tower is None:
        raise ValueError("history action tokens require an action tower")
    if actions.shape[:2] != layout.action_steps.shape:
        raise ValueError("history actions do not match their timeline")
    if layout.has_robust:
        if robust_actions is None or robust_actions.shape != actions.shape:
            raise ValueError(
                "layout.robust_action_valid needs robust_actions shaped like actions"
            )
        tokens = torch.cat((actions, robust_actions), 1)
        action_position_ids = torch.cat((action_position_ids, action_position_ids), 1)
    else:
        if robust_actions is not None:
            raise ValueError("robust_actions given without layout.robust_action_valid")
        tokens = actions
    batch = actions.shape[0]
    zero = actions.new_zeros(batch)
    video_ctx, video_x, *_ = _build_mot_video_context(
        dit,
        latents=observation_latents,
        timestep=zero,
        context=context,
        i2v_condition=i2v_condition,
        main_video_temporal_position_ids=observation_position_ids,
    )
    action_ctx, action_x, _ = _build_mot_action_context(
        dit,
        action_tower,
        action_tokens=tokens,
        action_timestep=zero,
        action_text_context=context,
        action_video_kv_window="full_window",
        action_branch_embedding=action_branch_embedding,
        # the builder's own window rows are replaced below by the history +
        # window timeline; the anchor is still required by its contract
        action_rope_anchor=action_rope_anchor,
    )
    ids = action_position_ids.to(dtype=torch.long)
    if ids.shape != tokens.shape[:2]:
        raise ValueError("history action RoPE positions do not match the timeline")
    if action_tower.uses_video_lattice_rope:
        # ids are table positions (history first, then the window); the
        # tower's lattice takes STEPS relative to the current frame, which
        # is where `action_position_origin` (the history size) sits.
        if action_rope_anchor is None:
            raise ValueError(
                "action_tower.rope_mode='video_lattice' needs action_rope_anchor "
                "for the joint-history prefill"
            )
        steps = ids - int(action_position_origin)
        # One timeline per DISTINCT row: a plain batch shares one, a batch of
        # rolling contexts has one per chunk (context n's actions sit 16n steps
        # later on the lattice than context 0's).
        rows, inverse = torch.unique(steps, dim=0, return_inverse=True)
        per_row = [
            action_tower.video_lattice_rope_freqs(
                row.to(action_x.device),
                anchor=int(action_rope_anchor),
                device=action_x.device,
            )
            for row in rows
        ]
        inverse = inverse.to(action_x.device)
        rope_freqs = (
            torch.cat([c for c, _ in per_row], 0)[inverse],
            torch.cat([s_ for _, s_ in per_row], 0)[inverse],
        )
    else:
        cos, sin = action_tower.freqs
        if bool(((ids < 0) | (ids >= cos.shape[0])).any()):
            raise ValueError(
                "history action RoPE positions are outside the supported lattice"
            )
        ids = ids.to(cos.device)
        rope_freqs = (cos[ids].to(action_x.device), sin[ids].to(action_x.device))
    video_mask, action_mask = layout.masks(video_ctx.tokens_per_frame)
    action_ctx = replace(action_ctx, freqs=rope_freqs, attention_mask=action_mask)
    vision_only_frame_causal = bool(
        os.environ.get("WALLX_MOT_FRAME_SPARSE", "0").lower() in ("1", "true", "on")
        and layout.action_steps.shape[1] == 0
        and layout.observation_valid.all().item()
    )
    layers = []
    for index, (video_block, action_block) in enumerate(
        zip(dit.blocks, action_tower.blocks)
    ):

        def run(vx, ax, vb=video_block, ab=action_block):
            def step(block, value):
                prepared = ab(
                    ax, step_fn=lambda b, x: _prepare_action_attention(b, x, action_ctx)
                )
                _, ak, av, _ = prepared
                vc = replace(
                    video_ctx,
                    history_kv=((ak, av),),
                    history_attention_mask=video_mask,
                    current_frame_causal_all_valid=vision_only_frame_causal,
                    self_attention_mask=None,
                )
                vo, vk, vv = _video_block_step(block, value, vc, 0)
                ao = ab(
                    ax,
                    step_fn=lambda b, x: _action_block_step(
                        action_tower, b, x, action_ctx, vk, vv, prepared=prepared
                    ),
                )
                return vo, ao, torch.cat((vk, ak), 1), torch.cat((vv, av), 1)

            return vb(vx, step_fn=step)

        video_x, action_x, keys, values = _maybe_checkpoint(
            run,
            video_x,
            action_x,
            use_gc=_checkpoint_layer_enabled(dit, index, bool(dit.training and use_gradient_checkpointing)),
            offload=False,
        )
        layers.append((keys, values))
    return JointHistoryMemory(
        tuple(layers),
        layout,
        video_ctx.tokens_per_frame,
        action_position_origin,
        action_reads=action_reads,
    )
