"""Chunk-AR inference primitives for MoT: a video-only denoising step that
returns per-layer K/V, an action-only step that reads a supplied per-layer
video K/V instead of recomputing the video tower, and a thin composition of
the two for the synchronous arm (``mot_synchronous_denoising=True``).

Both steps are built from ``forward.py``'s own pieces -- the shared
preambles (``_build_mot_video_context`` / ``_build_mot_action_context``) and
the per-layer steps (``_video_block_step`` / ``_action_block_step``, each run
through the block's own ``__call__`` via ``_run_video_block`` /
``_run_action_block``). There is no second copy of the per-layer math here,
so a caller driving one denoising step through ``mot_video_denoising_step``
+ ``mot_action_denoising_step`` gets bit-identical numbers to a single
``mot_wan_forward`` call on the same inputs (``tests/model/vga/mot/
test_inference.py``'s identity tests).

Scope: synchronous denoising only. ``mot_action_denoising_step`` takes
``action_video_kv_window`` as a required, non-defaulted parameter -- unlike
``mot_wan_forward``, this entry point has no single "reasonable default"
caller, so the choice is never silent. ``mot_synchronous_denoising_step``
(the sync driver) resolves it via ``resolve_action_video_kv_window(
synchronous_denoising=True)`` rather than hardcoding the string. Gradient
checkpointing is intentionally NOT implemented here: these are inference
entry points (``dit.eval()``).

The full multi-step chunk-AR rollout -- noise scheduling, the loop over
``num_inference_steps``, per-chunk bookkeeping, KV-cache retention across
steps -- is the policy layer's job (``policy.py``), not this module's.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
from dataclasses import replace

import torch
from einops import rearrange

from wm_infer.models.vga.modeling.wan_dit import WanModel, _reset_seg_block_forwards

from .action_tower import ActionTower
from .content_memory import ContentKVCache
from .action_video_kv_window import (
    ACTION_VIDEO_KV_WINDOWS,
    resolve_action_video_kv_window,
)
from .forward import (
    _build_mot_action_context,
    action_rope_anchor_from_window_ids,
    _build_mot_video_context,
    _run_action_block,
    _run_video_block,
    _select_action_video_kv_window,
    _validate_mot_cross_tower_shapes,
    _validate_obs_kv_cache,
    build_video_window_rope_freqs,  # noqa: F401  (re-export: the RoPE parity gate intercepts it here too)
)


def mot_video_denoising_step(
    dit: WanModel,
    *,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    video_attention_mask_mode: str = "bidirectional",
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    history_video_kv_cache: Optional[
        Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    history_video_attention_mask: Optional[torch.Tensor] = None,
    return_block_features: bool = False,
    export_content_keys: bool = False,
    runtime=None,
) -> Dict[str, Any]:
    """One video-tower-only denoising step: the window's own self-attention
    (optionally against a frozen ``history_video_kv_cache`` prefix, exactly
    ``prefill_video_history_kv_cache``'s history semantics), cross-attn to
    text, FFN -- no action tower involved. Returns this step's own per-layer
    post-RoPE ``(k, v)`` (the WINDOW's K/V, never the history prefix), so a
    later ``mot_action_denoising_step`` call reads exactly the step being
    denoised. Same preamble and per-layer math as ``mot_wan_forward``'s
    video half, including the i2v first-frame-clean-anchor handling.
    """
    if runtime is not None and return_block_features:
        raise ValueError("Returning block features requires eager video inference")
    video_ctx, x, t, f, h, w = _build_mot_video_context(
        dit,
        latents=latents,
        timestep=timestep,
        context=context,
        video_attention_mask_mode=video_attention_mask_mode,
        main_video_temporal_position_ids=main_video_temporal_position_ids,
        history_video_kv_cache=history_video_kv_cache,
        history_video_attention_mask=history_video_attention_mask,
        inference_cache=runtime.cache if runtime is not None else None,
        runtime=runtime,
    )

    _reset_seg_block_forwards(dit)
    video_x = x
    block_features = [] if return_block_features else None
    video_ctx = replace(video_ctx, export_content_keys=export_content_keys)
    if runtime is not None:
        output, layers = runtime.video(dit, x, t, video_ctx, (f, h, w))
        return {"video_output": output,
                "video_kv_cache": ContentKVCache(layers) if export_content_keys else list(layers),
                "tokens_per_frame": h * w, "num_frames": f}
    kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = ContentKVCache() if export_content_keys else []

    for layer_idx, video_block in enumerate(dit.blocks):
        video_x, k, v = _run_video_block(video_block, video_x, video_ctx, layer_idx)
        kv_cache.append((k, v))
        if return_block_features:
            block_features.append(
                rearrange(video_x, "b (f h w) c -> b f h w c", f=f, h=h, w=w)
            )

    rgb_output = dit.head(video_x, t)
    rgb_output = dit.unpatchify(rgb_output, (f, h, w))

    result: Dict[str, Any] = {
        "video_output": rgb_output,
        "video_kv_cache": kv_cache,
        "tokens_per_frame": h * w,
        "num_frames": f,
    }
    if return_block_features:
        result["block_features"] = block_features
    return result


def mot_action_denoising_step(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    action_tokens: torch.Tensor,
    action_timestep: torch.Tensor,
    action_text_context: torch.Tensor,
    video_kv_cache: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    video_tokens_per_frame: int,
    action_video_kv_window: str,
    noisy_action_position_offset: int = 0,
    action_obs_latents_raw: Optional[torch.Tensor] = None,
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor] = None,
    action_proprio_context: Optional[torch.Tensor] = None,
    action_proprio_mask: Optional[torch.Tensor] = None,
    action_proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    action_clean_prefix: Optional[torch.Tensor] = None,
    action_chunk_causal: bool = False,
    obs_kv_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    action_memory=None,
    action_rope_anchor: Optional[int] = None,
    runtime=None,
) -> Dict[str, Any]:
    """One action-tower denoising step against a supplied per-layer video
    K/V (from ``mot_video_denoising_step``, any single step) -- never
    recomputes the video tower and never calls the video blocks.
    ``action_video_kv_window`` is required, not defaulted: see this module's
    own docstring for why. ``dit`` is needed for the visual-obs K/V route's
    RoPE tables/patch size and the num_heads/attn_head_dim compatibility
    check. ``obs_kv_cache``: precomputed per-layer obs blocks (``forward.
    prefill_clean_obs_kv_cache``) in place of ``action_obs_latents_raw``/
    ``action_obs_chunk_video_frame_indices`` -- one or the other, never both.
    """
    if action_video_kv_window not in ACTION_VIDEO_KV_WINDOWS:
        raise ValueError(
            f"`action_video_kv_window` must be one of {ACTION_VIDEO_KV_WINDOWS}, "
            f"got {action_video_kv_window!r}."
        )
    if (getattr(video_kv_cache, "key_mode", "rotated") == "content") != action_tower.uses_content_memory:
        raise ValueError("video_kv_cache key mode does not match mot_action_rope")
    if len(video_kv_cache) != len(action_tower.blocks):
        raise ValueError(
            f"`video_kv_cache` has {len(video_kv_cache)} layers, `action_tower` "
            f"has {len(action_tower.blocks)}; MoT requires matching depth."
        )
    _validate_mot_cross_tower_shapes(dit, action_tower)
    _validate_obs_kv_cache(
        dit, obs_kv_cache, action_obs_latents_raw, action_obs_chunk_video_frame_indices
    )

    action_ctx, action_x, action_pre = _build_mot_action_context(
        dit,
        action_tower,
        action_tokens=action_tokens,
        action_timestep=action_timestep,
        action_text_context=action_text_context,
        action_video_kv_window=action_video_kv_window,
        noisy_action_position_offset=noisy_action_position_offset,
        action_obs_latents_raw=action_obs_latents_raw,
        action_obs_chunk_video_frame_indices=action_obs_chunk_video_frame_indices,
        action_proprio_context=action_proprio_context,
        action_proprio_mask=action_proprio_mask,
        action_proprio_add=action_proprio_add,
        action_branch_embedding=action_branch_embedding,
        action_clean_prefix=action_clean_prefix,
        action_chunk_causal=action_chunk_causal,
        action_memory=action_memory,
        action_rope_anchor=action_rope_anchor,
        inference_cache=runtime.cache if runtime is not None else None,
    )

    if runtime is not None:
        return {"action_output": runtime.action(action_tower, action_x, action_ctx,
                 video_kv_cache, video_tokens_per_frame, action_pre)}

    for layer_idx, action_block in enumerate(action_tower.blocks):
        video_k, video_v = video_kv_cache[layer_idx]
        video_k_window, video_v_window = _select_action_video_kv_window(
            video_k, video_v, video_tokens_per_frame, action_video_kv_window
        )
        action_x = _run_action_block(
            action_tower,
            action_block,
            action_x,
            action_ctx,
            video_k_window,
            video_v_window,
            obs_kv=obs_kv_cache[layer_idx] if obs_kv_cache is not None else None,
            layer_idx=layer_idx,
        )

    action_output = action_tower.post_forward(action_x, action_pre)
    return {"action_output": action_output}


def mot_synchronous_denoising_step(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    action_tokens: torch.Tensor,
    action_timestep: torch.Tensor,
    action_text_context: torch.Tensor,
    video_attention_mask_mode: str = "bidirectional",
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    action_rope_anchor: Optional[int] = None,
    history_video_kv_cache: Optional[
        Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    history_video_attention_mask: Optional[torch.Tensor] = None,
    noisy_action_position_offset: int = 0,
    action_obs_latents_raw: Optional[torch.Tensor] = None,
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor] = None,
    action_proprio_context: Optional[torch.Tensor] = None,
    action_proprio_mask: Optional[torch.Tensor] = None,
    action_proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    action_clean_prefix: Optional[torch.Tensor] = None,
    action_chunk_causal: bool = False,
    obs_kv_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    action_memory=None,
    runtime=None,
) -> Dict[str, Any]:
    """One synchronous-denoising step: the video tower's step ``s``
    immediately followed by the action tower's OWN step ``s`` against that
    step's video K/V. Ties the two towers' STEP INDEX, not their noise
    level -- ``timestep``/``action_timestep`` stay independent draws, only
    the call is joint. ``action_video_kv_window`` is always resolved via
    ``resolve_action_video_kv_window(synchronous_denoising=True)`` (==
    ``"full_window"``), never caller-chosen, since this function IS the
    synchronous arm's step.

    Returns the step's own per-layer video K/V (``video_kv_cache``)
    alongside both outputs, so a caller running more than one action chunk
    at this same step (``chunks_per_prefill > 1``) can call
    ``mot_action_denoising_step`` again directly with it instead of a second
    video forward. Owns exactly one step; the noise schedule, the loop over
    steps, and any KV retention across steps are the caller's own (the
    policy layer's job) -- see this module's own docstring.
    """
    video_out = mot_video_denoising_step(
        dit,
        runtime=runtime,
        export_content_keys=action_tower.uses_content_memory,
        latents=latents,
        timestep=timestep,
        context=context,
        video_attention_mask_mode=video_attention_mask_mode,
        main_video_temporal_position_ids=main_video_temporal_position_ids,
        history_video_kv_cache=history_video_kv_cache,
        history_video_attention_mask=history_video_attention_mask,
    )
    action_out = mot_action_denoising_step(
        dit,
        action_tower,
        runtime=runtime,
        action_tokens=action_tokens,
        action_timestep=action_timestep,
        action_text_context=action_text_context,
        video_kv_cache=video_out["video_kv_cache"],
        video_tokens_per_frame=video_out["tokens_per_frame"],
        action_video_kv_window=resolve_action_video_kv_window(True),
        noisy_action_position_offset=noisy_action_position_offset,
        action_obs_latents_raw=action_obs_latents_raw,
        action_obs_chunk_video_frame_indices=action_obs_chunk_video_frame_indices,
        action_proprio_context=action_proprio_context,
        action_proprio_mask=action_proprio_mask,
        action_proprio_add=action_proprio_add,
        action_branch_embedding=action_branch_embedding,
        action_clean_prefix=action_clean_prefix,
        action_chunk_causal=action_chunk_causal,
        obs_kv_cache=obs_kv_cache,
        action_memory=action_memory,
        action_rope_anchor=(action_rope_anchor if action_rope_anchor is not None else
                            action_rope_anchor_from_window_ids(
                                action_tower, main_video_temporal_position_ids,
                                inference_cache=runtime.anchor_cache if runtime is not None else None)),
    )
    return {
        "video_output": video_out["video_output"],
        "action_output": action_out["action_output"],
        "video_kv_cache": video_out["video_kv_cache"],
        "tokens_per_frame": video_out["tokens_per_frame"],
    }


__all__ = [
    "mot_video_denoising_step",
    "mot_action_denoising_step",
    "mot_synchronous_denoising_step",
]
