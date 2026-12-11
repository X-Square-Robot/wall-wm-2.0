"""Rolling context: one past-context construction, queried at two strides.

The context of a query at env step ``q`` is the last ``H`` chunks that ended at
``q``: the ``1 + 4k`` raw frames of ``[q - H * chunk, q]`` VAE-encoded as ONE
causal clip -- ``[single-frame latent, k group latents]``, ``G`` group latents
per chunk (``G = chunk_size / (4 * video_stride)``, 1 in the stride-4 /
chunk-16 recipes, 4 at stride 2 / chunk 32) -- optionally interleaved with the
actions of those ``H`` chunks, run through the towers at t=0
(``joint_history.prefill_joint_history``).

* The planner queries once per window, at the window's origin.
* The action expert queries once per chunk, at the chunk's start. Chunk 0 of a
  window reads the previous window's chunks, chunk 1 reads the last three of
  those plus the chunk that was just executed, and so on: a chunk is never
  represented differently for having fallen on one side of a window boundary.
  ``action_context_chunks`` (model.mot_action_context_chunks) shortens the
  action expert's clip to its last ``H_a`` chunks (the planner keeps the
  whole window): the long memory then reaches the action expert only through
  the plan it reads, its own context is the recent motion. A different clip
  length means a separate VAE encode, cold like the planner's.

Both are the SAME function of "the last H chunks of video", so the video tower
only ever encodes one kind of clip at t=0. (The legacy joint memory fed it the
previous window's clip latents next to cold single-frame stills of the current
window's chunk starts in the same pass.)

Training builds the planner's context with gradient and the ``N`` action
contexts of a window as one no-grad batch of ``B * N`` clips: they are the same
distribution through the same weights, so the encoder is trained by the planner
path and the video loss, and the action expert's regularizer below never
perturbs the planner. Serving builds one context per chunk; at a window's chunk
0 the planner and the action expert share it.

Context dropout (training, action contexts only) is the input-side kind: a
dropped context is encoded as if the episode had just started -- an EMPTY
history: only the last latent is valid, no action chunk is valid. That state
already exists (every episode's first step), so serving needs no extra path,
and nothing of the history leaks through the surviving latent (the encode-time
mask only lets valid latents be keys). What is left is the current observation
and the whole plan.

An empty history is encoded as the one-frame clip it is: the
current frame alone goes through the VAE's first-frame path and that latent is
written into the last (only valid) slot. Before, the clip was the current frame
edge-filled over every history slot -- a still video, which tells the towers
"the scene stood still for H chunks", a different claim from "no history"; the
static-frame filter removes real stills from the corpus, so that state only
ever appeared through dropout. The first-frame latent is the same encoding the
window's own frame 0 (the clean current observation) has, so "no history" is
represented by a state the towers already read. Serving's ``_clip_history``
does the same when its clip buffer holds no real frame.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import torch

from wall_x.model.vga.modeling.base import WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR

from .history_clip import clip_valid_latents, edge_fill_history
from .joint_history import HistoryLayout, prefill_joint_history

_F = WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR
KV = Tuple[torch.Tensor, torch.Tensor]


# ---------------------------------------------------------------------------
# Frozen half: raw frames -> per-chunk clips (no trainable parameter involved)
# ---------------------------------------------------------------------------
def rolling_clips(
    history_raw: torch.Tensor,
    raw_valid_len: torch.Tensor,
    window_raw: torch.Tensor,
    *,
    num_chunks: int,
    drop: Optional[torch.Tensor] = None,
    frames_per_chunk: int = _F,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The clip each chunk's context is encoded from.

    ``history_raw`` ``[B, C, R, H, W]``: the ``R`` raw frames before the window
    (every ``history_stride`` env steps, ``raw_valid_len[b]`` real ones,
    right-aligned). ``window_raw`` ``[B, C, 1 + ..., H, W]``: the window's own
    raw frames, the current frame first. One chunk spans ``frames_per_chunk``
    raw (sampled) frames -- ``chunk_size / video_stride``, a multiple of ``_F``
    (the default ``_F`` is one latent per chunk).

    Returns ``(clips [B, N, C, R + 1, H, W], valid_len [B, N])``: chunk ``n``'s
    clip ends on the frame the chunk starts from, ``valid_len`` counts the real
    frames among its ``R`` history slots. ``drop`` ``[B, N]`` bool marks
    contexts to encode as a fresh episode start (see the module docstring):
    their ``valid_len`` is 0, which is all ``edge_fill_history`` needs.
    """
    batch, _, raw, _, _ = history_raw.shape
    if raw % _F:
        raise ValueError(f"history raw frames must be a multiple of {_F}, got {raw}")
    step = int(frames_per_chunk)
    if step < _F or step % _F:
        raise ValueError(
            f"frames_per_chunk must be a positive multiple of {_F}, got {step}"
        )
    needed = 1 + (num_chunks - 1) * step
    if window_raw.shape[2] < needed:
        raise ValueError(
            f"{num_chunks} chunk contexts need the window's first {needed} raw frames, "
            f"got {window_raw.shape[2]}"
        )
    sequence = torch.cat((history_raw, window_raw[:, :, :needed].to(history_raw)), 2)
    base = raw_valid_len.to(device=sequence.device, dtype=torch.long).clamp(0, raw)
    clips, lens = [], []
    for n in range(num_chunks):
        clip = sequence[:, :, n * step : n * step + raw + 1]
        # the window's own frames are real: n chunks of them replace the n
        # oldest history slots
        valid = (base + n * step).clamp(max=raw)
        if drop is not None:
            valid = torch.where(drop[:, n].to(valid.device), torch.zeros_like(valid), valid)
        current = clip[:, :, -1]
        filled = edge_fill_history(clip[:, :, :-1], valid, current)
        clips.append(torch.cat((filled, current.unsqueeze(2)), 2))
        lens.append(valid)
    return torch.stack(clips, 1), torch.stack(lens, 1)


def build_rolling_context_inputs(
    vae,
    *,
    history_raw: torch.Tensor,
    raw_valid_len: torch.Tensor,
    window_raw: torch.Tensor,
    history_position_ids: torch.Tensor,
    action_rope_anchor: int,
    num_chunks: int,
    chunk_size: int,
    device,
    torch_dtype,
    dropout: float = 0.0,
    past_actions: Optional[torch.Tensor] = None,
    past_action_valid: Optional[torch.Tensor] = None,
    window_actions: Optional[torch.Tensor] = None,
    window_action_valid: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    drop_mask: Optional[torch.Tensor] = None,
    latents_per_chunk: int = 1,
    action_context_chunks: Optional[int] = None,
    planner_latents: Optional[torch.Tensor] = None,
    image_encoder=None,
) -> Dict[str, Any]:
    """Everything the rolling context needs that does not touch a trainable
    weight: the planner's clip and the ``N`` action clips VAE-encoded in one
    batch, their validity and RoPE positions, and -- with ``past_actions`` --
    each context's ``H`` action chunks. Runs on the frozen-input prefetch
    stream like the other VAE encodes. ``latents_per_chunk`` (``G``): how many
    clip latents one action chunk spans (``chunk_size / (4 * video_stride)``).
    ``action_context_chunks`` (``H_a``, default the whole context): the action
    clips cover only the last ``H_a`` chunks before each chunk's start."""
    batch = history_raw.shape[0]
    raw = int(history_raw.shape[2])
    group = int(latents_per_chunk)
    if group < 1:
        raise ValueError(f"latents_per_chunk must be >= 1, got {group}")
    latents_of_context = raw // _F           # group latents per clip
    if latents_of_context % group:
        raise ValueError(
            f"a {raw}-frame history is {latents_of_context} latents, not a whole "
            f"number of {group}-latent chunks"
        )
    horizon = latents_of_context // group    # chunks of context
    steps_per_latent = int(chunk_size) // group
    if steps_per_latent * group != int(chunk_size):
        raise ValueError(
            f"chunk_size={chunk_size} is not a whole number of {group} latents"
        )
    drop = drop_mask
    if drop is not None:
        if drop.shape != (batch, num_chunks) or drop.dtype != torch.bool:
            raise ValueError("rolling context drop_mask must be bool [batch, num_chunks]")
        drop = drop.to(device=history_raw.device)
    elif dropout > 0.0:
        drop = (
            torch.rand(batch, num_chunks, device=history_raw.device, generator=generator)
            < float(dropout)
        )
    frames_per_chunk = group * _F
    act_chunks = horizon if action_context_chunks is None else int(action_context_chunks)
    if not 1 <= act_chunks <= horizon:
        raise ValueError(
            f"action_context_chunks={act_chunks} must be in [1, {horizon}] (the "
            "context is at most the window)"
        )
    act_raw = act_chunks * frames_per_chunk          # the action clips' history frames
    # the action clips: the last act_raw history frames. The real frames are
    # right-aligned (the newest are real, padding sits on the left), so the
    # cut keeps min(raw_valid_len, act_raw) real ones.
    clips, valid_len = rolling_clips(
        history_raw[:, :, raw - act_raw:],
        raw_valid_len.to(dtype=torch.long).clamp(min=0, max=act_raw),
        window_raw, num_chunks=num_chunks, drop=drop,
        frames_per_chunk=frames_per_chunk,
    )
    # the planner reads chunk 0's clip over the whole context, never dropped
    planner_clip, planner_len = rolling_clips(
        history_raw, raw_valid_len, window_raw, num_chunks=1,
        frames_per_chunk=frames_per_chunk,
    )

    def _encode(pixels, rows, frames):
        latents = vae.encode(
            pixels.flatten(0, 1).to(dtype=torch_dtype), device=device
        ).to(dtype=torch_dtype)
        expect = frames // _F + 1
        if int(latents.shape[2]) != expect:
            raise ValueError(
                f"a {frames + 1}-frame clip encoded to {latents.shape[2]} latents, "
                f"expected {expect}"
            )
        return latents.unflatten(0, (batch, rows))

    if planner_latents is not None:
        if tuple(planner_latents.shape[:1]) != (batch,) or int(planner_latents.shape[2]) != raw // _F + 1:
            raise ValueError("pre-encoded planner latents do not match the history clip")
        context_latents = _encode(clips, num_chunks, act_raw)
    elif act_raw == raw:
        both = _encode(torch.cat((planner_clip, clips), 1), num_chunks + 1, raw)
        planner_latents, context_latents = both[:, 0], both[:, 1:]
    else:
        planner_latents = _encode(planner_clip, 1, raw)[:, 0]
        context_latents = _encode(clips, num_chunks, act_raw)

    def _first_frame_for_empty(latents, clip_frames, lens):
        """An empty history (``lens == 0``: a dropped context or a window at the
        episode's first frame) is the one-frame clip it is: the current frame
        alone through the VAE's first-frame path, in the last (only valid) slot
        -- see the module docstring. ``latents`` ``[B, N, Z, L, h, w]``,
        ``clip_frames`` ``[B, N, C, R + 1, H, W]``, ``lens`` ``[B, N]``."""
        empty = lens.to(device=latents.device) == 0
        if not bool(empty.any()):
            return latents
        current = clip_frames[:, :, :, -1][empty]                 # [k, C, H, W]
        single = vae.encode(
            current.unsqueeze(2).to(dtype=torch_dtype), device=device
        ).to(dtype=torch_dtype)                                     # [k, Z, 1, h, w]
        if int(single.shape[2]) != 1:
            raise ValueError(
                f"a one-frame clip encoded to {int(single.shape[2])} latents, expected 1"
            )
        rows = latents[empty].clone()
        rows[:, :, -1] = single[:, :, 0].to(rows.dtype)
        latents = latents.clone()
        latents[empty] = rows
        return latents

    context_latents = _first_frame_for_empty(context_latents, clips, valid_len)
    planner_latents = _first_frame_for_empty(
        planner_latents[:, None], planner_clip, planner_len
    )[:, 0]

    def _obs_valid(lens, frames):
        real = clip_valid_latents(lens.flatten(), frames).view(lens.shape)
        count = frames // _F + 1
        return torch.arange(count, device=real.device)[None, None] >= (
            count - real
        )[..., None]

    planner_valid = _obs_valid(planner_len, raw)[:, 0]
    context_valid = _obs_valid(valid_len, act_raw)
    # RoPE: context n's clip ends n chunks = n * G latents after the planner's
    # (uniform axis: one position per latent); a shorter action clip takes the
    # last 1 + H_a * G of the planner's positions
    ids = history_position_ids.to(device=planner_latents.device)
    if ids.ndim == 1:
        ids = ids[None].expand(batch, -1)
    act_ids = ids[:, ids.shape[1] - (act_raw // _F + 1):]
    shift = torch.arange(num_chunks, device=ids.device)[None, :, None] * group
    out: Dict[str, Any] = dict(
        planner_latents=planner_latents,
        planner_valid=planner_valid,
        planner_position_ids=ids,
        context_latents=context_latents.flatten(0, 1),
        context_valid=context_valid.flatten(0, 1),
        context_position_ids=(act_ids[:, None] + shift).flatten(0, 1),
        action_rope_anchor=int(action_rope_anchor),
        num_chunks=int(num_chunks),
        chunk_size=int(chunk_size),
        steps_per_latent=int(steps_per_latent),
        action_context_chunks=int(act_chunks),
        dropped_fraction=(
            drop.float().mean() if drop is not None else planner_latents.new_zeros(())
        ),
    )
    if image_encoder is not None:
        from .i2v_conditioning import encode_clip_image
        out["planner_i2v_clip_feature"] = encode_clip_image(image_encoder, planner_clip[:, 0, :, 0]).to(dtype=torch_dtype)
        out["context_i2v_clip_feature"] = encode_clip_image(image_encoder, clips[:, :, :, 0].flatten(0, 1)).to(dtype=torch_dtype)
    if past_actions is not None:
        size = horizon * chunk_size
        if past_actions.shape[1] != size:
            raise ValueError(
                f"the context interleaves {horizon} action chunks ({size} steps); the "
                f"data delivers {past_actions.shape[1]} history steps"
            )
        timeline = torch.cat((past_actions, window_actions.to(past_actions)), 1)
        timeline_valid = torch.cat(
            (past_action_valid.bool(), window_action_valid.bool()), 1
        )
        act_size = act_chunks * chunk_size
        base = size - act_size                     # the action clips start here
        slices = [
            (timeline[:, base + n * chunk_size : base + n * chunk_size + act_size],
             timeline_valid[:, base + n * chunk_size : base + n * chunk_size + act_size])
            for n in range(num_chunks)
        ]
        actions = torch.stack([a for a, _ in slices], 1)
        action_valid = torch.stack([v for _, v in slices], 1)
        if drop is not None:
            action_valid = action_valid & ~drop[..., None].to(action_valid.device)
        out.update(
            planner_actions=past_actions,
            planner_action_valid=past_action_valid.bool(),
            context_actions=actions.flatten(0, 1),
            context_action_valid=action_valid.flatten(0, 1),
        )
    return out


# ---------------------------------------------------------------------------
# Trainable half: clips (+ actions) -> per-layer K/V, and what reads them
# ---------------------------------------------------------------------------
def sparse_image_context_inputs(
    *, history_latents, history_valid_len,
    chunk_observations, chunk_position_ids, chunk_size, video_rope_stride,
):
    """Independent stills: planner reads past chunk boundaries, action reads q.

    All inputs have already been encoded with T=1 (cold VAE). The planner
    keeps exactly H slots; on a fresh episode, the last slot contains the
    current observation, matching the existing empty-context convention.
    Shared by training and serving, including padding and position handling.
    """
    batch, channels, count, height, width = history_latents.shape
    num_chunks = chunk_observations.shape[2]
    device = history_latents.device
    valid_len = history_valid_len.to(device=device, dtype=torch.long).clamp(0, count)
    valid = torch.arange(count, device=device)[None] >= (count - valid_len)[:, None]
    chunk_ids = chunk_position_ids.to(device=device).reshape(batch, num_chunks)
    # These are regular past chunk boundaries, never a pinned episode-first
    # image. In particular, a real frame at episode step 0 keeps its spacing.
    offsets = torch.arange(count, 0, -1, device=device) * int(chunk_size)
    ids = chunk_ids[:, :1] - offsets[None] // int(video_rope_stride)
    ids = ids.masked_fill(~valid, 0)
    planner = history_latents.clone()
    empty = valid_len == 0
    planner[empty, :, -1] = chunk_observations[empty, :, 0]
    valid[empty, -1] = True
    ids[empty, -1] = chunk_ids[empty, 0]
    return dict(
        planner_latents=planner, planner_valid=valid, planner_position_ids=ids,
        planner_observation_steps=(ids - chunk_ids[:, :1]) * int(video_rope_stride),
        context_latents=chunk_observations.transpose(1, 2).reshape(
            batch * num_chunks, channels, 1, height, width),
        context_valid=torch.ones(batch * num_chunks, 1, device=device, dtype=torch.bool),
        context_position_ids=chunk_ids.reshape(batch * num_chunks, 1),
        action_rope_anchor=int(chunk_ids[0, 0].item()),
        num_chunks=int(num_chunks), chunk_size=int(chunk_size),
        steps_per_latent=int(chunk_size), action_context_chunks=1,
        dropped_fraction=planner.new_zeros(()),
    )


def encode_contexts(
    dit,
    action_tower,
    *,
    latents: torch.Tensor,
    valid: torch.Tensor,
    position_ids: torch.Tensor,
    context: torch.Tensor,
    chunk_size: int,
    action_rope_anchor: int,
    action_branch_embedding=None,
    actions: Optional[torch.Tensor] = None,
    action_valid: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    steps_per_latent: Optional[int] = None,
    text_tower=None,
    export_content_keys: bool = False,
    observation_steps: Optional[torch.Tensor] = None,
    i2v_clip_feature: Optional[torch.Tensor] = None,
    capture_rotated_keys: bool = False,
):
    """``joint_history.prefill_joint_history`` over a batch of contexts.
    ``text_tower`` (v3 ``history_read``): also project every layer's clip input
    for the text layers (``JointHistoryMemory.text_layers``).

    Every context has the same LOCAL timeline -- the query sits at step 0, the
    observations at ``-H*chunk .. 0`` (one latent every ``steps_per_latent``
    env steps, ``chunk_size`` when omitted = one latent per chunk), the actions
    at ``-H*chunk .. -1`` -- so the step-causal masks are identical for all of
    them. Only the RoPE positions are absolute: ``position_ids`` for the
    latents, and for the actions the window-relative step, ``chunk_offsets[i]``
    chunks after the window's origin (0 for the planner and for serving)."""
    rows, count = valid.shape
    if export_content_keys:
        if actions is not None:
            raise ValueError("content memory must not contain history action tokens")
        # Rebase every clip to its own current observation, independent of
        # its bookkeeping index within a video window. Preserve time gaps.
        position_ids = position_ids - position_ids[:, -1:] + int(action_rope_anchor)
    latents_of_context = count - 1
    device = latents.device
    per_latent = int(chunk_size if steps_per_latent is None else steps_per_latent)
    if per_latent < 1 or int(chunk_size) % per_latent:
        raise ValueError(
            f"steps_per_latent={per_latent} must divide chunk_size={chunk_size}"
        )
    obs_steps = (
        (torch.arange(count, device=device) - latents_of_context) * per_latent
    )[None].expand(rows, -1)
    if observation_steps is not None:
        if actions is not None or tuple(observation_steps.shape) != (rows, count):
            raise ValueError("explicit observation_steps requires vision-only [rows, count]")
        obs_steps = observation_steps.to(device=device, dtype=torch.long)
    valid = valid.to(device)
    if (
        getattr(dit, "training", False)
        and os.environ.get("WALLX_MOT_HISTORY_COMPACT", "0").lower()
        in ("1", "true", "on")
        and rows == 1
        and actions is None
        and not bool(valid.all().item())
    ):
        # Invalid history frames are excluded as keys from every valid query
        # (HistoryLayout.masks). Their own outputs are never consumed, so a
        # vision-only batch=1 clip can drop them before the expensive 40-layer
        # planner/context encodes. Preserve the original temporal positions
        # and steps: compaction changes storage, never the model's timeline.
        indices = valid[0].nonzero(as_tuple=False).flatten()
        if indices.numel() > 0:
            original_count = count
            latents = latents.index_select(2, indices)
            position_ids = position_ids.index_select(
                1 if position_ids.ndim == 2 else 0,
                indices.to(position_ids.device),
            )
            obs_steps = obs_steps.index_select(1, indices)
            valid = valid.index_select(1, indices)
            count = int(indices.numel())
            if os.environ.get("RANK") == "0" and os.environ.get(
                "WALLX_MOT_HISTORY_DEBUG", "0"
            ).lower() in ("1", "true", "on"):
                print(
                    f"[HistoryCompaction] frames={original_count}->{count}",
                    flush=True,
                )
    size = latents_of_context * per_latent if actions is not None else 0
    local = torch.arange(size, device=device)[None].expand(rows, -1)
    if chunk_offsets is None:
        chunk_offsets = torch.zeros(rows, dtype=torch.long, device=device)
    layout = HistoryLayout(
        obs_steps,
        valid,
        local - size,
        (
            action_valid.to(device)
            if actions is not None
            else torch.zeros(rows, 0, dtype=torch.bool, device=device)
        ),
        chunk_size,
    )
    return prefill_joint_history(
        dit,
        action_tower,
        observation_latents=latents,
        i2v_clip_feature=i2v_clip_feature,
        actions=actions if actions is not None else latents.new_zeros(rows, 0, 1),
        layout=layout,
        observation_position_ids=position_ids,
        # table position == window-relative step + size (the window's own
        # tokens continue at ``size``); on the video lattice the prefill
        # subtracts ``action_position_origin`` again and rotates by the step
        action_position_ids=local + chunk_offsets.to(device)[:, None] * chunk_size,
        context=context,
        action_branch_embedding=action_branch_embedding,
        action_position_origin=size,
        action_rope_anchor=action_rope_anchor,
        use_gradient_checkpointing=use_gradient_checkpointing,
        text_tower=text_tower,
        export_content_keys=export_content_keys,
        capture_rotated_keys=capture_rotated_keys,
    )


def _left_pad(tensor, dim, target):
    amount = target - tensor.shape[dim]
    if amount < 0:
        raise ValueError("cannot pad to a shorter dimension")
    if amount == 0:
        return tensor
    shape = list(tensor.shape)
    shape[dim] = amount
    return torch.cat((tensor.new_zeros(shape), tensor), dim)


def encode_planner_and_contexts(
    dit,
    action_tower,
    *,
    rolling_context_inputs,
    context,
    chunk_size,
    steps_per_latent,
    action_rope_anchor,
    action_branch_embedding,
    use_gradient_checkpointing,
    text_tower=None,
):
    """Encode planner and action histories in one FSDP/autograd pass."""
    rc = rolling_context_inputs
    planner_latents = rc["planner_latents"]
    context_latents = rc["context_latents"]
    target = max(planner_latents.shape[2], context_latents.shape[2])
    planner_count = planner_latents.shape[2]
    context_count = context_latents.shape[2]
    num_contexts = int(rc["num_chunks"])

    def default_steps(count):
        return (
            torch.arange(count, device=context_latents.device) - (count - 1)
        )[None] * int(steps_per_latent)

    planner_steps = rc.get("planner_observation_steps")
    if planner_steps is None:
        planner_steps = default_steps(planner_count)
    context_steps = rc.get("context_observation_steps")
    if context_steps is None:
        context_steps = default_steps(context_count)

    memory = encode_contexts(
        dit,
        action_tower,
        latents=torch.cat(
            (
                _left_pad(planner_latents, 2, target),
                _left_pad(context_latents, 2, target),
            ),
            dim=0,
        ),
        i2v_clip_feature=(
            torch.cat(
                (rc["planner_i2v_clip_feature"], rc["context_i2v_clip_feature"]), 0
            )
            if rc.get("planner_i2v_clip_feature") is not None
            else None
        ),
        valid=torch.cat(
            (
                _left_pad(rc["planner_valid"], 1, target),
                _left_pad(rc["context_valid"], 1, target),
            ),
            0,
        ),
        position_ids=torch.cat(
            (
                _left_pad(rc["planner_position_ids"], 1, target),
                _left_pad(rc["context_position_ids"], 1, target),
            ),
            0,
        ),
        observation_steps=torch.cat(
            (
                _left_pad(planner_steps, 1, target),
                _left_pad(context_steps, 1, target),
            ),
            0,
        ),
        context=context.repeat_interleave(2, dim=0),
        chunk_size=chunk_size,
        steps_per_latent=steps_per_latent,
        action_rope_anchor=action_rope_anchor,
        action_branch_embedding=action_branch_embedding,
        actions=None,
        action_valid=None,
        chunk_offsets=torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=context_latents.device),
                torch.arange(num_contexts, device=context_latents.device),
            ),
            0,
        ),
        use_gradient_checkpointing=use_gradient_checkpointing,
        text_tower=text_tower,
        export_content_keys=action_tower.uses_content_memory,
        capture_rotated_keys=True,
    )
    def slice_layout(layout, sl):
        return replace(
            layout,
            observation_steps=layout.observation_steps[sl],
            observation_valid=layout.observation_valid[sl],
            action_steps=layout.action_steps[sl],
            action_valid=layout.action_valid[sl],
            chunk_bounds=layout.chunk_bounds[sl] if layout.chunk_bounds is not None else None,
            robust_action_valid=(
                layout.robust_action_valid[sl]
                if layout.robust_action_valid is not None else None
            ),
        )

    planner_memory = replace(
        memory,
        layers=tuple((k[:1], v[:1]) for k, v in memory.rotated_layers),
        layout=slice_layout(memory.layout, slice(0, 1)),
        key_mode="rotated",
    )
    context_memory = replace(
        memory,
        layers=tuple((k[1:].detach(), v[1:].detach()) for k, v in memory.layers),
        layout=slice_layout(memory.layout, slice(1, None)),
        text_layers=None,
    )
    return planner_memory, context_memory


@dataclass(frozen=True)
class RollingContextRead:
    """What the noisy window's action tokens read: chunk ``n`` reads context
    ``n`` (and the whole plan, and its own chunk). Duck-types
    ``joint_history.ActionHistoryRead`` for ``forward.py``."""

    layers: Tuple[KV, ...]
    key_valid: torch.Tensor  # [B, N * L] -- per memory key
    num_contexts: int
    chunk_size: int
    plan_tokens: int
    action_position_origin: int
    # [B, plan_tokens] bool, or None for "every plan token is a key". An
    # event window shorter than the horizon (event_chunk_window) pads its
    # tail latents; those are not keys for any chunk (loss.py derives this
    # from image_is_pad).
    plan_key_valid: Optional[torch.Tensor] = None
    key_mode: str = "rotated"

    @property
    def memory(self) -> "RollingContextRead":
        return self

    def attention_mask(self, num_candidates: int = 1) -> torch.Tensor:
        """``[B, 1, Q, plan + N*L + Q]`` over ``[plan | contexts | own]`` for
        ``Q`` noisy tokens laid out ``[candidate, chunk, token]``."""
        batch, keys = self.key_valid.shape
        per_context = keys // self.num_contexts
        device = self.key_valid.device
        queries = num_candidates * self.num_contexts * self.chunk_size
        group = torch.arange(queries, device=device) // self.chunk_size
        query_context = group % self.num_contexts
        key_context = torch.arange(keys, device=device) // per_context
        prefix = (query_context[:, None] == key_context[None, :])[None] & self.key_valid[
            :, None, :
        ]
        own = (group[:, None] == group[None, :])[None].expand(batch, -1, -1)
        if self.plan_key_valid is None:
            plan = torch.ones(
                batch, queries, self.plan_tokens, dtype=torch.bool, device=device
            )
        else:
            if tuple(self.plan_key_valid.shape) != (batch, self.plan_tokens):
                raise ValueError(
                    "plan_key_valid must be [B, plan_tokens] = "
                    f"{(batch, self.plan_tokens)}, got {tuple(self.plan_key_valid.shape)}"
                )
            plan = (
                self.plan_key_valid.to(device=device, dtype=torch.bool)[:, None, :]
                .expand(batch, queries, self.plan_tokens)
            )
        return torch.cat((plan, prefix, own), -1)[:, None]


def read_contexts(
    memory,
    *,
    batch: int,
    plan_tokens: int,
    plan_key_valid: Optional[torch.Tensor] = None,
) -> RollingContextRead:
    """Fold a ``[B * N]`` batch of encoded contexts into one reader per sample.
    ``plan_key_valid`` ``[B, plan_tokens]``: see ``RollingContextRead``."""
    rows = memory.layout.observation_valid.shape[0]
    if rows % batch:
        raise ValueError(f"{rows} contexts do not divide into {batch} samples")
    num_contexts = rows // batch
    key_valid = torch.cat(
        (
            memory.layout.observation_valid.repeat_interleave(memory.tokens_per_frame, 1),
            memory.layout.action_valid,
        ),
        1,
    )
    layers = tuple(
        (k.reshape(batch, -1, k.shape[-1]), v.reshape(batch, -1, v.shape[-1]))
        for k, v in memory.layers
    )
    return RollingContextRead(
        layers=layers,
        key_valid=key_valid.reshape(batch, -1),
        num_contexts=num_contexts,
        chunk_size=memory.layout.chunk_size,
        plan_tokens=int(plan_tokens),
        action_position_origin=int(memory.action_position_origin),
        plan_key_valid=plan_key_valid,
        key_mode=getattr(memory, "key_mode", "rotated"),
    )


__all__ = [
    "RollingContextRead",
    "build_rolling_context_inputs",
    "encode_contexts",
    "read_contexts",
    "rolling_clips",
]
