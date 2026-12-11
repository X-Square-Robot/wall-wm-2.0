"""The MoT joint forward: one layer across both towers (``mot_block_forward``),
the whole block loop (``mot_wan_forward``), the video-history K/V prefill,
and the K>1 min-over-K split (video prefill + action-only forward).

How a layer runs. Every MoT entry point computes with a block by calling THAT
block's own ``__call__`` with the per-layer step function as a keyword
argument -- ``block(x, step_fn=fn)`` -- and ``DiTBlock.forward`` delegates to
``fn(block, x)`` (``wan_dit.py``). The video tower's step
(``_video_block_step``) and the action tower's step (``_action_block_step``)
are the single implementation of the per-layer math for training, the K>1
split and serving (``inference.py``). Going through ``__call__`` is what makes
FSDP2's pre/post-forward hooks (unshard, reshard, post-backward reduce-
scatter), activation checkpointing and any other ``nn.Module`` hook apply to
the MoT path exactly as to a dense call; the video block and the action
block are separate FSDP2 units (``modeling_wan_act.py::convert_to_fsdp``),
each unsharded by its own call. Nothing is ever written onto a block
instance, so no state can leak between calls; ``_reset_seg_block_forwards``
still runs at every entry to clear the instance-level patch a prior
``seg_wan_forward`` call may have left on ``dit``.

The per-layer contexts (``MotVideoContext`` / ``MotActionContext``) are
captured by the step closures, never passed through ``__call__``: FSDP2's
forward-input casting recurses into dataclasses and would otherwise cast the
fp32 RoPE tables they carry.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from einops import rearrange

from wall_x.model.vga.modeling.attention import flash_attention
from wall_x.model.vga.modeling.wan_dit import (
    WanModel,
    _assert_rope_freqs_fp32,
    _reset_seg_block_forwards,
    sinusoidal_embedding_1d,
    split_modulation,
)

from .action_tower import ActionTower
from .content_memory import ContentKVCache, content_memory_attention
from .action_video_kv_window import ACTION_VIDEO_KV_WINDOWS
from .attention import (
    VIDEO_ATTENTION_MASK_MODES,
    dense_video_self_attention_mask,
    segment_isolated_video_self_attention,
)
from .rope_fast import rope_interleave
from .pointwise import (
    gated_residual,
    residual,
    modulated_norm,
    residual_norm_enabled,
    gated_residual_layer_norm,
    residual_modulated_norm,
    gated_residual_modulated_norm,
)
from .text_tower import MotTextState, MotTextTower


class MoTJointBlock(nn.Module):
    """One FSDP execution unit containing the same-index video/action blocks."""

    def __init__(self, video_block, action_block):
        super().__init__()
        self.video = video_block
        self.action = action_block

    def __getattr__(self, name):
        if name in ("video", "action"):
            return super().__getattr__(name)
        return getattr(self.video, name)

    def forward(self, video_x, action_x=None, *, step_fn):
        # History prefill only needs the video tower; the joint path supplies
        # both activations and one shared FSDP pre/post-forward boundary.
        if action_x is None:
            return step_fn(self, video_x)
        return step_fn(self, video_x, action_x)

    def state_dict(self, *args, **kwargs):
        from collections import OrderedDict

        destination = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        result = OrderedDict()
        for key, value in destination.items():
            if key.startswith(prefix + "video."):
                result[prefix + key[len(prefix + "video."):]] = value
            elif not key.startswith(prefix + "action."):
                result[key] = value
        return result

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for key in list(state_dict):
            if key.startswith(prefix) and not key.startswith(prefix + "video."):
                state_dict[prefix + "video." + key[len(prefix):]] = state_dict.pop(key)
        # The action tower has its own unchanged state path. When loading a
        # standalone joint block, satisfy strict loading without duplicating
        # action weights in this block's serialized state.
        for key, value in self.action.state_dict().items():
            state_dict.setdefault(prefix + "action." + key, value)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )


class MoTActionRef(nn.Module):
    """Non-owning action reference that preserves the original state path."""

    def __init__(self, action):
        super().__init__()
        object.__setattr__(self, "_action", action)

    def __getattr__(self, name):
        return getattr(self._action, name)

    def forward(self, *args, **kwargs):
        return self._action(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        return self._action.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return self._action.load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self._action.load_state_dict(state_dict, strict=strict)


_BLOCK_COMPILE_CACHE = {}


def _maybe_compile_block_step(fn, block, x, layer_idx, shape_key):
    """Compile only non-checkpointed blocks with one static graph per shape."""
    enabled = os.environ.get("WALLX_MOT_COMPILE_BLOCKS", "0").lower() in (
        "1", "true", "on"
    )
    start = int(os.environ.get("WALLX_MOT_COMPILE_BLOCK_START", "20"))
    if not enabled or layer_idx < start:
        return fn
    # Leading checkpoint layers stay eager. Later layers never recompute;
    # static per-block/per-shape graphs avoid cross-shape graph reuse.
    key = (fn, id(block), tuple(x.shape), tuple(shape_key))
    if key not in _BLOCK_COMPILE_CACHE:
        set_lru = getattr(torch._C._dynamo.eval_frame, "_set_lru_cache", None)
        if set_lru is not None:
            set_lru(False)
        use_cudagraphs = os.environ.get(
            "WALLX_MOT_COMPILE_CUDAGRAPHS", "0"
        ).lower() in ("1", "true", "on")
        _BLOCK_COMPILE_CACHE[key] = torch.compile(
            fn, dynamic=False, fullgraph=False,
            options={"triton.cudagraphs": use_cudagraphs},
        )
    return _BLOCK_COMPILE_CACHE[key]


@dataclass(frozen=True, eq=False)
class MotVideoContext:
    """Per-forward video-tower metadata, built once per forward and shared by
    every layer (mirrors ``wan_dit.SegAttnContext``)."""

    freqs: Tuple[torch.Tensor, torch.Tensor]
    context: torch.Tensor
    t_mod: torch.Tensor
    tokens_per_frame: int
    num_frames: int
    img_seq_len: int = 257
    # The video tower's own self-attention visibility -- "bidirectional"
    # (default), "per_frame_causal", or "first_frame_causal". See
    # `.attention.VIDEO_ATTENTION_MASK_MODES`.
    video_attention_mask_mode: str = "bidirectional"
    # History K/V prefix (one ``(k, v)`` per layer, each ``[B, Shist, H*Dh]``)
    # and the ``[B, Sv, Shist+Sv]`` mask the window's own self-attention
    # reads it under. Both `None` (the default) is the no-history path.
    # Given together or not at all -- `_build_mot_video_context` validates
    # the pairing.
    history_kv: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None
    history_attention_mask: Optional[torch.Tensor] = None
    # True when every query may read the complete history prefix.  The
    # current-window visibility can still be non-dense (first_frame_causal).
    history_prefix_all_valid: bool = False
    # For batch=1 with a query-invariant prefix, indices of the valid history
    # columns. Compacting these columns is equivalent to masking them out.
    history_valid_indices: Optional[torch.Tensor] = None
    # Fully valid joint-history clip with no action columns: eligible for
    # FA4's exact frame-causal block-sparse kernel.
    current_frame_causal_all_valid: bool = False
    # An explicit dense mask over this window's OWN K/V (``[B, 1, S, S]`` or
    # ``[B, S, S]``), used by the history prefill pass (causal-by-frame and
    # validity-gated). Mutually exclusive with `history_kv`; when set,
    # `video_attention_mask_mode` is not consulted.
    self_attention_mask: Optional[torch.Tensor] = None
    # Only the EXPORTED keys change. Video self-attention always uses RoPE.
    export_content_keys: bool = False


@dataclass(frozen=True, eq=False)
class MotActionContext:
    """Per-forward action-tower metadata, built once per forward and shared by
    every layer."""

    freqs: Tuple[torch.Tensor, torch.Tensor]
    context: torch.Tensor
    t_mod: torch.Tensor
    action_seq_len: int
    action_video_kv_window: str
    attention_mask: Optional[torch.Tensor] = None
    history_memory: Optional[Any] = None
    obs_tokens: Optional[torch.Tensor] = None
    obs_rope_freqs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    # Per-chunk proprioception, already projected to `context`'s width (the
    # model-level `proprio_encoder` runs upstream of this function).
    # `None` (the default) is the no-proprio path. Routed through cross-
    # attention (chunk-folded), not the K/V route `obs_tokens` above feeds --
    # see `action_tower.py`'s module docstring.
    proprio_context: Optional[torch.Tensor] = None
    # The min-over-K candidate fold (K, default 1): the action stream carries
    # K noise candidates of the same sample along its sequence axis, laid out
    # `[candidate, chunk, token]` (`action_seq_len` == K * horizon), sharing
    # the sample's video/obs K/V without a copy. `freqs`/`t_mod`/
    # `proprio_context` are already tiled K times to match; see
    # `_build_mot_action_context` and `ActionTower.chunk_routed_action_
    # attention`.
    num_candidates: int = 1
    # Chunk-causal action tower: the `clean_seq_len` leading rows of
    # `action_x` are the clean prefix (ground-truth chunks in training,
    # decoded chunks at serving); the noisy rows start at chunk
    # `noisy_chunk_start`.
    chunk_causal: bool = False
    clean_seq_len: int = 0
    noisy_chunk_start: int = 0


def _apply_self_attn_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs: Tuple[torch.Tensor, torch.Tensor],
    num_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Head-split, interleaved RoPE on ``q``/``k`` (``[B, S, H*Dh]`` in and
    out) -- the same reshape/rope/reshape ``wan_dit.SelfAttention.forward``'s
    non-SP branch does, reimplemented here because that method bundles
    projection + RoPE + attention + output-projection as one call and MoT
    splices a joint attention kernel in between RoPE and the output
    projection. ``out_shape`` makes the rotated tensors come back already
    head-merged and as fresh (non-view) tensors: the video step returns its
    ``k`` from the block's forward, and FSDP2 flags a returned view (an
    in-place op on it would silently drop the pre-backward hook)."""
    cos_freqs, sin_freqs = freqs
    _assert_rope_freqs_fp32(cos_freqs, sin_freqs)
    batch_size, seq_len, inner_dim = q.shape
    q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
    return rope_interleave(
        q, k, cos_freqs, sin_freqs, out_shape=(batch_size, seq_len, inner_dim)
    )


def build_action_obs_rope_freqs(
    dit_freqs: Tuple[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
    ],
    chunk_video_frame_indices: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The video tower's own per-token RoPE at each obs chunk's anchor
    frame, in the same h-major/w-minor token order
    ``ActionTower.embed_visual_obs_tokens`` produces -- built the same way
    ``model_fn_wan_video`` builds the main sequence's ``cos_freqs``/
    ``sin_freqs``, but anchored at explicit per-chunk frame indices instead
    of a contiguous ``0:f`` range. Returns ``(cos, sin)`` each
    ``[1, num_chunks * grid_h * grid_w, rope_dim]``.
    """
    if chunk_video_frame_indices.ndim != 1:
        raise ValueError(
            "`chunk_video_frame_indices` must be 1D (one frame index per chunk, "
            f"shared across the batch), got shape {tuple(chunk_video_frame_indices.shape)}."
        )
    (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = dit_freqs
    frame_indices = chunk_video_frame_indices.to(device=f_cos.device, dtype=torch.long)
    num_chunks = frame_indices.shape[0]
    fc = f_cos[frame_indices]
    fs = f_sin[frame_indices]
    cos = torch.cat(
        [
            fc.view(num_chunks, 1, 1, -1).expand(num_chunks, grid_h, grid_w, -1),
            h_cos[:grid_h]
            .view(1, grid_h, 1, -1)
            .expand(num_chunks, grid_h, grid_w, -1),
            w_cos[:grid_w]
            .view(1, 1, grid_w, -1)
            .expand(num_chunks, grid_h, grid_w, -1),
        ],
        dim=-1,
    ).reshape(1, num_chunks * grid_h * grid_w, -1)
    sin = torch.cat(
        [
            fs.view(num_chunks, 1, 1, -1).expand(num_chunks, grid_h, grid_w, -1),
            h_sin[:grid_h]
            .view(1, grid_h, 1, -1)
            .expand(num_chunks, grid_h, grid_w, -1),
            w_sin[:grid_w]
            .view(1, 1, grid_w, -1)
            .expand(num_chunks, grid_h, grid_w, -1),
        ],
        dim=-1,
    ).reshape(1, num_chunks * grid_h * grid_w, -1)
    return cos, sin


def build_video_window_rope_freqs(
    dit_freqs: Tuple[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
    ],
    temporal_position_ids: torch.Tensor,
    h: int,
    w: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(cos, sin)`` RoPE freqs for a video window of ``f`` latent frames
    whose temporal RoPE anchor is ``temporal_position_ids`` rather than the
    contiguous ``0:f`` default -- used for both the main window (with
    history, its absolute continuation position) and the history prefill
    pass (its own absolute -- and, under ``event_zero_rope``, genuinely
    per-row -- positions).

    ``temporal_position_ids`` 1D ``[f]`` (one RoPE anchor SHARED across the
    whole batch): returns ``(cos, sin)`` each ``[1, f*h*w, rope_dim]``. 2D
    ``[B, f]`` (one anchor PER ROW -- ``event_zero_rope``'s history rebase,
    ``rope_anchor.rebase_history_frame_indices``, is genuinely per-row):
    returns each ``[B, f*h*w, rope_dim]``. Both shapes are what
    ``_apply_self_attn_rope`` accepts (a batch-shared table broadcasts).
    """
    (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = dit_freqs
    ids = temporal_position_ids.to(device=f_cos.device, dtype=torch.long)
    if bool((ids < 0).any().item()):
        raise ValueError(
            "`temporal_position_ids` must be non-negative -- a negative "
            "position would silently wrap to the end of `dit.freqs`' table "
            "instead of raising."
        )
    if ids.ndim == 1:
        f = ids.shape[0]
        fc = f_cos[ids]
        fs = f_sin[ids]
        cos = torch.cat(
            [
                fc.view(f, 1, 1, -1).expand(f, h, w, -1),
                h_cos[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                w_cos[:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(1, f * h * w, -1)
        sin = torch.cat(
            [
                fs.view(f, 1, 1, -1).expand(f, h, w, -1),
                h_sin[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                w_sin[:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(1, f * h * w, -1)
        return cos, sin
    if ids.ndim != 2:
        raise ValueError(
            "`temporal_position_ids` must be 1D [f] (shared across the "
            "batch) or 2D [B, f] (one anchor per row), got shape "
            f"{tuple(ids.shape)}."
        )
    batch_size, f = ids.shape
    fc = f_cos[ids]  # [B, f, Df]
    fs = f_sin[ids]
    spatial_cos = torch.cat(
        [
            h_cos[:h].view(h, 1, -1).expand(h, w, -1),
            w_cos[:w].view(1, w, -1).expand(h, w, -1),
        ],
        dim=-1,
    ).reshape(
        1, 1, h * w, -1
    )  # [1, 1, h*w, Dh+Dw]
    spatial_sin = torch.cat(
        [
            h_sin[:h].view(h, 1, -1).expand(h, w, -1),
            w_sin[:w].view(1, w, -1).expand(h, w, -1),
        ],
        dim=-1,
    ).reshape(1, 1, h * w, -1)
    temporal_cos = fc.view(batch_size, f, 1, -1).expand(batch_size, f, h * w, -1)
    temporal_sin = fs.view(batch_size, f, 1, -1).expand(batch_size, f, h * w, -1)
    cos = torch.cat(
        [temporal_cos, spatial_cos.expand(batch_size, f, -1, -1)], dim=-1
    ).reshape(batch_size, f * h * w, -1)
    sin = torch.cat(
        [temporal_sin, spatial_sin.expand(batch_size, f, -1, -1)], dim=-1
    ).reshape(batch_size, f * h * w, -1)
    return cos, sin


# ---------------------------------------------------------------------------
# The per-layer math: ONE implementation each for the video and action halves
# ---------------------------------------------------------------------------


def _history_prefix_fast_metadata(history_attention_mask, history_kv):
    """Describe when a history prefix can be compacted or dropped as a mask."""
    if history_attention_mask is None or history_kv is None:
        return False, None
    history_len = history_kv[0][0].shape[1]
    prefix = history_attention_mask[..., :history_len]
    if prefix.ndim == 4:
        prefix = prefix[:, 0]
    all_valid = bool(prefix.all().item())
    valid_indices = None
    if not all_valid and prefix.shape[0] == 1:
        # All production history-prefix masks are query invariant. Keep a
        # guard here so a future genuinely query-dependent mask retains the
        # original dense-SDPA path instead of being compacted wrongly.
        if bool((prefix == prefix[:, :1]).all().item()):
            valid_indices = prefix[0, 0].nonzero(as_tuple=False).flatten()
    return all_valid, valid_indices


def _history_attention_debug_enabled(layer_idx: int) -> bool:
    return bool(
        layer_idx == 0
        and os.environ.get("RANK") == "0"
        and os.environ.get("WALLX_MOT_HISTORY_DEBUG", "0").lower()
        in ("1", "true", "on")
    )


def _video_self_attention(
    vq: torch.Tensor,
    vk: torch.Tensor,
    vv: torch.Tensor,
    *,
    num_heads: int,
    video_ctx: "MotVideoContext",
    layer_idx: int,
    text_kv: Optional[
        Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]
    ] = None,
) -> torch.Tensor:
    """History-absent: delegates to ``segment_isolated_video_self_attention``
    under ``video_ctx.video_attention_mask_mode`` (the varlen fast path for
    ``bidirectional``, its own generic per-group dense path otherwise).
    History-present: a dense masked call over ``[history_kv[layer_idx],
    (vk, vv)]`` under ``video_ctx.history_attention_mask`` -- history
    validity (the ragged/short-history case) is per-sample, which the varlen
    primitive's hard-exclusion groups cannot express. ``video_ctx.self_
    attention_mask`` (the history prefill's own pass): a dense masked call
    over this window's own K/V.

    ``text_kv`` (``(k, v, bias)``, already video-RoPE'd, from
    ``_video_block_step``): the text tower's columns, appended after the
    history/window K/V under the additive ``bias`` (its hold/ramp gate) --
    ``_video_self_attention_with_text``. ``None`` keeps every path above
    byte-for-byte."""
    if text_kv is not None:
        return _video_self_attention_with_text(
            vq,
            vk,
            vv,
            num_heads=num_heads,
            video_ctx=video_ctx,
            layer_idx=layer_idx,
            text_kv=text_kv,
        )
    if video_ctx.self_attention_mask is not None:
        mask = video_ctx.self_attention_mask
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        return flash_attention(
            vq,
            vk,
            vv,
            num_heads,
            mask=mask,
        )
    if video_ctx.history_kv is None:
        return segment_isolated_video_self_attention(
            vq,
            vk,
            vv,
            num_heads=num_heads,
            segment_latent_frame_counts=[video_ctx.num_frames],
            video_tokens_per_frame=video_ctx.tokens_per_frame,
            video_attention_mask_mode=video_ctx.video_attention_mask_mode,
            segment_history_lens=None,
        )
    hist_k, hist_v = video_ctx.history_kv[layer_idx]
    if (
        hist_k.shape[1] == 0
        and video_ctx.current_frame_causal_all_valid
        and os.environ.get("WALLX_MOT_FRAME_SPARSE", "0").lower()
        in ("1", "true", "on")
    ):
        from .attention import frame_causal_block_sparse_attention

        sparse = frame_causal_block_sparse_attention(
            vq, vk, vv,
            num_heads=num_heads,
            tokens_per_frame=video_ctx.tokens_per_frame,
        )
        if sparse is not None:
            return sparse
    if (
        (video_ctx.history_prefix_all_valid or video_ctx.history_valid_indices is not None)
        and video_ctx.video_attention_mask_mode
        in ("bidirectional", "first_frame_causal")
        and os.environ.get("WALLX_MOT_HISTORY_FAST_ATTENTION", "0").lower()
        in ("1", "true", "on")
    ):
        # With a fully valid prefix, the production first_frame_causal mask
        # is just two dense row groups:
        #   frame 0 -> [history, frame 0]
        #   frames 1..N -> [history, complete window]
        # Splitting queries therefore preserves the exact attention semantics
        # while allowing the native unmasked FA4 kernel on supported devices.
        # It also
        # avoids reading the large [B, 1, Sv, Sh+Sv] mask in every layer.
        if _history_attention_debug_enabled(layer_idx):
            print(
                "[HistoryAttention] fast "
                f"mode={video_ctx.video_attention_mask_mode} q={vq.shape[1]} "
                f"history={hist_k.shape[1]} "
                f"compact={video_ctx.history_valid_indices is not None}",
                flush=True,
            )
        if video_ctx.history_valid_indices is not None:
            indices = video_ctx.history_valid_indices
            hist_k = hist_k.index_select(1, indices)
            hist_v = hist_v.index_select(1, indices)
        k_in = torch.cat([hist_k.to(device=vk.device, dtype=vk.dtype), vk], dim=1)
        v_in = torch.cat([hist_v.to(device=vv.device, dtype=vv.dtype), vv], dim=1)
        if video_ctx.video_attention_mask_mode == "bidirectional":
            return flash_attention(vq, k_in, v_in, num_heads)
        if video_ctx.video_attention_mask_mode == "first_frame_causal":
            tpf = video_ctx.tokens_per_frame
            history_len = hist_k.shape[1]
            first = flash_attention(
                vq[:, :tpf],
                k_in[:, : history_len + tpf],
                v_in[:, : history_len + tpf],
                num_heads,
            )
            if vq.shape[1] == tpf:
                return first
            rest = flash_attention(
                vq[:, tpf:], k_in, v_in, num_heads
            )
            return torch.cat((first, rest), dim=1)
    k_in = torch.cat([hist_k.to(device=vk.device, dtype=vk.dtype), vk], dim=1)
    v_in = torch.cat([hist_v.to(device=vv.device, dtype=vv.dtype), vv], dim=1)
    if _history_attention_debug_enabled(layer_idx):
        print(
            "[HistoryAttention] masked "
            f"mode={video_ctx.video_attention_mask_mode} q={vq.shape[1]} "
            f"history={hist_k.shape[1]} "
            f"all_valid={video_ctx.history_prefix_all_valid} "
            f"has_indices={video_ctx.history_valid_indices is not None}",
            flush=True,
        )
    mask = video_ctx.history_attention_mask
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    return flash_attention(
        vq,
        k_in,
        v_in,
        num_heads,
        mask=mask,
    )


def _video_self_attention_with_text(
    vq: torch.Tensor,
    vk: torch.Tensor,
    vv: torch.Tensor,
    *,
    num_heads: int,
    video_ctx: "MotVideoContext",
    layer_idx: int,
    text_kv: Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]],
) -> torch.Tensor:
    """``_video_self_attention`` with the text tower's ``text_kv`` columns
    appended: one dense SDPA call over ``[history (if any); window; text]``
    under a float additive mask -- ``0``/``-inf`` reproducing the bool mask
    the no-text path uses (``dense_video_self_attention_mask`` for the
    window's own visibility groups, ``history_attention_mask`` when history
    is present) and the scalar ``bias`` on every real text column (``0.0``
    once the edge is fully open; a finite negative value during the ramp;
    ``-inf`` on text padding per ``key_mask``). Every query keeps its own
    video columns, so no row is fully masked."""
    tk, tv, bias, key_mask = text_kv
    batch_size = vq.shape[0]
    if video_ctx.self_attention_mask is not None:
        raise ValueError(
            "text-tower columns are not part of the history prefill pass "
            "(`self_attention_mask` set): prefill history without a text tower."
        )
    if video_ctx.history_kv is None:
        visible = dense_video_self_attention_mask(
            num_frames=video_ctx.num_frames,
            tokens_per_frame=video_ctx.tokens_per_frame,
            video_attention_mask_mode=video_ctx.video_attention_mask_mode,
            device=vq.device,
        )[
            None, None
        ]  # [1, 1, Sv, Sv]
        k_in, v_in = vk, vv
    else:
        hist_k, hist_v = video_ctx.history_kv[layer_idx]
        k_in = torch.cat([hist_k.to(device=vk.device, dtype=vk.dtype), vk], dim=1)
        v_in = torch.cat([hist_v.to(device=vv.device, dtype=vv.dtype), vv], dim=1)
        visible = video_ctx.history_attention_mask
        if visible.ndim == 3:
            visible = visible.unsqueeze(1)  # [B, 1, Sv, Sh+Sv]
    float_mask = torch.zeros(visible.shape, dtype=vq.dtype, device=vq.device)
    float_mask.masked_fill_(~visible, float("-inf"))
    float_mask = float_mask.expand(batch_size, -1, -1, -1)
    text_cols = torch.full(
        (batch_size, 1, visible.shape[-2], tk.shape[1]),
        float(bias),
        dtype=vq.dtype,
        device=vq.device,
    )
    if key_mask is not None:
        text_cols = text_cols.masked_fill(
            ~key_mask[:, None, None, :].to(vq.device), float("-inf")
        )
    mask = torch.cat([float_mask, text_cols], dim=-1)
    k_in = torch.cat([k_in, tk.to(device=k_in.device, dtype=k_in.dtype)], dim=1)
    v_in = torch.cat([v_in, tv.to(device=v_in.device, dtype=v_in.dtype)], dim=1)
    return flash_attention(
        vq,
        k_in,
        v_in,
        num_heads,
        mask=mask,
    )


def _select_action_video_kv_window(
    video_k: torch.Tensor,
    video_v: torch.Tensor,
    tokens_per_frame: int,
    action_video_kv_window: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The action tower's own K/V window onto ONE layer's video self-
    attention K/V (``action_video_kv_window``-gated): the whole window under
    synchronous denoising, the first (observed) frame otherwise. Lives in
    exactly one place so the joint path, the K>1 split's prefill and the
    serving step all slice identically."""
    if action_video_kv_window == "first_frame":
        return video_k[:, :tokens_per_frame], video_v[:, :tokens_per_frame]
    if action_video_kv_window == "full_window":
        return video_k, video_v
    raise ValueError(
        f"`action_video_kv_window` must be one of {ACTION_VIDEO_KV_WINDOWS}, "
        f"got {action_video_kv_window!r}."
    )


def _video_block_step(
    video_block: nn.Module,
    video_x: torch.Tensor,
    video_ctx: MotVideoContext,
    layer_idx: int,
    text_kv: Optional[
        Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]
    ] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One DiT layer's video-tower half: self-attn + cross-attn + ffn.
    Returns ``(video_x_out, vk, vv)`` -- ``vk``/``vv`` are this layer's own
    post-RoPE self-attention key/value, BEFORE any action-tower windowing
    (``_select_action_video_kv_window`` does that in every caller). Always
    reached through ``video_block(x, step_fn=...)``, see the module
    docstring. Modulation and residual accumulation run in fp32 (bf16-
    overflow safety over many layers), matching ``wan_dit.seg_block_
    forward``'s convention.

    ``text_kv`` (``(k, v, bias, key_mask)``, un-RoPE'd ``[B, T, H*Dh]``
    text-tower columns, their additive attention bias and a ``[B, T]`` bool
    key mask (True = real token; ``None`` = all real) -- ``text_tower.py``'s
    ``MotTextTower.kv_for_video``): when given, the keys are RoPE'd at this
    window's first position and appended to the self-attention K/V under
    ``bias`` (masked-out columns get ``-inf``). ``None`` (the default, and
    the closed-edge state) leaves the computation exactly as it is without
    a text tower."""
    orig_video_dtype = video_x.dtype
    (
        v_shift_msa,
        v_scale_msa,
        v_gate_msa,
        v_shift_mlp,
        v_scale_mlp,
        v_gate_mlp,
    ) = split_modulation(video_block.modulation, video_ctx.t_mod)
    v_inp = modulated_norm(video_x, video_block.norm1, v_shift_msa, v_scale_msa)
    vq, vk, vv = video_block.self_attn.project_qkv(v_inp)
    # project_qkv returns a fresh contiguous V, not a view of the packed
    # linear output, so it is safe to return through this block's FSDP hook.
    content_key = vk
    vq, vk = _apply_self_attn_rope(vq, vk, video_ctx.freqs, video_block.num_heads)

    text_cols = None
    if text_kv is not None:
        tk, tv, text_bias, text_key_mask = text_kv
        # Text keys take the window's FIRST RoPE position (the observed
        # frame's anchor), so every video query sees them at a consistent
        # relative offset instead of an un-rotated key scrambled per query.
        cos_freqs, sin_freqs = video_ctx.freqs
        _assert_rope_freqs_fp32(cos_freqs, sin_freqs)
        num_text = tk.shape[1]
        cos_t = cos_freqs[:, :1].expand(-1, num_text, -1)
        sin_t = sin_freqs[:, :1].expand(-1, num_text, -1)
        tk = rearrange(tk.to(vk.dtype), "b s (n d) -> b s n d", n=video_block.num_heads)
        _, tk = rope_interleave(
            None, tk, cos_t, sin_t, out_shape=(tk.shape[0], num_text, vk.shape[-1])
        )
        text_cols = (tk, tv.to(vv.dtype), float(text_bias), text_key_mask)

    v_attn_out = _video_self_attention(
        vq,
        vk,
        vv,
        num_heads=video_block.num_heads,
        video_ctx=video_ctx,
        layer_idx=layer_idx,
        text_kv=text_cols,
    )
    v_o = video_block.self_attn.o(v_attn_out)
    if residual_norm_enabled():
        video_x, cross_normed = gated_residual_layer_norm(
            video_x, v_gate_msa, v_o, video_block.norm3
        )
    else:
        video_x = gated_residual(video_x, v_gate_msa, v_o)
        cross_normed = video_block.norm3(video_x)

    v_ca = video_block.cross_attn(
        cross_normed, video_ctx.context, img_seq_len=video_ctx.img_seq_len
    )
    if residual_norm_enabled():
        video_x, v_ffn_inp = residual_modulated_norm(
            video_x, v_ca, video_block.norm2, v_shift_mlp, v_scale_mlp
        )
    else:
        video_x = residual(video_x, v_ca)
        v_ffn_inp = modulated_norm(video_x, video_block.norm2, v_shift_mlp, v_scale_mlp)

    v_ffn_out = video_block.ffn(v_ffn_inp)
    video_x = gated_residual(video_x, v_gate_mlp, v_ffn_out)

    return video_x, content_key if video_ctx.export_content_keys else vk, vv


def _prepare_action_attention(action_block, action_x, action_ctx, *, content_query=False):
    modulation = split_modulation(action_block.modulation, action_ctx.t_mod)
    shift, scale = modulation[:2]
    inp = modulated_norm(action_x, action_block.norm1, shift, scale)
    query, key, value = action_block.self_attn.project_qkv(inp)
    raw_query = query
    query, key = _apply_self_attn_rope(
        query, key, action_ctx.freqs, action_block.num_heads
    )
    result = (query, key, value, modulation)
    return (*result, raw_query) if content_query else result


def _action_block_step(
    action_tower: ActionTower,
    action_block: nn.Module,
    action_x: torch.Tensor,
    action_ctx: MotActionContext,
    video_k_window: torch.Tensor,
    video_v_window: torch.Tensor,
    obs_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    prepared=None,
) -> torch.Tensor:
    """One DiT layer's action-tower half: self-attn (against the video K/V
    WINDOW, plus the visual-obs K/V route) + cross-attn + ffn.
    ``video_k_window``/``video_v_window`` are ALREADY windowed
    (``_select_action_video_kv_window``'s job). Always reached through
    ``action_block(x, step_fn=...)``, see the module docstring.

    ``obs_kv``: this layer's visual-obs ``(k, v)`` already projected through
    this block's own K/V path (``ActionTower.build_visual_obs_kv``). The obs
    K/V does not depend on the action tokens, so the K>1 split builds it
    ONCE per layer in the video prefill and hands it in here for every
    candidate; ``None`` (the joint path and serving) builds it from
    ``action_ctx.obs_tokens``."""
    orig_action_dtype = action_x.dtype
    if action_tower.uses_content_memory:
        if prepared is not None:
            raise ValueError("content_memory does not support a pre-rotated prepared query")
        aq, ak, av, modulation, aq_content = _prepare_action_attention(
            action_block, action_x, action_ctx, content_query=True)
    else:
        aq, ak, av, modulation = prepared or _prepare_action_attention(
            action_block, action_x, action_ctx)
    (
        a_shift_msa,
        a_scale_msa,
        a_gate_msa,
        a_shift_mlp,
        a_scale_mlp,
        a_gate_mlp,
    ) = modulation

    obs_k = obs_v = None
    if obs_kv is not None:
        obs_k, obs_v = obs_kv
    elif action_ctx.obs_tokens is not None:
        obs_k, obs_v = ActionTower.build_visual_obs_kv(
            block=action_block,
            action_obs_tokens=action_ctx.obs_tokens,
            rope_freqs=action_ctx.obs_rope_freqs,
        )

    if action_tower.uses_content_memory:
        if action_ctx.history_memory is None or obs_k is not None:
            raise ValueError("content_memory requires vision-only rolling memory")
        mixed_action = content_memory_attention(
            aq_content, aq, ak, av, video_k_window, video_v_window,
            num_heads=action_block.num_heads, mask=action_ctx.attention_mask)
    elif action_ctx.attention_mask is not None:
        mixed_action = flash_attention(
            aq,
            torch.cat((video_k_window, ak), 1),
            torch.cat((video_v_window, av), 1),
            action_block.num_heads,
            mask=action_ctx.attention_mask,
        )
    else:
        mixed_action = action_tower.chunk_routed_action_attention(
            q_action=aq,
            k_action=ak,
            v_action=av,
            video_keys=video_k_window,
            video_values=video_v_window,
            action_seq_len=action_ctx.action_seq_len,
            obs_keys=obs_k,
            obs_values=obs_v,
            clean_action_keys=None,
            clean_action_values=None,
            clean_action_ctx_mask=None,
            num_candidates=action_ctx.num_candidates,
            chunk_causal=action_ctx.chunk_causal,
            clean_seq_len=action_ctx.clean_seq_len,
            noisy_chunk_start=action_ctx.noisy_chunk_start,
        )
    a_o = action_block.self_attn.o(mixed_action)
    fuse_residual_norm = residual_norm_enabled()
    cross_attn = getattr(action_block, "cross_attn", None)
    if fuse_residual_norm and cross_attn is None:
        action_x, a_ffn_inp = gated_residual_modulated_norm(
            action_x, a_gate_msa, a_o, action_block.norm2, a_shift_mlp, a_scale_mlp
        )
    else:
        action_x = gated_residual(action_x, a_gate_msa, a_o)

    # A tower built with has_cross_attn=False has no cross_attn/norm3 on
    # its blocks (DiTBlock leaves the attributes unset): the block is
    # self-attention (with the video K/V route) + FFN only.
    if cross_attn is not None:
        normed_action = action_block.norm3(action_x)
        if action_ctx.proprio_context is not None:
            a_ca = action_tower.chunk_folded_proprio_cross_attention(
                cross_attn=cross_attn,
                x_normed=normed_action,
                context=action_ctx.context,
                proprio_context=action_ctx.proprio_context,
                num_candidates=action_ctx.num_candidates,
            )
        else:
            a_ca = cross_attn(normed_action, action_ctx.context)
        if fuse_residual_norm:
            action_x, a_ffn_inp = residual_modulated_norm(
                action_x, a_ca, action_block.norm2, a_shift_mlp, a_scale_mlp
            )
        else:
            action_x = residual(action_x, a_ca)
    elif action_ctx.proprio_context is not None:
        raise ValueError(
            "proprio_context was given but the action tower was built without "
            "cross-attention (has_cross_attn=False) -- nothing can attend to it; "
            "set model.mot_proprio_dim to null or model.mot_action_cross_attn to true."
        )

    if not fuse_residual_norm:
        a_ffn_inp = modulated_norm(action_x, action_block.norm2, a_shift_mlp, a_scale_mlp)
    a_ffn_out = action_block.ffn(a_ffn_inp)
    action_x = gated_residual(action_x, a_gate_mlp, a_ffn_out)

    return action_x


# ---------------------------------------------------------------------------
# Running a step INSIDE a block's own __call__
# ---------------------------------------------------------------------------


def _run_video_block(
    video_block: nn.Module,
    video_x: torch.Tensor,
    video_ctx: MotVideoContext,
    layer_idx: int,
    text_kv: Optional[
        Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]
    ] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_video_block_step`` through ``video_block.__call__`` (so the block's
    FSDP2/AC/other hooks fire). Returns ``(video_x, k, v)``."""

    def step(block: nn.Module, x: torch.Tensor):
        history_len = (
            video_ctx.history_kv[layer_idx][0].shape[1]
            if video_ctx.history_kv is not None else 0
        )
        shape_key = (
            history_len,
            video_ctx.video_attention_mask_mode,
            video_ctx.self_attention_mask is not None,
            text_kv is not None,
        )
        return _maybe_compile_block_step(
            _video_block_step, block, x, layer_idx, shape_key
        )(block, x, video_ctx, layer_idx, text_kv=text_kv)

    return video_block(video_x, step_fn=step)


def _run_action_block(
    action_tower: ActionTower,
    action_block: nn.Module,
    action_x: torch.Tensor,
    action_ctx: MotActionContext,
    video_k_window: torch.Tensor,
    video_v_window: torch.Tensor,
    obs_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    layer_idx: int = 0,
) -> torch.Tensor:
    """``_action_block_step`` through ``action_block.__call__``."""

    if action_ctx.history_memory is not None:
        hk, hv = action_ctx.history_memory.layers[layer_idx]
        video_k_window = torch.cat((video_k_window, hk), 1)
        video_v_window = torch.cat((video_v_window, hv), 1)

    def step(block: nn.Module, x: torch.Tensor):
        shape_key = (
            tuple(video_k_window.shape),
            obs_kv is not None,
            action_ctx.history_memory is not None,
        )
        return _maybe_compile_block_step(
            _action_block_step, block, x, layer_idx, shape_key
        )(
            action_tower,
            block,
            x,
            action_ctx,
            video_k_window,
            video_v_window,
            obs_kv=obs_kv,
        )

    return action_block(action_x, step_fn=step)


def _run_obs_kv_projection(
    action_block: nn.Module,
    obs_tokens: torch.Tensor,
    obs_rope_freqs: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``ActionTower.build_visual_obs_kv`` through ``action_block.__call__``
    -- the obs tokens ride in the ``x`` slot -- so the block's own K/V
    weights are unsharded by its own hook when the K>1 split builds the
    per-layer obs K/V cache."""

    def step(block: nn.Module, tokens: torch.Tensor):
        return ActionTower.build_visual_obs_kv(
            block=block, action_obs_tokens=tokens, rope_freqs=obs_rope_freqs
        )

    return action_block(obs_tokens, step_fn=step)


def _checkpoint_layer_enabled(dit, layer_idx: int, enabled: bool) -> bool:
    """Honor the distributed config's existing leading-layer recompute budget."""
    count = getattr(dit, "gradient_checkpoint_num_layers", None)
    return bool(enabled and (count is None or layer_idx < max(0, int(count))))


def _maybe_checkpoint(
    fn: Callable, *tensors: torch.Tensor, use_gc: bool, offload: bool
):
    """Run ``fn(*tensors)`` directly, or under non-reentrant activation
    checkpointing (optionally with CPU offload of the saved activations).
    The step closures inside ``fn`` re-enter the blocks' own ``__call__`` on
    recompute, so a checkpointed MoT layer recomputes exactly like a dense
    one -- there is no per-call state to reinstall."""
    if not use_gc:
        return fn(*tensors)
    from wall_x.model.core.ops.execution import native_ops_enabled, native_torch_ops
    kwargs = {}
    if native_ops_enabled():
        kwargs["context_fn"] = lambda: (native_torch_ops(), native_torch_ops())
    if offload:
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            return torch.utils.checkpoint.checkpoint(fn, *tensors, use_reentrant=False, **kwargs)
    return torch.utils.checkpoint.checkpoint(fn, *tensors, use_reentrant=False, **kwargs)


# ---------------------------------------------------------------------------
# History K/V prefill
# ---------------------------------------------------------------------------


def prefill_video_history_kv_cache(
    dit: WanModel,
    *,
    history_latents: torch.Tensor,
    history_temporal_position_ids: torch.Tensor,
    context: torch.Tensor,
    i2v_clip_feature: Optional[torch.Tensor] = None,
    history_self_attention_mask: torch.Tensor,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Encode a video history window through every ``dit`` block once (own
    self-attention only under ``history_self_attention_mask``, at timestep 0
    -- history is always clean/observed, never noisy) and return each
    layer's post-RoPE ``(k, v)``, ``[B, Shist, H*Dh]`` -- the prefix
    ``mot_wan_forward``'s main window reads via ``MotVideoContext.history_
    kv``. The same ``_video_block_step`` as the main window, with the
    history's own mask carried in ``MotVideoContext.self_attention_mask``.
    ``history_temporal_position_ids``: 1D ``[N]`` (shared across the batch --
    the default ``arange`` scheme) or 2D ``[B, N]`` (one rebased position per
    row -- ``event_zero_rope``, see ``build_video_window_rope_freqs``)."""
    from .i2v_conditioning import clean_history_condition, video_inputs
    condition = clean_history_condition(history_latents, i2v_clip_feature) if dit.has_image_input else None
    patch_input, video_context, img_seq_len = video_inputs(dit, history_latents, context, condition)
    x = dit.patchify(patch_input, None)
    f, h, w = x.shape[2:]
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
    freqs = build_video_window_rope_freqs(
        dit.freqs, history_temporal_position_ids, h, w
    )
    # dit.freqs is a plain tuple, never a registered buffer, so it can sit on
    # a different device than x.
    freqs = (freqs[0].to(x.device), freqs[1].to(x.device))

    zero_t = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
    t = dit.time_embedding(
        sinusoidal_embedding_1d(dit.freq_dim, zero_t, output_dtype=x.dtype)
    )
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    mask = history_self_attention_mask
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    video_ctx = MotVideoContext(
        freqs=freqs,
        context=video_context,
        img_seq_len=img_seq_len,
        t_mod=t_mod,
        tokens_per_frame=h * w,
        num_frames=f,
        self_attention_mask=mask,
    )

    _reset_seg_block_forwards(dit)
    kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx, block in enumerate(dit.blocks):
        x, k, v = _run_video_block(block, x, video_ctx, layer_idx)
        kv_cache.append((k, v))
    return kv_cache


def prefill_clean_obs_kv_cache(
    dit: WanModel,
    *,
    obs_latents_raw: torch.Tensor,
    obs_temporal_position_ids: torch.Tensor,
    context: torch.Tensor,
    i2v_clip_feature: Optional[torch.Tensor] = None,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """``model.mot_clean_obs_context``: a window's chunk-start observation
    frames (``obs_latents_raw`` ``[B, N, C, H, W]`` -- the SAME raw VAE
    latents the visual-obs K/V route projects, one per chunk in chunk
    order) run through every ``dit`` block once as a clean clip at timestep
    0, frame-causal (frame n's tokens read frames <= n only), and each
    layer's post-RoPE ``(k, v)`` is returned as ``[B, N, T, H*Dh]`` (T tokens
    per frame): the ``obs_kv_cache`` ``mot_wan_forward``/``mot_action_only_
    forward`` take in place of the raw latents, which ``ActionTower.chunk_
    routed_action_attention`` reads as the obs blocks under ``visual_obs_
    causal`` (chunk n reads blocks <= n). ``obs_temporal_position_ids``: each
    frame's window position (1D ``[N]``, the same ``action_obs_chunk_video_
    frame_indices`` the raw route tags its keys with), so the blocks carry
    the RoPE the window's own frames carry. The head output is never read
    -- this is conditioning, not prediction -- and the noisy window never
    reads these tokens, so a cache built once per chunk stays valid for the
    window's cached video K/V. ``prefill_video_history_kv_cache`` with a
    causal frame mask."""
    if obs_latents_raw.ndim != 5:
        raise ValueError(
            "`obs_latents_raw` must be 5D [B, N, C, H, W], got "
            f"{tuple(obs_latents_raw.shape)}."
        )
    latents = obs_latents_raw.transpose(1, 2).contiguous()  # [B, C, N, H, W]
    batch_size, num_frames = int(latents.shape[0]), int(latents.shape[2])
    tokens_per_frame = (int(latents.shape[3]) // dit.patch_size[1]) * (
        int(latents.shape[4]) // dit.patch_size[2]
    )
    frame_mask = torch.ones(
        num_frames, num_frames, dtype=torch.bool, device=latents.device
    ).tril()
    token_mask = frame_mask.repeat_interleave(tokens_per_frame, 0).repeat_interleave(
        tokens_per_frame, 1
    )
    kv_cache = prefill_video_history_kv_cache(
        dit,
        history_latents=latents,
        history_temporal_position_ids=obs_temporal_position_ids,
        context=context,
        i2v_clip_feature=i2v_clip_feature,
        history_self_attention_mask=token_mask[None, None],
    )
    return [
        (
            k.view(batch_size, num_frames, tokens_per_frame, k.shape[-1]),
            v.view(batch_size, num_frames, tokens_per_frame, v.shape[-1]),
        )
        for k, v in kv_cache
    ]


def _validate_obs_kv_cache(
    dit: WanModel,
    obs_kv_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]],
    action_obs_latents_raw: Optional[torch.Tensor],
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor],
) -> None:
    """``obs_kv_cache`` REPLACES ``action_obs_latents_raw``/``action_obs_
    chunk_video_frame_indices``: one or the other, never both -- the cache
    is exactly what those two would have been projected into, so accepting
    both would silently let a stale cache shadow fresh latents."""
    if obs_kv_cache is None:
        return
    if (
        action_obs_latents_raw is not None
        or action_obs_chunk_video_frame_indices is not None
    ):
        raise ValueError(
            "`obs_kv_cache` replaces `action_obs_latents_raw`/"
            "`action_obs_chunk_video_frame_indices` -- pass one or the "
            "other, not both."
        )
    if len(obs_kv_cache) != len(dit.blocks):
        raise ValueError(
            f"`obs_kv_cache` has {len(obs_kv_cache)} layers, `dit` has "
            f"{len(dit.blocks)}; one (obs_k, obs_v) pair per layer is "
            "required (from `mot_prefill_video_tokens_and_editor_cache` or "
            "`prefill_clean_obs_kv_cache`)."
        )


# ---------------------------------------------------------------------------
# Joint forward
# ---------------------------------------------------------------------------


def mot_block_forward(
    *,
    video_block: nn.Module,
    video_x: torch.Tensor,
    video_ctx: MotVideoContext,
    action_tower: ActionTower,
    action_block: nn.Module,
    action_x: torch.Tensor,
    action_ctx: MotActionContext,
    layer_idx: int = 0,
    text_kv: Optional[
        Tuple[torch.Tensor, torch.Tensor, float, Optional[torch.Tensor]]
    ] = None,
    obs_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One DiT layer, both towers: the video half through
    ``video_block.__call__``, then the action half through
    ``action_block.__call__`` against this layer's just-computed video K/V
    (windowed per ``action_ctx.action_video_kv_window``) plus the visual-obs
    K/V route -- projected here from ``action_ctx.obs_tokens``, or given
    precomputed as ``obs_kv`` (see ``_action_block_step``). The video block
    never reads the action tower. ``text_kv``: the text tower's columns for
    the video half (see ``_video_block_step``); the action half does not
    read the text tower."""
    if isinstance(video_block, MoTJointBlock):
        def joint_step(joint, vx, ax):
            vx, vk, vv = _video_block_step(
                joint.video, vx, video_ctx, layer_idx, text_kv=text_kv
            )
            video_k_window, video_v_window = _select_action_video_kv_window(
                vk, vv, video_ctx.tokens_per_frame, action_ctx.action_video_kv_window
            )
            if action_ctx.history_memory is not None:
                hk, hv = action_ctx.history_memory.layers[layer_idx]
                video_k_window = torch.cat((video_k_window, hk), 1)
                video_v_window = torch.cat((video_v_window, hv), 1)
            ax = _action_block_step(
                action_tower,
                joint.action,
                ax,
                action_ctx,
                video_k_window,
                video_v_window,
                obs_kv=obs_kv,
            )
            return vx, ax, vk, vv

        video_x, action_x, _, _ = video_block(
            video_x, action_x, step_fn=joint_step
        )
        return video_x, action_x

    video_x, vk, vv = _run_video_block(
        video_block, video_x, video_ctx, layer_idx, text_kv=text_kv
    )
    video_k_window, video_v_window = _select_action_video_kv_window(
        vk, vv, video_ctx.tokens_per_frame, action_ctx.action_video_kv_window
    )
    action_x = _run_action_block(
        action_tower,
        action_block,
        action_x,
        action_ctx,
        video_k_window,
        video_v_window,
        obs_kv=obs_kv,
        layer_idx=layer_idx,
    )
    return video_x, action_x


def _build_mot_video_context(
    dit: WanModel,
    *,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    i2v_condition: Optional[Dict[str, torch.Tensor]] = None,
    action_video_kv_window: Optional[str] = None,
    video_attention_mask_mode: str = "bidirectional",
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    history_video_kv_cache: Optional[
        Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    history_video_attention_mask: Optional[torch.Tensor] = None,
    video_clean_prefix_mask: Optional[torch.Tensor] = None,
) -> Tuple[MotVideoContext, torch.Tensor, torch.Tensor, int, int, int]:
    """Video-tower preamble shared by the joint ``mot_wan_forward``, the K>1
    split's video-only prefill and the serving video step: validates the
    video-side args, patchifies ``latents``, builds this window's RoPE table
    (continuing from ``history_video_kv_cache``'s own anchor when given) and
    per-token/per-sample time modulation (the I2V first-frame-at-timestep-0
    convention, when ``dit.seperated_timestep and dit.fuse_vae_embedding_in_
    latents``). One code path so every caller builds the IDENTICAL video
    conditioning. ``action_video_kv_window`` is validated when given (the
    video-only serving step has none).

    Returns ``(video_ctx, video_x, t, f, h, w)`` -- ``t`` is the un-
    modulated time embedding ``dit.head`` needs at the end of the block
    loop; ``f, h, w`` are the patchified grid the caller needs for
    ``return_block_features``/``dit.unpatchify``.
    """
    if (
        action_video_kv_window is not None
        and action_video_kv_window not in ACTION_VIDEO_KV_WINDOWS
    ):
        raise ValueError(
            f"`action_video_kv_window` must be one of {ACTION_VIDEO_KV_WINDOWS}, "
            f"got {action_video_kv_window!r}."
        )
    if video_attention_mask_mode not in VIDEO_ATTENTION_MASK_MODES:
        raise ValueError(
            f"`video_attention_mask_mode` must be one of "
            f"{sorted(VIDEO_ATTENTION_MASK_MODES)}, got {video_attention_mask_mode!r}."
        )
    if (history_video_kv_cache is None) != (history_video_attention_mask is None):
        raise ValueError(
            "`history_video_kv_cache` and `history_video_attention_mask` must "
            "be provided together."
        )
    if history_video_kv_cache is not None and main_video_temporal_position_ids is None:
        raise ValueError(
            "`main_video_temporal_position_ids` is required alongside "
            "`history_video_kv_cache` (the window's RoPE base point must "
            "continue from wherever the history prefix was itself anchored)."
        )
    from .i2v_conditioning import video_inputs

    patch_input, video_context, img_seq_len = video_inputs(dit, latents, context, i2v_condition)
    x = dit.patchify(patch_input, None)
    f, h, w = x.shape[2:]
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

    main_temporal_ids = (
        main_video_temporal_position_ids
        if main_video_temporal_position_ids is not None
        else torch.arange(f, device=x.device)
    )
    cos_freqs, sin_freqs = build_video_window_rope_freqs(
        dit.freqs, main_temporal_ids, h, w
    )
    cos_freqs, sin_freqs = cos_freqs.to(x.device), sin_freqs.to(x.device)
    video_freqs = (cos_freqs, sin_freqs)

    # MoT pins the observed anchor for both TI2V-5B and Wan2.1 I2V. Keep
    # its t=0 modulation explicit for I2V too: recovery batches carry a
    # prefix mask, while ordinary serving does not. Both must agree.
    # The window's first latent frame is the clean observed
    # anchor and is embedded at timestep 0 regardless of `timestep`, via a
    # per-token `t_mod`/`t` -- `split_modulation`/`Head.forward` already
    # support both the per-sample and per-token shapes.
    i2v_cond = bool(
        (getattr(dit, "seperated_timestep", False)
         and getattr(dit, "fuse_vae_embedding_in_latents", False))
        or dit.has_image_input
    )
    if i2v_cond or video_clean_prefix_mask is not None:
        sin_t = sinusoidal_embedding_1d(
            dit.freq_dim, timestep, output_dtype=latents.dtype
        )
        sin_t0 = sinusoidal_embedding_1d(
            dit.freq_dim, torch.zeros_like(timestep), output_dtype=latents.dtype
        )
        t_win = dit.time_embedding(sin_t)  # [B, dim]
        t0 = dit.time_embedding(sin_t0)  # [B, dim]
        t_mod_win = dit.time_projection(t_win).unflatten(1, (6, dit.dim))  # [B, 6, dim]
        t_mod0 = dit.time_projection(t0).unflatten(1, (6, dit.dim))
        hw = h * w
        t_per_frame = t_win.unsqueeze(1).expand(-1, f, -1).clone()  # [B, f, dim]
        t_per_frame[:, 0] = t0
        t_mod_per_frame = (
            t_mod_win.unsqueeze(1).expand(-1, f, -1, -1).clone()
        )  # [B,f,6,dim]
        t_mod_per_frame[:, 0] = t_mod0
        if video_clean_prefix_mask is not None:
            clean = video_clean_prefix_mask.to(device=x.device, dtype=torch.bool)
            if tuple(clean.shape) != (x.shape[0], f):
                raise ValueError("video_clean_prefix_mask must match patchified [B, F]")
            t_per_frame = torch.where(clean[:, :, None], t0[:, None], t_per_frame)
            t_mod_per_frame = torch.where(
                clean[:, :, None, None], t_mod0[:, None], t_mod_per_frame
            )
        t = t_per_frame.repeat_interleave(hw, dim=1)  # [B, f*h*w, dim]
        video_t_mod = t_mod_per_frame.repeat_interleave(hw, dim=1)  # [B, f*h*w, 6, dim]
    else:
        t = dit.time_embedding(
            sinusoidal_embedding_1d(dit.freq_dim, timestep, output_dtype=latents.dtype)
        )
        video_t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    recovery_self_mask = None
    if video_clean_prefix_mask is not None:
        from .recovery_prefix import prefix_attention_mask

        if video_attention_mask_mode != "first_frame_causal":
            raise ValueError(
                "recovery clean prefix requires first_frame_causal video attention"
            )
        recovery_self_mask = prefix_attention_mask(
            video_clean_prefix_mask.bool(), h * w
        )
        if history_video_attention_mask is not None:
            history_video_attention_mask = history_video_attention_mask.clone()
            history_video_attention_mask[..., -(f * h * w) :] &= (
                recovery_self_mask[:, None]
                if history_video_attention_mask.ndim == 4
                else recovery_self_mask
            )
            recovery_self_mask = None

    history_prefix_all_valid, history_valid_indices = _history_prefix_fast_metadata(
        history_video_attention_mask, history_video_kv_cache
    )

    video_ctx = MotVideoContext(
        freqs=video_freqs,
        context=video_context,
        img_seq_len=img_seq_len,
        t_mod=video_t_mod,
        tokens_per_frame=h * w,
        num_frames=f,
        video_attention_mask_mode=video_attention_mask_mode,
        history_kv=history_video_kv_cache,
        history_attention_mask=history_video_attention_mask,
        history_prefix_all_valid=history_prefix_all_valid,
        history_valid_indices=history_valid_indices,
        self_attention_mask=recovery_self_mask,
    )
    return video_ctx, x, t, f, h, w


def _build_action_obs_tokens(
    dit: WanModel,
    action_tower: ActionTower,
    action_obs_latents_raw: torch.Tensor,
    action_obs_chunk_video_frame_indices: torch.Tensor,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Embed the per-chunk visual-obs latents into action-tower tokens and
    build their video-RoPE tag -- the candidate-independent half of the obs
    K/V route, shared by ``_build_mot_action_context`` (joint path, serving)
    and the K>1 split's video prefill (which then projects these tokens
    through each layer's own K/V ONCE, see ``mot_prefill_video_tokens_and_
    editor_cache``).
    """
    patch_h, patch_w = dit.patch_size[1], dit.patch_size[2]
    action_obs_tokens, _ = action_tower.embed_visual_obs_tokens(
        action_obs_latents_raw, patch_h=patch_h, patch_w=patch_w
    )
    grid_h = action_obs_latents_raw.shape[3] // patch_h
    grid_w = action_obs_latents_raw.shape[4] // patch_w
    action_obs_rope_freqs = build_action_obs_rope_freqs(
        dit.freqs, action_obs_chunk_video_frame_indices, grid_h, grid_w
    )
    # dit.freqs lives wherever it was built, not necessarily
    # action_obs_tokens.device -- same move as the main window's own
    # cos_freqs/sin_freqs, in `_build_mot_video_context`.
    action_obs_rope_freqs = (
        action_obs_rope_freqs[0].to(action_obs_tokens.device),
        action_obs_rope_freqs[1].to(action_obs_tokens.device),
    )
    return action_obs_tokens, action_obs_rope_freqs


def _build_mot_action_context(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    action_tokens: torch.Tensor,
    action_timestep: torch.Tensor,
    action_text_context: torch.Tensor,
    action_video_kv_window: str,
    noisy_action_position_offset: int = 0,
    action_obs_latents_raw: Optional[torch.Tensor] = None,
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor] = None,
    action_proprio_context: Optional[torch.Tensor] = None,
    action_proprio_mask: Optional[torch.Tensor] = None,
    action_proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    num_candidates: int = 1,
    action_clean_prefix: Optional[torch.Tensor] = None,
    action_chunk_causal: bool = False,
    action_memory=None,
    action_rope_anchor: Optional[int] = None,
) -> Tuple[MotActionContext, torch.Tensor, Dict[str, Any]]:
    """Action-tower preamble shared by the joint ``mot_wan_forward``, the K>1
    split's action-only forward and the serving action step: validates the
    action-side args, encodes ``action_tokens`` (``ActionTower.pre_forward``),
    projects proprioception/visual-obs onto the action tower's own K/V
    space, and applies ``action_branch_embedding``.

    ``num_candidates`` (K, default 1): the min-over-K candidate fold.
    ``action_tokens`` is then ``[B, K, T, action_dim]`` -- K noise candidates
    of each sample -- and the returned ``action_x`` is ``[B, K*T, hidden]``,
    the candidates laid along the sequence axis as ``[candidate, chunk,
    token]``. Everything positional (RoPE, per-token time modulation, the
    per-chunk proprio rows) is tiled K times so candidate k sees exactly
    what it would see alone; the per-sample video/obs K/V is left as-is and
    shared through the attention mask (``ActionTower.chunk_routed_action_
    attention``). ``action_timestep`` keeps its per-sample shape (``[B]``,
    ``[B, num_chunks]`` or ``[B, T]``): every candidate of a sample is
    ranked at that sample's own timestep. Only ``pre_forward`` sees a
    batch-folded ``[B*K, T, ...]`` view (so its own shape checks and the RoPE
    slice stay per-candidate); ``context`` is projected once per sample.

    Returns ``(action_ctx, action_x, action_pre)`` -- ``action_pre`` is
    threaded through unchanged to ``ActionTower.post_forward`` at the end of
    the block loop.
    """
    if action_tower.uses_content_memory:
        if (action_memory is None or action_clean_prefix is not None
                or getattr(action_memory.memory, "key_mode", None) != "content"):
            raise ValueError("content_memory requires content-key rolling memory without clean actions")
    elif action_memory is not None and getattr(action_memory.memory, "key_mode", "rotated") != "rotated":
        raise ValueError("rotated action attention cannot read content-key memory")
    if action_memory is not None:
        if (
            action_clean_prefix is not None
            or action_obs_latents_raw is not None
            or action_proprio_context is not None
        ):
            raise ValueError(
                "joint history replaces separate action/observation conditioning"
            )
        if not action_tower.uses_video_lattice_rope:
            # the tower's own table continues after the history rows; on the
            # video lattice the window step IS the position (anchor + step /
            # chunk), history steps are negative, nothing to offset.
            noisy_action_position_offset += action_memory.memory.action_position_origin
    if action_tower.uses_video_lattice_rope and action_rope_anchor is None:
        raise ValueError(
            "action_tower.rope_mode='video_lattice' requires action_rope_anchor "
            "(main_video_temporal_position_ids[0], the current frame's video RoPE "
            "position) at every action-context call"
        )
    if num_candidates < 1:
        raise ValueError(f"`num_candidates` must be >= 1, got {num_candidates}.")
    if num_candidates > 1:
        if action_tokens.ndim != 4 or action_tokens.shape[1] != num_candidates:
            raise ValueError(
                "`action_tokens` must be [B, K, T, action_dim] with K == "
                f"num_candidates ({num_candidates}), got {tuple(action_tokens.shape)}."
            )
        batch_size, _, horizon, action_dim = action_tokens.shape
        action_tokens = action_tokens.reshape(
            batch_size * num_candidates, horizon, action_dim
        )
        if action_timestep.ndim == 0 or action_timestep.shape[0] != batch_size:
            raise ValueError(
                "`action_timestep` must be per-sample ([B], [B, num_chunks] or "
                f"[B, T], B={batch_size}) under the candidate fold, got "
                f"{tuple(action_timestep.shape)}."
            )
        action_timestep = action_timestep.repeat_interleave(num_candidates, dim=0)
        if action_proprio_context is not None and action_proprio_context.ndim == 3:
            # 3D rows [B, N, D]: chunk n of every candidate reads the sample's
            # own proprio row n, so tile along the chunk axis -- matching
            # `chunk_folded_proprio_cross_attention`'s fold of the
            # [candidate, chunk, token] sequence into K*N groups. 4D rows
            # [B, N, T, D] are NOT tiled: that method folds the candidates
            # into the query axis instead and reads each chunk's T keys once
            # (`num_candidates` below), which matters when T is large.
            action_proprio_context = action_proprio_context.repeat(1, num_candidates, 1)
            if action_proprio_mask is not None:
                action_proprio_mask = action_proprio_mask.repeat(1, num_candidates)
    if (action_obs_latents_raw is None) != (
        action_obs_chunk_video_frame_indices is None
    ):
        raise ValueError(
            "`action_obs_latents_raw` and `action_obs_chunk_video_frame_indices` "
            "must be provided together."
        )
    if action_proprio_mask is not None:
        if action_proprio_context is None:
            raise ValueError(
                "`action_proprio_mask` given without `action_proprio_context`."
            )
        if not bool(action_proprio_mask.all()):
            raise ValueError(
                "`action_proprio_mask` must be all-True: this port's proprio "
                "route is unconditional, like the visual-obs K/V route above -- "
                "chunk-folded cross-attention has no per-token masking "
                "capability (vga's `CrossAttention` takes none)."
            )
    if action_branch_embedding is not None and tuple(action_branch_embedding.shape) != (
        2,
        action_tower.hidden_dim,
    ):
        raise ValueError(
            "`action_branch_embedding` must be [2, action_tower.hidden_dim] = "
            f"(2, {action_tower.hidden_dim}), got {tuple(action_branch_embedding.shape)}."
        )

    action_pre = action_tower.pre_forward(
        action_tokens=action_tokens,
        timestep=action_timestep,
        context=action_text_context,
        noisy_position_offset=noisy_action_position_offset,
        rope_time_anchor=action_rope_anchor,
    )
    # Same `text_embedding` call `action_pre["context"]` above already went
    # through, applied to `action_proprio_context` too (token-wise Linears
    # make "project-then-concat" and "concat-then-project" identical, so a
    # single shared projection over the merged [text, obs/proprio] context
    # is equivalent to projecting each piece separately).
    if action_proprio_context is not None and action_tower.text_embedding is None:
        raise ValueError(
            "action_proprio_context was given but the action tower was built without "
            "cross-attention (has_cross_attn=False, no text_embedding) -- nothing can "
            "attend to it; set model.mot_proprio_dim to null or model.mot_action_cross_attn "
            "to true."
        )
    action_proprio_embedded = (
        None
        if action_proprio_context is None
        else action_tower.text_embedding(action_proprio_context)
    )

    action_obs_tokens = None
    action_obs_rope_freqs = None
    if action_obs_latents_raw is not None:
        action_obs_tokens, action_obs_rope_freqs = _build_action_obs_tokens(
            dit,
            action_tower,
            action_obs_latents_raw,
            action_obs_chunk_video_frame_indices,
        )

    action_x = action_pre["tokens"]
    if action_proprio_add is not None:
        # `model.mot_proprio_route: token_add`: every NOISY action token of a
        # chunk gets that chunk's start-proprio embedding ([B, chunks, hidden],
        # already zero where the row has no proprio or the dropout hit). Rows
        # are [B*K, T, H] here, candidate k of sample b at b*K + k, so tile K.
        chunk = int(action_tower.action_chunk_size)
        add = action_proprio_add.to(device=action_x.device, dtype=action_x.dtype)
        if add.ndim != 3 or add.shape[1] * chunk != action_x.shape[1] or add.shape[-1] != action_x.shape[-1]:
            raise ValueError(
                "`action_proprio_add` must be [B, noisy_chunks, action_hidden] for "
                f"{action_x.shape[1] // chunk} noisy chunk(s) of width {action_x.shape[-1]}, "
                f"got {tuple(add.shape)}."
            )
        add = add.repeat_interleave(chunk, dim=1)
        if add.shape[0] != action_x.shape[0]:
            if add.shape[0] * num_candidates != action_x.shape[0]:
                raise ValueError(
                    f"`action_proprio_add` batch {add.shape[0]} does not match the action "
                    f"rows {action_x.shape[0]} (num_candidates={num_candidates})."
                )
            add = add.repeat_interleave(num_candidates, dim=0)
        action_x = action_x + add
    freqs = action_pre["freqs"]
    t_mod = action_pre["t_mod"]
    if num_candidates > 1:
        if action_pre["self_attn_mask"] is not None:
            raise ValueError(
                "The candidate fold does not support a clean-prefix action "
                "self-attention mask."
            )
        # [B*K, T, ...] -> [B, K*T, ...]: candidates along the sequence axis.
        horizon = int(action_x.shape[1])
        action_x = action_x.reshape(
            batch_size, num_candidates * horizon, action_x.shape[-1]
        )
        t_mod = t_mod.reshape(batch_size, num_candidates * horizon, *t_mod.shape[2:])
        # RoPE: candidate k's tokens carry positions offset..offset+T-1, the
        # same as they would alone -- the [1, T, d] tables tile K times.
        freqs = (
            freqs[0].repeat(1, num_candidates, 1),
            freqs[1].repeat(1, num_candidates, 1),
        )
    batch_size = int(action_x.shape[0])
    noisy_seq_len = int(action_x.shape[1])
    clean_seq_len = 0
    # The window chunk index of the first noisy chunk: 0 for a whole window,
    # n for a served chunk n (`noisy_action_position_offset` = n * chunk).
    # Read by the chunk-causal mask and by the causal visual-obs blocks
    # (`ActionTower.visual_obs_causal`).
    chunk_size = int(action_tower.action_chunk_size)
    noisy_chunk_start = noisy_action_position_offset // chunk_size
    if action_clean_prefix is not None and not action_chunk_causal:
        raise ValueError("`action_clean_prefix` requires `action_chunk_causal=True`.")
    if action_chunk_causal:
        if action_proprio_embedded is not None:
            raise ValueError(
                "the chunk-causal action tower does not take proprio cross-attention "
                "context (set model.mot_proprio_dim to null)."
            )
        if action_clean_prefix is not None:
            if (
                action_clean_prefix.ndim != 3
                or action_clean_prefix.shape[0] != batch_size
            ):
                raise ValueError(
                    "`action_clean_prefix` must be [B, L_clean, action_dim], got "
                    f"{tuple(action_clean_prefix.shape)}."
                )
            clean_seq_len = int(action_clean_prefix.shape[1])
            if (
                clean_seq_len % chunk_size != 0
                or clean_seq_len // chunk_size < noisy_chunk_start
            ):
                raise ValueError(
                    f"`action_clean_prefix` length {clean_seq_len} must be a whole number of "
                    f"chunks covering chunks 0..{noisy_chunk_start - 1} (chunk_size={chunk_size})."
                )
        if clean_seq_len > 0:
            # The clean prefix runs through the tower at timestep 0, at the
            # RoPE positions of the steps it holds (the positions the noisy
            # tokens of those chunks carry).
            clean_tokens = action_tower.action_encoder(
                action_clean_prefix.to(dtype=action_x.dtype)
            )
            clean_t_mod = action_tower._time_modulation(
                torch.zeros(
                    batch_size,
                    clean_seq_len,
                    device=action_x.device,
                    dtype=action_timestep.dtype,
                ),
                batch_size=batch_size,
                seq_len=clean_seq_len,
            )
            if t_mod.dim() == 3:
                t_mod = t_mod[:, None].expand(
                    batch_size, noisy_seq_len, *t_mod.shape[1:]
                )
            t_mod = torch.cat([clean_t_mod.to(dtype=t_mod.dtype), t_mod], dim=1)
            if action_tower.uses_video_lattice_rope:
                # the clean prefix is the same window, teacher-forced: steps
                # 0..L_clean-1 at anchor + k / chunk_size
                clean_cos, clean_sin = action_tower.video_lattice_rope_freqs(
                    torch.arange(clean_seq_len, device=action_x.device),
                    anchor=int(action_rope_anchor),
                    device=action_x.device,
                )
            else:
                cos_all, sin_all = action_tower.freqs
                clean_cos = cos_all[:clean_seq_len].view(1, clean_seq_len, -1)
                clean_sin = sin_all[:clean_seq_len].view(1, clean_seq_len, -1)
            freqs = (
                torch.cat([clean_cos.to(freqs[0].device), freqs[0]], dim=1),
                torch.cat([clean_sin.to(freqs[1].device), freqs[1]], dim=1),
            )
            action_x = torch.cat([clean_tokens, action_x], dim=1)
            action_pre["meta"]["clean_seq_len"] = clean_seq_len
    action_ctx = MotActionContext(
        freqs=freqs,
        context=action_pre["context"],
        t_mod=t_mod,
        action_seq_len=noisy_seq_len,
        action_video_kv_window=action_video_kv_window,
        attention_mask=(
            action_memory.attention_mask(num_candidates)
            if action_memory is not None
            else None
        ),
        history_memory=(action_memory.memory if action_memory is not None else None),
        obs_tokens=action_obs_tokens,
        obs_rope_freqs=action_obs_rope_freqs,
        proprio_context=action_proprio_embedded,
        num_candidates=num_candidates,
        chunk_causal=action_chunk_causal,
        clean_seq_len=clean_seq_len,
        noisy_chunk_start=noisy_chunk_start,
    )
    if action_branch_embedding is not None:
        # Only row 1 is live -- row 0 is a dead row, kept only for
        # checkpoint shape compatibility (see mot_wan_forward's docstring).
        action_x = action_x + action_branch_embedding[1].to(
            device=action_x.device, dtype=action_x.dtype
        ).view(1, 1, -1)
    return action_ctx, action_x, action_pre


def action_rope_anchor_from_window_ids(
    action_tower: ActionTower, main_video_temporal_position_ids: Optional[torch.Tensor]
) -> Optional[int]:
    """The current frame's video RoPE position (window latent 0) when the
    action tower rotates on the video lattice, else ``None``. ``None``
    window ids under ``video_lattice`` is an error: the caller must have
    resolved the event-zero anchor (``mot_history_and_window_position_ids``)."""
    if not action_tower.uses_video_lattice_rope:
        return None
    if main_video_temporal_position_ids is None:
        raise ValueError(
            "action_tower.rope_mode='video_lattice' needs main_video_temporal_position_ids "
            "(event_zero_rope) to anchor the action tokens on the video lattice"
        )
    ids = torch.as_tensor(main_video_temporal_position_ids)
    return int(ids.reshape(-1)[0].item())


def _validate_mot_cross_tower_shapes(dit: WanModel, action_tower: ActionTower) -> None:
    """Depth/head-geometry checks shared by every MoT entry point that loops
    ``zip(dit.blocks, action_tower.blocks)``."""
    if len(action_tower.blocks) != len(dit.blocks):
        raise ValueError(
            f"`action_tower` has {len(action_tower.blocks)} blocks, `dit` has "
            f"{len(dit.blocks)}; MoT requires matching depth."
        )
    video_num_heads = dit.blocks[0].num_heads
    video_head_dim = dit.blocks[0].head_dim
    if action_tower.num_heads != video_num_heads:
        raise ValueError(
            f"`action_tower.num_heads` ({action_tower.num_heads}) != `dit`'s "
            f"({video_num_heads}); MoT requires matching head count -- the "
            "action tower's own hidden_dim/ffn_dim may differ from the video "
            "tower's, but num_heads/attn_head_dim must match for cross-tower "
            "K/V concatenation to be well-defined."
        )
    if action_tower.attn_head_dim != video_head_dim:
        raise ValueError(
            f"`action_tower.attn_head_dim` ({action_tower.attn_head_dim}) != "
            f"`dit`'s head_dim ({video_head_dim}); MoT requires matching "
            "attn_head_dim for cross-tower K/V concatenation to be "
            "well-defined."
        )


def mot_wan_forward(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    i2v_condition: Optional[Dict[str, torch.Tensor]] = None,
    action_tokens: torch.Tensor,
    action_timestep: torch.Tensor,
    action_text_context: torch.Tensor,
    action_video_kv_window: str = "first_frame",
    video_attention_mask_mode: str = "bidirectional",
    noisy_action_position_offset: int = 0,
    action_obs_latents_raw: Optional[torch.Tensor] = None,
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor] = None,
    action_proprio_context: Optional[torch.Tensor] = None,
    action_proprio_mask: Optional[torch.Tensor] = None,
    action_proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    action_clean_prefix: Optional[torch.Tensor] = None,
    action_chunk_causal: bool = False,
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    history_video_kv_cache: Optional[
        Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    history_video_attention_mask: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    return_block_features: bool = False,
    text_tower: Optional[MotTextTower] = None,
    text_state: Optional[MotTextState] = None,
    obs_kv_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    video_clean_prefix_mask: Optional[torch.Tensor] = None,
    action_memory=None,
) -> Dict[str, Any]:
    """MoT joint video+action forward (free function, no class swap --
    ``dit`` stays a plain ``WanModel``). Single view, no CLIP/VACE/reference-
    latents/multi-view, no teacher-forced clean action prefix;
    the visual-obs K/V route is applied whenever ``action_obs_latents_raw`` is
    given, unconditionally (never config-gated), and likewise proprioception
    via ``action_proprio_context`` -- through the action tower's cross-
    attention (chunk-folded), not the K/V route ``action_obs_latents_raw``
    feeds. ``action_proprio_context`` is at the SAME (pre-``text_embedding``)
    width as ``action_text_context``: the model-level ``proprio_encoder`` runs
    upstream of this function and produces exactly that width, and this
    tower's own ``text_embedding`` is applied to it here.

    ``action_branch_embedding``, when given: ``[2, action_tower.hidden_dim]``,
    row 1 added to every action token before the block loop (row 0 is
    unused, kept only so the shape matches the checkpoint this warm-starts
    from). Unconditional like the routes above; `None` (default) is the
    no-op path.

    ``obs_kv_cache``: per-layer precomputed obs blocks ``[B, N, L_obs, D]``
    (``prefill_clean_obs_kv_cache``) in place of ``action_obs_latents_raw``
    /``action_obs_chunk_video_frame_indices`` -- one or the other, never
    both (``_validate_obs_kv_cache``).

    ``main_video_temporal_position_ids`` (1D ``[f]``, one entry per latent
    frame, shared across the batch in every current caller) anchors the
    window's own RoPE at explicit absolute positions -- required together
    with ``history_video_kv_cache`` (translation invariance: once history
    exists, the window's base point must match the position the history
    prefix was itself built at); `None` keeps the contiguous ``0:f`` default.
    ``history_video_kv_cache``/``history_video_attention_mask`` (from
    ``prefill_video_history_kv_cache`` and ``wall_x.model.vga.mot.history``)
    are the window's history K/V prefix and the mask it reads that prefix
    under -- given together or not at all. When ``dit.seperated_timestep and
    dit.fuse_vae_embedding_in_latents`` (this backbone's I2V convention, also
    used by ``seg_wan_forward``), the window's OWN first latent frame is
    embedded at timestep 0 (the clean observed anchor) regardless of
    ``timestep`` -- train/serve must restore that frame's clean value and
    exclude it from the video loss, exactly as ``seg_wan_forward``'s callers
    already do.

    ``text_tower``/``text_state`` (given together or not at all, see
    ``text_tower.py``): the event-caption text tower rides along the same
    layer loop -- at each video layer the text tower's mapped layer (if
    any) contributes K/V columns to the video self-attention under its
    hold/ramp bias, and reads this layer's INPUT video hidden state as its
    own K/V (Jacobi order, no serial dependency inside a layer). The
    action tower never reads the text tower. Adds ``"text_logits"``
    (``[B, canvas_len, vocab]``) to the result.

    Returns ``{"video_output", "action_output"}`` plus ``"block_features"``
    when requested.
    """
    if os.environ.get("WALLX_MOT_COMPILE_CUDAGRAPHS", "0").lower() in (
        "1", "true", "on"
    ):
        torch.compiler.cudagraph_mark_step_begin()
    _validate_mot_cross_tower_shapes(dit, action_tower)
    _validate_text_tower_args(text_tower, text_state)
    _validate_obs_kv_cache(
        dit, obs_kv_cache, action_obs_latents_raw, action_obs_chunk_video_frame_indices
    )
    video_ctx, x, t, f, h, w = _build_mot_video_context(
        dit,
        latents=latents,
        timestep=timestep,
        context=context,
        i2v_condition=i2v_condition,
        action_video_kv_window=action_video_kv_window,
        video_attention_mask_mode=video_attention_mask_mode,
        main_video_temporal_position_ids=main_video_temporal_position_ids,
        history_video_kv_cache=history_video_kv_cache,
        history_video_attention_mask=history_video_attention_mask,
        video_clean_prefix_mask=video_clean_prefix_mask,
    )
    video_ctx = replace(video_ctx, export_content_keys=action_tower.uses_content_memory)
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
        action_rope_anchor=action_rope_anchor_from_window_ids(
            action_tower, main_video_temporal_position_ids
        ),
    )

    _reset_seg_block_forwards(dit)
    use_gc = bool(dit.training and use_gradient_checkpointing)
    video_x = x
    block_features = [] if return_block_features else None
    text_x = (text_tower.initial_joint_hidden(text_state, x, h * w, dit.patch_size[0])
              if text_state is not None else None)

    for layer_idx, (video_block, action_block) in enumerate(
        zip(dit.blocks, action_tower.blocks)
    ):

        obs_kv = obs_kv_cache[layer_idx] if obs_kv_cache is not None else None

        def _run_layer(
            vx, ax, _vb=video_block, _ab=action_block, _i=layer_idx, _obs=obs_kv
        ):
            return mot_block_forward(
                video_block=_vb,
                video_x=vx,
                video_ctx=video_ctx,
                action_tower=action_tower,
                action_block=_ab,
                action_x=ax,
                action_ctx=action_ctx,
                layer_idx=_i,
                obs_kv=_obs,
            )

        def _run_layer_with_text(
            vx, ax, tx, _vb=video_block, _ab=action_block, _i=layer_idx, _obs=obs_kv
        ):
            text_kv = text_tower.kv_for_video(_i, tx, text_state)
            vx_out, ax_out = mot_block_forward(
                video_block=_vb,
                video_x=vx,
                video_ctx=video_ctx,
                action_tower=action_tower,
                action_block=_ab,
                action_x=ax,
                action_ctx=action_ctx,
                layer_idx=_i,
                text_kv=text_kv,
                obs_kv=_obs,
            )
            tx_out = text_tower.layer_step(_i, tx, vx, text_state)
            return vx_out, ax_out, tx_out

        if text_state is None:
            video_x, action_x = _maybe_checkpoint(
                _run_layer,
                video_x,
                action_x,
                use_gc=_checkpoint_layer_enabled(dit, layer_idx, use_gc),
                offload=use_gradient_checkpointing_offload,
            )
        else:
            video_x, action_x, text_x = _maybe_checkpoint(
                _run_layer_with_text,
                video_x,
                action_x,
                text_x,
                use_gc=_checkpoint_layer_enabled(dit, layer_idx, use_gc),
                offload=use_gradient_checkpointing_offload,
            )

        if return_block_features:
            block_features.append(
                rearrange(video_x, "b (f h w) c -> b f h w c", f=f, h=h, w=w)
            )

    rgb_output = dit.head(video_x, t)
    rgb_output = dit.unpatchify(rgb_output, (f, h, w))
    action_output = action_tower.post_forward(action_x, action_pre)

    result: Dict[str, Any] = {
        "video_output": rgb_output,
        "action_output": action_output,
    }
    if return_block_features:
        result["block_features"] = block_features
    if text_state is not None:
        result["text_logits"] = text_tower.finish(text_x)
        if text_tower.task_state is not None:
            result["task_state_predictions"] = text_tower.task_predictions(text_x)
    return result


def _validate_text_tower_args(
    text_tower: Optional[MotTextTower], text_state: Optional[MotTextState]
) -> None:
    if (text_tower is None) != (text_state is None):
        raise ValueError(
            "`text_tower` and `text_state` must be given together (both None "
            "runs the forward exactly as without a text tower)."
        )


# ---------------------------------------------------------------------------
# K>1 min-over-K split: video prefill once, action-only forward per candidate
# ---------------------------------------------------------------------------


def mot_prefill_video_tokens_and_editor_cache(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    i2v_condition: Optional[Dict[str, torch.Tensor]] = None,
    action_video_kv_window: str = "first_frame",
    video_attention_mask_mode: str = "bidirectional",
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    history_video_kv_cache: Optional[
        Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    history_video_attention_mask: Optional[torch.Tensor] = None,
    action_obs_latents_raw: Optional[torch.Tensor] = None,
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    text_tower: Optional[MotTextTower] = None,
    text_state: Optional[MotTextState] = None,
    obs_kv_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    video_clean_prefix_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """The K>1 min-over-K split's video half. Runs the video tower through
    every layer EXACTLY ONCE -- its output
    cannot depend on which action noise is drawn, since video self-attention
    never reads the action tower -- and caches each layer's post-RoPE
    action-video-K/V WINDOW (``action_video_kv_window``-sliced) for
    ``mot_action_only_forward`` to read back, once per noise candidate.

    ``action_obs_latents_raw``/``action_obs_chunk_video_frame_indices``
    (given together or not at all): when given, each layer's visual-obs
    K/V (``ActionTower.build_visual_obs_kv`` through that layer's own K/V
    path, video-RoPE-tagged) is built here as well -- it depends only on
    the obs latents and the layer's weights, never on the action noise, so
    the K ranking passes and the winner pass all read the same per-layer
    ``(obs_k, obs_v)`` instead of re-projecting the obs tokens once per
    candidate. Built through the action block's own ``__call__``.

    NOT detached: both caches stay attached to this call's own autograd
    graph, so a later WITH-GRAD ``mot_action_only_forward`` call (the K>1
    winner's rerun, in ``loss.py``) still lets gradient from the action loss
    reach the video tower's own parameters and the obs projection.

    ``text_tower``/``text_state``: as in ``mot_wan_forward`` -- the text
    tower runs in lockstep with the video tower here (the action-only
    candidate passes never touch it), adding ``"text_logits"``.

    Returns ``{"video_output", "editor_cache", "obs_kv_cache"}`` --
    ``editor_cache`` is a list of ``len(dit.blocks)`` ``(video_k_window,
    video_v_window)`` pairs, one per layer, in block order; ``obs_kv_cache``
    is the matching list of ``(obs_k, obs_v)`` pairs, or ``None`` when no
    obs latents were given.
    """
    _validate_mot_cross_tower_shapes(dit, action_tower)
    _validate_text_tower_args(text_tower, text_state)
    _validate_obs_kv_cache(
        dit, obs_kv_cache, action_obs_latents_raw, action_obs_chunk_video_frame_indices
    )
    if (action_obs_latents_raw is None) != (
        action_obs_chunk_video_frame_indices is None
    ):
        raise ValueError(
            "`action_obs_latents_raw` and `action_obs_chunk_video_frame_indices` "
            "must be provided together."
        )
    obs_tokens = obs_rope_freqs = None
    if action_obs_latents_raw is not None:
        obs_tokens, obs_rope_freqs = _build_action_obs_tokens(
            dit,
            action_tower,
            action_obs_latents_raw,
            action_obs_chunk_video_frame_indices,
        )
    video_ctx, x, t, f, h, w = _build_mot_video_context(
        dit,
        latents=latents,
        timestep=timestep,
        context=context,
        i2v_condition=i2v_condition,
        action_video_kv_window=action_video_kv_window,
        video_attention_mask_mode=video_attention_mask_mode,
        main_video_temporal_position_ids=main_video_temporal_position_ids,
        history_video_kv_cache=history_video_kv_cache,
        history_video_attention_mask=history_video_attention_mask,
        video_clean_prefix_mask=video_clean_prefix_mask,
    )

    _reset_seg_block_forwards(dit)
    use_gc = bool(dit.training and use_gradient_checkpointing)
    video_x = x
    video_ctx = replace(video_ctx, export_content_keys=action_tower.uses_content_memory)
    editor_cache: List[Tuple[torch.Tensor, torch.Tensor]] = (
        ContentKVCache() if action_tower.uses_content_memory else [])
    projected_obs_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
    text_x = (text_tower.initial_joint_hidden(text_state, x, h * w, dit.patch_size[0])
              if text_state is not None else None)

    for layer_idx, (video_block, action_block) in enumerate(
        zip(dit.blocks, action_tower.blocks)
    ):

        def _run_layer(vx, _vb=video_block, _ab=action_block, _i=layer_idx):
            vx_out, vk, vv = _run_video_block(_vb, vx, video_ctx, _i)
            if obs_tokens is None:
                return vx_out, vk, vv
            obs_k, obs_v = _run_obs_kv_projection(_ab, obs_tokens, obs_rope_freqs)
            return vx_out, vk, vv, obs_k, obs_v

        def _run_layer_with_text(
            vx, tx, _vb=video_block, _ab=action_block, _i=layer_idx
        ):
            text_kv = text_tower.kv_for_video(_i, tx, text_state)
            vx_out, vk, vv = _run_video_block(_vb, vx, video_ctx, _i, text_kv=text_kv)
            tx_out = text_tower.layer_step(_i, tx, vx, text_state)
            if obs_tokens is None:
                return vx_out, vk, vv, tx_out
            obs_k, obs_v = _run_obs_kv_projection(_ab, obs_tokens, obs_rope_freqs)
            return vx_out, vk, vv, tx_out, obs_k, obs_v

        if text_state is None:
            outs = _maybe_checkpoint(
                _run_layer,
                video_x,
                use_gc=_checkpoint_layer_enabled(dit, layer_idx, use_gc),
                offload=use_gradient_checkpointing_offload,
            )
            video_x, vk, vv = outs[0], outs[1], outs[2]
            obs_outs = outs[3:]
        else:
            outs = _maybe_checkpoint(
                _run_layer_with_text,
                video_x,
                text_x,
                use_gc=_checkpoint_layer_enabled(dit, layer_idx, use_gc),
                offload=use_gradient_checkpointing_offload,
            )
            video_x, vk, vv, text_x = outs[0], outs[1], outs[2], outs[3]
            obs_outs = outs[4:]
        if obs_tokens is not None:
            projected_obs_kv.append((obs_outs[0], obs_outs[1]))

        editor_cache.append(
            _select_action_video_kv_window(
                vk, vv, video_ctx.tokens_per_frame, action_video_kv_window
            )
        )

    rgb_output = dit.head(video_x, t)
    rgb_output = dit.unpatchify(rgb_output, (f, h, w))
    if obs_tokens is not None:
        obs_kv_cache = projected_obs_kv
    elif obs_kv_cache is not None:
        # A precomputed cache (`prefill_clean_obs_kv_cache`) passes through.
        obs_kv_cache = list(obs_kv_cache)
    result: Dict[str, Any] = {
        "video_output": rgb_output,
        "editor_cache": editor_cache,
        "obs_kv_cache": obs_kv_cache,
    }
    if text_state is not None:
        result["text_logits"] = text_tower.finish(text_x)
        if text_tower.task_state is not None:
            result["task_state_predictions"] = text_tower.task_predictions(text_x)
    return result


def mot_action_only_forward(
    dit: WanModel,
    action_tower: ActionTower,
    *,
    editor_cache: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    action_tokens: torch.Tensor,
    action_timestep: torch.Tensor,
    action_text_context: torch.Tensor,
    action_video_kv_window: str = "first_frame",
    noisy_action_position_offset: int = 0,
    action_obs_latents_raw: Optional[torch.Tensor] = None,
    action_obs_chunk_video_frame_indices: Optional[torch.Tensor] = None,
    obs_kv_cache: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
    action_proprio_context: Optional[torch.Tensor] = None,
    action_proprio_mask: Optional[torch.Tensor] = None,
    action_proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    num_candidates: int = 1,
    action_clean_prefix: Optional[torch.Tensor] = None,
    action_chunk_causal: bool = False,
    action_memory=None,
    action_rope_anchor: Optional[int] = None,
) -> Dict[str, Any]:
    """The K>1 min-over-K split's action half: an action-only forward
    against ``editor_cache`` (built ONCE by
    ``mot_prefill_video_tokens_and_editor_cache``) -- this function never
    touches the video tower's blocks. Callers (``loss.py``'s
    ``mot_training_loss``) rank the K candidates in ONE call under
    ``torch.no_grad()`` (``num_candidates=K``, ``action_tokens`` ``[B, K, T,
    action_dim]``, ``action_output`` ``[B, K, T, action_dim]``) and rerun the
    per-sample argmin winner once more with grad (``num_candidates=1``, the
    default: ``[B, T, action_dim]`` in and out, also the serving shape). The
    K candidates ride along the action sequence axis and share the cached
    video/obs K/V through the attention mask, never a K-fold copy of the
    cache -- see ``_build_mot_action_context``. ``dit`` is needed only for
    the geometry/RoPE tables the action context is built from and the
    cross-tower shape check.

    ``obs_kv_cache`` (the prefill's own per-layer ``(obs_k, obs_v)``)
    REPLACES ``action_obs_latents_raw``/``action_obs_chunk_video_frame_
    indices``: pass one or the other, never both -- the cache is exactly
    what those two would have been projected into, so accepting both would
    silently let a stale cache shadow fresh latents.

    Returns ``{"action_output"}`` only -- video is never recomputed here.
    """
    _validate_mot_cross_tower_shapes(dit, action_tower)
    if (getattr(editor_cache, "key_mode", "rotated") == "content") != action_tower.uses_content_memory:
        raise ValueError("editor_cache key mode does not match mot_action_rope")
    if len(editor_cache) != len(dit.blocks):
        raise ValueError(
            f"`editor_cache` has {len(editor_cache)} layers, `dit` has "
            f"{len(dit.blocks)}; one (video_k_window, video_v_window) pair "
            "per layer is required (from `mot_prefill_video_tokens_and_"
            "editor_cache`)."
        )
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
        num_candidates=num_candidates,
        action_clean_prefix=action_clean_prefix,
        action_chunk_causal=action_chunk_causal,
        action_memory=action_memory,
        action_rope_anchor=action_rope_anchor,
    )

    use_gc = bool(dit.training and use_gradient_checkpointing)
    for layer_idx, action_block in enumerate(action_tower.blocks):
        video_k_window, video_v_window = editor_cache[layer_idx]
        obs_kv = obs_kv_cache[layer_idx] if obs_kv_cache is not None else None

        def _run_layer(
            ax,
            _ab=action_block,
            _vk=video_k_window,
            _vv=video_v_window,
            _obs=obs_kv,
            _i=layer_idx,
        ):
            return _run_action_block(
                action_tower, _ab, ax, action_ctx, _vk, _vv, obs_kv=_obs, layer_idx=_i
            )

        action_x = _maybe_checkpoint(
            _run_layer,
            action_x,
            use_gc=_checkpoint_layer_enabled(dit, layer_idx, use_gc),
            offload=use_gradient_checkpointing_offload,
        )

    action_output = action_tower.post_forward(action_x, action_pre)
    if num_candidates > 1:
        # [B, K*T, action_dim] -> [B, K, T, action_dim]
        action_output = action_output.reshape(
            int(action_output.shape[0]),
            num_candidates,
            -1,
            int(action_output.shape[-1]),
        )
    return {"action_output": action_output}


__all__ = [
    "MotVideoContext",
    "MotActionContext",
    "build_action_obs_rope_freqs",
    "build_video_window_rope_freqs",
    "prefill_video_history_kv_cache",
    "prefill_clean_obs_kv_cache",
    "mot_block_forward",
    "mot_wan_forward",
    "mot_video_denoising_step",
    "mot_prefill_video_tokens_and_editor_cache",
    "mot_action_only_forward",
]


def mot_video_denoising_step(
    dit: WanModel,
    *,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    i2v_condition: Optional[Dict[str, torch.Tensor]] = None,
    video_attention_mask_mode: str = "bidirectional",
    main_video_temporal_position_ids: Optional[torch.Tensor] = None,
    history_video_kv_cache: Optional[
        Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    history_video_attention_mask: Optional[torch.Tensor] = None,
    return_block_features: bool = False,
    text_tower: Optional[MotTextTower] = None,
    text_state: Optional[MotTextState] = None,
    export_content_keys: bool = False,
    use_gradient_checkpointing: bool = False,
    video_clean_prefix_mask: Optional[torch.Tensor] = None,
    return_kv_cache: bool = True,
) -> Dict[str, Any]:
    """One video-tower-only denoising step: the window's own self-attention
    (optionally against a frozen ``history_video_kv_cache`` prefix, exactly
    ``prefill_video_history_kv_cache``'s history semantics), cross-attn to
    text, FFN -- no action tower involved. Returns this step's own per-layer
    post-RoPE ``(k, v)`` (the WINDOW's K/V, never the history prefix), so a
    later ``mot_action_denoising_step`` call reads exactly the step being
    denoised. Same preamble and per-layer math as ``mot_wan_forward``'s
    video half, including the i2v first-frame-clean-anchor handling.

    ``text_tower``/``text_state`` (given together or not at all): the
    event-caption text tower rides along exactly as in ``mot_wan_forward``
    (its mapped layer reads this layer's INPUT video hidden state, the
    video block reads the text tower's current K/V under the state's edge
    bias) and the result gains ``"text_logits"`` -- the caller's masked-
    diffusion decoding (``MotTextTower.decode_step``) turns those into
    the next step's canvas.
    """
    if (text_tower is None) != (text_state is None):
        raise ValueError("`text_tower` and `text_state` must be given together.")
    if use_gradient_checkpointing and text_tower is not None:
        raise ValueError("video-only checkpointing does not support a text tower")
    video_ctx, x, t, f, h, w = _build_mot_video_context(
        dit,
        latents=latents,
        timestep=timestep,
        context=context,
        i2v_condition=i2v_condition,
        video_attention_mask_mode=video_attention_mask_mode,
        main_video_temporal_position_ids=main_video_temporal_position_ids,
        history_video_kv_cache=history_video_kv_cache,
        history_video_attention_mask=history_video_attention_mask,
        video_clean_prefix_mask=video_clean_prefix_mask,
    )

    _reset_seg_block_forwards(dit)
    video_x = x
    block_features = [] if return_block_features else None
    video_ctx = replace(video_ctx, export_content_keys=export_content_keys)
    kv_cache: List[Tuple[torch.Tensor, torch.Tensor]] = ContentKVCache() if export_content_keys else []
    text_x = (text_tower.initial_joint_hidden(text_state, x, h * w, dit.patch_size[0])
              if text_state is not None else None)

    for layer_idx, video_block in enumerate(dit.blocks):
        if text_state is None:
            def run(value, block=video_block, index=layer_idx):
                return _run_video_block(block, value, video_ctx, index)
            video_x, k, v = _maybe_checkpoint(
                run, video_x,
                use_gc=use_gradient_checkpointing and torch.is_grad_enabled(),
                offload=False,
            )
        else:
            text_kv = text_tower.kv_for_video(layer_idx, text_x, text_state)
            video_x_in = video_x
            video_x, k, v = _run_video_block(
                video_block, video_x, video_ctx, layer_idx, text_kv=text_kv
            )
            text_x = text_tower.layer_step(layer_idx, text_x, video_x_in, text_state)
        if return_kv_cache:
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
    if text_state is not None:
        result["text_logits"] = text_tower.finish(text_x)
        if text_tower.task_state is not None:
            result["task_state_predictions"] = text_tower.task_predictions(text_x)
    return result
