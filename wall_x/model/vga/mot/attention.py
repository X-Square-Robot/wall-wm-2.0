"""MoT joint-attention primitives.

Three pieces, each usable standalone:

- ``video_visibility_groups`` / ``segment_isolated_video_self_attention`` --
  the video tower's own self-attention under ``bidirectional`` (the
  production mode -- see ``VGAModelConfig.mot_video_attention_mask_mode``),
  ``per_frame_causal`` (frame-level lower-triangular) and
  ``first_frame_causal``, expressed as ``(q_start, q_end, k_start, k_end,
  segment_idx)`` visibility groups so no ``[S, S]`` mask is ever
  materialized.
- ``concat_open_kv`` / ``joint_attention`` -- another tower's K/V joining a
  query's attention, gated per edge by ``open_names``. A CLOSED edge is a
  HARD EXCLUSION: its K/V columns are never concatenated, not masked to
  zero -- ``torch.equal`` to that tower never existing, and immune to the
  dilution a same-value-different-logit "zeroed K/V, no mask" bug would
  cause (a zero row still gets ``exp(q . 0) = 1`` softmax weight).
- ``chunk_routed_attention`` -- the chunk-causal / group-routed shape used
  by chunked AR: chunks fold into the batch dimension, so chunk n's query
  only ever reaches chunk n's own K/V slice of any per-chunk edge.

All three dispatch into ``wall_x.model.vga.modeling.attention``'s own
``flash_attention`` / ``build_cu_seqlens`` / ``_varlen_attn`` -- no
env-var backend switch: a run's attention kernel must be reproducible from
its own config, not ambient environment state.
"""

from typing import List, Mapping, Optional, Sequence, Tuple

import torch
from einops import rearrange

from wall_x.model.vga.modeling.attention import (
    FLASH_ATTN_4_AVAILABLE,
    _fa4_flash_attn_func,
    _fa_kernel_capable,
    _varlen_attn,
    build_cu_seqlens,
    flash_attention,
)

VIDEO_ATTENTION_MASK_MODES = frozenset(
    {"bidirectional", "per_frame_causal", "first_frame_causal"}
)

_FRAME_CAUSAL_SPARSE_CACHE = {}


def video_visibility_groups(
    segment_latent_frame_counts: Sequence[int],
    video_tokens_per_frame: int,
    video_attention_mask_mode: str,
) -> List[Tuple[int, int, int, int, int]]:
    """Per-sample ``(q_start, q_end, k_start, k_end, segment_idx)``
    visibility groups for the video tower's own self-attention.

    ``k_start``/``k_end`` always lie within the query's OWN segment's
    video-token range (segments never see each other's video tokens);
    ``segment_idx`` selects that segment's history K/V slice, if any.
    Groups are emitted in increasing ``q_start`` order and partition
    ``[0, sum(segment_latent_frame_counts) * video_tokens_per_frame)``
    exactly once each.
    """
    if video_attention_mask_mode not in VIDEO_ATTENTION_MASK_MODES:
        raise ValueError(
            f"Unsupported video_attention_mask_mode: {video_attention_mask_mode!r}, "
            f"expected one of {sorted(VIDEO_ATTENTION_MASK_MODES)}"
        )
    groups: List[Tuple[int, int, int, int, int]] = []
    tpf = int(video_tokens_per_frame)
    offset = 0
    for seg_idx, frames_k in enumerate(segment_latent_frame_counts):
        frames_k = int(frames_k)
        seg_len = frames_k * tpf
        if video_attention_mask_mode == "bidirectional":
            groups.append((offset, offset + seg_len, offset, offset + seg_len, seg_idx))
        elif video_attention_mask_mode == "per_frame_causal":
            for f in range(frames_k):
                q_s = offset + f * tpf
                q_e = q_s + tpf
                groups.append((q_s, q_e, offset, q_e, seg_idx))
        else:  # first_frame_causal
            first_len = min(tpf, seg_len)
            groups.append(
                (offset, offset + first_len, offset, offset + first_len, seg_idx)
            )
            if seg_len > first_len:
                groups.append(
                    (
                        offset + first_len,
                        offset + seg_len,
                        offset,
                        offset + seg_len,
                        seg_idx,
                    )
                )
        offset += seg_len
    return groups


def dense_video_self_attention_mask(
    *,
    num_frames: int,
    tokens_per_frame: int,
    video_attention_mask_mode: str,
    device: torch.device,
) -> torch.Tensor:
    """``[Sv, Sv]`` bool mask (True = visible) for one segment's own video
    self-attention under ``video_attention_mask_mode``, materialized from
    the same ``video_visibility_groups`` the varlen fast path above uses.

    For callers that must build an explicit dense mask themselves (e.g. to
    concatenate with a per-sample ragged history-validity mask, which
    ``segment_isolated_video_self_attention``'s varlen fast path cannot
    express) rather than calling that fast path directly.
    """
    groups = video_visibility_groups(
        [num_frames], tokens_per_frame, video_attention_mask_mode
    )
    seq_len = int(num_frames) * int(tokens_per_frame)
    mask = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
    for q_s, q_e, k_s, k_e, _ in groups:
        mask[q_s:q_e, k_s:k_e] = True
    return mask


def frame_causal_block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    tokens_per_frame: int,
):
    """FA4 block-sparse frame-causal attention, or ``None`` if unsupported.

    Flex's BlockMask provides the sparse metadata, while FA4 executes the
    supported device kernel. Fully visible blocks skip mask evaluation; masked-out
    blocks are not computed. Metadata and the compiled mask callable are
    cached per shape/device, including backward dQ write ordering.
    """
    if (
        not FLASH_ATTN_4_AVAILABLE
        or q.shape[0] != 1
        or q.shape != k.shape
        or k.shape != v.shape
        or q.shape[1] % tokens_per_frame
        or not _fa_kernel_capable(q, k, v, (10,))
    ):
        return None
    from flash_attn.cute.block_sparsity import (
        BlockSparseTensorsTorch,
        compute_dq_write_order_from_block_mask,
    )
    from torch.nn.attention.flex_attention import create_block_mask

    seq_len = q.shape[1]
    key = (q.device, seq_len, tokens_per_frame)
    if key not in _FRAME_CAUSAL_SPARSE_CACHE:
        tpf = tokens_per_frame

        def block_mask_mod(b, h, q_idx, kv_idx):
            return q_idx // tpf >= kv_idx // tpf

        def fa4_mask_mod(b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
            return q_idx // tpf >= kv_idx // tpf

        block_mask = create_block_mask(
            block_mask_mod,
            B=1,
            H=1,
            Q_LEN=seq_len,
            KV_LEN=seq_len,
            device=q.device,
            BLOCK_SIZE=(256, 128),
            _compile=False,
        )
        (
            _, _, mask_cnt, mask_idx, full_cnt, full_idx,
            bwd_mask_cnt, bwd_mask_idx, bwd_full_cnt, bwd_full_idx, *_,
        ) = block_mask.as_tuple()
        dq_order, dq_order_full = compute_dq_write_order_from_block_mask(block_mask)
        forward_sparse = BlockSparseTensorsTorch(
            mask_cnt, mask_idx, full_cnt, full_idx, block_size=(256, 128)
        )
        backward_sparse = BlockSparseTensorsTorch(
            bwd_mask_cnt,
            bwd_mask_idx,
            bwd_full_cnt,
            bwd_full_idx,
            block_size=(256, 128),
            dq_write_order=dq_order,
            dq_write_order_full=dq_order_full,
            spt=False,
        )
        _FRAME_CAUSAL_SPARSE_CACHE[key] = (
            fa4_mask_mod, forward_sparse, backward_sparse
        )
    mask_mod, forward_sparse, backward_sparse = _FRAME_CAUSAL_SPARSE_CACHE[key]
    out = _fa4_flash_attn_func(
        q.reshape(1, seq_len, num_heads, -1),
        k.reshape(1, seq_len, num_heads, -1),
        v.reshape(1, seq_len, num_heads, -1),
        deterministic=True,
        mask_mod=mask_mod,
        block_sparse_tensors=forward_sparse,
        block_sparse_tensors_bwd=backward_sparse,
    )
    if isinstance(out, tuple):
        out = out[0]
    return out.reshape_as(q)


def segment_isolated_video_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    segment_latent_frame_counts: Sequence[int],
    video_tokens_per_frame: int,
    video_attention_mask_mode: str,
    segment_history_lens: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Block-diagonal video self-attention without materializing an
    ``[S, S]`` mask.

    ``q``: ``[B, Sv, H*Dh]``, this layer's video queries (``Sv =
    sum(segment_latent_frame_counts) * video_tokens_per_frame``).
    ``k``/``v``: ``[B, Shist_total + Sv, H*Dh]`` -- an optional per-segment
    history K/V prefix (``Shist_total = sum(segment_history_lens)``,
    concatenated in segment order) followed by this layer's video K/V.
    ``segment_history_lens=None`` means no history.

    Equivalent to ``F.scaled_dot_product_attention(q, k, v, attn_mask=
    <the dense block-diagonal mask this mode implies>)``, but every group
    only ever materializes its own small ``[Sq, Sk]`` slice.
    """
    if q.ndim != 3:
        raise ValueError(f"`q` must be [B, Sv, D], got shape {tuple(q.shape)}")
    batch_size, seq_v, hidden = q.shape
    if hidden % num_heads != 0:
        raise ValueError(
            f"`hidden` ({hidden}) must be divisible by `num_heads` ({num_heads})."
        )

    num_segments = len(list(segment_latent_frame_counts))
    hist_lens = (
        [int(h) for h in segment_history_lens]
        if segment_history_lens is not None
        else [0] * num_segments
    )
    if len(hist_lens) != num_segments:
        raise ValueError(
            "`segment_history_lens` must have one entry per segment, "
            f"got {len(hist_lens)} for {num_segments} segments."
        )
    hist_total = sum(hist_lens)
    if k.shape[1] != hist_total + seq_v:
        raise ValueError(
            "`k`/`v` seq length must equal sum(segment_history_lens) + Sv, "
            f"got {k.shape[1]} vs {hist_total + seq_v}."
        )

    groups = video_visibility_groups(
        segment_latent_frame_counts, video_tokens_per_frame, video_attention_mask_mode
    )

    if hist_total == 0 and video_attention_mask_mode == "bidirectional":
        # Fast path: the whole (batch, segment) grid is one multi-group
        # varlen call -- no python loop, no [S,S] mask.
        seg_lens = [ge - gs for gs, ge, _, _, _ in groups]
        q_flat = rearrange(q, "b s (n d) -> (b s) n d", n=num_heads).contiguous()
        k_flat = rearrange(k, "b s (n d) -> (b s) n d", n=num_heads).contiguous()
        v_flat = rearrange(v, "b s (n d) -> (b s) n d", n=num_heads).contiguous()
        cu, max_seg = build_cu_seqlens(seg_lens, batch_size, q.device)
        out = _varlen_attn(q_flat, k_flat, v_flat, cu, cu, max_seg, max_seg)
        return rearrange(out, "(b s) n d -> b s (n d)", b=batch_size)

    # Generic path: per-(batch, group) dense calls, each bounded by that
    # group's own (small) visible K range -- no [S,S] mask.
    hist_bounds = [0]
    for h in hist_lens:
        hist_bounds.append(hist_bounds[-1] + h)

    per_batch_outputs = []
    for b in range(batch_size):
        group_outputs = []
        for q_s, q_e, k_s, k_e, seg_idx in groups:
            q_slice = q[b : b + 1, q_s:q_e]
            k_own = k[b : b + 1, hist_total + k_s : hist_total + k_e]
            v_own = v[b : b + 1, hist_total + k_s : hist_total + k_e]
            h_s, h_e = hist_bounds[seg_idx], hist_bounds[seg_idx + 1]
            if h_e > h_s:
                k_slice = torch.cat([k[b : b + 1, h_s:h_e], k_own], dim=1)
                v_slice = torch.cat([v[b : b + 1, h_s:h_e], v_own], dim=1)
            else:
                k_slice, v_slice = k_own, v_own
            group_outputs.append(
                flash_attention(
                    q_slice,
                    k_slice,
                    v_slice,
                    num_heads,
                )
            )
        per_batch_outputs.append(torch.cat(group_outputs, dim=1))
    return torch.cat(per_batch_outputs, dim=0)


def concat_open_kv(
    kv_by_name: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    open_names: Sequence[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate K/V for ``open_names`` only, in that order.

    A name in ``kv_by_name`` but not in ``open_names`` contributes NOTHING
    to the returned tensors -- not zeroed, not masked, physically absent --
    so a downstream attention call over the result is bit-identical
    (``torch.equal``) to that edge's tower never having been in
    ``kv_by_name`` at all. Every entry is ``[B, S_i, H*Dh]``.
    """
    if not kv_by_name:
        raise ValueError("`kv_by_name` cannot be empty.")
    missing = [name for name in open_names if name not in kv_by_name]
    if missing:
        raise ValueError(f"`open_names` references unknown edges: {missing}")
    any_k, any_v = next(iter(kv_by_name.values()))
    if not open_names:
        return (
            any_k.new_zeros(any_k.shape[0], 0, any_k.shape[-1]),
            any_v.new_zeros(any_v.shape[0], 0, any_v.shape[-1]),
        )
    ks = [kv_by_name[name][0] for name in open_names]
    vs = [kv_by_name[name][1] for name in open_names]
    return torch.cat(ks, dim=1), torch.cat(vs, dim=1)


def _mask_with_head_axis(mask: torch.Tensor) -> torch.Tensor:
    """``vga``'s own ``flash_attention`` forwards ``mask`` straight into
    SDPA's ``attn_mask`` with no shape normalization, so a mask missing
    the heads axis must get one here -- otherwise a ``[B, Sq, Sk]`` mask
    broadcasts against ``[B, num_heads, Sq, Sk]`` by ALIGNING ITS BATCH
    AXIS TO num_heads, which is silently wrong (not even an error) unless
    ``B == num_heads``. A bare ``[Sq, Sk]`` mask is unambiguous either way
    (both missing axes broadcast as 1) and is left alone."""
    if mask.ndim == 3:
        return mask.unsqueeze(1)
    return mask


def joint_attention(
    q: torch.Tensor,
    kv_by_name: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    open_names: Sequence[str],
    *,
    num_heads: int,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dense attention of ``q`` over the hard-exclusion concatenation of
    ``open_names``' K/V (see ``concat_open_kv``).

    ``mask``, if given, is a standard boolean SDPA mask (``True`` =
    attend) over the concatenated OPEN columns -- for fine-grained
    within-edge visibility (e.g. a causal narrowing of one edge's
    columns), never for closing a whole edge; closing a whole edge is
    ``open_names`` excluding it. Accepted as ``[Sq, Sk]``, ``[B, Sq, Sk]``
    or ``[B, num_heads, Sq, Sk]``.
    """
    k_cat, v_cat = concat_open_kv(kv_by_name, open_names)
    if mask is not None:
        mask = _mask_with_head_axis(mask)
    return flash_attention(q, k_cat, v_cat, num_heads, mask=mask)


def _broadcast_to_chunks(t: torch.Tensor, num_chunks: int) -> torch.Tensor:
    if t.ndim == 3:
        return t.unsqueeze(1).expand(-1, num_chunks, -1, -1)
    if t.ndim == 4:
        if t.shape[1] != num_chunks:
            raise ValueError(
                f"Per-chunk K/V must have {num_chunks} chunks, got {t.shape[1]}."
            )
        return t
    raise ValueError(
        f"K/V must be 3D [B, S, D] or 4D [B, N, S, D], got shape {tuple(t.shape)}"
    )


def chunk_routed_attention(
    q_chunks: torch.Tensor,
    kv_by_name: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    open_names: Sequence[str],
    *,
    num_heads: int,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``joint_attention`` with chunks folded into the batch dimension, so
    chunk n's query only ever reaches chunk n's own K/V slice of any edge.

    ``q_chunks``: ``[B, N, chunk_size, H*Dh]``.
    ``kv_by_name`` entries: ``[B, S_i, H*Dh]`` (broadcast identically to
    every chunk) or ``[B, N, S_i, H*Dh]`` (chunk n's own slice).
    ``mask``: ``[chunk_size, K]`` (shared by every (batch, chunk) row),
    ``[N, chunk_size, K]`` (shared across the batch, per chunk) or
    ``[B, N, chunk_size, K]`` (per-sample), ``K = sum`` of the open edges'
    widths in ``open_names`` order.
    """
    if q_chunks.ndim != 4:
        raise ValueError(
            f"`q_chunks` must be [B, N, chunk_size, D], got {tuple(q_chunks.shape)}"
        )
    batch_size, num_chunks, chunk_size, hidden = q_chunks.shape

    folded_kv = {}
    for name, (k, v) in kv_by_name.items():
        k4 = _broadcast_to_chunks(k, num_chunks)
        v4 = _broadcast_to_chunks(v, num_chunks)
        folded_kv[name] = (
            k4.reshape(batch_size * num_chunks, k4.shape[2], hidden),
            v4.reshape(batch_size * num_chunks, v4.shape[2], hidden),
        )
    q_flat = q_chunks.reshape(batch_size * num_chunks, chunk_size, hidden)

    mask_flat = None
    if mask is not None:
        if mask.ndim == 2:
            mask_flat = mask.unsqueeze(0).expand(batch_size * num_chunks, -1, -1)
        elif mask.ndim == 3:
            if mask.shape[0] != num_chunks:
                raise ValueError(
                    f"A 3D `mask` must be [N, chunk_size, K] with N={num_chunks}, "
                    f"got {tuple(mask.shape)}."
                )
            mask_flat = (
                mask.unsqueeze(0)
                .expand(batch_size, -1, -1, -1)
                .reshape(batch_size * num_chunks, mask.shape[-2], mask.shape[-1])
            )
        elif mask.ndim == 4:
            if mask.shape[0] != batch_size or mask.shape[1] != num_chunks:
                raise ValueError(
                    f"A 4D `mask` must be [B, N, chunk_size, K] with B={batch_size}, "
                    f"N={num_chunks}, got {tuple(mask.shape)}."
                )
            mask_flat = mask.reshape(
                batch_size * num_chunks, mask.shape[2], mask.shape[3]
            )
        else:
            raise ValueError(
                f"`mask` must be 2D, 3D or 4D, got shape {tuple(mask.shape)}"
            )

    out_flat = joint_attention(
        q_flat,
        folded_kv,
        open_names,
        num_heads=num_heads,
        mask=mask_flat,
    )
    return out_flat.reshape(batch_size, num_chunks, chunk_size, hidden)


__all__ = [
    "VIDEO_ATTENTION_MASK_MODES",
    "video_visibility_groups",
    "dense_video_self_attention_mask",
    "frame_causal_block_sparse_attention",
    "segment_isolated_video_self_attention",
    "concat_open_kv",
    "joint_attention",
    "chunk_routed_attention",
]
