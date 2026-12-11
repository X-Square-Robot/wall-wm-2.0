"""The ``event_zero_rope`` anchor's derivation and history-index rebase.
Kept a leaf module (only ``torch``), matching ``action_video_kv_window.py``'s
placement precedent, so a serving/policy caller can import it without
pulling in the rest of ``wall_x.model.vga.mot``.

Called by both real paths: ``build_training_inputs.
mot_history_and_window_position_ids`` (training, per-row -- see that
module's docstring) and ``MotChunkARPolicy.step`` (serving, one row per
lockstepped batch, via the same function). Both feed this module the raw
per-sample lattice indices ``x2robot_dataset_v2``'s
``MotHistoryEpilogueProcessor`` emits (``video_history_frame_indices``/
``video_current_frame_index``, ``(index - episode_start) //
video_rope_stride``) or, for serving, the policy's own episode-step
bookkeeping in the same units.

**The invariant these functions exist to serve, stated because this module
cannot enforce it by itself:** under ``event_zero_rope``, RoPE is multiplied
into K at token-compute time, and the CURRENT clip is anchored at the
constant ``derive_event_zero_rope_anchor(...)`` position on every prefill. A
cached key from an earlier prefill still carries the position it held when
it was current -- so reusing cached history K/V across prefills makes every
history frame claim the same position, collapsing every relative distance to
a constant. **Re-encode every history frame fresh, every prefill, at its
rebased position; never cache history K/V across prefills.** This is already
true of ``forward.prefill_video_history_kv_cache``, which re-encodes the
whole history window on every call rather than accepting a cache to append
to -- the same rule expressed as an API shape, not just a warning here.

The formula alone is not the defense: a caller passing the anchor
CONSTANT where a per-frame lattice-index VECTOR belongs collapses every
history frame plus the current frame onto the same claimed position (every
relative distance zero) while this module, tested in isolation, stays
correct. Training/serving parity is therefore checked on the ACTUAL tensors
both call paths hand ``forward.py``'s ``build_video_window_rope_freqs``,
including a ragged batch (rows at different real elapsed history depth).
"""

from __future__ import annotations

import torch


def derive_event_zero_rope_anchor(
    *,
    num_history_frames: int,
    history_stride: int,
    video_rope_frame_stride: int,
    action_horizon: int,
) -> int:
    """The constant RoPE position ``event_zero_rope`` anchors the CURRENT
    clip at, every prefill (this module's docstring explains why that must
    stay constant).

    Only ``num_history_frames - 1`` slots contribute to the regular-stride
    span the anchor must clear: one configured slot is always the pinned
    episode-first frame, which is off the stride lattice and is clamped to
    position 0 by ``rebase_history_frame_indices``.
    ``action_horizon / video_rope_frame_stride`` reserves headroom for the
    window itself, and ``+ 1`` keeps position 0 exclusively for that
    clamped/padded case so an un-clamped slot never collides with it.

    Divisions are integer floor division (exact for every configured value
    here); a remainder would only bias the anchor by a fraction of a
    RoPE-position unit, so exactness is not asserted.

    At ``num_history_frames=6``, ``history_stride=64``, ``action_horizon=64``:
    ``video_rope_frame_stride=8`` -> 49, ``video_rope_frame_stride=4`` -> 97
    (historical checkpoint constants -- pinned by this module's test suite
    so they never silently drift).
    """
    if num_history_frames <= 0:
        raise ValueError(
            f"num_history_frames must be positive, got {num_history_frames}"
        )
    if history_stride <= 0:
        raise ValueError(f"history_stride must be positive, got {history_stride}")
    if video_rope_frame_stride <= 0:
        raise ValueError(
            f"video_rope_frame_stride must be positive, got {video_rope_frame_stride}"
        )
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}")
    history_span_units = (
        (num_history_frames - 1) * history_stride // video_rope_frame_stride
    )
    window_units = action_horizon // video_rope_frame_stride
    return history_span_units + window_units + 1


def rebase_history_frame_indices(
    *,
    current_frame_index,
    history_frame_indices,
    event_zero_rope_offset: int,
    valid_history_len,
) -> torch.Tensor:
    """Re-expresses each history slot's lattice index relative to the
    constant anchor ``event_zero_rope_offset`` (from
    ``derive_event_zero_rope_anchor``) instead of its absolute lattice
    position: ``rel = current - hist``, rebased ``= clamp(offset - rel, min=
    0)``. The pinned episode-first slot is then forced to position 0
    regardless of the distance that formula would otherwise give it: that
    distance grows monotonically with elapsed episode time, which would leak
    a progress-clock signal invisible to both the training loss and
    open-loop pred-vs-GT error.

    ``valid_history_len`` (each row's own count of real, non-zero-pad slots
    -- e.g. ``x2robot_dataset_v2``'s ``video_history_valid_len``, which
    right-aligns real slots to the END of each ``[num_history_frames]`` row,
    see ``wall_x.model.vga.mot.history``) is what identifies BOTH cases the
    forced-to-0 rule must cover, explicitly rather than by an incidental
    lattice value: true zero-pixel left-pad filler (``position <
    num_history_frames - valid_len``, forced regardless of its own lattice
    value) and the pinned episode-first slot, which -- by construction of
    the epilogues that produce this data (``prepend_episode_first_frame``)
    -- is always exactly the EARLIEST of the valid slots (``position ==
    num_history_frames - valid_len``) and always carries lattice index 0
    there.

    A naive ``masked_fill(hist == 0, 0)`` would conflate that pin with a
    DIFFERENT thing -- a genuine, non-pinned history frame that happens to
    land within ``video_rope_stride`` raw frames of the episode start, so
    it ALSO floor-divides to lattice index 0 (e.g. a row whose current frame
    is 321, 322 or 323 raw env steps into the episode has a genuine oldest
    REGULAR history sample at raw distance 1, 2 or 3 from the episode
    start, immediately AFTER the pin at position ``first_valid + 1``);
    forcing that slot to 0 would destroy its real rebased position and
    alias the row onto the pattern a ``valid_len`` one-shorter row
    produces. This function forces to 0 ONLY the slot at exactly
    ``position == first_valid`` (and only when ITS OWN lattice value is
    genuinely 0 -- a defensive check, not required by any real epilogue's
    construction) plus true padding (``position < first_valid``); every
    other slot, even one whose lattice value happens to be 0, is rebased by
    the real formula above.

    Both index arguments are lattice indices, not already-anchored
    positions -- only their difference is rebased. Accepts anything
    ``torch.as_tensor`` accepts (Python ints/lists, numpy arrays, tensors).
    ``history_frame_indices`` must resolve to 2D ``[B, num_history_frames]``
    (every real caller already shapes it this way -- see this module's own
    test suite) so ``valid_history_len`` can be broadcast per row.
    """
    hist = torch.as_tensor(history_frame_indices, dtype=torch.long)
    if hist.ndim != 2:
        raise ValueError(
            "`history_frame_indices` must be 2D [B, num_history_frames], got "
            f"shape {tuple(hist.shape)}."
        )
    # `hist` is the reference device: a real training batch is already on
    # GPU by the time this runs (build_mot_training_inputs is called after
    # move_batch_to_device), so `current`/`valid_len` (plain Python
    # ints/lists in a serving policy, or GPU tensors in training) and every
    # tensor this function builds itself (`positions`, below) must land on
    # the SAME device `hist` did, not silently default to CPU.
    current = torch.as_tensor(current_frame_index, dtype=torch.long, device=hist.device)
    rel = current.reshape(-1, 1) - hist
    rebased = (int(event_zero_rope_offset) - rel).clamp(min=0)

    num_history_frames = hist.shape[1]
    valid_len = torch.as_tensor(valid_history_len, dtype=torch.long, device=hist.device)
    if valid_len.ndim == 0:
        valid_len = valid_len.expand(hist.shape[0])
    first_valid = (num_history_frames - valid_len).clamp(min=0, max=num_history_frames)
    first_valid = first_valid.reshape(-1, 1)
    positions = torch.arange(
        num_history_frames, dtype=torch.long, device=hist.device
    ).reshape(1, -1)
    is_padding = positions < first_valid
    is_pinned_slot = (positions == first_valid) & (hist == 0)
    return rebased.masked_fill(is_padding | is_pinned_slot, 0)


__all__ = ["derive_event_zero_rope_anchor", "rebase_history_frame_indices"]
