"""Video history K/V prefix bookkeeping for MoT training: validity length
resolution, the causal+valid mask history's own encoding pass attends
under, and the mask the main window uses to read history's cached K/V.

The masks below have always been per-row (built from each sample's own
`valid_history_len`, right-aligning real slots to the END of the
`[num_history_frames]` axis) -- that has never depended on whether the
actual RoPE POSITION each slot claims is shared across the batch (the
`arange` scheme) or genuinely per-row (`event_zero_rope`,
`rope_anchor.rebase_history_frame_indices`, threaded through `forward.py`'s
`build_video_window_rope_freqs`); this module only ever computed masks over
FRAME SLOT INDICES (0..N-1), never position values.
"""

from __future__ import annotations


import torch


def resolve_video_history_valid_len(
    raw_valid_len,
    *,
    batch_size: int,
    num_history_frames: int,
    device: torch.device,
) -> torch.Tensor:
    """`[B]` long tensor, each entry in `[0, num_history_frames]`: how many
    of that sample's `num_history_frames` slots (from the END) hold a real
    frame."""
    if raw_valid_len is None:
        raise ValueError(
            "`video_history_valid_len` is required when `num_history_frames` "
            f"is {num_history_frames}."
        )
    valid_len = torch.as_tensor(raw_valid_len, device=device, dtype=torch.long)
    if valid_len.ndim == 0:
        valid_len = valid_len.expand(batch_size)
    if valid_len.ndim != 1 or int(valid_len.shape[0]) != batch_size:
        raise ValueError(
            "`video_history_valid_len` must be scalar or [B], got shape "
            f"{tuple(valid_len.shape)} for batch_size={batch_size}."
        )
    if bool(((valid_len < 0) | (valid_len > num_history_frames)).any().item()):
        raise ValueError(
            f"`video_history_valid_len` must be in [0, {num_history_frames}], "
            f"got {valid_len.detach().cpu().tolist()}."
        )
    return valid_len


def build_history_video_frame_mask(
    *,
    num_history_frames: int,
    valid_history_len: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """`[B, N, N]` causal-and-valid mask for history's OWN self-attention
    during the prefill pass: frame `i` attends frame `j <= i`, and both must
    be valid (a sample with `valid_history_len < num_history_frames` has its
    EARLIEST slots invalid -- right-aligned padding)."""
    frame_ids = torch.arange(num_history_frames, device=device)
    causal = frame_ids.unsqueeze(1) >= frame_ids.unsqueeze(0)
    history_positions = torch.arange(num_history_frames, device=device).unsqueeze(0)
    valid_history_len = valid_history_len.to(device=device)
    first_valid_history = (num_history_frames - valid_history_len).unsqueeze(1)
    valid_frames = history_positions >= first_valid_history
    return causal.unsqueeze(0) & valid_frames.unsqueeze(1) & valid_frames.unsqueeze(2)


def expand_frame_mask_to_token_mask(
    frame_mask: torch.Tensor, tokens_per_frame: int
) -> torch.Tensor:
    """Expand a `[..., Fq, Fk]` frame mask to `[..., Fq*T, Fk*T]`."""
    return frame_mask.repeat_interleave(tokens_per_frame, dim=-2).repeat_interleave(
        tokens_per_frame, dim=-1
    )


def build_main_video_history_prefix_mask(
    *,
    valid_history_len: torch.Tensor,
    num_history_frames: int,
    video_tokens_per_frame: int,
    video_seq_len_q: int,
    device: torch.device,
) -> torch.Tensor:
    """`[B, Sv_query, Shist]` mask the MAIN window's own self-attention uses
    to read history's cached K/V: every query row sees every VALID history
    token (no causal constraint -- the whole main window is temporally
    after all of history), invalid (padding) history tokens are excluded
    for every query, for every sample."""
    positions = torch.arange(num_history_frames, device=device)
    first_valid = (num_history_frames - valid_history_len).clamp(min=0).unsqueeze(1)
    valid_frame_mask = positions.unsqueeze(0) >= first_valid  # [B, N]
    valid_token_mask = valid_frame_mask.repeat_interleave(
        video_tokens_per_frame, dim=1
    )  # [B, N*T]
    return valid_token_mask.unsqueeze(1).expand(-1, video_seq_len_q, -1)


def effective_history_frames(valid_history_len: torch.Tensor) -> int:
    return int(valid_history_len.max().item())


__all__ = [
    "resolve_video_history_valid_len",
    "build_history_video_frame_mask",
    "expand_frame_mask_to_token_mask",
    "build_main_video_history_prefix_mask",
    "effective_history_frames",
]
