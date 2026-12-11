from __future__ import annotations
import torch


def compute_chunk_obs_video_indices(
    *, action_horizon: int, action_chunk_size: int, num_video_frames: int
) -> torch.Tensor:
    """Sampled-video-frame index each action chunk's own observation reads.

    Derived from uniform alignment between action chunks and sampled video
    steps -- never hardcoded. `[num_chunks]` long tensor.
    """
    if num_video_frames <= 1:
        raise ValueError(
            f"`num_video_frames` must be > 1 for chunk-aligned obs, got {num_video_frames}"
        )
    if action_horizon % action_chunk_size != 0:
        raise ValueError(
            f"`action_horizon` ({action_horizon}) must be divisible by action_chunk_size ({action_chunk_size})."
        )
    video_transitions = num_video_frames - 1
    if action_horizon % video_transitions != 0:
        raise ValueError(
            "Cannot derive action/video alignment for chunk obs context: "
            f"action_horizon={action_horizon}, num_video_frames={num_video_frames}."
        )
    actions_per_video_step = action_horizon // video_transitions
    if action_chunk_size % actions_per_video_step != 0:
        raise ValueError(
            "`action_chunk_size` must align with sampled video frames for chunk obs context: "
            f"action_chunk_size={action_chunk_size}, actions_per_video_step={actions_per_video_step}."
        )
    sampled_video_step = action_chunk_size // actions_per_video_step
    num_chunks = action_horizon // action_chunk_size
    chunk_indices = torch.arange(num_chunks, dtype=torch.long) * sampled_video_step
    if int(chunk_indices[-1].item()) >= num_video_frames:
        raise ValueError(
            "Chunk-aligned obs frame index exceeds available sampled video frames: "
            f"max_index={int(chunk_indices[-1].item())}, num_video_frames={num_video_frames}."
        )
    return chunk_indices


def build_action_self_attention_mask(
    *,
    noisy_seq_len: int,
    chunk_size: int,
    device: torch.device,
    clean_seq_len: int = 0,
    noisy_position_offset: int = 0,
) -> torch.Tensor:
    """Bidirectional-within-chunk, causal-across-chunk self-attention mask
    for a standalone (non chunk-routed) action forward: every noisy chunk
    attends its own tokens and every earlier clean chunk, never a later one.
    """
    if noisy_seq_len <= 0:
        raise ValueError(f"`noisy_seq_len` must be positive, got {noisy_seq_len}")
    if chunk_size <= 0:
        raise ValueError(f"`chunk_size` must be positive, got {chunk_size}")
    if noisy_seq_len % chunk_size != 0:
        raise ValueError(
            f"`noisy_seq_len` ({noisy_seq_len}) must be divisible by `chunk_size` ({chunk_size})."
        )
    if clean_seq_len % chunk_size != 0:
        raise ValueError(
            f"`clean_seq_len` ({clean_seq_len}) must be divisible by `chunk_size` ({chunk_size})."
        )
    if noisy_position_offset % chunk_size != 0:
        raise ValueError(
            "`noisy_position_offset` must align to chunk_size, "
            f"got {noisy_position_offset} and {chunk_size}."
        )

    if clean_seq_len == 0:
        return torch.ones(
            (noisy_seq_len, noisy_seq_len), dtype=torch.bool, device=device
        )

    num_clean_chunks = clean_seq_len // chunk_size
    num_noisy_chunks = noisy_seq_len // chunk_size
    total_seq_len = clean_seq_len + noisy_seq_len
    mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

    clean_chunk_ids = torch.arange(num_clean_chunks, device=device).repeat_interleave(
        chunk_size
    )
    noisy_chunk_start = noisy_position_offset // chunk_size
    noisy_chunk_ids = (
        torch.arange(num_noisy_chunks, device=device) + noisy_chunk_start
    ).repeat_interleave(chunk_size)

    clean_to_clean = clean_chunk_ids.unsqueeze(1) >= clean_chunk_ids.unsqueeze(0)
    mask[:clean_seq_len, :clean_seq_len] = clean_to_clean

    noisy_to_noisy = noisy_chunk_ids.unsqueeze(1) == noisy_chunk_ids.unsqueeze(0)
    mask[clean_seq_len:, clean_seq_len:] = noisy_to_noisy

    noisy_to_clean = noisy_chunk_ids.unsqueeze(1) > clean_chunk_ids.unsqueeze(0)
    mask[clean_seq_len:, :clean_seq_len] = noisy_to_clean
    return mask

