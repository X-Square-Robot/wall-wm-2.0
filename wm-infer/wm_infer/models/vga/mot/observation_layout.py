from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..modeling.wan_dit import WanModel
from typing import Any, Optional, Tuple
import torch
from wm_infer.models.vga.modeling.base import WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR
from .history_clip import clip_history_position_ids
from .rope_anchor import derive_event_zero_rope_anchor, rebase_history_frame_indices


def _left_pad_history(history: torch.Tensor, length: int) -> torch.Tensor:
    if history.shape[2] > length:
        history = history[:, :, -length:]
    missing = length - int(history.shape[2])
    if missing <= 0:
        return history
    padding = history.new_zeros(
        history.shape[0], history.shape[1], missing, history.shape[3], history.shape[4]
    )
    return torch.cat((padding, history), dim=2)


def mot_history_and_window_position_ids(
    *,
    num_history_frames: int,
    num_video_frames: int,
    device: torch.device,
    event_zero_rope: bool = False,
    history_stride: Optional[int] = None,
    video_rope_frame_stride: Optional[int] = None,
    action_horizon: Optional[int] = None,
    current_frame_index: Any = None,
    history_frame_indices: Any = None,
    video_history_valid_len: Any = None,
    history_clip: bool = False,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """``(history_temporal_position_ids, main_video_temporal_position_ids
    [num_video_frames])`` -- the ONE call site both ``build_mot_training_
    inputs`` (training) and ``MotChunkARPolicy`` (serving) use, selecting
    between two conventions via ``event_zero_rope``; neither scheme is
    reimplemented inline anywhere else.

    ``event_zero_rope=False`` (default): plain sequential token order, see
    this module's own docstring. ``history_stride``/``video_rope_frame_stride``/``action_horizon``/
    ``current_frame_index``/``history_frame_indices``/``video_history_
    valid_len`` must all be omitted (``None``) -- they have no meaning under
    this scheme. ``history_temporal_position_ids`` is 1D ``[num_history_
    frames]``.

    ``event_zero_rope=True``: ``wm_infer.models.vga.mot.rope_anchor``'s
    constant-anchor, rebased-history scheme. ``history_stride``/
    ``video_rope_frame_stride``/``action_horizon`` are required (fed
    straight to ``derive_event_zero_rope_anchor``).
    ``main_video_temporal_position_ids`` is always ``anchor +
    arange(num_video_frames)`` -- a recipe-level constant, identical on
    every prefill / every training row, so it never needs
    ``current_frame_index``/``history_frame_indices``/``video_history_
    valid_len``.
    History positions depend on elapsed time. Supply each row's current and
    history frame indices in video RoPE steps, plus ``video_history_valid_len``
    to identify padding and the pinned first frame. Omit both frame indices
    when only the fixed main-video positions are needed.

    ``history_temporal_position_ids`` is genuinely per-row here: ``[B,
    num_history_frames]``, ``B`` matching ``current_frame_index``/
    ``history_frame_indices``'s own row count (1 for a serving policy's
    single lockstepped episode-time state, the real training batch size for
    ``build_mot_training_inputs``) -- ``forward.py``'s
    ``build_video_window_rope_freqs`` and ``loss.py``'s history K/V prefix
    both carry that batch dimension through end to end, so a ragged batch
    (rows at different real elapsed history depth) works like any other."""
    if not event_zero_rope:
        if any(
            value is not None
            for value in (
                history_stride,
                video_rope_frame_stride,
                action_horizon,
                current_frame_index,
                history_frame_indices,
                video_history_valid_len,
            )
        ):
            raise ValueError(
                "mot_history_and_window_position_ids: history_stride/"
                "video_rope_frame_stride/action_horizon/current_frame_index/"
                "history_frame_indices/video_history_valid_len only apply "
                "when event_zero_rope=True."
            )
        history_ids = torch.arange(num_history_frames, device=device)
        window_ids = torch.arange(
            num_history_frames, num_history_frames + num_video_frames, device=device
        )
        return history_ids, window_ids

    if (
        history_stride is None
        or video_rope_frame_stride is None
        or action_horizon is None
    ):
        raise ValueError(
            "mot_history_and_window_position_ids: event_zero_rope=True "
            "requires history_stride, video_rope_frame_stride, and "
            "action_horizon (derive_event_zero_rope_anchor's own inputs)."
        )
    anchor = derive_event_zero_rope_anchor(
        num_history_frames=num_history_frames,
        history_stride=history_stride,
        video_rope_frame_stride=video_rope_frame_stride,
        action_horizon=action_horizon,
    )
    window_ids = anchor + torch.arange(num_video_frames, device=device)

    if history_clip:
        # model.mot_history_clip: the clip is always exactly the previous
        # window, so every latent sits at a fixed offset behind the anchor
        # (history_clip.py) -- no per-row lattice rebase, nothing to leak.
        history_ids = clip_history_position_ids(
            anchor=anchor,
            num_latents=num_history_frames,
            latent_steps=WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR * int(history_stride),
            rope_stride=int(video_rope_frame_stride),
            device=device,
        )
        return history_ids, window_ids
    if current_frame_index is None or history_frame_indices is None:
        return None, window_ids

    if video_history_valid_len is None:
        raise ValueError(
            "mot_history_and_window_position_ids: event_zero_rope=True with "
            "current_frame_index/history_frame_indices also requires "
            "video_history_valid_len -- rebase_history_frame_indices needs "
            "each row's own valid length to tell a padded/pinned slot from a "
            "genuine history frame that happens to land on the same lattice "
            "index (see rope_anchor.py's own docstring)."
        )

    rebased = rebase_history_frame_indices(
        current_frame_index=current_frame_index,
        history_frame_indices=history_frame_indices,
        event_zero_rope_offset=anchor,
        valid_history_len=video_history_valid_len,
    )
    if rebased.shape[0] == 0:
        raise ValueError(
            "mot_history_and_window_position_ids: history_frame_indices has "
            "zero rows."
        )
    history_ids = rebased.to(device=device)
    return history_ids, window_ids


def _encode_frames_independently(
    vae, pixels: torch.Tensor, *, device: torch.device, runtime=None,
) -> torch.Tensor:
    """VAE-encode each of ``pixels``' ``[B, C, N, H, W]`` frames as its own
    standalone 1-frame clip (see module docstring), returning
    ``[B, z_dim, N, H', W']`` -- exactly ``N`` latent frames, never fewer."""
    batch, channels, num_frames, height, width = pixels.shape
    flat = pixels.transpose(1, 2).reshape(
        batch * num_frames, channels, 1, height, width
    )
    encoded = (vae.encode(flat, device=device) if runtime is None
               else runtime.encode_video(vae, flat, device))
    z_dim = encoded.shape[1]
    return (
        encoded.reshape(batch, num_frames, z_dim, encoded.shape[3], encoded.shape[4])
        .transpose(1, 2)
        .contiguous()
    )





def _video_tokens_per_frame(dit: WanModel, input_latents: torch.Tensor) -> int:
    patch_h, patch_w = dit.patch_size[1], dit.patch_size[2]
    return (int(input_latents.shape[3]) // patch_h) * (
        int(input_latents.shape[4]) // patch_w
    )

