"""Previous-window video clip as visual history (``model.mot_history_clip``).

Instead of ``num_history_frames`` sparse still frames encoded one by one,
the history is the raw frames of the previous ``action_horizon`` env steps,
sampled every ``history_stride`` (= the data side's video stride) steps and
VAE-encoded as ONE clip together with the current frame -- the window's own
encoding convention (``1 + 4k`` raw frames -> ``1 + k`` causal latents), so
the history K/V carries scene dynamics. The model's ``num_history_frames``
then counts these LATENTS (``clip_latent_count``); latent ``i`` ends
``(N - 1 - i) * 4 * history_stride`` env steps before the current frame and
sits at that fixed offset on the RoPE time axis (no per-row rebase: the clip
is always exactly the previous window). Both training
(``build_training_inputs``) and serving (``MotChunkARPolicy``) build the clip
through these helpers, so the two stay bit-identical by construction.

Near an episode start the data side delivers zero-filled, invalid leading
slots (``video_history_valid_len`` real frames, right-aligned); a causal
VAE would smear those zeros into the neighbouring latents, so the invalid
slots are edge-filled with the earliest real frame (the robot standing
still before the episode) and a latent counts as valid only when its LAST
raw frame is real (``clip_valid_latents``). The clip's last latent ends at
the current step: the joint memory's equal-step de-duplication then keeps
it and drops the window's chunk-0 still, on both sides alike.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from wm_infer.models.vga.modeling.base import WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR

_F = WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR


def clip_raw_frames(num_history_latents: int) -> int:
    """Raw history frames (excluding the current frame) behind ``num_history_
    latents`` clip latents."""
    if num_history_latents < 2:
        raise ValueError(
            f"a history clip needs >= 2 latents, got {num_history_latents}"
        )
    return (num_history_latents - 1) * _F


def clip_latent_count(raw_frames: int) -> int:
    if raw_frames <= 0 or raw_frames % _F:
        raise ValueError(
            f"history clip raw frames must be a positive multiple of {_F}, got "
            f"{raw_frames}"
        )
    return 1 + raw_frames // _F


def edge_fill_history(
    frames: torch.Tensor, valid_len: torch.Tensor, fallback: torch.Tensor
) -> torch.Tensor:
    """``frames`` ``[B, C, N, H, W]`` with ``valid_len[b]`` real slots
    right-aligned: fill each row's leading invalid slots with its earliest
    real frame, or with ``fallback`` ``[B, C, H, W]`` (the current frame)
    when the row has no real frame at all."""
    batch, _, count, _, _ = frames.shape
    valid_len = valid_len.to(device=frames.device, dtype=torch.long).clamp(0, count)
    first_valid = (count - valid_len).clamp(max=count - 1)
    source = frames[torch.arange(batch, device=frames.device), :, first_valid]
    source = torch.where(
        (valid_len > 0).view(batch, 1, 1, 1), source, fallback.to(frames)
    )
    slot = torch.arange(count, device=frames.device).view(1, 1, count, 1, 1)
    invalid = slot < (count - valid_len).view(batch, 1, 1, 1, 1)
    return torch.where(invalid, source.unsqueeze(2), frames)


def assemble_clip(history: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """``[B, C, raw, H, W]`` history followed by the current ``[B, C, H, W]``
    frame: the ``1 + raw`` frame clip the VAE encodes."""
    if history.shape[2] % _F:
        raise ValueError(
            f"history clip raw frames must be a multiple of {_F}, got "
            f"{history.shape[2]}"
        )
    return torch.cat((history, current.to(history).unsqueeze(2)), dim=2)


def clip_valid_latents(valid_len: torch.Tensor, raw_frames: int) -> torch.Tensor:
    """``[B]``: how many of the clip's latents (from the END) are real -- a
    latent is real when its last raw frame is; the current-frame latent
    always is."""
    valid_len = valid_len.to(dtype=torch.long).clamp(0, raw_frames)
    ends = torch.arange(0, raw_frames, _F, device=valid_len.device)
    real = ends[None, :] >= (raw_frames - valid_len)[:, None]
    return 1 + real.sum(dim=1)


def clip_history_position_ids(
    *, anchor: int, num_latents: int, latent_steps: int, rope_stride: int, device
) -> torch.Tensor:
    """``[num_latents]`` RoPE positions: latent ``i`` ends ``(N - 1 - i) *
    latent_steps`` env steps before the current frame at ``anchor``."""
    offsets = (
        num_latents - 1 - torch.arange(num_latents, device=device)
    ) * latent_steps
    return anchor - offsets // rope_stride


def clip_observation_steps(
    current_step: torch.Tensor, *, num_latents: int, latent_steps: int
) -> torch.Tensor:
    """``[B, num_latents]`` env step each latent observes up to (its last
    raw frame), relative to the same origin as ``current_step`` ``[B]``."""
    offsets = (
        num_latents - 1 - torch.arange(num_latents, device=current_step.device)
    ) * latent_steps
    return current_step.to(torch.long)[:, None] - offsets[None, :]


class ClipFrameBuffer:
    """Serving-side raw-frame ring buffer: the frames observed every
    ``stride`` env steps, most recent last, at most ``raw_frames`` of them."""

    def __init__(self, *, raw_frames: int, stride: int):
        if raw_frames <= 0 or stride <= 0:
            raise ValueError("ClipFrameBuffer needs raw_frames > 0 and stride > 0")
        self.raw_frames = int(raw_frames)
        self.stride = int(stride)
        self.frames: List[torch.Tensor] = []
        self.steps: List[int] = []

    def reset(self) -> None:
        self.frames, self.steps = [], []

    def __len__(self) -> int:
        return len(self.frames)

    def append(self, frames: Sequence[torch.Tensor], steps: Sequence[int]) -> None:
        """``frames``: ``[B, C, H, W]`` each, at consecutive ``stride``-spaced
        env steps continuing the buffer."""
        if len(frames) != len(steps):
            raise ValueError("frames and steps differ in length")
        for frame, step in zip(frames, steps):
            if self.steps and int(step) != self.steps[-1] + self.stride:
                raise ValueError(
                    f"history clip frames must arrive every {self.stride} env steps: "
                    f"got step {step} after {self.steps[-1]}"
                )
            self.frames.append(frame.detach())
            self.steps.append(int(step))
        if len(self.frames) > self.raw_frames:
            self.frames = self.frames[-self.raw_frames :]
            self.steps = self.steps[-self.raw_frames :]

    def history(self, current: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """``([B, C, raw_frames, H, W], valid_len)``: the buffer left-padded
        (edge-filled) to ``raw_frames`` slots, plus how many are real."""
        count = len(self.frames)
        if count:
            stacked = torch.stack(self.frames, dim=2)
        else:
            stacked = current.new_zeros(
                current.shape[0], current.shape[1], 0, *current.shape[2:]
            )
        pad = self.raw_frames - count
        if pad > 0:
            stacked = torch.cat(
                (
                    stacked.new_zeros(*stacked.shape[:2], pad, *stacked.shape[3:]),
                    stacked,
                ),
                dim=2,
            )
        valid = torch.full(
            (current.shape[0],), count, dtype=torch.long, device=current.device
        )
        return edge_fill_history(stacked, valid, current), count


__all__ = [
    "ClipFrameBuffer",
    "assemble_clip",
    "clip_history_position_ids",
    "clip_latent_count",
    "clip_observation_steps",
    "clip_raw_frames",
    "clip_valid_latents",
    "edge_fill_history",
]
