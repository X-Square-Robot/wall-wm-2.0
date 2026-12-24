# Adapted from DiffSynth-Studio for standalone inference. See THIRD_PARTY_NOTICES.md.
"""Pack events into one varlen DiT sequence.

Each event is ``[text | C | audio | video]``: Qwen states of the keyframe
image and instruction, the clean keyframe latent, the audio latents (two
channels, channel-major) and the noised video latents. Every event restarts
at RoPE time 0 and owns four timestep rows (video, audio, C, unused).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import H3Spec

VIDEO_TAG, AUDIO_TAG = 0, 2
FRAME_RESCALE = 5.0 / 3.0
FRAMES_PER_LATENT = (1, 4, 4, 4, 4)


@dataclass
class EventInput:
    text: torch.Tensor
    text_tags: torch.Tensor
    c_latent: torch.Tensor
    c_t: float
    audio: torch.Tensor
    audio_t: float
    video: torch.Tensor
    video_t: float


@dataclass
class ActionInput:
    values: torch.Tensor
    t: torch.Tensor
    embodiment: torch.Tensor
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    events: list[int] | None = None
    dof_mask: torch.Tensor | None = None


@dataclass
class PackedSeq:
    text: torch.Tensor           # [N_text, text_dim]
    text_pos: torch.Tensor
    text_segments: list          # (start, end) of every event's text rows in ``text``
    vis_rows: torch.Tensor       # [N_vis, 96] C and video patch rows
    vis_pos: torch.Tensor
    audio_rows: torch.Tensor     # [N_audio, 32]
    audio_pos: torch.Tensor
    out_pos: torch.Tensor        # noised video rows
    positions: torch.Tensor      # [rows, 3] fp32
    tags: torch.Tensor
    t_index: torch.Tensor
    t_table: torch.Tensor        # [time_table_rows] fp32
    cu_seqlens: torch.Tensor
    max_seqlen: int
    video_shapes: list           # (T, h, w) per event
    audio_shapes: list           # (channels, A) per event


def patchify(latent):
    """[1, C, T, h, w] -> [T * h/2 * w/2, C * 4]."""
    _, c, t, h, w = latent.shape
    rows = latent.reshape(c, t, h // 2, 2, w // 2, 2).permute(1, 2, 4, 0, 3, 5)
    return rows.reshape(t * (h // 2) * (w // 2), c * 4).contiguous()


def unpatchify(rows, t, h, w):
    c = rows.shape[-1] // 4
    latent = rows.reshape(t, h // 2, w // 2, c, 2, 2).permute(3, 0, 1, 4, 2, 5)
    return latent.reshape(1, c, t, h, w).contiguous()


def _event(ev: EventInput):
    lt = ev.text.shape[0]
    _, _, t, h, w = ev.video.shape
    channels, _, steps = ev.audio.shape
    frame = (h // 2) * (w // 2)
    o_audio = lt + frame
    o_video = o_audio + channels * steps
    n = o_video + t * frame

    sqrt_area = np.sqrt(h * w)
    axes = []
    for size in (h, w):
        left = (1.0 - size / sqrt_area) * 0.5
        axes.append(torch.from_numpy(np.linspace(left, left + size / sqrt_area, size // 2, endpoint=False) * 32))
    hh, ww = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)
    spans = torch.tensor([FRAME_RESCALE * FRAMES_PER_LATENT[i % 5] for i in range(t)], dtype=torch.float64)
    times = float(lt) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])

    pos = torch.zeros(n, 3, dtype=torch.float64)
    pos[:lt, 0] = torch.arange(lt, dtype=torch.float64)
    pos[lt:o_audio, 0] = float(lt)
    pos[lt:o_audio, 1:] = grid
    video = pos[o_video:].view(t, frame, 3)
    video[:, :, 0] = times[:, None]
    video[:, :, 1:] = grid[None]
    pos[o_audio:o_video, 0] = (float(lt) + torch.arange(steps, dtype=torch.float64)).repeat(channels)
    pos[o_audio:o_audio + steps, 2] = float(axes[1][0])
    pos[o_audio + steps:o_video, 2] = float(axes[1][-1])

    tags = torch.full((n,), VIDEO_TAG, dtype=torch.long)
    tags[:lt] = ev.text_tags.to("cpu", torch.long)
    tags[o_audio:o_video] = AUDIO_TAG
    slot = torch.zeros(n, dtype=torch.long)
    slot[lt:o_audio] = 2
    slot[o_audio:o_video] = 1
    return dict(n=n, lt=lt, text=(0, lt), c=(lt, o_audio), audio=(o_audio, o_video), video=(o_video, n), pos=pos,
                tags=tags, slot=slot, video_shape=(t, h, w), audio_shape=(channels, steps))


def pack_events(events: list[EventInput], spec: H3Spec) -> PackedSeq:
    device = events[0].text.device
    lays = [_event(ev) for ev in events]
    offsets = np.cumsum([0] + [lay["n"] for lay in lays]).tolist()
    text_offsets = np.cumsum([0] + [lay["lt"] for lay in lays]).tolist()
    t_table = []
    for ev in events:
        t_table += [float(ev.video_t), float(ev.audio_t), float(ev.c_t), 1.0]
    t_table += [0.0] * (spec.time_table_rows - len(t_table))

    def rows(*parts):
        return torch.cat([torch.arange(o + lay[p][0], o + lay[p][1]) for o, lay in zip(offsets, lays)
                          for p in parts]).to(device)

    return PackedSeq(
        text=torch.cat([ev.text for ev in events]),
        text_pos=rows("text"),
        text_segments=list(zip(text_offsets[:-1], text_offsets[1:])),
        vis_rows=torch.cat([torch.cat([patchify(ev.c_latent), patchify(ev.video)]) for ev in events]),
        vis_pos=rows("c", "video"),
        audio_rows=torch.cat([ev.audio.permute(0, 2, 1).reshape(-1, ev.audio.shape[1]) for ev in events]),
        audio_pos=rows("audio"),
        out_pos=rows("video"),
        positions=torch.cat([lay["pos"] for lay in lays]).to(torch.float32).to(device),
        tags=torch.cat([lay["tags"] for lay in lays]).to(device),
        t_index=torch.cat([4 * k + lay["slot"] for k, lay in enumerate(lays)]).to(device),
        t_table=torch.tensor(t_table, dtype=torch.float32, device=device),
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        max_seqlen=max(lay["n"] for lay in lays),
        video_shapes=[lay["video_shape"] for lay in lays],
        audio_shapes=[lay["audio_shape"] for lay in lays],
    )


def unpack(seq: PackedSeq, video: torch.Tensor, audio: torch.Tensor):
    """Per-event ``[1, 24, T, h, w]`` video and ``[channels, 32, A]`` audio outputs of ``forward_video``."""
    videos, audios, v0, a0 = [], [], 0, 0
    for (t, h, w), (channels, steps) in zip(seq.video_shapes, seq.audio_shapes):
        n = t * (h // 2) * (w // 2)
        videos.append(unpatchify(video[v0:v0 + n], t, h, w))
        audios.append(audio[a0:a0 + channels * steps].reshape(channels, steps, -1).permute(0, 2, 1).contiguous())
        v0, a0 = v0 + n, a0 + channels * steps
    return videos, audios


def action_positions(text_len: int, slots: int, k: int = 2) -> torch.Tensor:
    """Action slot j sits at RoPE time ``Lt + 5/3 * (j + 1) / k`` on the video frame axis."""
    pos = torch.zeros(slots, 3, dtype=torch.float64)
    pos[:, 0] = float(text_len) + FRAME_RESCALE * ((torch.arange(slots, dtype=torch.float64) + 1.0) / float(k))
    return pos.to(torch.float32)


def legal_frames(frames: int) -> int:
    """Smallest length >= ``frames`` of the form 17q + 1 + 4m (m <= 4)."""
    q, r = divmod(frames - 1, 17)
    return 17 * q + 1 + 4 * -(-r // 4)


def latents_of(frames: int) -> int:
    q, r = divmod(frames - 1, 17)
    return 5 * q + 1 + r // 4


def audio_latents_of(frames: int) -> int:
    return round(frames / 24.0 * 40.0)
