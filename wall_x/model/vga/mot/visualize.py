"""In-training open-loop visualization of MoT windows.

Every ``logging.mot_visualize_interval`` steps the trainer takes the first
``mot_visualize_samples`` rows of the CURRENT batch, rebuilds their inputs
exactly as the training forward does (``mot_forward_preprocess``), and runs
one open-loop rollout from noise: the window's video latents and all of the
window's action chunks are denoised together over
``mot_visualize_denoise_steps`` synchronous steps (``mot_wan_forward``, the
same joint forward the loss runs once per training step, driven along the
INFERENCE schedules -- ``mot_video_inference_shift`` / ``mot_action_
inference_shift``, like serving). Frame 0 stays the clean current
observation, exactly as in the policy's prefill.

Under the rolling context every chunk reads its own context, the plan and
its own tokens -- there is no clean prefix from earlier chunks -- so "all
chunks in parallel" IS the chunk-AR rollout of one window
(``chunks_per_prefill = chunks``); per-chunk re-planning (``chunks_per_
prefill = 1``, what this recipe serves with) only re-imagines the plan at
every chunk start.

What goes to wandb (``wall_x.trainer.adapters.vga_model_adapter``):

* ``vis/video_<i>``: ``[ground truth | generated]`` mosaic frames, both
  through the VAE decoder (a fair comparison; pad frames of an event window
  shorter than the horizon are dimmed on the generated side), with the
  prompt text as caption;
* ``vis/actions_<i>``: one panel per action dim, predicted vs ground-truth
  normalized chunk-relative targets over the window, chunk boundaries and
  pad steps marked;
* ``vis/text``: a table row per sample (step, prompt, real chunks,
  per-chunk action MSE);
* scalars ``vis/action_mse_valid``, ``vis/action_mse_chunk<k>``,
  ``vis/video_psnr_valid``.

Nothing here touches a trainable weight or the training RNG: the rollout
runs under ``torch.no_grad()`` in eval mode with its own generator.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .action_video_kv_window import resolve_action_video_kv_window
from .forward import mot_wan_forward
from .loss import prepare_rolling_memory
from .video_loss_pad_mask import image_pad_to_video_latent_pad

ACTION_DIM_NAMES_EE20 = (
    ["L pos x", "L pos y", "L pos z"]
    + [f"L rot {i}" for i in range(6)]
    + ["L grip"]
    + ["R pos x", "R pos y", "R pos z"]
    + [f"R rot {i}" for i in range(6)]
    + ["R grip"]
)


@dataclass
class RolloutResult:
    video_latents: torch.Tensor      # [B, C, F, h, w] generated (frame 0 = clean obs)
    actions: torch.Tensor            # [B, T, D] predicted normalized targets
    latent_is_pad: Optional[torch.Tensor]  # [B, F] bool or None
    num_steps: int
    captions: Optional[List[str]] = None   # the text tower's decoded canvas per row, or None


@torch.no_grad()
def mot_open_loop_rollout(
    dit,
    action_tower,
    *,
    input_latents: torch.Tensor,
    i2v_condition: Optional[Dict[str, torch.Tensor]] = None,
    context: torch.Tensor,
    action_shape: Tuple[int, int, int],
    rolling_context_inputs: Dict[str, Any],
    main_video_temporal_position_ids: torch.Tensor,
    video_scheduler,
    action_scheduler,
    num_steps: int,
    video_attention_mask_mode: str,
    synchronous_denoising: bool,
    action_chunk_causal: bool,
    vae_temporal_downsample_factor: int,
    image_is_pad: Optional[torch.Tensor] = None,
    proprio_add: Optional[torch.Tensor] = None,
    action_branch_embedding: Optional[torch.Tensor] = None,
    video_clean_prefix_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    text_tower=None,
    text_state=None,
    text_decode_mode: str = "lockstep",
    text_decode=None,
) -> RolloutResult:
    """Denoise one window (video + every action chunk) from noise. Rolling
    context only (the recipe family this was written for); ``action_shape``
    is ``(B, action_horizon, action_dim)``. ``video_clean_prefix_mask``
    ``[B, F]`` (a takeover recovery window's executed prefix) keeps those
    latents clean throughout, as training does. ``text_tower``/``text_state``
    (together or not at all; ``text_tower.MotTextTower.serving_state``): the
    event-caption canvas rides along and is decoded the way serving decodes
    it (``text_tower.MotTextTower.decode_step``, ``text_decode_mode``
    ``lockstep`` = committed while it conditions the video, ``allmask`` =
    masked throughout; ``text_decode`` a ``DecodeSchedule``), the remainder
    filled by extra text passes on the finished video."""
    if rolling_context_inputs is None:
        raise ValueError("mot_open_loop_rollout supports the rolling context path only")
    if not synchronous_denoising or not action_chunk_causal:
        raise ValueError("the rolling context needs synchronous chunk-causal MoT")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if (text_tower is None) != (text_state is None):
        raise ValueError("text_tower and text_state must be given together")
    device = input_latents.device
    dtype = input_latents.dtype
    batch = int(input_latents.shape[0])

    memory = prepare_rolling_memory(
        dit,
        action_tower,
        rolling_context_inputs=rolling_context_inputs,
        context=context,
        input_latents=input_latents,
        image_is_pad=image_is_pad,
        vae_temporal_downsample_factor=vae_temporal_downsample_factor,
        video_attention_mask_mode=video_attention_mask_mode,
        action_branch_embedding=action_branch_embedding,
        use_gradient_checkpointing=False,
        text_tower=text_tower,
    )
    if text_state is not None and memory.history_text_kv is not None:
        # v3 history_read: the canvas reads the planner clip, as training does
        text_state = text_tower.attach_history(
            text_state, memory.history_text_kv, memory.history_text_key_mask
        )
    latent_is_pad = None
    if image_is_pad is not None:
        latent_is_pad = image_pad_to_video_latent_pad(
            image_is_pad.to(device=device, dtype=torch.bool),
            vae_temporal_downsample_factor=vae_temporal_downsample_factor,
            include_initial_video_step=True,
        )

    video = torch.randn(
        input_latents.shape, generator=generator, device=device, dtype=dtype
    )
    clean = None
    if video_clean_prefix_mask is not None:
        clean = video_clean_prefix_mask.to(device=device, dtype=torch.bool)[:, None, :, None, None]

    def _pin(x: torch.Tensor) -> torch.Tensor:
        x[:, :, 0:1] = input_latents[:, :, 0:1]
        return x if clean is None else torch.where(clean, input_latents, x)

    video = _pin(video)
    actions = torch.randn(action_shape, generator=generator, device=device, dtype=dtype)
    video_t, video_d = video_scheduler.build_inference_schedule(num_steps, device, dtype)
    action_t, action_d = action_scheduler.build_inference_schedule(num_steps, device, dtype)
    kv_window = resolve_action_video_kv_window(synchronous_denoising)
    if text_state is not None:
        from .text_tower import DecodeSchedule, video_progress

        if text_decode_mode not in ("lockstep", "allmask"):
            raise ValueError(f"text_decode_mode must be lockstep or allmask, got {text_decode_mode!r}")
        text_decode = text_decode or DecodeSchedule()

    def _forward(video_in, actions_in, video_ts, action_ts, state):
        return mot_wan_forward(
            dit,
            action_tower,
            latents=video_in,
            i2v_condition=i2v_condition,
            timestep=video_ts.expand(batch),
            context=context,
            action_tokens=actions_in,
            action_timestep=action_ts.expand(batch),
            action_text_context=context,
            action_video_kv_window=kv_window,
            video_attention_mask_mode=video_attention_mask_mode,
            action_proprio_add=proprio_add,
            action_branch_embedding=action_branch_embedding,
            action_clean_prefix=None,
            action_chunk_causal=action_chunk_causal,
            action_memory=memory.action_memory,
            main_video_temporal_position_ids=main_video_temporal_position_ids,
            history_video_kv_cache=memory.history_kv_cache,
            history_video_attention_mask=memory.history_attention_mask,
            video_clean_prefix_mask=video_clean_prefix_mask,
            use_gradient_checkpointing=False,
            text_tower=text_tower,
            text_state=state,
        )

    for i in range(num_steps):
        out = _forward(video, actions, video_t[i], action_t[i], text_state)
        video = _pin(video_scheduler.step(out["video_output"], video_d[i], video))
        actions = action_scheduler.step(out["action_output"], action_d[i], actions)
        if text_state is not None and text_decode_mode == "lockstep":
            # progress = 1 - sigma of the video the text just read (serving's rule)
            text_state = text_tower.decode_step(
                text_state, out["text_logits"],
                video_progress(float(video_t[i]) / video_scheduler.num_train_timesteps), text_decode,
            )
    captions = None
    if text_state is not None:
        # the same tail as serving: extra text passes on the finished video
        last_progress = video_progress(float(video_t[-1]) / video_scheduler.num_train_timesteps)
        for j in range(text_decode.extra_steps):
            if not bool((text_state.masked & text_state.canvas_mask).any()):
                break
            extra = _forward(video, actions, video_t[-1], action_t[-1], text_state)
            text_state = text_tower.decode_step(
                text_state, extra["text_logits"], text_decode.extra_progress(j, last_progress), text_decode
            )
        captions = list(text_tower.decode_text(text_state))
    return RolloutResult(
        video_latents=video, actions=actions, latent_is_pad=latent_is_pad,
        num_steps=int(num_steps), captions=captions,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def action_open_loop_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    action_is_pad: Optional[torch.Tensor],
    action_dof_mask: Optional[torch.Tensor],
    chunk_size: int,
) -> Dict[str, float]:
    """Masked MSE of the predicted normalized targets, overall and per chunk.
    ``pred``/``target`` ``[B, T, D]``; a step counts when it is not pad and
    the dof is present."""
    pred = pred.float()
    target = target.float().to(pred.device)
    valid = torch.ones(target.shape, dtype=torch.bool, device=pred.device)
    if action_is_pad is not None:
        valid &= ~action_is_pad.to(device=pred.device, dtype=torch.bool)[..., None]
    if action_dof_mask is not None:
        valid &= action_dof_mask.to(device=pred.device) > 0
    err = (pred - target) ** 2
    out: Dict[str, float] = {}
    total = valid.sum()
    out["action_mse_valid"] = float((err * valid).sum() / total.clamp(min=1))
    chunks = int(target.shape[1]) // int(chunk_size)
    for k in range(chunks):
        sl = slice(k * chunk_size, (k + 1) * chunk_size)
        v = valid[:, sl]
        out[f"action_mse_chunk{k}"] = float(
            (err[:, sl] * v).sum() / v.sum().clamp(min=1)
        )
    out["action_valid_fraction"] = float(valid.float().mean())
    return out


def video_psnr(
    pred: np.ndarray, target: np.ndarray, frame_valid: Optional[np.ndarray] = None
) -> float:
    """PSNR (dB) over uint8 frames ``[T, H, W, 3]``, valid frames only."""
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    if frame_valid is not None:
        keep = np.asarray(frame_valid, dtype=bool)
        if keep.shape[0] != p.shape[0]:
            raise ValueError("frame_valid must have one entry per frame")
        p, t = p[keep], t[keep]
    if p.size == 0:
        return float("nan")
    mse = float(((p - t) ** 2).mean())
    if mse <= 0.0:
        return 99.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def latents_to_uint8_frames(vae, latents: torch.Tensor, device) -> np.ndarray:
    """``[B, C, F, h, w]`` latents -> ``[B, T, H, W, 3]`` uint8 through the
    VAE decoder (``[-1, 1]`` -> ``[0, 255]``)."""
    pixels = vae.decode(latents, device=device)  # [B, 3, T, H, W] in [-1, 1]
    pixels = pixels.float().clamp(-1.0, 1.0)
    frames = ((pixels + 1.0) * 127.5).round().to(torch.uint8)
    return frames.permute(0, 2, 3, 4, 1).cpu().numpy()


def latent_pad_to_frame_pad(latent_is_pad: np.ndarray, num_frames: int, factor: int) -> np.ndarray:
    """``[F]`` latent pad flags -> ``[T]`` decoded-frame pad flags (frame 0 is
    latent 0; latent k >= 1 decodes ``factor`` frames)."""
    out = np.zeros(num_frames, dtype=bool)
    out[0] = bool(latent_is_pad[0])
    for k in range(1, len(latent_is_pad)):
        out[1 + (k - 1) * factor : 1 + k * factor] = bool(latent_is_pad[k])
    return out


def compose_side_by_side(
    truth: np.ndarray, generated: np.ndarray, pad_frames: Optional[np.ndarray] = None
) -> np.ndarray:
    """``[T, H, W, 3]`` x 2 -> ``[T, H, 2W (+ gap), 3]``; generated pad frames
    are dimmed to a third of their brightness."""
    gen = generated.copy()
    if pad_frames is not None:
        gen[np.asarray(pad_frames, dtype=bool)] //= 3
    gap = np.full((truth.shape[0], truth.shape[1], 8, 3), 255, dtype=np.uint8)
    return np.concatenate([truth, gap, gen], axis=2)


def write_mp4(frames: np.ndarray, path: str, fps: int = 10) -> str:
    """``[T, H, W, 3]`` uint8 -> H.264 mp4 through PyAV (no ffmpeg binary
    needed); even dimensions are required by yuv420p, so odd edges are
    cropped by one pixel."""
    import av

    frames = np.ascontiguousarray(frames)
    t, h, w, _ = frames.shape
    h -= h % 2
    w -= w % 2
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=int(fps))
    stream.width, stream.height = w, h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "fast"}
    for i in range(t):
        frame = av.VideoFrame.from_ndarray(frames[i, :h, :w], format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return path


def render_action_panels(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    chunk_size: int,
    action_is_pad: Optional[np.ndarray] = None,
    action_dof_mask: Optional[np.ndarray] = None,
    dim_names: Optional[Sequence[str]] = None,
    title: str = "",
) -> np.ndarray:
    """One panel per action dim: predicted (orange) vs ground truth (blue)
    over the window; chunk boundaries as dotted lines, pad steps shaded,
    absent dofs greyed. Returns an ``[H, W, 3]`` uint8 image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    horizon, dims = pred.shape
    names = list(dim_names) if dim_names is not None else [f"dim {i}" for i in range(dims)]
    cols = 5 if dims % 5 == 0 else 4
    rows = int(np.ceil(dims / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.1 * rows), sharex=True)
    axes = np.atleast_1d(axes).reshape(-1)
    steps = np.arange(horizon)
    pad = np.asarray(action_is_pad, dtype=bool) if action_is_pad is not None else None
    for d in range(dims):
        ax = axes[d]
        ax.plot(steps, target[:, d], color="#1f77b4", lw=1.2, label="truth")
        ax.plot(steps, pred[:, d], color="#ff7f0e", lw=1.2, label="pred")
        for b in range(chunk_size, horizon, chunk_size):
            ax.axvline(b, color="#999999", lw=0.6, ls=":")
        if pad is not None and pad.any():
            first = int(np.argmax(pad))
            ax.axvspan(first, horizon - 1, color="#000000", alpha=0.08, lw=0)
        if action_dof_mask is not None and not bool(np.asarray(action_dof_mask)[:, d].any()):
            ax.set_facecolor("#dddddd")
        ax.set_title(names[d], fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[dims:]:
        ax.axis("off")
    axes[0].legend(fontsize=6, loc="upper left")
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)
    from PIL import Image

    return np.asarray(Image.open(buf).convert("RGB"))


def slice_batch(batch: Any, rows: int, batch_size: int) -> Any:
    """The first ``rows`` rows of a collated batch: tensors / arrays / lists
    whose leading dimension is ``batch_size`` are cut along it, dicts
    recursively, everything else (per-batch constants such as the view name
    list) untouched."""
    if torch.is_tensor(batch) or isinstance(batch, np.ndarray):
        if batch.ndim > 0 and batch.shape[0] == batch_size:
            return batch[:rows]
        return batch
    if isinstance(batch, dict):
        result = {}
        for k, v in batch.items():
            # default_collate transposes per-sample camera masks into three
            # [B] tensors. This is a view axis, not a list of batch rows.
            if k == "camera_valid_mask" and isinstance(v, (list, tuple)):
                result[k] = type(v)(slice_batch(view, rows, batch_size) for view in v)
            else:
                result[k] = slice_batch(v, rows, batch_size)
        return result
    if isinstance(batch, (list, tuple)) and len(batch) == batch_size:
        return type(batch)(batch[:rows])
    return batch


__all__ = [
    "ACTION_DIM_NAMES_EE20",
    "RolloutResult",
    "action_open_loop_metrics",
    "compose_side_by_side",
    "latent_pad_to_frame_pad",
    "latents_to_uint8_frames",
    "mot_open_loop_rollout",
    "render_action_panels",
    "slice_batch",
    "video_psnr",
    "write_mp4",
]
