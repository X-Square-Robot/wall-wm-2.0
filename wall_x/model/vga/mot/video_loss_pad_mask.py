"""Pad-aware video diffusion loss for MoT's chunk-AR training windows.

The fixed-length VGA video loss never masks padded frames, because its
windows never carry any. MoT's variable-length windows do, so this module
provides frame-to-latent pad alignment for the video loss and a pad-masked
reduction for the action loss. Both are decoupled from ``self.*`` config
reads (``vae_temporal_downsample_factor`` becomes an explicit argument) so
both are independently testable, matching ``action_chunk_geometry.py``'s
"pure functions over explicit arguments" convention.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def image_pad_to_video_latent_pad(
    image_is_pad: torch.Tensor,
    *,
    vae_temporal_downsample_factor: int,
    include_initial_video_step: bool,
) -> torch.Tensor:
    """Frame-level ``image_is_pad`` ``[B, num_frames]`` to latent-level
    ``video_is_pad`` ``[B, num_latent_steps]``.

    A latent step is pad only when every raw frame it downsamples from is
    pad. The first raw frame is its own latent step (VAE temporal
    downsampling keeps frame 0 unshared); every later latent step folds
    ``vae_temporal_downsample_factor`` raw frames.
    """
    if vae_temporal_downsample_factor <= 0:
        raise ValueError(
            "`vae_temporal_downsample_factor` must be positive, got "
            f"{vae_temporal_downsample_factor}."
        )
    if image_is_pad.ndim != 2:
        raise ValueError(
            f"`image_is_pad` must be 2D [B, num_frames], got shape {tuple(image_is_pad.shape)}"
        )
    if image_is_pad.shape[1] < 1:
        raise ValueError("`image_is_pad` must contain at least one frame.")
    if (image_is_pad.shape[1] - 1) % vae_temporal_downsample_factor != 0:
        raise ValueError(
            "Cannot align `image_is_pad` with video latent steps: "
            f"num_frames={image_is_pad.shape[1]}, "
            f"vae_temporal_downsample_factor={vae_temporal_downsample_factor}."
        )

    tail_is_pad = image_is_pad[:, 1:]
    latent_tail_is_pad = tail_is_pad.view(
        image_is_pad.shape[0], -1, vae_temporal_downsample_factor
    ).all(dim=2)
    if include_initial_video_step:
        return torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
    return latent_tail_is_pad


def compute_video_loss_per_sample(
    pred_video: torch.Tensor,
    target_video: torch.Tensor,
    image_is_pad: Optional[torch.Tensor],
    *,
    vae_temporal_downsample_factor: int,
    include_initial_video_step: bool,
    spatial_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-sample video MSE, masking out latent steps whose source frames
    are entirely padding. ``pred_video``/``target_video``:
    ``[B, C, T_latent, H, W]``. ``image_is_pad=None`` skips masking entirely
    (an all-real batch). ``spatial_valid`` (``[B, H, W]`` bool, optional):
    latent positions that are real content -- a rig missing a camera gets
    that mosaic tile black-filled by the data side
    (``video_required_views``'s ``camera_valid_mask``), and those positions
    must not be video targets (``build_training_inputs.
    build_mosaic_view_valid_mask``). ``None`` keeps the plain spatial mean."""
    if spatial_valid is None:
        video_loss_token = F.mse_loss(
            pred_video.float(), target_video.float(), reduction="none"
        ).mean(dim=(1, 3, 4))
    else:
        if spatial_valid.shape != (
            pred_video.shape[0],
            pred_video.shape[3],
            pred_video.shape[4],
        ):
            raise ValueError(
                "`spatial_valid` must be [B, H, W] matching the latent grid, got "
                f"{tuple(spatial_valid.shape)} vs {tuple(pred_video.shape)}."
            )
        per_position = F.mse_loss(
            pred_video.float(), target_video.float(), reduction="none"
        ).mean(
            dim=1
        )  # [B, T, H, W]
        weight = spatial_valid.to(device=per_position.device, dtype=per_position.dtype)[
            :, None
        ]
        video_loss_token = (per_position * weight).sum(dim=(2, 3)) / weight.sum(
            dim=(2, 3)
        ).clamp(min=1.0)
    if image_is_pad is None:
        return video_loss_token.mean(dim=1)

    video_is_pad = image_pad_to_video_latent_pad(
        image_is_pad,
        vae_temporal_downsample_factor=vae_temporal_downsample_factor,
        include_initial_video_step=include_initial_video_step,
    )
    if video_is_pad.shape[1] != video_loss_token.shape[1]:
        raise ValueError(
            "`image_is_pad` does not align with `pred_video`'s latent steps: "
            f"got {video_is_pad.shape[1]} vs {video_loss_token.shape[1]}."
        )
    valid = (~video_is_pad).to(
        device=video_loss_token.device, dtype=video_loss_token.dtype
    )
    valid_sum = valid.sum(dim=1).clamp(min=1.0)
    return (video_loss_token * valid).sum(dim=1) / valid_sum


def masked_action_loss_per_sample(
    action_loss_token: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
) -> torch.Tensor:
    """Per-sample action MSE reduction over the chunk/token axis, masking
    out padded chunks. ``action_loss_token``: ``[B, T]`` (already reduced
    over the action-dim axis). ``action_is_pad=None`` skips masking."""
    if action_is_pad is None:
        return action_loss_token.mean(dim=1)
    if action_is_pad.shape != action_loss_token.shape:
        raise ValueError(
            "`action_is_pad` does not align with `action_loss_token`: "
            f"got {tuple(action_is_pad.shape)} vs {tuple(action_loss_token.shape)}."
        )
    valid = (~action_is_pad).to(
        device=action_loss_token.device, dtype=action_loss_token.dtype
    )
    valid_sum = valid.sum(dim=1).clamp(min=1.0)
    return (action_loss_token * valid).sum(dim=1) / valid_sum


def action_loss_per_token(
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    action_dof_mask: Optional[torch.Tensor] = None,
    dim_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-token action MSE ``[B, T]``: the mean over the action-dim axis,
    or -- with ``action_dof_mask`` (``[B, T, action_dim]`` bool, True =
    real target) -- the mean over the VALID dims only, so a single-arm
    embodiment's neutral-filled arm (``missing_dof: mask``, the data side's
    ``mot_action_dof_mask``) and any NaN-filled DOF never act as targets. A
    token with no valid dim contributes 0 (its chunk is pad-masked by the
    caller's ``action_is_pad`` anyway). ``None`` is the plain mean.

    ``dim_weights`` (``[action_dim]``, ``model.mot_action_loss_dim_weights``)
    multiplies every dim's squared error BEFORE the mean over dims; the
    denominator stays the number of (valid) dims, so a weight is a plain
    coefficient on that dim's loss. Why it exists: the targets are normalized
    per dim with very different headroom (q01/q99 half-range: the pose dims'
    normalized std is ~0.28, the gripper's ~0.7), so an unweighted mean lets
    the gripper dominate both the gradient and the min-over-K ranking."""
    token_dims = F.mse_loss(
        pred_action.float(), target_action.float(), reduction="none"
    )
    if dim_weights is not None:
        weights = dim_weights.to(device=token_dims.device, dtype=token_dims.dtype)
        if weights.shape != (token_dims.shape[-1],):
            raise ValueError(
                "`dim_weights` must be [action_dim] matching the action, got "
                f"{tuple(weights.shape)} vs action_dim {token_dims.shape[-1]}."
            )
        token_dims = token_dims * weights
    if action_dof_mask is None:
        return token_dims.mean(dim=2)
    if action_dof_mask.shape != token_dims.shape:
        raise ValueError(
            "`action_dof_mask` must be [B, T, action_dim] matching the action, got "
            f"{tuple(action_dof_mask.shape)} vs {tuple(token_dims.shape)}."
        )
    valid = action_dof_mask.to(device=token_dims.device, dtype=token_dims.dtype)
    return (token_dims * valid).sum(dim=2) / valid.sum(dim=2).clamp(min=1.0)


def compute_weighted_action_loss(
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    action_weight: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
    action_dof_mask: Optional[torch.Tensor] = None,
    dim_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scalar action loss: per-token MSE (mean over the action-dim axis, or
    over the valid dims under ``action_dof_mask`` -- ``action_loss_per_
    token``), scaled by ``action_weight`` (0-dim/``[B]``/``[B, T]``, e.g. a
    scheduler's ``training_weight(timestep)``), pad-masked over the chunk
    axis, then averaged over the batch. ``pred_action``/``target_action``:
    ``[B, T, action_dim]``."""
    action_loss_token = action_loss_per_token(
        pred_action, target_action, action_dof_mask, dim_weights
    )
    weight = action_weight.to(
        device=action_loss_token.device, dtype=action_loss_token.dtype
    )
    if weight.ndim == 0:
        weight = weight.reshape(1)
    if weight.ndim == 1:
        per_sample = masked_action_loss_per_sample(action_loss_token, action_is_pad)
        return (per_sample * weight).mean()
    if weight.shape != action_loss_token.shape:
        raise ValueError(
            "`action_weight` shape mismatch: got "
            f"{tuple(weight.shape)} vs expected {tuple(action_loss_token.shape)}."
        )
    weighted_token = action_loss_token * weight
    return masked_action_loss_per_sample(weighted_token, action_is_pad).mean()


def compute_weighted_action_loss_per_sample(
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    action_weight: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
    action_dof_mask: Optional[torch.Tensor] = None,
    dim_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-sample counterpart of ``compute_weighted_action_loss``: same
    weighting/pad-masking, returns ``[B]`` instead of the batch-mean scalar.

    Used ONLY to rank per-sample noise candidates by argmin (``mot_training_
    loss``'s min-over-K branch, ``loss.py``) -- never itself backpropagated.
    Deliberately a separate implementation rather than
    ``compute_weighted_action_loss(...).unsqueeze(0)``-style reuse: the
    winning candidate's real loss is always recomputed through the
    untouched ``compute_weighted_action_loss``, so this function's own
    floating-point reduction order need not match it. ``masked_action_loss_
    per_sample``'s ``valid.sum(dim=1)`` denominator is already computed
    per row (batch axis untouched), so stacking this across K candidates
    and taking ``argmin(dim=0)`` is a genuine per-sample minimum, never a
    reduction that pools tokens across different samples -- the packing
    layout that would break that guarantee (multiple logical samples
    sharing one row) is refused upstream, at config-build time, whenever
    ``model.mot_enabled=True`` (``mot_mode.require_mot_single_view_no_
    segments`` requires ``model.segment_mode='none'``, unconditionally --
    see ``mot_mode.resolve_mot_config``'s validation for ``mot_action_loss_
    noise_candidates`` for the cross-reference)."""
    action_loss_token = action_loss_per_token(
        pred_action, target_action, action_dof_mask, dim_weights
    )
    weight = action_weight.to(
        device=action_loss_token.device, dtype=action_loss_token.dtype
    )
    if weight.ndim == 0:
        weight = weight.reshape(1)
    if weight.ndim == 1:
        per_sample = masked_action_loss_per_sample(action_loss_token, action_is_pad)
        return per_sample * weight
    if weight.shape != action_loss_token.shape:
        raise ValueError(
            "`action_weight` shape mismatch: got "
            f"{tuple(weight.shape)} vs expected {tuple(action_loss_token.shape)}."
        )
    weighted_token = action_loss_token * weight
    return masked_action_loss_per_sample(weighted_token, action_is_pad)


def compute_weighted_action_loss_per_chunk(
    pred_action: torch.Tensor,
    target_action: torch.Tensor,
    action_weight: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
    action_dof_mask: Optional[torch.Tensor] = None,
    dim_weights: Optional[torch.Tensor] = None,
    *,
    chunk_size: int,
) -> torch.Tensor:
    """``[B, C]`` counterpart of ``compute_weighted_action_loss_per_sample``
    (``C = T / chunk_size``): the same per-token loss and time weight,
    pad-masked and averaged inside each chunk. Ranks noise candidates per
    chunk (``model.mot_action_loss_noise_select: chunk``); a chunk with no
    valid token scores 0 for every candidate. Never backpropagated."""
    action_loss_token = action_loss_per_token(
        pred_action, target_action, action_dof_mask, dim_weights
    )
    weight = action_weight.to(
        device=action_loss_token.device, dtype=action_loss_token.dtype
    )
    if weight.ndim == 0:
        weight = weight.reshape(1)
    if weight.ndim == 1:
        weight = weight[:, None]
    elif weight.shape != action_loss_token.shape:
        raise ValueError(
            "`action_weight` shape mismatch: got "
            f"{tuple(weight.shape)} vs expected {tuple(action_loss_token.shape)}."
        )
    batch_size, steps = action_loss_token.shape
    if chunk_size <= 0 or steps % chunk_size != 0:
        raise ValueError(
            f"action horizon {steps} is not a multiple of chunk_size {chunk_size}."
        )
    weighted = (action_loss_token * weight).reshape(batch_size, -1, chunk_size)
    if action_is_pad is None:
        return weighted.mean(dim=2)
    if action_is_pad.shape != action_loss_token.shape:
        raise ValueError(
            "`action_is_pad` does not align with the action loss: "
            f"got {tuple(action_is_pad.shape)} vs {tuple(action_loss_token.shape)}."
        )
    valid = (~action_is_pad).to(dtype=weighted.dtype).reshape(
        batch_size, -1, chunk_size
    )
    return (weighted * valid).sum(dim=2) / valid.sum(dim=2).clamp(min=1.0)


__all__ = [
    "action_loss_per_token",
    "image_pad_to_video_latent_pad",
    "compute_video_loss_per_sample",
    "masked_action_loss_per_sample",
    "compute_weighted_action_loss",
    "compute_weighted_action_loss_per_sample",
    "compute_weighted_action_loss_per_chunk",
]
