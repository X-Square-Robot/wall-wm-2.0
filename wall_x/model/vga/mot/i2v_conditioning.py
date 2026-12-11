"""Wan2.1 I2V conditioning shared by training, history prefill and serving."""
from __future__ import annotations

import torch


@torch.no_grad()
def encode_clip_image(image_encoder, image: torch.Tensor) -> torch.Tensor:
    if image_encoder is None:
        raise ValueError("Wan2.1 I2V requires its frozen CLIP image encoder")
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("CLIP image must be [B,3,H,W] in [-1,1]")
    return image_encoder.encode_image([row.unsqueeze(0) for row in image])


@torch.no_grad()
def build_i2v_condition(vae, image_encoder, image, num_latent_frames, *, device, dtype):
    """Encode only the observed image followed by pixel zeros, never targets.

    The four packed temporal mask channels and VAE channel order match Wan2.1.
    Even the unobserved tail's VAE features must come from this causal encode;
    copying target latents or merely zero-padding an image latent is incorrect.
    """
    if int(num_latent_frames) < 1:
        raise ValueError("num_latent_frames must be positive")
    image = image.to(device=device, dtype=dtype)
    raw_frames = 4 * (int(num_latent_frames) - 1) + 1
    pixels = image.new_zeros(image.shape[0], 3, raw_frames, *image.shape[-2:])
    pixels[:, :, 0] = image
    latent = vae.encode(pixels, device=device).to(device=device, dtype=dtype)
    if latent.shape[1] != 16 or latent.shape[2] != num_latent_frames:
        raise ValueError("Wan2.1 I2V requires its 16-channel, temporal-stride-4 VAE")
    mask = latent.new_zeros(latent.shape[0], 4, *latent.shape[2:])
    mask[:, :, 0] = 1
    return {"y": torch.cat((mask, latent), 1),
            "clip_feature": encode_clip_image(image_encoder, image).to(dtype=dtype)}


def clean_history_condition(latents, clip_feature):
    """All history latents are observed; CLIP uses that clip's oldest image.

    Using the oldest (left-edge-filled) image preserves frame causality inside
    the history encoder. No future window image or target is used here.
    """
    if clip_feature is None:
        raise ValueError("I2V history requires its own observed CLIP image features")
    mask = latents.new_ones(latents.shape[0], 4, *latents.shape[2:])
    return {"y": torch.cat((mask, latents), 1), "clip_feature": clip_feature}


def video_inputs(dit, latents, context, condition=None):
    video_context = dit.text_embedding(context)
    if not dit.has_image_input:
        if condition is not None:
            raise ValueError("image conditioning supplied to an image-free DiT")
        if latents.shape[1] != dit.in_dim:
            raise ValueError("latent channels do not match DiT; conditional inputs are required")
        return latents, video_context, 257
    if condition is None or set(condition) != {"y", "clip_feature"}:
        raise ValueError("Wan2.1 I2V requires explicit y and clip_feature")
    y, clip = condition["y"], condition["clip_feature"]
    if (y.ndim != 5 or y.shape[0] != latents.shape[0]
            or y.shape[2:] != latents.shape[2:]
            or y.shape[1] + latents.shape[1] != dit.in_dim):
        raise ValueError("I2V y must match latent B/F/H/W and DiT input channels")
    if clip.ndim != 3 or clip.shape[0] != latents.shape[0] or clip.shape[1] < 1 or clip.shape[2] != 1280:
        raise ValueError("I2V clip_feature must be [B,image_tokens,1280]")
    image_context = dit.img_emb(clip.to(latents))
    return (torch.cat((latents, y.to(latents)), 1),
            torch.cat((image_context, video_context), 1), image_context.shape[1])
