"""Clean video conditioning for recovery windows, independent of loss masks."""

import torch


def clean_video_prefix_mask(
    prefix_steps, *, batch_size, num_frames, steps_per_latent, device
):
    steps = torch.as_tensor(prefix_steps, device=device, dtype=torch.long).reshape(-1)
    if steps.shape != (batch_size,) or bool((steps < 0).any()):
        raise ValueError("takeover_prefix_steps must be nonnegative [B]")
    if bool((steps % steps_per_latent != 0).any()):
        raise ValueError("recovery boundary must align to a complete video latent")
    count = steps // steps_per_latent
    if bool((count >= num_frames - 1).any()):
        raise ValueError("recovery prefix must leave a supervised video latent")
    return torch.arange(num_frames, device=device)[None] <= count[:, None]


def prefix_attention_mask(clean_mask, tokens_per_frame):
    """Clean queries are frame-causal; future queries may read all keys.

    No future noisy/target token can contaminate a clean conditioning key.
    The ordinary first-frame-only sample is exactly first_frame_causal.
    """
    b, f = clean_mask.shape
    if not bool(clean_mask[:, 0].all()) or bool(
        (clean_mask[:, 1:] & ~clean_mask[:, :-1]).any()
    ):
        raise ValueError(
            "video clean mask must be a contiguous prefix including frame 0"
        )
    causal = torch.ones(f, f, dtype=torch.bool, device=clean_mask.device).tril()
    mask = ~clean_mask[:, :, None] | causal[None]
    return mask.repeat_interleave(tokens_per_frame, 1).repeat_interleave(
        tokens_per_frame, 2
    )
