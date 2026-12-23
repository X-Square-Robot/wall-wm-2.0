"""Two-stage event sampling: denoise the video, then denoise the actions against its K/V.

The video runs without action tokens. Its result is renoised to ``sigma_star``,
one forward pass caches the K/V of every layer, and the action expert runs its
own Euler schedule against that cache. Audio rows carry silence renoised to
the audio timestep. All noise is drawn on the CPU in float32.
"""
import torch

from wm_infer.wan.scheduler import WanContinuousFlowMatchScheduler

from .packing import ActionInput, EventInput, action_positions, audio_latents_of, latents_of, pack_events, unpack

C_TIME = 0.999


def schedule(steps, shift):
    """-> (timesteps, Euler deltas) of the shifted flow-matching grid."""
    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    return WanContinuousFlowMatchScheduler.timesteps_and_deltas(u, shift=shift, time_scale=1000)


def renoise(clean, noise, t):
    """Flow-matching interpolation at time ``t``: ``t * clean + (1 - t) * noise``."""
    return t * clean + (1.0 - t) * noise


def noise(shape, seed):
    return torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)


@torch.no_grad()
def sample(model, text_encoder, vae, silence, image, text, *, frames, embodiment, video_steps, action_steps, seed,
           action_seed, video_shift, audio_shift, action_shift, sigma_star, sigma_star_seed):
    """uint8 [H, W, 3] keyframe -> (video latents [1, 24, T, h, w], normalized actions [2 (F - 1), 20])."""
    hidden, tags = text_encoder.encode(image, text)
    device = hidden.device
    clean = vae.encode(image[None]).float()
    _, _, _, h, w = clean.shape
    latents, audio_len = latents_of(frames), audio_latents_of(frames)
    video = noise((1, 24, latents, h, w), seed).to(device)
    audio = noise((2, 32, audio_len), seed).to(device)
    # The C-block noise is the first latent of a (T + 1)-latent draw from ``seed``; it is weighted by 1 - C_TIME.
    c_noise = noise((1, 24, latents + 1, h, w), seed)[:, :, :1].to(device)
    keep = torch.tensor(C_TIME, dtype=torch.float32, device=device)
    c_latent = renoise(clean, c_noise, keep)
    silence = silence[audio_len].to(device).float()

    def event(video, video_t, audio_t):
        return pack_events([EventInput(text=hidden, text_tags=tags, c_latent=c_latent, c_t=C_TIME,
                                       audio=renoise(silence, audio, audio_t), audio_t=audio_t,
                                       video=video, video_t=video_t)], model.spec)

    times, deltas = schedule(video_steps, video_shift)
    audio_times, _ = schedule(video_steps, audio_shift)
    for t, audio_t, delta in zip(times, audio_times, deltas):
        seq = event(video, 1.0 - float(t) / 1000, 1.0 - float(audio_t) / 1000)
        out, out_audio = model.forward_video(seq)
        pred = unpack(seq, out, out_audio)[0][0]
        video = WanContinuousFlowMatchScheduler.step(-pred, delta, video)

    read_t = 1.0 - sigma_star
    eps = noise(video.shape, sigma_star_seed).to(device)
    kv = model.video_kv_cache(event(renoise(video, eps, read_t), read_t, read_t))

    slots = 2 * (frames - 1)
    action = noise((slots, 20), action_seed).to(device)
    positions = action_positions(hidden.shape[0], slots).to(device)
    embodiment = torch.tensor([embodiment], device=device)
    cu_seqlens = torch.tensor([0, slots], dtype=torch.int32, device=device)
    times, deltas = schedule(action_steps, action_shift)
    for t, delta in zip(times, deltas):
        step_t = torch.tensor([1.0 - float(t) / 1000], dtype=torch.float32, device=device)
        out = model.forward_action_from_kv(kv, ActionInput(values=action, t=step_t, embodiment=embodiment,
                                                           positions=positions, cu_seqlens=cu_seqlens))
        action = WanContinuousFlowMatchScheduler.step(out.float(), delta, action)
    return video, action
