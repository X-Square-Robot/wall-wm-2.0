"""Turn a batch of events into DiT inputs and flow-matching targets.

Every random draw of an event is seeded from the run seed, the global step and
the event identity, which includes its slot in the pack stream, so the draws do
not depend on the rank.  Caption dropout has its own seed.
"""

import hashlib
import json
from dataclasses import dataclass, field
from functools import partial

import torch

from wall_x.model.vap.runtime.loss import sample_shifted_sigma
from wm_infer.models.vga_35b.model import H3Spec
from wm_infer.models.vga_35b.packing import ActionInput, EventInput, action_positions, audio_latents_of
from wm_infer.models.vga_35b.processing import EMBODIMENTS
from wm_infer.models.vga_35b.sampler import C_TIME, renoise

AUDIO_SHIFT = 3.0
ACTION_DIM = H3Spec.action_dim
PLACEHOLDER_EMBODIMENT = 1
MASKED_EMBODIMENT = EMBODIMENTS.index("embodiment_3")


def event_digest(identity):
    frames = identity["frame_indices"]
    record = {"sampler": "prefix_history_sampler_v1", "episode": str(identity["uid"]),
              "bounds": [int(b) for b in identity["event_bounds"]],
              "frames_sha256": hashlib.sha256(",".join(str(int(i)) for i in frames).encode()).hexdigest(),
              "n_frames": len(frames), "tagged_idx": int(identity["tagged_idx"])}
    if identity.get("group") is not None:
        record["group"] = str(identity["group"])
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def seed64(message, byteorder):
    """Non-negative 63-bit seed from the first 8 bytes of sha256(``message``)."""
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], byteorder) & ((1 << 63) - 1)


def stream_seed(version, stream, run_seed, step, digest):
    return seed64(f"{version}|{stream}|run_seed={int(run_seed)}|step={int(step)}|{digest}", "big")


def text_dropped(seed, step, digest, p):
    h = hashlib.sha256(f"vga_h3_text_dropout_v1|{int(seed)}|{int(step)}|{digest}".encode()).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64) < p


def shifted_sigma(seed, shift):
    """u ~ U(0, 1), sigma = s u / (1 + (s - 1) u) in fp32 -> (sigma, 1 - sigma)."""
    sigma = sample_shifted_sigma((), shift=shift, device="cpu", generator=torch.Generator("cpu").manual_seed(seed))
    return float(sigma), float(1.0 - sigma)


def _randn(shape, seed, device):
    g = torch.Generator(device).manual_seed(seed)
    return torch.randn(tuple(shape), generator=g, device=device, dtype=torch.float32)


@dataclass
class Prepared:
    events: list = field(default_factory=list)
    video_targets: list = field(default_factory=list)
    actions: ActionInput = None
    action_targets: list = field(default_factory=list)   # (target, dof_mask, keep or None) per segment


def _action(a, text_len, skip, seeds, shift, device):
    values = a["values"].to(device, torch.float32)
    dof_mask = a["dof_mask"].to(device, torch.float32)
    keep = a["valid"].to(device) & (dof_mask > 0)
    sigma, t = shifted_sigma(seeds("fva_v1", "action_sigma"), shift)
    noise = _randn(values.shape, seeds("joint_action_sampler_v1", "action_noise"), device)
    # Structurally missing and masked elements are exactly zero in the input and the target.
    a0 = torch.where(keep, values, values.new_zeros(()))
    eps = torch.where(keep, noise, noise.new_zeros(()))
    slots = values.shape[0]
    item = dict(values=(1.0 - sigma) * a0 + sigma * eps, t=t, embodiment=int(a["embodiment"]),
                positions=action_positions(text_len, slots, int(skip)).to(device), dof_mask=keep.float())
    masked = int(a["embodiment"]) == MASKED_EMBODIMENT
    return item, (eps - a0, dof_mask, keep if masked else None)


def _supervised(a):
    need = a["valid"][:, a["dof_mask"] > 0]
    return bool(need.any() if int(a["embodiment"]) == MASKED_EMBODIMENT else need.all())


def _pack_actions(items, events, device):
    if not items:
        # A self-only token keeps every action parameter in this rank's backward.
        return ActionInput(values=torch.zeros(1, ACTION_DIM, device=device), t=torch.ones(1, device=device),
                           embodiment=torch.tensor([PLACEHOLDER_EMBODIMENT], device=device),
                           positions=torch.zeros(1, 3, device=device),
                           cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=device), events=[-1],
                           dof_mask=torch.ones(1, ACTION_DIM, device=device))
    lengths = [item["values"].shape[0] for item in items]
    cu = torch.tensor([0] + lengths, device=device).cumsum(0).to(torch.int32)
    return ActionInput(values=torch.cat([i["values"] for i in items]),
                       t=torch.tensor([i["t"] for i in items], dtype=torch.float32, device=device),
                       embodiment=torch.tensor([i["embodiment"] for i in items], dtype=torch.long, device=device),
                       positions=torch.cat([i["positions"] for i in items]), cu_seqlens=cu, events=events,
                       dof_mask=torch.cat([i["dof_mask"] for i in items]))


@torch.no_grad()
def prepare(batch, encoders, cfg, run_seed, step):
    """``batch["events"]`` -> noised DiT inputs, video targets (stage A) and actions (stage B)."""
    out = Prepared()
    action_stage = cfg.stage == "action_expert"
    items, action_events = [], []
    device = batch["events"][0]["video"].device
    for index, ev in enumerate(batch["events"]):
        digest = event_digest(ev["identity"])
        seeds = partial(stream_seed, run_seed=run_seed, step=step, digest=digest)
        video = ev["video"]
        text = ev["text"]
        # Blanked (empty) and dropped captions both condition on a single space.
        if not text or text_dropped(cfg.text_dropout_seed, step, digest, cfg.text_dropout):
            text = " "
        hidden, tags = encoders.text.encode(video[0], text)
        c_clean = encoders.vae.encode(video[:1]).to(device, torch.float32)
        x0 = encoders.vae.encode(video).to(device, torch.float32)
        noise = _randn(x0.shape, seeds("prefix_history_sampler_v1", "noise"), device)
        if action_stage:
            u = torch.rand((), generator=torch.Generator("cpu").manual_seed(seeds("fva_v1", "video_sigma")),
                           dtype=torch.float64)
            low, high = (float(v) for v in cfg.video_sigma)
            video_t = 1.0 - (low + float(u) * (high - low))
            x_t = renoise(x0, noise, video_t)
        else:
            _, video_t = shifted_sigma(seeds("prefix_history_sampler_v1", "timestep"), float(cfg.shift))
            t = torch.tensor(video_t, dtype=torch.float32, device=device)
            x_t = renoise(x0, noise, t)
            out.video_targets.append((noise - x0).contiguous())

        silence = encoders.silence[audio_latents_of(video.shape[0])].to(device, torch.float32)
        _, audio_t = shifted_sigma(seeds("fl2va_sampler_v1", "audio_timestep"), AUDIO_SHIFT)
        t = torch.tensor(audio_t, dtype=torch.float32, device=device)
        audio = renoise(silence, _randn(silence.shape, seeds("fl2va_sampler_v1", "audio_noise"), device), t)
        c_noise = _randn(c_clean.shape, seeds("fl2va_sampler_v1", "c_noise"), device)
        ts = torch.tensor(C_TIME, dtype=torch.float32, device=device)
        out.events.append(EventInput(text=hidden, text_tags=tags, c_latent=renoise(c_clean, c_noise, ts),
                                     c_t=C_TIME, audio=audio.contiguous(), audio_t=audio_t,
                                     video=x_t.contiguous(), video_t=video_t))

        if action_stage and ev["actions"] is not None and _supervised(ev["actions"]):
            item, target = _action(ev["actions"], hidden.shape[0], ev["skip"], seeds, float(cfg.shift), device)
            items.append(item)
            action_events.append(index)
            out.action_targets.append(target)
    if action_stage:
        out.actions = _pack_actions(items, action_events, device)
    return out
