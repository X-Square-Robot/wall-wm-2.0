"""Video-only rCM: continuous TrigFlow, sCM/JVP, DMD and fake-score loss.

The backbone predicts rectified-flow velocity (noise - clean). No discrete
scheduler lookup belongs in this path. Actions and frozen input encoders are
deliberately outside these objectives.
"""
from dataclasses import dataclass
from contextlib import nullcontext
import math

import torch
from torch import nn

from .config import RCMConfig




@dataclass
class VideoBatch:
    clean: torch.Tensor             # [B,C,T,H,W], frozen VAE latents in fp32
    inputs: dict                   # frozen text/visual conditioning, no model K/V
    clean_mask: torch.Tensor        # bool [B,1,T,1,1], includes observation frame 0
    loss_mask: torch.Tensor         # bool, broadcastable to clean; excludes padding

    def pin(self, value):
        return torch.where(self.clean_mask, self.clean, value)

    def tangent(self, value):
        return torch.where(self.clean_mask, 0.0, value)


def expand_time(t):
    return t.reshape(-1, 1, 1, 1, 1)


def denoise(net, x, theta, batch, config):
    """RF u=sin(theta)/(cos(theta)+sin(theta)); x0=x_RF-u*v_RF.

    The equivalent F=((cos-sin)*x+v_RF)/(cos+sin) avoids cancellation
    in (cos*x-x0)/sin near zero. Fixed observations have zero tangent.
    """
    c, s = expand_time(theta.cos()).to(x.dtype), expand_time(theta.sin()).to(x.dtype)
    scale = c + s
    u = theta.sin() / (theta.cos() + theta.sin())
    velocity = net(batch.pin(x / scale), u * config.time_scale, batch.inputs).to(x.dtype)
    clean = batch.pin((x - s * velocity) / scale)
    field = batch.tangent(((c - s) * x + velocity) / scale)
    return clean, field


def draw_time(batch, config, *, discriminator=False):
    shape = (batch.clean.shape[0],)
    if discriminator:
        u = torch.rand(shape, device=batch.clean.device, dtype=torch.float64)
        u = config.discriminator_shift * u / (1 + (config.discriminator_shift - 1) * u)
        u = u.clamp(1e-6, 1 - 1e-6)
        return torch.atan2(u, 1 - u)
    z = torch.randn(shape, device=batch.clean.device, dtype=torch.float64)
    return (z * config.log_sigma_std + config.log_sigma_mean).exp().atan()


def add_noise(clean, theta, batch):
    c, s = expand_time(theta.cos()).to(clean.dtype), expand_time(theta.sin()).to(clean.dtype)
    return batch.pin(c * clean + s * torch.randn_like(clean))


def squared_sum(value):
    return value.square().flatten(1).sum(1).mean()


def scm_loss(student, teacher, batch, config, student_step):
    theta = draw_time(batch, config)
    x = add_noise(batch.clean, theta, batch)
    c, s = expand_time(theta.cos()).to(x.dtype), expand_time(theta.sin()).to(x.dtype)
    with torch.no_grad():
        _, target = denoise(teacher, x, theta, batch, config)
        _, tangent = torch.func.jvp(
            lambda xt, t: denoise(student, xt, t, batch, config)[1],
            (x, theta), (batch.tangent(c * s * target), theta.cos() * theta.sin()),
        )
    _, prediction = denoise(student, x, theta, batch, config)
    r = min(1.0, student_step / config.tangent_warmup) if config.tangent_warmup else 1.0
    direction = -c * (1 - r * r * s * s).sqrt() * (prediction.detach() - target)
    # r multiplies the explicit x term, not the JVP (sCM tangent warmup).
    direction = (direction - r * c * s * x - tangent) * batch.loss_mask
    direction = direction / (direction.flatten(1).norm(dim=1).reshape(-1, 1, 1, 1, 1) + 0.1)
    return squared_sum((prediction - prediction.detach()) * batch.loss_mask - direction.detach())


def rollout(net, batch, config, *, steps=4, training=False, last_step_grad=False, noise=None):
    """Restart sampler; only the final denoiser carries DMD gradients."""
    if not 1 <= steps <= 4:
        raise ValueError("steps must be in [1, 4]")
    angles = (math.pi / 2 if training else math.atan(config.sigma_max), *config.intermediate_angles)
    x = batch.pin(torch.randn_like(batch.clean) if noise is None else noise)
    for index, angle in enumerate(angles[:steps]):
        theta = torch.full((x.shape[0],), angle, device=x.device, dtype=torch.float64)
        with torch.set_grad_enabled(last_step_grad and index == steps - 1):
            x, _ = denoise(net, x.detach(), theta, batch, config)
        if index + 1 < steps:
            following = torch.full_like(theta, angles[index + 1])
            x = add_noise(x, following, batch)
    return x


def dmd_loss(student, teacher, fake, batch, config, student_step):
    generated = rollout(student, batch, config, steps=student_step % 4 + 1,
                        training=True, last_step_grad=True)
    with torch.no_grad():
        theta = draw_time(batch, config, discriminator=True)
        x = add_noise(generated.detach(), theta, batch)
        real_clean, _ = denoise(teacher, x, theta, batch, config)
        fake_clean, _ = denoise(fake, x, theta, batch, config)
        mask = batch.loss_mask.expand_as(generated)
        weight = ((generated.detach() - real_clean).abs() * mask).flatten(1).sum(1)
        weight = weight / mask.flatten(1).sum(1).clamp_min(1)
        direction = (fake_clean - real_clean) / expand_time(weight.clamp_min(1e-5))
        direction = direction * mask
    return squared_sum((generated - generated.detach()) * mask + direction)


def fake_loss(fake, student, batch, config, fake_step):
    with torch.no_grad():
        generated = rollout(student, batch, config, steps=fake_step % 4 + 1, training=True)
        theta = draw_time(batch, config, discriminator=True)
        x = add_noise(generated, theta, batch)
    prediction, _ = denoise(fake, x, theta, batch, config)
    return squared_sum((prediction - generated) * batch.loss_mask / expand_time(theta.sin()).to(x.dtype))


class StudentObjective(nn.Module):
    """One DDP forward owns all student backward paths; JVP stays no-grad."""
    def __init__(self, net, config):
        super().__init__()
        self.net, self.config = net, config

    def forward(self, batch, teacher, fake, step):
        networks = (self.net, teacher, fake) if step >= self.config.tangent_warmup else (self.net, teacher)
        scope = (self.net.history_cache(batch.inputs, networks)
                 if hasattr(self.net, "history_cache") else nullcontext())
        with scope:
            scm = scm_loss(self.net, teacher, batch, self.config, step)
            dmd = (dmd_loss(self.net, teacher, fake, batch, self.config, step)
                   if step >= self.config.tangent_warmup else scm.new_zeros(()))
        return self.config.scm_weight * scm + self.config.dmd_weight * dmd, {
            "scm": scm.detach(), "dmd": dmd.detach()}


class FakeObjective(nn.Module):
    def __init__(self, net, config):
        super().__init__()
        self.net, self.config = net, config

    def forward(self, batch, student, step):
        scope = (self.net.history_cache(batch.inputs, (student,))
                 if hasattr(self.net, "history_cache") else nullcontext())
        with scope:
            return fake_loss(self.net, student, batch, self.config, step)
