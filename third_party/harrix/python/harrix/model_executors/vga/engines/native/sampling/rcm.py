"""RCM TrigFlow inference for VGA Video."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from harrix.model_executors.vga.engines.native.models.video import model_fn
from harrix.model_executors import validation


class RcmPreparedStep(NamedTuple):
    time: float
    c_skip: torch.Tensor
    c_out: torch.Tensor
    c_in: torch.Tensor
    model_timestep: torch.Tensor
    following_cos: torch.Tensor | None
    following_sin: torch.Tensor | None



def trigflow_schedule(sigma_max: float, mid_t) -> tuple[float, ...]:
    schedule = (math.atan(float(sigma_max)), *(float(t) for t in mid_t), 0.0)
    if float(sigma_max) <= 0 or any(not math.isfinite(t) for t in schedule):
        raise ValueError(f"invalid RCM TrigFlow schedule: {schedule}")
    if any(left <= right for left, right in zip(schedule, schedule[1:])):
        raise ValueError(f"RCM TrigFlow schedule must be decreasing: {schedule}")
    return schedule


def _pin_first_frame(value, first_frame):
    if first_frame is None:
        return value
    first_frame = first_frame.to(device=value.device, dtype=value.dtype)
    return torch.cat((first_frame, value[:, :, 1:]), dim=2)


class RcmTrigFlowSampler:
    def __init__(self, operation_points):
        self.sigma_max = validation.finite_number(operation_points["sigma_max"], "sigma_max")
        mid_t = operation_points["mid_t"]
        if not isinstance(mid_t, (list, tuple)):
            raise TypeError("RCM mid_t must be a list or tuple")
        self.mid_t = tuple(
            validation.finite_number(value, f"mid_t[{index}]")
            for index, value in enumerate(mid_t)
        )
        self.sigma_data = validation.finite_number(operation_points["sigma_data"], "sigma_data")
        self.timestep_scale = validation.finite_number(
            operation_points["timestep_scale"], "timestep_scale"
        )
        self.steps = operation_points["steps"]
        if isinstance(self.steps, bool) or not isinstance(self.steps, int):
            raise TypeError("RCM steps must be an integer")
        if self.steps < 1:
            raise ValueError("RCM steps must be positive")
        if self.sigma_data != 1.0:
            raise ValueError("RCM TrigFlow requires sigma_data=1.0")
        if len(self.mid_t) != self.steps - 1:
            raise ValueError("RCM TrigFlow mid_t must contain steps - 1 values")
        self.schedule = trigflow_schedule(self.sigma_max, self.mid_t)

    def prepare_steps(self, *, device, model_dtype):
        result = []
        pairs = tuple(zip(self.schedule[:-1], self.schedule[1:]))
        for index, (current, following) in enumerate(pairs):
            trig_t = torch.as_tensor(
                current,
                device=device,
                dtype=torch.float64,
            ).reshape(1, 1, 1, 1, 1)
            denominator = torch.cos(trig_t) + torch.sin(trig_t)
            following_t = torch.as_tensor(
                following,
                device=device,
                dtype=torch.float64,
            )
            result.append(
                RcmPreparedStep(
                    time=current,
                    c_skip=1.0 / denominator,
                    c_out=-torch.sin(trig_t) / denominator,
                    c_in=1.0 / denominator,
                    model_timestep=(
                        torch.sin(trig_t) / denominator * self.timestep_scale
                    )
                    .reshape(1)
                    .to(dtype=model_dtype),
                    following_cos=(
                        torch.cos(following_t) if index + 1 < len(pairs) else None
                    ),
                    following_sin=(
                        torch.sin(following_t) if index + 1 < len(pairs) else None
                    ),
                )
            )
        return tuple(result)

    @torch.no_grad()
    def sample(
        self,
        model,
        inputs,
        initial_noise,
        *,
        generator,
        cache=None,
        time_cache=None,
        noises=None,
        prepared_steps=None,
        validate_output=True,
    ):
        if initial_noise.shape != inputs.latents.shape:
            raise ValueError(
                f"RCM initial noise shape {tuple(initial_noise.shape)} != "
                f"Video latent shape {tuple(inputs.latents.shape)}"
            )
        x = _pin_first_frame(initial_noise.float(), inputs.first_frame_latents)
        pairs = tuple(zip(self.schedule[:-1], self.schedule[1:]))
        if noises is not None and len(noises) != max(0, len(pairs) - 1):
            raise ValueError("RCM restart noise count must equal steps - 1")
        if prepared_steps is not None and len(prepared_steps) != len(pairs):
            raise ValueError("prepared RCM steps do not match the schedule")
        for index, (current, following) in enumerate(pairs):
            prepared = None if prepared_steps is None else prepared_steps[index]
            x = self._denoise(
                model,
                inputs,
                x,
                current,
                cache=cache,
                time_cache=time_cache,
                prepared=prepared,
            )
            if index < self.steps - 1:
                noise = (
                    torch.randn(
                        x.shape,
                        device=x.device,
                        dtype=x.dtype,
                        generator=generator,
                    )
                    if noises is None
                    else noises[index]
                )
                if prepared is None:
                    following_t = torch.as_tensor(
                        following,
                        device=x.device,
                        dtype=torch.float64,
                    )
                    following_cos = torch.cos(following_t)
                    following_sin = torch.sin(following_t)
                else:
                    following_cos = prepared.following_cos
                    following_sin = prepared.following_sin
                x = following_cos * x + following_sin * noise
                x = _pin_first_frame(x, inputs.first_frame_latents)
        if validate_output and not torch.isfinite(x).all():
            raise FloatingPointError("RCM Video output contains NaN or Inf")
        return x

    def _denoise(
        self,
        model,
        inputs,
        x,
        time,
        *,
        cache,
        time_cache,
        prepared=None,
    ):
        if prepared is None:
            trig_t = torch.as_tensor(
                time,
                device=x.device,
                dtype=torch.float64,
            ).reshape(1, 1, 1, 1, 1)
            denominator = torch.cos(trig_t) + torch.sin(trig_t)
            c_skip = 1.0 / denominator
            c_out = -torch.sin(trig_t) / denominator
            c_in = 1.0 / denominator
            model_timestep = torch.sin(trig_t) / denominator * self.timestep_scale
        else:
            c_skip = prepared.c_skip
            c_out = prepared.c_out
            c_in = prepared.c_in
            model_timestep = prepared.model_timestep

        network_input = _pin_first_frame(x * c_in, inputs.first_frame_latents).to(
            dtype=next(model.parameters()).dtype
        )
        output = model_fn(
            dit=model,
            latents=network_input,
            timestep=model_timestep.reshape(1).to(dtype=network_input.dtype),
            context=inputs.context,
            num_views=inputs.num_views,
            view_ids=inputs.view_ids,
            fuse_vae_embedding_in_latents=inputs.has_first_frame,
            cache=cache,
            time_cache=time_cache,
            time_cache_key=("rcm", time, self.timestep_scale),
        ).float()
        x0 = (c_skip * x + c_out * output).float()
        return _pin_first_frame(x0, inputs.first_frame_latents)
