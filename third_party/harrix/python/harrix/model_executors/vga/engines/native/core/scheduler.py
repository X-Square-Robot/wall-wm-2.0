"""Flow-matching scheduler for VGA inference."""

import math
from typing import NamedTuple

import torch
from harrix.model_executors import validation


class FlowMatchStep(NamedTuple):
    timestep: torch.Tensor
    model_timestep: torch.Tensor
    sigma: torch.Tensor
    next_sigma: torch.Tensor | int





class FlowMatchScheduler:
    def __init__(
        self,
        *,
        num_train_timesteps=1000,
        shift=3.0,
        sigma_max=1.0,
        sigma_min=0.0,
        inverse_timesteps=False,
        extra_one_step=False,
        reverse_sigmas=False,
    ):
        self.num_train_timesteps = validation.positive_integer(
            num_train_timesteps, "num_train_timesteps"
        )
        self.shift = validation.finite_number(shift, "shift")
        if self.shift <= 0:
            raise ValueError("shift must be positive")
        self.sigma_max = validation.finite_number(sigma_max, "sigma_max")
        self.sigma_min = validation.finite_number(sigma_min, "sigma_min")
        if self.sigma_min < 0 or self.sigma_max < self.sigma_min:
            raise ValueError(
                "scheduler sigmas must satisfy 0 <= sigma_min <= sigma_max"
            )
        self.inverse_timesteps = validation.boolean(inverse_timesteps, "inverse_timesteps")
        self.extra_one_step = validation.boolean(extra_one_step, "extra_one_step")
        self.reverse_sigmas = validation.boolean(reverse_sigmas, "reverse_sigmas")
        self.exponential_shift = False
        self.shift_terminal = None
        self.set_timesteps(100)

    @classmethod
    def from_scheduler(cls, source):
        if source.exponential_shift or source.shift_terminal is not None:
            raise NotImplementedError(
                "exponential and terminal scheduler shifts are not supported"
            )
        return cls(
            num_train_timesteps=source.num_train_timesteps,
            shift=source.shift,
            sigma_max=source.sigma_max,
            sigma_min=source.sigma_min,
            inverse_timesteps=source.inverse_timesteps,
            extra_one_step=source.extra_one_step,
            reverse_sigmas=source.reverse_sigmas,
        )

    def set_timesteps(self, num_inference_steps, denoising_strength=1.0, shift=None):
        num_inference_steps = validation.positive_integer(
            num_inference_steps, "num_inference_steps"
        )
        denoising_strength = validation.finite_number(denoising_strength, "denoising_strength")
        if not 0 <= denoising_strength <= 1:
            raise ValueError("denoising_strength must be within [0, 1]")
        if shift is not None:
            shift = validation.finite_number(shift, "shift")
            if shift <= 0:
                raise ValueError("shift must be positive")
            self.shift = shift
        sigma_start = (
            self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        )
        count = num_inference_steps + int(self.extra_one_step)
        self.sigmas = torch.linspace(sigma_start, self.sigma_min, count)
        if self.extra_one_step:
            self.sigmas = self.sigmas[:-1]
        if self.inverse_timesteps:
            self.sigmas = self.sigmas.flip(0)
        self.sigmas = self.shift * self.sigmas / (1 + (self.shift - 1) * self.sigmas)
        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps

    def _sigma(self, timestep):
        if isinstance(timestep, torch.Tensor) and timestep.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError("scheduler timestep must remain fp32")
        timestep = torch.as_tensor(
            timestep, device=self.timesteps.device, dtype=self.timesteps.dtype
        )
        index = torch.argmin((self.timesteps - timestep).abs())
        return index, self.sigmas[index]

    def resolve_timestep(self, timestep, *, dtype, device):
        timestep = torch.as_tensor(
            timestep,
            device=self.timesteps.device,
            dtype=self.timesteps.dtype,
        ).reshape(-1)
        if timestep.numel() != 1:
            raise ValueError("scheduler timestep must contain one value")
        index = torch.argmin((self.timesteps - timestep).abs())
        return self.timesteps[index : index + 1].to(
            device=device,
            dtype=dtype,
        )

    def prepare_timestep(self, timestep, *, dtype, device):
        timestep = torch.as_tensor(
            timestep,
            device=self.timesteps.device,
            dtype=self.timesteps.dtype,
        ).reshape(-1)
        if timestep.numel() != 1:
            raise ValueError("scheduler timestep must contain one value")
        index = int(torch.argmin((self.timesteps - timestep).abs()))
        next_sigma = (
            self.sigmas[index + 1]
            if index + 1 < len(self.timesteps)
            else (1 if self.inverse_timesteps or self.reverse_sigmas else 0)
        )
        return FlowMatchStep(
            timestep=self.timesteps[index],
            model_timestep=self.timesteps[index : index + 1].to(
                device=device,
                dtype=dtype,
            ),
            sigma=self.sigmas[index],
            next_sigma=next_sigma,
        )

    def prepare_steps(self, *, dtype, device):
        return tuple(
            self.prepare_timestep(timestep, dtype=dtype, device=device)
            for timestep in self.timesteps
        )

    def add_noise(self, clean, noise, timestep):
        _, sigma = self._sigma(timestep)
        return (1.0 - sigma) * clean + sigma * noise

    @staticmethod
    def add_noise_prepared(clean, noise, sigma):
        return (1.0 - sigma) * clean + sigma * noise

    def invert_to_data_domain(
        self,
        model_output,
        sample,
        timestep,
        pred_type="v_pred",
    ):
        if pred_type not in {"v_pred", "x_pred"}:
            raise ValueError(f"unsupported prediction type: {pred_type!r}")
        if pred_type == "x_pred":
            return model_output
        _, sigma = self._sigma(timestep)
        return sample - sigma * model_output

    @staticmethod
    def invert_to_data_domain_prepared(
        model_output,
        sample,
        sigma,
        pred_type="v_pred",
    ):
        if pred_type not in {"v_pred", "x_pred"}:
            raise ValueError(f"unsupported prediction type: {pred_type!r}")
        if pred_type == "x_pred":
            return model_output
        return sample - sigma * model_output

    def step(self, model_output, timestep, sample, pred_type="v_pred"):
        if pred_type not in {"v_pred", "x_pred"}:
            raise ValueError(f"unsupported prediction type: {pred_type!r}")
        index, sigma = self._sigma(timestep)
        if index + 1 >= len(self.timesteps):
            next_sigma = 1 if self.inverse_timesteps or self.reverse_sigmas else 0
        else:
            next_sigma = self.sigmas[index + 1]

        if pred_type == "x_pred":
            if sigma > 0:
                model_output = (sample - model_output) / sigma
            else:
                model_output = torch.zeros_like(model_output)
        return sample + model_output * (next_sigma - sigma)

    @staticmethod
    def step_prepared(model_output, step, sample, pred_type="v_pred"):
        if pred_type not in {"v_pred", "x_pred"}:
            raise ValueError(f"unsupported prediction type: {pred_type!r}")
        if pred_type == "x_pred":
            if step.sigma > 0:
                model_output = (sample - model_output) / step.sigma
            else:
                model_output = torch.zeros_like(model_output)
        return sample + model_output * (step.next_sigma - step.sigma)
