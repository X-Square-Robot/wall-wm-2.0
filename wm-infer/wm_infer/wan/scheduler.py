# Adapted from uni for standalone inference. See THIRD_PARTY_NOTICES.md.
import torch


class WanContinuousFlowMatchScheduler:
    """Continuous flow matching with shifted timesteps and scalar, per-sample or per-position steps."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, eps: float = 1e-10):
        if num_train_timesteps <= 0:
            raise ValueError(f"`num_train_timesteps` must be positive, got {num_train_timesteps}")
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)
        self._y_min, self._weight_norm_const = self._precompute_training_weight_stats()

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def _precompute_training_weight_stats(self) -> tuple[float, float]:
        steps = self.num_train_timesteps
        u_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        t_grid = self._phi(u_grid, self.shift) * float(steps)
        y_grid = torch.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
        y_min = float(y_grid.min().item())
        y_shifted_grid = y_grid - y_min
        norm_const = float(y_shifted_grid.mean().item())
        return y_min, norm_const

    def sample_training_t(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, got {batch_size}")
        u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        return self.timestep_from_u(u, dtype=dtype)

    def timestep_from_u(self, u: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Map a uniform draw `u` in [0, 1) to this scheduler's own timestep.

        Lets two schedulers share the SAME `u` (e.g. to synchronize two
        towers' noise levels) while each still applies its own shift /
        num_train_timesteps.
        """
        sigma = self._phi(u, self.shift)
        timestep = sigma * float(self.num_train_timesteps)
        return timestep.to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.to(dtype=torch.float32)
        steps = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        y_shifted = y - self._y_min
        weight = y_shifted / (self._weight_norm_const + self.eps)
        if weight.numel() == 1:
            return weight.reshape(())
        return weight

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = (timestep / float(self.num_train_timesteps)).to(
            original_samples.device, dtype=original_samples.dtype
        )
        if sigma.ndim == 0:
            return (1 - sigma) * original_samples + sigma * noise
        if sigma.ndim > original_samples.ndim:
            raise ValueError(
                "`timestep` rank cannot exceed sample rank: "
                f"got timestep.ndim={sigma.ndim}, sample.ndim={original_samples.ndim}"
            )
        sigma = sigma.view(*sigma.shape, *([1] * (original_samples.ndim - sigma.ndim)))
        return (1 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def sigma_from_timestep(self, timestep: torch.Tensor) -> torch.Tensor:
        """This scheduler's flow-matching interpolation coefficient -- the
        same `sigma` `add_noise`/`step` compute internally -- for an
        already-sampled `timestep`."""
        return timestep.to(dtype=torch.float32) / float(self.num_train_timesteps)

    def timestep_from_sigma(self, sigma: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Inverse of `sigma_from_timestep`: this scheduler's own `timestep`
        (the DiT time-embedding input) for a `sigma` constructed directly,
        rather than through `timestep_from_u`'s u -> sigma shift."""
        return (sigma.to(dtype=torch.float32) * float(self.num_train_timesteps)).to(dtype=dtype)

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}")
        u_steps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32)
        return self.build_inference_schedule_from_u(
            u_steps,
            dtype=dtype,
            shift_override=shift_override,
        )

    def build_inference_schedule_from_u(
        self,
        u_steps: torch.Tensor,
        *,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map an explicit raw ``u`` grid through this scheduler.

        Joint video/action inference passes the same tensor here twice, once
        per modality. Each scheduler can still apply its own shift and train
        timestep count without independently constructing a second path grid.
        """
        shift = self.shift if shift_override is None else float(shift_override)
        timesteps, deltas = self.timesteps_and_deltas(
            u_steps, shift=shift, time_scale=self.num_train_timesteps
        )
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @classmethod
    def timesteps_and_deltas(
        cls, u_steps: torch.Tensor, *, shift: float, time_scale: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return model timesteps and Euler step sizes in the grid's precision."""
        if u_steps.ndim != 1 or u_steps.numel() < 2:
            raise ValueError(
                "`u_steps` must be a 1-D tensor with at least two points, got "
                f"shape {tuple(u_steps.shape)}."
            )
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        sigma_steps = cls._phi(u_steps, shift)
        return sigma_steps[:-1] * float(time_scale), sigma_steps[1:] - sigma_steps[:-1]

    @staticmethod
    def step(model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        if delta.ndim > sample.ndim:
            raise ValueError(
                "`delta` rank cannot exceed sample rank: "
                f"got delta.ndim={delta.ndim}, sample.ndim={sample.ndim}"
            )
        # Leading axes line up with the sample's own, so a `[B]` delta stays a
        # per-sample step and a `[B, T]` one is a per-position step; same rule
        # `add_noise` applies to `timestep`.
        delta = delta.view(*delta.shape, *([1] * (sample.ndim - delta.ndim)))
        return sample + model_output * delta
