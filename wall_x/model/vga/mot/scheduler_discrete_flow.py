"""Uniform-source discrete flow matching scheduler for the event-caption
text tower.

Method surface mirrors `WanContinuousFlowMatchScheduler` so a joint
denoising loop can treat all towers' schedulers interchangeably, but the
underlying process is discrete: every canvas position holds a real
vocabulary id at every step (there is no `[MASK]` token, no absorbing
state), corrupted by independent per-position Bernoulli replacement rather
than continuous interpolation.
"""

from __future__ import annotations

import torch


class DiscreteFlowMatchScheduler:
    def __init__(
        self,
        canvas_length: int,
        shift: float = 1.0,
        eps: float | None = None,
        num_pseudo_timesteps: int = 1000,
    ):
        if canvas_length <= 0:
            raise ValueError(f"`canvas_length` must be positive, got {canvas_length}")
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        if num_pseudo_timesteps <= 0:
            raise ValueError(
                f"`num_pseudo_timesteps` must be positive, got {num_pseudo_timesteps}"
            )
        self.canvas_length = int(canvas_length)
        self.shift = float(shift)
        # eps = 1/T, not LLaDA's 1e-3 -- it bounds the loss weight
        # (`1/max(p, eps)`), not "at least one masked position" (there is no
        # masked subset here; every position is always CE-supervised).
        self.eps = float(eps) if eps is not None else 1.0 / self.canvas_length
        self.num_pseudo_timesteps = int(num_pseudo_timesteps)

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def corrupt_ratio_from_u(self, u: torch.Tensor) -> torch.Tensor:
        """Map a uniform draw `u` in [0, 1) to this scheduler's corruption
        ratio `p`, clamped to `[eps, 1.0]`. Mirrors `timestep_from_u`'s
        shift, letting the text stream share the SAME `u` draw the video/
        action streams use while applying its own `shift`."""
        p = self._phi(u, self.shift)
        return p.clamp(min=self.eps, max=1.0)

    def timestep_from_corrupt_ratio(
        self, p: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """This scheduler's own pseudo-timestep (the DiT time-embedding
        input) for a corruption ratio `p` -- arithmetically identical to
        `WanContinuousFlowMatchScheduler.timestep_from_sigma`, so the text
        tower reuses the existing sinusoidal time embedding with no new
        mechanism."""
        return (p.to(dtype=torch.float32) * float(self.num_pseudo_timesteps)).to(
            dtype=dtype
        )

    def corrupt(
        self,
        token_ids: torch.Tensor,
        p: torch.Tensor,
        source_ids: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Uniform-source corruption: independent per-position Bernoulli(p)
        decides whether a position is replaced; a replaced position draws
        uniformly from `source_ids` -- NOT a `[MASK]` token.

        `token_ids`: `[B, T]` long, the clean canvas `x_1`.
        `p`: `[B]` or scalar, broadcastable over `T`.
        `source_ids`: 1-D long tensor, the id support the replacement draws
        from (the observed-id support set, not the full vocabulary).
        `generator`: explicit seed source -- required for the joint loop to
        be reproducible.
        """
        if token_ids.ndim != 2:
            raise ValueError(
                f"`token_ids` must be [B, T], got shape {tuple(token_ids.shape)}"
            )
        if source_ids.ndim != 1 or source_ids.numel() == 0:
            raise ValueError(
                f"`source_ids` must be a non-empty 1-D tensor, got shape {tuple(source_ids.shape)}"
            )
        batch_size, canvas_length = token_ids.shape
        p = p.to(device=token_ids.device, dtype=torch.float32)
        if p.ndim == 0:
            p = p.expand(batch_size)
        if p.shape != (batch_size,):
            raise ValueError(
                f"`p` must be scalar or [B={batch_size}], got shape {tuple(p.shape)}"
            )

        replace = torch.rand(
            (batch_size, canvas_length), device=token_ids.device, generator=generator
        ) < p.unsqueeze(1)
        draw_index = torch.randint(
            low=0,
            high=int(source_ids.numel()),
            size=(batch_size, canvas_length),
            device=token_ids.device,
            generator=generator,
        )
        replacement_ids = source_ids.to(device=token_ids.device, dtype=token_ids.dtype)[
            draw_index
        ]
        return torch.where(replace, replacement_ids, token_ids)

    def loss_weight(self, p: torch.Tensor) -> torch.Tensor:
        """`1 / max(p, eps)` -- NOT `WanContinuousFlowMatchScheduler.
        training_weight`'s bell-shaped curve (the ELBO weight for a
        uniform-source process, not the hand-tuned continuous one)."""
        return 1.0 / p.to(dtype=torch.float32).clamp(min=self.eps)

    def build_progress_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> torch.Tensor:
        """Returns `progress[i] = 1 - corrupt_ratio_from_u(u_{i+1})` for
        `i = 0 .. N-1`, where `u` is the SAME `linspace(1.0, 0.0, N+1)` grid
        `WanContinuousFlowMatchScheduler.build_inference_schedule` uses --
        not a sigma increment, not a commit count (there is no commit
        schedule here). `progress[N-1]` is exactly `1.0` (`u_N = 0` =>
        `phi(0, shift) = 0`), the sole convergence guarantee of the
        uniform-source process: the last step recorrupts nothing and
        resamples every position."""
        if num_inference_steps <= 0:
            raise ValueError(
                f"`num_inference_steps` must be positive, got {num_inference_steps}"
            )
        shift = self.shift if shift_override is None else float(shift_override)
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        u_steps = torch.linspace(
            1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32
        )
        p_steps = self._phi(u_steps[1:], shift)
        progress = (1.0 - p_steps).to(dtype=dtype)
        return progress


__all__ = ["DiscreteFlowMatchScheduler"]
