"""FlowTimeGenerator -- flow matching timestep sampling.

Supports four schedules:

- **uniform**: ``t ~ U(0, 1)``
- **beta**: ``sample ~ Beta(alpha, beta)``, ``t = 1 - sample``
  (wall-x default: alpha=1.5, beta=1.0)
- **logit_normal**: ``t = sigmoid(z)``, ``z ~ N(mean, sigma^2)``
- **cosine**: ``t = 1 - cos(u * pi/2)``, ``u ~ U(0, 1)``

After the base sample, an optional **time-shift** transform is applied::

    t = (time_shift * t) / (1 + (time_shift - 1) * t)

Finally, the result is scaled by ``s`` (default 0.999) to avoid exact 1.0.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from x2robot_dataset_v2.generators.base import Generator, register_generator


@register_generator("flow_time")
class FlowTimeGenerator(Generator):
    """Sample continuous timesteps for flow matching training.

    Parameters
    ----------
    schedule:
        Distribution family.  One of ``"uniform"``, ``"beta"``,
        ``"logit_normal"``, ``"cosine"``.
    alpha:
        Alpha parameter for Beta distribution (only used when *schedule*
        is ``"beta"``).  Default 1.5.
    beta:
        Beta parameter for Beta distribution (only used when *schedule*
        is ``"beta"``).  Default 1.0.
    mean:
        Mean of the normal distribution (only used when *schedule* is
        ``"logit_normal"``).
    sigma:
        Standard deviation of the normal distribution (only used when
        *schedule* is ``"logit_normal"``).
    eps:
        Small constant used to clamp the logit-normal output away from
        exact 0 or 1.
    time_shift:
        Time-shift factor.  When != 1.0, applies the transform
        ``t = (time_shift * t) / (1 + (time_shift - 1) * t)``.
        Default 1.0 (no shift).
    s:
        Final scaling factor.  ``t = t * s``.  Default 0.999.
    """

    output_key = "sample_time"
    requires_key = "action_chunk"

    def __init__(
        self,
        schedule: str = "logit_normal",
        alpha: float = 1.5,
        beta: float = 1.0,
        mean: float = 0.0,
        sigma: float = 1.0,
        eps: float = 1e-5,
        time_shift: float = 1.0,
        s: float = 0.999,
    ) -> None:
        self.schedule = schedule
        self.alpha = alpha
        self.beta = beta
        self.mean = mean
        self.sigma = sigma
        self.eps = eps
        self.time_shift = time_shift
        self.s = s

    def generate(
        self,
        batch_size: int,
        device: torch.device = torch.device("cuda"),
    ) -> torch.Tensor:
        """Return a ``(batch_size,)`` tensor of timesteps in ``(0, 1)``.

        Parameters
        ----------
        batch_size:
            Number of samples.
        device:
            Target device for the returned tensor.

        Returns
        -------
        torch.Tensor
            Shape ``(batch_size,)``, dtype ``float32``.
        """
        if self.schedule == "uniform":
            time = torch.rand(batch_size, device=device)
        elif self.schedule == "beta":
            # Use torch-seeded numpy generator for reproducibility
            _np_seed = torch.randint(0, 2**31, (1,)).item()
            sample_np = np.random.default_rng(_np_seed).beta(
                self.alpha, self.beta, size=(batch_size,)
            ).astype(np.float32)
            time = 1.0 - torch.from_numpy(sample_np).to(device)
        elif self.schedule == "logit_normal":
            z = torch.randn(batch_size, device=device) * self.sigma + self.mean
            time = torch.sigmoid(z).clamp(self.eps, 1.0 - self.eps)
        elif self.schedule == "cosine":
            u = torch.rand(batch_size, device=device)
            time = 1.0 - torch.cos(u * math.pi / 2.0)
        else:
            raise ValueError(
                f"Unknown schedule '{self.schedule}'. "
                "Choose from 'uniform', 'beta', 'logit_normal', 'cosine'."
            )

        # Time-shift transform
        if self.time_shift != 1.0:
            time = (self.time_shift * time) / (
                1.0 + (self.time_shift - 1.0) * time
            )

        # Final scaling
        time = time * self.s

        return time
