"""DDPMTimeGenerator -- discrete DDPM timestep sampling.

Samples integer timesteps uniformly from ``[0, num_steps)``.
"""

from __future__ import annotations

import torch

from x2robot_dataset_v2.generators.base import Generator, register_generator


@register_generator("ddpm_time")
class DDPMTimeGenerator(Generator):
    """Sample discrete timesteps for DDPM-style diffusion training.

    Parameters
    ----------
    num_steps:
        Total number of diffusion steps (default 1000).
    """

    output_key = "sample_time"
    requires_key = "action_chunk"

    def __init__(self, num_steps: int = 1000) -> None:
        self.num_steps = num_steps

    def generate(self, batch_size: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
        """Return a ``(batch_size,)`` LongTensor of timesteps in ``[0, num_steps)``."""
        return torch.randint(0, self.num_steps, (batch_size,), device=device)
