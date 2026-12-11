"""NoiseGenerator -- Gaussian noise generation.

Produces standard-normal noise of shape ``(batch_size, *shape)``.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch

from x2robot_dataset_v2.generators.base import Generator, register_generator


@register_generator("noise")
class NoiseGenerator(Generator):
    """Generate i.i.d. Gaussian noise tensors.

    Parameters
    ----------
    shape:
        Per-sample shape *excluding* the batch dimension.
        For example, ``(horizon, dof)`` yields output of shape
        ``(batch_size, horizon, dof)``.
    """

    output_key = "noise"
    requires_key = "action_chunk"

    def __init__(self, shape: Union[Tuple[int, ...], Sequence[int]]) -> None:
        self.shape = tuple(shape)

    def generate(self, batch_size: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
        """Return a ``(batch_size, *shape)`` tensor of standard-normal noise."""
        return torch.randn(batch_size, *self.shape, device=device)
