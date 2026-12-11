"""CFGMaskGenerator -- classifier-free guidance drop mask.

Produces a binary mask where each element is 1 with probability *drop_prob*
(indicating that the corresponding sample should have its conditioning
dropped during training).
"""

from __future__ import annotations

import torch

from x2robot_dataset_v2.generators.base import Generator, register_generator


@register_generator("cfg_mask")
class CFGMaskGenerator(Generator):
    """Generate per-sample CFG drop masks.

    Parameters
    ----------
    drop_prob:
        Probability that a sample's conditioning is dropped (default 0.1).
    """

    output_key = "cfg_mask"

    def __init__(self, drop_prob: float = 0.1) -> None:
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}")
        self.drop_prob = drop_prob

    def generate(self, batch_size: int, device: torch.device = torch.device("cuda")) -> torch.Tensor:
        """Return a ``(batch_size,)`` float mask (1.0 = drop, 0.0 = keep)."""
        return (torch.rand(batch_size, device=device) < self.drop_prob).float()
