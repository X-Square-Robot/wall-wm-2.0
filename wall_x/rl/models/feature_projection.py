"""Per-modality feature projection blocks shared by RLT actor/critic designs."""

import torch.nn as nn


class FeatureProjection(nn.Module):
    """Normalize and project one input modality before feature fusion."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError(
                "feature projection dimensions must be positive, "
                f"got input_dim={input_dim}, output_dim={output_dim}"
            )
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.output_dim),
            nn.SiLU(),
            nn.LayerNorm(self.output_dim),
        )

    def forward(self, features):
        return self.net(features)
