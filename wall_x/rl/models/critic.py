"""RLTCritic — Twin Q (两个独立 _QNet 实例; 非共享参数)."""

import torch
import torch.nn as nn

from wall_x.rl.models.feature_projection import FeatureProjection


class _QNet(nn.Module):
    def __init__(
        self,
        z_rl_dim,
        proprio_dim,
        action_chunk_dim,
        hidden_dim,
        num_layers,
        use_feature_projections,
        z_proj_dim,
        proprio_proj_dim,
        action_proj_dim,
    ):
        super().__init__()
        if use_feature_projections:
            self.z_projection = FeatureProjection(z_rl_dim, z_proj_dim)
            self.proprio_projection = FeatureProjection(proprio_dim, proprio_proj_dim)
            self.action_projection = FeatureProjection(
                action_chunk_dim, action_proj_dim
            )
            input_dim = z_proj_dim + proprio_proj_dim + action_proj_dim
        else:
            self.z_projection = nn.Identity()
            self.proprio_projection = nn.Identity()
            self.action_projection = nn.Identity()
            input_dim = z_rl_dim + proprio_dim + action_chunk_dim
        layers = []
        last_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.SiLU())
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z_rl, proprio, a):
        x = torch.cat(
            [
                self.z_projection(z_rl),
                self.proprio_projection(proprio),
                self.action_projection(a),
            ],
            dim=-1,
        )
        return self.mlp(x).squeeze(-1)


class RLTCritic(nn.Module):
    def __init__(
        self,
        *,
        z_rl_dim: int = 2048,
        proprio_dim: int = 14,
        action_chunk_dim: int = 140,
        hidden_dim: int = 512,
        num_layers: int = 3,
        use_feature_projections: bool = True,
        z_proj_dim: int = 1024,
        proprio_proj_dim: int = 128,
        action_proj_dim: int = 512,
    ):
        super().__init__()
        self.use_feature_projections = bool(use_feature_projections)
        self.z_proj_dim = int(z_proj_dim)
        self.proprio_proj_dim = int(proprio_proj_dim)
        self.action_proj_dim = int(action_proj_dim)
        q_kwargs = {
            "z_rl_dim": z_rl_dim,
            "proprio_dim": proprio_dim,
            "action_chunk_dim": action_chunk_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "use_feature_projections": self.use_feature_projections,
            "z_proj_dim": self.z_proj_dim,
            "proprio_proj_dim": self.proprio_proj_dim,
            "action_proj_dim": self.action_proj_dim,
        }
        # Each Q owns its projections. Sharing them would correlate twin critics.
        self.q1 = _QNet(**q_kwargs)
        self.q2 = _QNet(**q_kwargs)

    def forward(self, z_rl, proprio, action_chunk):
        return self.q1(z_rl, proprio, action_chunk), self.q2(
            z_rl, proprio, action_chunk
        )

    def q_min(self, z_rl, proprio, action_chunk):
        q1, q2 = self(z_rl, proprio, action_chunk)
        return torch.min(q1, q2)
