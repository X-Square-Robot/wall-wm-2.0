"""RLTActor — direct-action by default, with an experimental residual ABI.

相对参考实现, 显式不支持以下旧参数:
  - residual_alpha (legacy bounded-mode switch; current optional residual ABI uses
    explicit ``forward_mode`` + ``residual_scale`` instead)
  - temporal_kernel (时序卷积平滑; 不启用)
  - noise_num_knots (样条噪声; 改用 gaussian)

Contract: the online materializer selects ``forward_mode="direct"`` and
the actor output is the final policy-space action. ``ref_action`` remains a
conditioning/BC reference; it is not added again by serving. Residual execution
(``ref_action + residual_scale * actor_delta``) is explicit experiment opt-in.
"""

import math

import torch
import torch.nn as nn

from wall_x.rl.models.feature_projection import FeatureProjection


class RLTActor(nn.Module):
    """RLT TD3 actor.

    ``forward_mode``, ``squash_output``, ``action_output_limit``, and
    ``residual_scale`` are serving checkpoint ABI fields and must match actor
    package metadata during startup and hot-swap. The constructor keeps
    compatibility defaults; the canonical online materializer explicitly
    selects the standard recipe (direct + squashed).

    Compatibility notes:

    - `action_horizon` 与 `rl_chunk_size` 两个 ctor 参数当前都接受, 但只用 action_horizon
      计算 action_chunk_dim; rl_chunk_size 仅 self.rl_chunk_size 暴露给 adapter, 内部不读.
      ctor 的 legacy compatibility 默认两者都 = 20；实际任务由 config 显式设置。
      两者有意分离：actor 发出 ``action_horizon`` 个 action，
      ``rl_chunk_size`` 控制 transition/discount gap；运行配方必须检查二者关系。

    - `sigma_target` / `noise_clip` / `ref_dropout_*` remain accepted for checkpoint
      construction compatibility, but training semantics read their single source
      of truth from ``cfg.hyperparams`` in ``RLTTD3Adapter``. ``fixed_sigma`` alone
      is consumed by ``sample()``.
    """

    def __init__(
        self,
        *,
        z_rl_dim: int = 2048,
        proprio_dim: int = 14,
        action_dim: int = 7,
        action_horizon: int = 20,
        rl_chunk_size: int = 20,
        hidden_dim: int = 512,
        num_layers: int = 3,
        squash_output: bool = False,
        action_output_limit: float = 0.0,
        fixed_sigma: float = 0.01,
        sigma_target: float = 0.02,
        noise_clip: float = 0.05,
        ref_dropout_min: float = 0.5,
        ref_dropout_max: float = 0.5,
        forward_mode: str = "direct",
        residual_scale: float = 0.1,
        use_feature_projections: bool = True,
        z_proj_dim: int = 1024,
        proprio_proj_dim: int = 128,
        action_proj_dim: int = 512,
    ):
        super().__init__()
        self.action_chunk_dim = action_horizon * action_dim
        self.action_horizon = action_horizon
        self.rl_chunk_size = rl_chunk_size
        self.action_dim = action_dim
        self.squash_output = squash_output
        self.action_output_limit = float(action_output_limit)
        self.fixed_sigma = fixed_sigma
        self.sigma_target = sigma_target
        self.noise_clip = noise_clip
        self.ref_dropout_min = ref_dropout_min
        self.ref_dropout_max = ref_dropout_max
        self.forward_mode = self._normalize_forward_mode(forward_mode)
        self.residual_scale = float(residual_scale)
        self.use_feature_projections = bool(use_feature_projections)
        self.z_proj_dim = int(z_proj_dim)
        self.proprio_proj_dim = int(proprio_proj_dim)
        self.action_proj_dim = int(action_proj_dim)
        self._validate_output_contract(
            self.forward_mode, self.squash_output, self.action_output_limit
        )

        if self.use_feature_projections:
            self.z_projection = FeatureProjection(z_rl_dim, self.z_proj_dim)
            self.proprio_projection = FeatureProjection(
                proprio_dim, self.proprio_proj_dim
            )
            self.ref_action_projection = FeatureProjection(
                self.action_chunk_dim, self.action_proj_dim
            )
            input_dim = self.z_proj_dim + self.proprio_proj_dim + self.action_proj_dim
        else:
            # Identity modules preserve the legacy state-dict ABI when projections
            # are explicitly disabled, so old checkpoints remain loadable.
            self.z_projection = nn.Identity()
            self.proprio_projection = nn.Identity()
            self.ref_action_projection = nn.Identity()
            input_dim = z_rl_dim + proprio_dim + self.action_chunk_dim
        layers = []
        last_dim = input_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(nn.SiLU())
            last_dim = hidden_dim
        out = nn.Linear(last_dim, self.action_chunk_dim)
        # zero-init 最后一层 → 启动时输出 ≈ 0 (unbounded mode 启动近 origin)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.mlp = nn.Sequential(*layers)

    @staticmethod
    def _normalize_forward_mode(mode: str | None) -> str:
        key = (mode or "direct").lower()
        if key not in {"direct", "residual"}:
            raise ValueError(
                f"unsupported RLTActor forward_mode={mode!r}; "
                "expected 'direct' or 'residual'"
            )
        return key

    @staticmethod
    def _validate_output_contract(
        forward_mode: str, squash_output: bool, action_output_limit: float
    ) -> None:
        if not math.isfinite(action_output_limit) or action_output_limit < 0.0:
            raise ValueError("action_output_limit must be finite and >= 0")
        if forward_mode == "residual" and squash_output:
            raise ValueError(
                "squash_output=True is incompatible with "
                "forward_mode='residual'; residual output is "
                "ref_action + residual_scale * delta and is not bounded by tanh"
            )

    def set_forward_mode(
        self,
        *,
        forward_mode=None,
        residual_scale=None,
        action_output_limit=None,
    ):
        next_mode = (
            self.forward_mode
            if forward_mode is None
            else self._normalize_forward_mode(forward_mode)
        )
        next_limit = (
            self.action_output_limit
            if action_output_limit is None
            else float(action_output_limit)
        )
        self._validate_output_contract(next_mode, self.squash_output, next_limit)
        next_scale = (
            self.residual_scale if residual_scale is None else float(residual_scale)
        )
        self.forward_mode = next_mode
        self.residual_scale = next_scale
        self.action_output_limit = next_limit

    def _bound_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_output_limit > 0.0:
            return torch.clamp(
                action, -self.action_output_limit, self.action_output_limit
            )
        return action

    def forward(self, z_rl, proprio, ref_action, dropout_prob: float = 0.0):
        """Manual direct/residual actor forward used by inference and actor loss.

        dropout_prob>0 (training only) applies the per-sample ref_action binary
        mask — semantics identical to forward_with_dropout below. The mask lives
        here ON forward (not only in the custom method) so a DDP-wrapped actor
        syncs gradients: DDP proxies ONLY forward, so the actor's gradient forward
        MUST go through forward()/__call__ or the reducer never runs and per-rank
        gradients silently diverge. forward_with_dropout stays as a thin alias.
        """
        ref_action_mask = None
        if dropout_prob > 0 and self.training:
            mask = (
                torch.rand(ref_action.shape[0], 1, device=ref_action.device)
                > dropout_prob
            ).float()
            ref_action_mask = mask
            ref_action = ref_action * ref_action_mask
        ref_action_features = self.ref_action_projection(ref_action)
        if ref_action_mask is not None:
            # A projected zero input can become non-zero once projection biases
            # learn. Re-apply the whole-chunk mask after projection so dropped
            # references retain the legacy meaning: exactly zero contribution
            # to feature fusion, rather than a learned "missing reference"
            # embedding. ``ref_action`` itself stays masked for residual mode.
            ref_action_features = ref_action_features * ref_action_mask
        x = torch.cat(
            [
                self.z_projection(z_rl),
                self.proprio_projection(proprio),
                ref_action_features,
            ],
            dim=-1,
        )
        delta = self.mlp(x)
        if self.forward_mode == "residual":
            return self._bound_action(ref_action + self.residual_scale * delta)
        if self.squash_output:
            action = torch.tanh(delta)
            if self.action_output_limit > 0.0:
                action = action * self.action_output_limit
            return action
        return self._bound_action(delta)

    def forward_with_dropout(self, z_rl, proprio, ref_action, dropout_prob: float):
        """API-parity alias for forward(..., dropout_prob=...). Behaviour unchanged.

        NOTE: 这是 **per-sample binary mask** (mask shape (B, 1) broadcast 到
        整个 ref_action chunk), 不是 nn.Dropout 那种 element-wise dropout.
        每个 batch elem 独立掷骰: 要么整段 ref_action 全保留, 要么全置 0.
        语义 = "每个样本独立决定本步是否引用 ref_action".

        该行为与参考实现保持一致, 不可改 (API parity 硬约束).

        ⚠ Training callers under DDP must use forward()/__call__ with dropout_prob=
        (see forward docstring); calling this method on a DDP-wrapped actor raises
        AttributeError (DDP does not proxy custom methods) and, if unwrapped, skips
        gradient all-reduce.
        """
        return self.forward(z_rl, proprio, ref_action, dropout_prob=dropout_prob)

    def sample(self, z_rl, proprio, ref_action):
        """forward + Gaussian noise (σ=fixed_sigma); 用于环境探索 / TD3 target policy smoothing."""
        a = self.forward(z_rl, proprio, ref_action)
        noise = torch.randn_like(a) * self.fixed_sigma
        return self._bound_action(a + noise)
