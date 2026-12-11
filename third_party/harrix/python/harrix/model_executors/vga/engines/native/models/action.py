"""VGA Action denoising model."""

import torch
import torch.nn as nn

from harrix.model_executors.vga.contract import resolve_action_prediction_type
from harrix.model_executors.vga.engines.native.core.ops import precompute_freqs_cis
from harrix.model_executors.vga.engines.native.models.attention import (
    CrossAttention,
    SelfAttention,
)


class ActionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        num_views: int = 3,
        view_as_tokens: bool = False,
        state_attn: bool = False,
    ):
        super().__init__()
        self.state_attn = state_attn
        self.self_attn = SelfAttention(dim, num_heads, eps)
        if self.state_attn:
            self.cross_attn_state = CrossAttention(
                dim, num_heads, eps, has_image_input=False, multi_views=False
            )
        # Keep the checkpoint key ``cross_attn``.
        self.cross_attn = CrossAttention(
            dim,
            num_heads,
            eps,
            has_image_input=False,
            multi_views=True,
            view_as_tokens=view_as_tokens,
            num_views=num_views,
        )
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)  # for video cross-attn
        if self.state_attn:
            self.norm4 = nn.LayerNorm(dim, eps=eps)  # for state cross-attn
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = lambda x, g, r: x + g * r

    def forward(
        self,
        a_tokens: torch.Tensor,  # [B, 1+T, dim] - includes state at position 0
        state_tokens,  # [B, 1, dim] or None - state for explicit cross-attention
        video_tokens: torch.Tensor,
        t_mod: torch.Tensor,
        freqs_action,
        video_kv_cache=None,
        state_kv_cache=None,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=1)
        inp = (self.norm1(a_tokens) * (1 + scale_msa)) + shift_msa
        a_tokens = self.gate(a_tokens, gate_msa, self.self_attn(inp, freqs_action))
        if self.state_attn and state_tokens is not None:
            a_tokens = a_tokens + self.cross_attn_state(
                self.norm4(a_tokens), state_tokens, kv_cache=state_kv_cache
            )
        a_tokens = a_tokens + self.cross_attn(
            self.norm3(a_tokens), video_tokens, kv_cache=video_kv_cache
        )
        inp = (self.norm2(a_tokens) * (1 + scale_mlp)) + shift_mlp
        a_tokens = self.gate(a_tokens, gate_mlp, self.ffn(inp))
        return a_tokens


class ActionTransformer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        action_dim: int,
        action_embed_dim: int,
        action_mlp_ratio: float = 4.0,
        eps: float = 1e-6,
        video_block_mapping: list = None,
        num_views: int = 3,
        view_as_tokens: bool = False,
        share_state_action_encoder: bool = True,
        local_alignment_pe: bool = False,
        state_attn: bool = False,
        actions_per_latent_frame: int = 8,
        action_pred_type: str = "v_pred",
        dit_dim: int = None,
    ):
        super().__init__()
        self.dim = dim
        self.action_dim = action_dim
        self.local_alignment_pe = local_alignment_pe
        self.state_attn = state_attn
        self.actions_per_latent_frame = actions_per_latent_frame
        primary_pred_type = resolve_action_prediction_type(action_pred_type)
        self.dual_head = action_pred_type.endswith("_uni")
        self._primary_pred_type = primary_pred_type
        hidden_dim = int(max(action_dim, action_embed_dim) * action_mlp_ratio)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_embed_dim),
        )

        self.share_state_action_encoder = share_state_action_encoder
        if not self.share_state_action_encoder:
            self.state_encoder = nn.Sequential(
                nn.Linear(action_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, action_embed_dim),
            )

        self.proj_in = nn.Linear(action_embed_dim, dim)

        if dit_dim is not None and dit_dim != dim:
            self.video_proj = nn.Linear(dit_dim, dim)
            self.t_mod_proj = nn.Linear(dit_dim, dim)
        else:
            self.video_proj = None
            self.t_mod_proj = None

        if self.local_alignment_pe:
            self.abs_time_pe = nn.Embedding(64, dim)

        if video_block_mapping is None:
            video_block_mapping = list(range(num_layers))
        elif not isinstance(video_block_mapping, list):
            raise TypeError("video_block_mapping must be a list of layer indices")
        if not video_block_mapping:
            raise ValueError("video_block_mapping must not be empty")
        if any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in video_block_mapping
        ):
            raise ValueError(
                "video_block_mapping must contain non-negative integer indices"
            )
        self.video_block_mapping = list(video_block_mapping)

        actual_num_layers = len(self.video_block_mapping)
        self.blocks = nn.ModuleList(
            [
                ActionBlock(
                    dim,
                    num_heads,
                    ffn_dim,
                    eps,
                    num_views=num_views,
                    view_as_tokens=view_as_tokens,
                    state_attn=self.state_attn,
                )
                for _ in range(actual_num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, action_embed_dim)
        self.action_decoder = nn.Sequential(
            nn.Linear(action_embed_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_dim),
        )

        if self.dual_head:
            self.head_second = nn.Linear(dim, action_embed_dim)
            self.action_decoder_second = nn.Sequential(
                nn.Linear(action_embed_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, action_dim),
            )

    def _get_action_time_ids(self, T, device, n_state=1):
        state_ids = torch.arange(n_state, dtype=torch.long, device=device)
        action_ids = (
            torch.arange(T, device=device) // self.actions_per_latent_frame + n_state
        )
        return torch.cat([state_ids, action_ids])

    def _get_video_time_ids(self, f, hw, device):
        """Assign one time ID to every token in a video frame."""
        frame_ids = torch.arange(f, device=device)
        return frame_ids.repeat_interleave(hw)  # [f*hw]

    def forward(
        self,
        noisy_actions: torch.Tensor,
        agent_pos: torch.Tensor,
        video_features_per_block: list[torch.Tensor],
        t_mod: torch.Tensor,
        action_history: torch.Tensor,
        active_head: str = "both",
        cache=None,
    ):
        if not isinstance(noisy_actions, torch.Tensor) or noisy_actions.ndim != 3:
            raise ValueError("noisy_actions must have shape [B,T,D]")
        if noisy_actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"noisy_actions width {noisy_actions.shape[-1]} != "
                f"action_dim {self.action_dim}"
            )
        if not isinstance(agent_pos, torch.Tensor) or agent_pos.ndim != 3:
            raise ValueError("agent_pos must have shape [B,S,D]")
        if agent_pos.shape[0] != noisy_actions.shape[0]:
            raise ValueError("agent_pos batch must match noisy_actions batch")
        if agent_pos.shape[-1] != self.action_dim:
            raise ValueError(
                f"agent_pos width {agent_pos.shape[-1]} != action_dim {self.action_dim}"
            )
        if action_history is not None:
            if not isinstance(action_history, torch.Tensor) or action_history.ndim != 3:
                raise ValueError("action_history must have shape [B,T,D]")
            if (
                action_history.shape[0] != noisy_actions.shape[0]
                or action_history.shape[-1] != self.action_dim
            ):
                raise ValueError(
                    "action_history batch and width must match noisy_actions"
                )
        if not isinstance(video_features_per_block, list):
            raise TypeError("video_features_per_block must be a list")
        if not isinstance(t_mod, torch.Tensor) or t_mod.ndim != 3:
            raise ValueError("t_mod must have shape [1|B,6,D]")
        if t_mod.shape[0] not in {1, noisy_actions.shape[0]} or t_mod.shape[1] != 6:
            raise ValueError("t_mod must have shape [1|B,6,D]")
        allowed_heads = {"both", self._primary_pred_type}
        if self.dual_head:
            allowed_heads.add(
                "x_pred" if self._primary_pred_type == "v_pred" else "v_pred"
            )
        if active_head not in allowed_heads:
            raise ValueError(
                f"unsupported Action head {active_head!r}; "
                f"expected one of {sorted(allowed_heads)}"
            )
        B_action, T, _ = noisy_actions.shape
        N_state = agent_pos.shape[1]
        if action_history is not None and action_history.shape[1] != N_state:
            raise ValueError(
                "action_history length must match the number of agent_pos tokens: "
                f"{action_history.shape[1]} != {N_state}"
            )
        device = noisy_actions.device

        required_video_blocks = max(self.video_block_mapping) + 1
        if len(video_features_per_block) < required_video_blocks:
            raise ValueError(
                "Action Video block mapping requires Video block index "
                f"{required_video_blocks - 1}, but only "
                f"{len(video_features_per_block)} block features were provided"
            )

        action_embed = self.action_encoder(noisy_actions)
        if cache is not None and cache.action_state_embedding is not None:
            state_embed = cache.action_state_embedding
        elif self.share_state_action_encoder:
            state_embed = self.action_encoder(agent_pos)
        else:
            state_embed = self.state_encoder(agent_pos)
        if cache is not None and cache.action_state_embedding is None:
            cache.action_state_embedding = state_embed
        if action_history is not None:
            if cache is not None and cache.action_history_embedding is not None:
                action_history_embed = cache.action_history_embedding
            else:
                action_history_embed = self.action_encoder(action_history)
                if cache is not None:
                    cache.action_history_embedding = action_history_embed

        if action_history is not None:
            history_future_action_embed = torch.cat(
                [action_history_embed, action_embed], dim=1
            )
            a = self.proj_in(history_future_action_embed)
        else:
            state_action_embed = torch.cat([state_embed, action_embed], dim=1)
            a = self.proj_in(state_action_embed)

        if self.local_alignment_pe:
            action_time_ids = self._get_action_time_ids(T, device, n_state=N_state)
            a = a + self.abs_time_pe(action_time_ids)

        state_tokens = None
        if self.state_attn:
            if action_history is not None:
                state_tokens = self.proj_in(state_embed)
            else:
                state_tokens = a[:, :N_state, :].clone()

        head_dim = self.dim // self.blocks[0].self_attn.num_heads
        if cache is not None and cache.action_rope is not None:
            freqs_action = cache.action_rope
        else:
            cos_action, sin_action = precompute_freqs_cis(
                head_dim, end=a.shape[1], device=device
            )
            cos_action = cos_action.view(1, a.shape[1], -1)
            sin_action = sin_action.view(1, a.shape[1], -1)
            if cache is not None and B_action > 1:
                cos_action = cos_action.expand(B_action, -1, -1).contiguous()
                sin_action = sin_action.expand(B_action, -1, -1).contiguous()
            freqs_action = (cos_action, sin_action)
            if cache is not None:
                cache.action_rope = freqs_action

        if self.t_mod_proj is not None:
            t_mod = self.t_mod_proj(t_mod)
        if t_mod.shape[-1] != self.dim:
            raise ValueError(f"t_mod width {t_mod.shape[-1]} != model dim {self.dim}")

        for blk_idx, blk in enumerate(self.blocks):
            if cache is not None and blk_idx in cache.action_video_tokens:
                vt_flat = cache.action_video_tokens[blk_idx]
            else:
                video_blk_idx = self.video_block_mapping[blk_idx]
                vt = video_features_per_block[video_blk_idx]
                if not isinstance(vt, torch.Tensor) or vt.ndim != 5:
                    raise ValueError(
                        f"Video block feature {video_blk_idx} must have shape "
                        "[B*V,F,H,W,D]"
                    )
                if self.video_proj is not None:
                    vt = self.video_proj(vt)
                B_video, f, h, w, dim_feat = vt.shape
                hw = h * w
                num_views = self.blocks[0].cross_attn.num_views
                if B_video == 0 or B_video % num_views:
                    raise ValueError(
                        f"Video feature batch {B_video} must be a positive multiple "
                        f"of num_views={num_views}"
                    )
                B_data = B_video // num_views
                if B_action < B_data or B_action % B_data:
                    raise ValueError(
                        f"Action batch {B_action} must be a positive multiple of "
                        f"Video data batch {B_data}"
                    )
                view_as_tokens = self.blocks[0].cross_attn.view_as_tokens

                if self.local_alignment_pe:
                    video_time_ids = self._get_video_time_ids(f, hw, device)
                    video_time_pe = self.abs_time_pe(video_time_ids)
                    vt_flat = vt.reshape(B_video, f * hw, dim_feat)
                    vt_flat = vt_flat + video_time_pe
                    vt_flat = vt_flat.reshape(B_data, num_views, f * hw, dim_feat)
                    if view_as_tokens:
                        vt_flat = vt_flat.reshape(B_data, num_views * f * hw, dim_feat)
                    else:
                        vt_flat = vt_flat.permute(0, 2, 1, 3).reshape(
                            B_data, f * hw, dim_feat * num_views
                        )
                else:
                    vt_flat = vt.reshape(B_data, num_views, f * h * w, dim_feat)
                    if view_as_tokens:
                        vt_flat = vt_flat.reshape(
                            B_data, num_views * f * h * w, dim_feat
                        )
                    else:
                        vt_flat = vt_flat.permute(0, 2, 1, 3).reshape(
                            B_data, f * h * w, dim_feat * num_views
                        )

                if B_action > B_data:
                    vt_flat = vt_flat.repeat(B_action // B_data, 1, 1)
                if cache is not None:
                    cache.action_video_tokens[blk_idx] = vt_flat

            if vt_flat.shape[0] != B_action:
                raise ValueError(
                    f"cached Video token batch {vt_flat.shape[0]} does not match "
                    f"Action batch {B_action}"
                )

            video_kv_cache = (
                None if cache is None else cache.action_video_kv.setdefault(blk_idx, {})
            )
            state_kv_cache = (
                None
                if cache is None or not self.state_attn
                else cache.action_state_kv.setdefault(blk_idx, {})
            )
            a = blk(
                a,
                state_tokens,
                vt_flat,
                t_mod,
                freqs_action,
                video_kv_cache=video_kv_cache,
                state_kv_cache=state_kv_cache,
            )

        a_normed = self.norm_out(a)

        if self.dual_head:
            if active_head != "both":
                _primary_type = self._primary_pred_type
                if active_head == _primary_type:
                    out = self.action_decoder(self.head(a_normed))[:, N_state:, :]
                else:
                    out = self.action_decoder_second(self.head_second(a_normed))[
                        :, N_state:, :
                    ]
                return out
            else:
                out_primary = self.action_decoder(self.head(a_normed))[:, N_state:, :]
                out_second = self.action_decoder_second(self.head_second(a_normed))[
                    :, N_state:, :
                ]
                return out_primary, out_second

        a_embed_out = self.head(a_normed)
        return self.action_decoder(a_embed_out)[:, N_state:, :]
