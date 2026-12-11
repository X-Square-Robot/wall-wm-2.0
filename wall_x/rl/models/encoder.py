"""RLTEncoderDecoder — Pi 0.5 trunk image-token 压缩成单 z_rl token.

Faithful port of the validated reference implementation (the enc=3/dec=6
recipe that reached the reference reconstruction quality): decoder regime,
block internals, positional embeddings and output projection all match the
source 1:1, so train and serve agree. Differences that remain are ONLY the
intended ones (base-policy backend is pluggable; the frozen trunk
that produces ``z_images`` is selected elsewhere).

Architecture (identical to source):
  - Block = pre-norm ``RLTBlock``: RMSNorm + bias-free MultiheadAttention +
    SwiGLU FFN (``ffn_inner_dim`` ≈ 8/3·dim).
  - Encoder: bidirectional. Input = ``[z_images, e_rl]`` + learned
    ``encoder_pos_embed`` (N+1). ``z_rl`` read from the trailing e_rl position.
  - Decoder: causal, **teacher-forced**. Input = ``[z_rl, sg(z_targets[:-1])]``
    + learned ``decoder_pos_embed`` (N), causal mask, then a linear
    ``decoder_output_proj`` (the paper's h_ϕ). Predicting token i may attend to
    z_rl + the previous ground-truth tokens (stop-gradiented).
  - Optional BC aux head (``bc_head_hidden_dim > 0``) predicts an action chunk
    from ``z_rl``; OFF in the SL warmup default.

Interface note: ``forward(z_images)`` returns a dict ``{z_rl, reconstructed,
bc_pred?}`` (NOT the source's ``(z_rl, loss)`` tuple) so the wall-x trainer keeps
ownership of the MSE + optional BC-aux loss. The teacher-forced reconstruction
is built INSIDE ``decode`` from ``sg(z_images)`` exactly as the source does, so
``F.mse_loss(reconstructed, z_images)`` in the trainer == the source loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network. gate(x) = silu(w1(x)) * w3(x); out = w2(gate(x))."""

    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, inner_dim, bias=False)  # gate projection
        self.w2 = nn.Linear(inner_dim, dim, bias=False)  # down projection
        self.w3 = nn.Linear(dim, inner_dim, bias=False)  # value projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RLTBlock(nn.Module):
    """Pre-norm transformer block with RMSNorm + MHA + SwiGLU FFN."""

    def __init__(self, dim: int, num_heads: int, ffn_inner_dim: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, bias=False, batch_first=True
        )
        self.norm2 = nn.RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_inner_dim)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(
            normed, normed, normed, attn_mask=attn_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class BCActionHead(nn.Module):
    """Predicts an action chunk from z_rl. Task-agnostic auxiliary pretext that
    applies gradient pressure to the encoder at every frame.

    Input:  z_rl   (B, z_rl_dim)
    Output: action (B, action_horizon, action_dim)
    """

    def __init__(
        self,
        z_rl_dim: int,
        action_horizon: int,
        action_dim: int,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.mlp = nn.Sequential(
            nn.Linear(z_rl_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_horizon * action_dim),
        )

    def forward(self, z_rl: torch.Tensor) -> torch.Tensor:
        return self.mlp(z_rl).view(-1, self.action_horizon, self.action_dim)


class RLTEncoderDecoder(nn.Module):
    """Encoder-decoder transformer for RLT.

    Encoder: bidirectional, compresses N image tokens + learned e_rl -> z_rl.
    Decoder: causal autoregressive (teacher-forced), reconstructs image tokens
    from z_rl (training only).
    """

    def __init__(
        self,
        *,
        dim: int = 2048,
        n_image_tokens: int = 768,
        num_heads: int = 16,
        ffn_inner_dim: int = 5461,  # ≈ 8/3 · dim (SwiGLU expansion)
        encoder_layers: int = 2,
        decoder_layers: int = 4,
        bc_head_hidden_dim: int = 0,  # 0 = OFF; only SL fine-tune may enable
        bc_action_horizon: int = 20,
        bc_action_dim: int = 7,
    ):
        super().__init__()
        self.dim = dim
        self.n_image_tokens = n_image_tokens

        # Learned RL token embedding (appended to the encoder input).
        self.e_rl = nn.Parameter(torch.empty(1, 1, dim))

        # Learned positional embeddings (separate for encoder and decoder).
        self.encoder_pos_embed = nn.Parameter(torch.empty(1, n_image_tokens + 1, dim))
        self.decoder_pos_embed = nn.Parameter(torch.empty(1, n_image_tokens, dim))

        # Encoder: bidirectional (no mask).
        self.encoder = nn.ModuleList(
            [RLTBlock(dim, num_heads, ffn_inner_dim) for _ in range(encoder_layers)]
        )

        # Decoder: causal (teacher-forced at training time).
        self.decoder = nn.ModuleList(
            [RLTBlock(dim, num_heads, ffn_inner_dim) for _ in range(decoder_layers)]
        )

        # Final projection for decoder output (paper's h_ϕ).
        self.decoder_output_proj = nn.Linear(dim, dim, bias=False)

        # Optional BC auxiliary head (trainer-only; disabled if hidden_dim=0).
        self.bc_head_hidden_dim = bc_head_hidden_dim
        if bc_head_hidden_dim > 0:
            self.bc_head = BCActionHead(
                z_rl_dim=dim,
                action_horizon=bc_action_horizon,
                action_dim=bc_action_dim,
                hidden_dim=bc_head_hidden_dim,
            )
        else:
            self.bc_head = None

        # Causal mask buffer (bool, True = disallowed). persistent=False — not in
        # ckpt; save_extra also strips it explicitly.
        causal_mask = torch.triu(
            torch.ones(n_image_tokens, n_image_tokens, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", causal_mask, persistent=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.e_rl, std=0.02)
        nn.init.normal_(self.encoder_pos_embed, std=0.02)
        nn.init.normal_(self.decoder_pos_embed, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                nn.init.xavier_uniform_(module.out_proj.weight)

    def encode(self, z_images: torch.Tensor) -> torch.Tensor:
        """input z_images: (B, n_image_tokens, dim) -> z_rl: (B, dim).

        Used at inference / Stage-2 TD3 (encode-only) — must stay self-contained
        on ``e_rl`` + ``encoder_pos_embed`` + ``encoder.*`` (the keys save_extra
        exports).
        """
        B, N, D = z_images.shape
        if N != self.n_image_tokens:
            raise ValueError(f"Expected {self.n_image_tokens} image tokens, got {N}")

        e_rl = self.e_rl.expand(B, -1, -1)  # (B, 1, dim)
        x = torch.cat([z_images, e_rl], dim=1)  # (B, N+1, dim)
        x = x + self.encoder_pos_embed[:, : N + 1, :]

        for block in self.encoder:  # bidirectional, no mask
            x = block(x)

        return x[:, -1, :]  # z_rl from the trailing e_rl position

    def decode(self, z_rl: torch.Tensor, z_targets: torch.Tensor) -> torch.Tensor:
        """Teacher-forced causal decode: reconstruct z_images from z_rl.

        decoder_input = [z_rl, sg(z_targets_0), ..., sg(z_targets_{N-2})]; the
        causal mask lets position i attend to z_rl + the previous ground-truth
        tokens. Targets are stop-gradiented (frozen reconstruction objective).
        """
        N = self.n_image_tokens
        z_targets = z_targets.detach()
        decoder_input = torch.cat(
            [z_rl.unsqueeze(1), z_targets[:, :-1, :]], dim=1
        )  # (B, N, dim)
        decoder_input = decoder_input + self.decoder_pos_embed[:, :N, :]

        x = decoder_input
        mask = self.causal_mask[:N, :N]
        for block in self.decoder:
            x = block(x, attn_mask=mask)

        return self.decoder_output_proj(x)  # (B, N, dim)

    def forward(self, z_images: torch.Tensor) -> dict:
        """SL training: encode -> teacher-forced decode -> dict.

        Returns ``{z_rl, reconstructed, bc_pred?}``; the trainer computes
        ``F.mse_loss(reconstructed, z_images)`` (== source recon loss, since the
        teacher-forced targets are ``sg(z_images)``).
        """
        z_rl = self.encode(z_images)
        reconstructed = self.decode(z_rl, z_images)
        out = {"z_rl": z_rl, "reconstructed": reconstructed}
        if self.bc_head is not None:
            out["bc_pred"] = self.bc_head(z_rl)
        return out
