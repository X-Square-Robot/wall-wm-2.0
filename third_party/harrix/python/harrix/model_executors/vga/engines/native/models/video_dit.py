"""VGA Video DiT blocks."""

from typing import Optional

import torch
import torch.nn as nn

from einops import rearrange

from harrix.model_executors.vga.engines.native.models.attention import (
    CrossAttention,
    SelfAttention,
)
from harrix.model_executors.vga.engines.native.core.ops import modulate


class GateModule(nn.Module):
    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):
    def __init__(
        self,
        has_image_input: bool,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim,
            num_heads,
            eps,
            has_image_input=has_image_input,
        )
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(
        self,
        x,
        context,
        t_mod,
        freqs,
        view_freqs,
        v,
        f,
        h,
        w,
        img_seq_len=257,
        view_mask: Optional[torch.Tensor] = None,
        context_kv_cache=None,
    ):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )

        input_x = modulate(self.norm1(x).to(t_mod.dtype), shift_msa, scale_msa).to(
            x.dtype
        )
        x = self.gate(
            x,
            gate_msa.to(x.dtype),
            self.self_attn(input_x, freqs),
        )

        if not hasattr(self, "view_attn"):
            x = x + self.cross_attn(
                self.norm3(x),
                context,
                img_seq_len=img_seq_len,
                kv_cache=context_kv_cache,
            )
            input_x = modulate(self.norm2(x).to(t_mod.dtype), shift_mlp, scale_mlp).to(
                x.dtype
            )
            return self.gate(x, gate_mlp.to(x.dtype), self.ffn(input_x))

        if has_seq:
            shift_view, scale_view, gate_view = (
                self.modulation_view.unsqueeze(1).to(
                    dtype=t_mod.dtype, device=t_mod.device
                )
                + t_mod[:, :, :3, :]
            ).chunk(3, dim=2)
            shift_view = shift_view.squeeze(2)
            scale_view = scale_view.squeeze(2)
            gate_view = gate_view.squeeze(2)
        else:
            shift_view, scale_view, gate_view = (
                self.modulation_view.to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod[:, :3, :]
            ).chunk(3, dim=1)

        input_x = modulate(
            self.norm_view(x).to(t_mod.dtype), shift_view, scale_view
        ).to(x.dtype)
        # Group same-frame tokens across views.
        input_x = rearrange(
            input_x, "(b v) (f h w) d -> (b f) (v h w) d", v=v, f=f, h=h, w=w
        )
        if view_mask is not None:
            view_mask = (
                view_mask[:, None, :, :].repeat(1, f, 1, 1).flatten(0, 1)[:, None, :, :]
            )
        attn_out = self.view_projector(
            self.view_attn(input_x, view_freqs, mask=view_mask)
        )
        if has_seq:
            attn_out = rearrange(
                attn_out, "(b f) (v h w) d -> (b v) (f h w) d", v=v, f=f, h=h, w=w
            )
            x = x + gate_view.to(x.dtype) * attn_out
        else:
            x = x + rearrange(
                gate_view.to(attn_out.dtype) * attn_out,
                "(b f) (v h w) d -> (b v) (f h w) d",
                v=v,
                f=f,
                h=h,
                w=w,
            )

        x = x + self.cross_attn(
            self.norm3(x),
            context,
            img_seq_len=img_seq_len,
            kv_cache=context_kv_cache,
        )
        input_x = modulate(self.norm2(x).to(t_mod.dtype), shift_mlp, scale_mlp).to(
            x.dtype
        )
        return self.gate(x, gate_mlp.to(x.dtype), self.ffn(input_x))
