"""Single-device attention layers shared by VGA Video and Action."""

from typing import Optional

import torch
import torch.nn as nn

from harrix.model_executors.vga.engines.native.core.ops import (
    _assert_rope_freqs_fp32,
    flash_attention,
    rmsnorm,
    rmsnorm_qk_rope,
)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return rmsnorm(x, self.weight, self.eps)


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v, mask: Optional[torch.Tensor] = None):
        return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, mask=mask)


def _pack_linear_group(state_dict, prefix, target, sources):
    for parameter in ("weight", "bias"):
        target_key = f"{prefix}{target}.{parameter}"
        source_keys = [f"{prefix}{source}.{parameter}" for source in sources]
        present = [key for key in source_keys if key in state_dict]
        if target_key in state_dict:
            if present:
                raise RuntimeError(
                    f"checkpoint contains both {target_key} and legacy projections"
                )
            continue
        if not present:
            continue
        if len(present) != len(source_keys):
            missing = sorted(set(source_keys) - set(present))
            raise RuntimeError(f"incomplete projection group; missing {missing}")
        values = [state_dict.pop(key) for key in source_keys]
        state_dict[target_key] = torch.cat(values, dim=0)


def pack_attention_state_dict(module, state_dict):
    """Convert legacy projection keys to the native packed checkpoint ABI."""

    for name, child in module.named_modules():
        prefix = f"{name}." if name else ""
        if isinstance(child, SelfAttention):
            _pack_linear_group(state_dict, prefix, "qkv", ("q", "k", "v"))
        elif isinstance(child, CrossAttention):
            _pack_linear_group(state_dict, prefix, "kv", ("k", "v"))
            if child.has_image_input:
                _pack_linear_group(state_dict, prefix, "kv_img", ("k_img", "v_img"))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs, mask: Optional[torch.Tensor] = None):
        qkv = self.qkv(x)
        cos_freqs, sin_freqs = freqs
        B = qkv.shape[0]
        if cos_freqs.shape[0] != B:
            cos_freqs = cos_freqs.expand(B, -1, -1).contiguous()
            sin_freqs = sin_freqs.expand(B, -1, -1).contiguous()
        _assert_rope_freqs_fp32(cos_freqs, sin_freqs)
        q, k = rmsnorm_qk_rope(
            qkv,
            self.norm_q.weight,
            self.norm_k.weight,
            cos_freqs,
            sin_freqs,
            self.norm_q.eps,
        )
        v = qkv[..., 2 * self.dim :]

        return self.o(self.attn(q, k, v, mask=mask))


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        has_image_input: bool = False,
        multi_views: bool = False,
        view_as_tokens: bool = False,
        num_views: int = 3,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_views = num_views
        self.view_as_tokens = view_as_tokens

        self.q = nn.Linear(dim, dim)
        context_dim = dim * num_views if multi_views and not view_as_tokens else dim
        self.kv = nn.Linear(context_dim, 2 * dim)

        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.kv_img = nn.Linear(dim, 2 * dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        img_seq_len: int = 257,
        kv_cache: dict | None = None,
    ):
        if self.has_image_input:
            img = y[:, :img_seq_len]
            ctx = y[:, img_seq_len:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        if kv_cache is not None and "context" in kv_cache:
            k, v = kv_cache["context"]
        else:
            k, v = self.kv(ctx).chunk(2, dim=-1)
            k = self.norm_k(k)
            if kv_cache is not None:
                kv_cache["context"] = (k, v)
        x = self.attn(q, k, v)
        if self.has_image_input:
            if kv_cache is not None and "image" in kv_cache:
                k_img, v_img = kv_cache["image"]
            else:
                k_img, v_img = self.kv_img(img).chunk(2, dim=-1)
                k_img = self.norm_k_img(k_img)
                if kv_cache is not None:
                    kv_cache["image"] = (k_img, v_img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)
