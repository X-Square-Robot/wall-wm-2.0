"""VGA inference operators."""

from typing import Optional

import torch
import torch.nn.functional as F

from einops import rearrange

try:
    import flash_attn_interface

    FLASH_ATTN_3_AVAILABLE = True
except (ImportError, OSError):
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn

    FLASH_ATTN_2_AVAILABLE = True
except (ImportError, OSError):
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn

    SAGE_ATTN_AVAILABLE = True
except (ImportError, OSError):
    SAGE_ATTN_AVAILABLE = False


def rmsnorm(hidden_states, weight, eps=1e-6):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return (weight * hidden_states).to(input_dtype)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rotate_interleave(x):
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def rope(q, k, cos, sin, interleave=False, **_):
    cos = cos.float()
    sin = sin.float()
    rotary_dim = cos.size(-1) * 2
    head_dim = q.size(-1)
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) > head_dim ({head_dim})")

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    if interleave:
        cos = cos.repeat_interleave(2, dim=-1)
        sin = sin.repeat_interleave(2, dim=-1)
        rotate = _rotate_interleave
    else:
        cos = torch.cat((cos, cos), dim=-1)
        sin = torch.cat((sin, sin), dim=-1)
        rotate = _rotate_half
    q_embed = (q_rot.float() * cos + rotate(q_rot.float()) * sin).to(q.dtype)
    k_embed = (k_rot.float() * cos + rotate(k_rot.float()) * sin).to(k.dtype)
    if rotary_dim < head_dim:
        q_embed = torch.cat((q_embed, q_pass), dim=-1)
        k_embed = torch.cat((k_embed, k_pass), dim=-1)
    return q_embed, k_embed


def rmsnorm_qk_rope(qkv, q_weight, k_weight, cos, sin, eps):
    hidden_size = q_weight.numel()
    head_dim = cos.size(-1) * 2
    if hidden_size % head_dim:
        raise ValueError(
            f"hidden size ({hidden_size}) must be divisible by head dim ({head_dim})"
        )
    q, k, _ = qkv.chunk(3, dim=-1)
    q = rmsnorm(q, q_weight, eps)
    k = rmsnorm(k, k_weight, eps)
    num_heads = hidden_size // head_dim
    q, k = rope(
        q.view(*q.shape[:-1], num_heads, head_dim),
        k.view(*k.shape[:-1], num_heads, head_dim),
        cos,
        sin,
        interleave=True,
    )
    return q.flatten(-2), k.flatten(-2)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim, position, output_dtype=None):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(output_dtype if output_dtype is not None else position.dtype)


def precompute_freqs_cis(dim, end=1024, theta=10000.0, device=None):
    """Precompute 1D RoPE cosine and sine frequencies."""
    if device is None:
        base = torch.arange(0, dim, 2)[: (dim // 2)].float()
        freqs = 1.0 / (theta ** (base / dim))
        positions = torch.arange(end, device=freqs.device).float()
    else:
        base = torch.arange(0, dim, 2, device=device)[: (dim // 2)].float()
        freqs = 1.0 / (theta ** (base / dim))
        positions = torch.arange(end, device=device).float()

    freqs = torch.outer(positions, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def precompute_freqs_cis_3d(dim, end=1024, theta=10000.0, device=None):
    """Precompute temporal and spatial RoPE frequencies."""
    third = dim // 3
    return (
        precompute_freqs_cis(dim - 2 * third, end, theta, device),
        precompute_freqs_cis(third, end, theta, device),
        precompute_freqs_cis(third, end, theta, device),
    )


def _assert_rope_freqs_fp32(cos: torch.Tensor, sin: torch.Tensor):
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise TypeError(
            "VGA RoPE requires fp32 cos/sin; check the frequency construction path"
        )


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    compatibility_mode=False,
    mask: Optional[torch.Tensor] = None,
):
    if mask is not None:
        compatibility_mode = True
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v, deterministic=True)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x
