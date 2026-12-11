import torch


def _rotate_half(x):
    """Rotate half: split last dim in two halves, negate-swap, concat."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rotate_interleave(x):
    """Interleaved rotation: pairs of (even, odd) elements."""
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


class RoPEOp:
    """Standard rotary position embedding.

    Signature: rope(q, k, cos, sin, interleave=False) -> (q_embed, k_embed)
    """

    def __call__(self, q, k, cos, sin, interleave=False, **kwargs):
        cos = cos.float()
        sin = sin.float()
        rotary_dim = cos.size(-1) * 2
        head_dim = q.size(-1)
        if rotary_dim > head_dim:
            raise ValueError(
                f"rotary_dim ({rotary_dim}) > head_dim ({head_dim}): "
                f"cos last dim ({cos.size(-1)}) is too large for q"
            )
        partial = rotary_dim < head_dim
        if partial:
            q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
            k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        else:
            q_rot, k_rot = q, k
        cos = cos.unsqueeze(-2)  # (..., 1, half_dim)
        sin = sin.unsqueeze(-2)
        if interleave:
            cos = cos.repeat_interleave(2, dim=-1)
            sin = sin.repeat_interleave(2, dim=-1)
            q_embed = q_rot.float() * cos + _rotate_interleave(q_rot.float()) * sin
            k_embed = k_rot.float() * cos + _rotate_interleave(k_rot.float()) * sin
        else:
            cos = torch.cat((cos, cos), dim=-1)
            sin = torch.cat((sin, sin), dim=-1)
            q_embed = q_rot.float() * cos + _rotate_half(q_rot.float()) * sin
            k_embed = k_rot.float() * cos + _rotate_half(k_rot.float()) * sin
        if partial:
            q_embed = torch.cat([q_embed.to(q.dtype), q_pass], dim=-1)
            k_embed = torch.cat([k_embed.to(k.dtype), k_pass], dim=-1)
        else:
            q_embed = q_embed.to(q.dtype)
            k_embed = k_embed.to(k.dtype)
        return q_embed, k_embed

    def full(self, q, k, cos, sin, interleave=False, rotary_dim=None):
        """Rotate the prefix and preserve the rest of each head."""
        if rotary_dim is None:
            rotary_dim = cos.size(-1) * 2
        q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        q_embed, k_embed = self(q_rot, k_rot, cos, sin, interleave=interleave)
        q_embed = torch.cat([q_embed, q_pass], dim=-1)
        k_embed = torch.cat([k_embed, k_pass], dim=-1)
        return q_embed, k_embed

    def pack(self, qkv, q_num_heads, kv_num_heads, cos, sin, interleave=False, **kwargs):
        """Rotate packed Q/K in place and return the original QKV tensor."""
        if qkv.dim() != 2:
            raise ValueError(f"Expected packed qkv to be 2D, got {qkv.dim()}D")
        if qkv.stride(-1) != 1:
            raise ValueError("Expected packed qkv last dimension to have stride 1")
        if cos.dtype != torch.float32 or sin.dtype != torch.float32:
            raise ValueError("Expected rope cos/sin to be float32")
        if not cos.is_contiguous() or not sin.is_contiguous():
            raise ValueError("Expected rope cos/sin to be contiguous")

        head_dim = cos.size(-1) * 2
        q_dim = q_num_heads * head_dim
        kv_dim = kv_num_heads * head_dim
        if qkv.size(-1) != q_dim + 2 * kv_dim:
            raise ValueError(
                f"Expected packed qkv last dim {q_dim + 2 * kv_dim}, got {qkv.size(-1)}"
            )

        q = qkv[..., :q_dim].view(*qkv.shape[:-1], q_num_heads, head_dim)
        k = qkv[..., q_dim : q_dim + kv_dim].view(
            *qkv.shape[:-1], kv_num_heads, head_dim
        )

        if qkv.dim() == 2 and cos.dim() == 3 and cos.shape[0] == 1:
            cos = cos.squeeze(0)
            sin = sin.squeeze(0)

        q_embed, k_embed = self(q, k, cos, sin, interleave=interleave)
        q.copy_(q_embed)
        k.copy_(k_embed)
        return qkv


rope = RoPEOp()
