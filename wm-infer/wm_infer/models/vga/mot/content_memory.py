"""Content-only memory reads and local action RoPE, with ONE softmax.

Direct-sum heads express the two score blocks in a single SDPA call:
Q=[Qcontent,Qlocal], Kmemory=[Kcontent,0], Kaction=[0,Klocal].
The scale remains 1/sqrt(original head_dim), NOT the doubled dimension.
V is padded for fused CUDA kernels, then sliced back. No learnable weights.
"""
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class ContentKVCache(list):
    """Only keys exported before RoPE may enter this cache."""
    key_mode = "content"


def pack_content_memory_inputs(q_content, q_local, k_local, v_action,
                               k_memory, v_memory, num_heads):
    """Pure layout operations, shared by eager and optionally compiled inference."""
    def heads(x):
        return x.reshape(x.shape[0], x.shape[1], num_heads, -1).transpose(1, 2)

    qc, ql, ka, va, km, vm = map(heads, (
        q_content, q_local, k_local, v_action, k_memory, v_memory))
    d = qc.shape[-1]
    q = torch.cat((qc, ql), dim=-1)
    km = torch.cat((km, torch.zeros_like(km)), dim=-1)
    ka = torch.cat((torch.zeros_like(ka), ka), dim=-1)
    k = torch.cat((km, ka), dim=-2)
    v = F.pad(torch.cat((vm, va), dim=-2), (0, d))
    return q.contiguous(), k.contiguous(), v.contiguous()


def content_memory_attention(q_content, q_local, k_local, v_action,
                             k_memory, v_memory, *, num_heads, mask, pack=None, attention=None):
    q, k, v = (pack or pack_content_memory_inputs)(
        q_content, q_local, k_local, v_action, k_memory, v_memory, num_heads)
    d = q_content.shape[-1] // num_heads
    if mask is None or mask.dtype != torch.bool:
        raise ValueError("content_memory requires an explicit boolean visibility mask")
    if attention is not None:
        out = attention(q, k, v, mask=mask, scale=d ** -0.5)
        return out[..., :d].transpose(1, 2).reshape(q_content.shape)
    # Never silently fall back to a quadratic-memory math kernel on CUDA.
    # CPU math remains available for small exact-reference tests.
    backend = sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                           SDPBackend.EFFICIENT_ATTENTION,
                           SDPBackend.CUDNN_ATTENTION]) if q.is_cuda else nullcontext()
    with backend:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=0.0, scale=d ** -0.5)
    return out[..., :d].transpose(1, 2).reshape(q_content.shape)
