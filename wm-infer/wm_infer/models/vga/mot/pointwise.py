"""Fused MoT pointwise math, retaining fp32 residual/modulation arithmetic."""
import torch
import torch.nn.functional as F
from wm_infer.ops import compiled


@compiled.fuse_cuda
def gated_residual(x, gate, value):
    return (x.float() + gate * value.float()).to(x.dtype)


@compiled.fuse_cuda
def residual(x, value):
    return (x.float() + value.float()).to(x.dtype)


@compiled.fuse_cuda
def _modulated_norm(x, shift, scale, eps):
    normalized = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    return (normalized * (1 + scale) + shift).to(x.dtype)


def modulated_norm(x, norm, shift, scale):
    if compiled.ENABLED and x.is_cuda and isinstance(norm, torch.nn.LayerNorm) and not norm.elementwise_affine:
        return _modulated_norm(x, shift, scale, norm.eps)
    return (norm(x.float()) * (1 + scale) + shift).to(x.dtype)
