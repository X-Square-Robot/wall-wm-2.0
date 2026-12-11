"""Fused MoT pointwise math, retaining fp32 residual/modulation arithmetic."""
import torch
import torch.nn.functional as F
from wall_x.model.core.ops import compiled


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


@compiled.fuse_cuda
def _gated_residual_layer_norm(x, gate, value, normalized_shape, eps):
    x = (x.float() + gate * value.float()).to(x.dtype)
    return x, F.layer_norm(x.float(), normalized_shape, eps=eps).to(x.dtype)


@compiled.fuse_cuda
def _residual_modulated_norm(x, value, normalized_shape, eps, shift, scale):
    x = (x.float() + value.float()).to(x.dtype)
    normalized = F.layer_norm(x.float(), normalized_shape, eps=eps)
    return x, (normalized * (1 + scale) + shift).to(x.dtype)


@compiled.fuse_cuda
def _gated_residual_modulated_norm(x, gate, value, normalized_shape, eps, shift, scale):
    x = (x.float() + gate * value.float()).to(x.dtype)
    normalized = F.layer_norm(x.float(), normalized_shape, eps=eps)
    return x, (normalized * (1 + scale) + shift).to(x.dtype)


def residual_norm_enabled():
    import os
    return any(
        os.environ.get(name, "0").lower() in ("1", "true", "on")
        for name in ("WALLX_FUSED_RESIDUAL_NORM", "WALLX_MANUAL_RESIDUAL_NORM")
    )


def _manual_residual_norm_enabled():
    import os
    return os.environ.get("WALLX_MANUAL_RESIDUAL_NORM", "0").lower() in (
        "1", "true", "on"
    )


def gated_residual_layer_norm(x, gate, value, norm):
    if _manual_residual_norm_enabled() and x.is_cuda:
        from .manual_residual_norm import gated_residual_layer_norm as manual
        return manual(x, gate, value, norm)
    return _gated_residual_layer_norm(
        x, gate, value, norm.normalized_shape, norm.eps
    )


def residual_modulated_norm(x, value, norm, shift, scale):
    if _manual_residual_norm_enabled() and x.is_cuda:
        from .manual_residual_norm import residual_modulated_norm as manual
        return manual(x, value, norm, shift, scale)
    return _residual_modulated_norm(
        x, value, norm.normalized_shape, norm.eps, shift, scale
    )


def gated_residual_modulated_norm(x, gate, value, norm, shift, scale):
    if _manual_residual_norm_enabled() and x.is_cuda:
        from .manual_residual_norm import gated_residual_modulated_norm as manual
        return manual(x, gate, value, norm, shift, scale)
    return _gated_residual_modulated_norm(
        x, gate, value, norm.normalized_shape, norm.eps, shift, scale
    )
