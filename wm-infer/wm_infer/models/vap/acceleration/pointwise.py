"""VAP operator bindings; model-specific norm semantics stay at this boundary."""

import torch

from wm_infer.models.vap.base.attention import RMSNorm

from wm_infer.ops.pointwise import gated_residual as residual
from wm_infer.ops.pointwise import modulate

__all__ = ["modulate", "normalize", "residual"]


def normalize(module, x, *, fused=False):
    # WAN norms round in a different order. Only the native VAP norm is eligible.
    if (
        fused
        and not torch.is_grad_enabled()
        and type(module) is RMSNorm
        and not module.training
        and "forward" not in module.__dict__
        and not module._forward_hooks
        and not module._forward_pre_hooks
    ):
        from wm_infer.ops.rms_norm import rms_norm

        return rms_norm(x, module.weight, module.eps)
    return module(x)
