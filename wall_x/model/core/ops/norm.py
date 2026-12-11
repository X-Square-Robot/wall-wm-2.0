"""Normalization operators (RMSNorm + LayerNorm)."""

import torch
import torch.nn.functional as F
from wall_x.model.core.ops.base import OpsProxy
from wall_x.model.core.ops.compiled import fuse_cuda


@fuse_cuda
def _rmsnorm_fallback(hidden_states, weight, eps=1e-6, zero_centered=False):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    if zero_centered:
        weight = weight + 1.0
    return (weight * hidden_states).to(input_dtype)


class RMSNormOp(OpsProxy):
    """RMS normalization: rmsnorm(x, weight, eps).

    Signatures observed in codebase:
      - rmsnorm(x, self.weight, self.eps)           # wan_video_dit.py
      - rmsnorm(x.contiguous(), weight, self.eps)   # wan_video_vae.py
    """

    def _pytorch_fallback(self, hidden_states, weight, eps=1e-6, zero_centered=False):
        """Pure PyTorch RMSNorm, preserving the model's 1e-6 default epsilon."""
        return _rmsnorm_fallback(hidden_states, weight, eps, zero_centered)


class AddRMSNormOp(OpsProxy):
    """Fused residual-add + RMSNorm.

    add_rmsnorm(residual, input, weight, eps, zero_centered=False)
        -> (sum_output, norm_output)
    where sum_output = residual + input (materialized, reused by the next
    residual add) and norm_output = RMSNorm(sum_output) * weight_effective.
    Autograd differentiates through both returned tensors.
    """

    def _pytorch_fallback(
        self, residual, input, weight, eps=1e-6, inference=False, zero_centered=False
    ):
        sum_output = residual + input
        input_dtype = sum_output.dtype
        x = sum_output.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + eps)
        if zero_centered:
            weight = weight + 1.0
        norm_output = (weight * x).to(input_dtype)
        return sum_output, norm_output


class GatedRMSNormOp(OpsProxy):
    """Gated RMSNorm used at the end of GatedDeltaNet:

        gated_rmsnorm(input, gate, weight, eps)
            = (RMSNorm(input) * weight) * silu(gate)

    The public implementation preserves the float32 variance and gating math.
    """

    def _pytorch_fallback(self, input, gate, weight, eps=1e-6, inference=False):
        input_dtype = input.dtype
        hidden_states = input.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)
        hidden_states = weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * torch.nn.functional.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


rmsnorm = RMSNormOp()
add_rmsnorm = AddRMSNormOp()
gated_rmsnorm = GatedRMSNormOp()


class LayerNormOp(OpsProxy):
    """Layer normalization with an explicit affine weight and bias."""

    def _pytorch_fallback(self, input_tensor, weight, bias, eps):
        # F.layer_norm normalizes over weight.shape (the trailing dims).
        return F.layer_norm(input_tensor, weight.shape, weight, bias, eps)


layernorm = LayerNormOp()
