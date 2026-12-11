"""Inference fusions that retain the reference reductions and FP32 rounding."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from wm_infer.ops.norm import _rmsnorm_fallback
from wm_infer.ops.pointwise import apply
from .rope_fast import _rotate, rope_interleave
from .layer_norm_modulation import exact_layer_mod, matches_native_layer_norm


def _square(x):
    return x.float().square()


def _finish_rms(x, weight, variance, eps):
    return (weight * (x.float() * torch.rsqrt(variance + eps))).to(x.dtype)



class InferenceOps:
    def __init__(self, device):
        options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
        self.square = torch.compile(_square, fullgraph=True, dynamic=True, options=options)
        self.finish_rms = torch.compile(_finish_rms, fullgraph=True, dynamic=True, options=options)
        self.native_layer_mod = (
            torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
            and torch.version.hip is None and matches_native_layer_norm(device))

    def rmsnorm(self, x, weight, eps=1e-6, zero_centered=False):
        if (torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.bfloat16
                or x.ndim not in (2, 3) or x.stride(-1) != 1 or zero_centered):
            return _rmsnorm_fallback(x, weight, eps, zero_centered)
        # Keep the native mean: changing its reduction tree changes BF16 results.
        variance = self.square(x).mean(-1, keepdim=True)
        return self.finish_rms(x, weight, variance, eps)

    def modulated_norm(self, x, norm, shift, scale):
        supported = (not torch.is_grad_enabled() and x.is_cuda and x.numel()
                and x.dtype in (torch.bfloat16, torch.float32) and shift.device == scale.device == x.device
                and x.ndim == shift.ndim == scale.ndim == 3
                and shift.dtype == scale.dtype
                and shift.dtype in (torch.float32, torch.bfloat16)
                and shift.shape == scale.shape and shift.stride() == scale.stride()
                and shift.stride(-1) == 1 and shift.shape[-1] == x.shape[-1]
                and shift.shape[0] in (1, x.shape[0]) and shift.shape[1] in (1, x.shape[1]))
        if (supported and self.native_layer_mod and x.is_contiguous() and x.shape[-1] in (1536, 3072)
                and type(norm) is torch.nn.LayerNorm and not norm.elementwise_affine):
            return exact_layer_mod(x, shift, scale, norm.eps)[0]
        return apply(norm(x.float()), shift, scale, modulate=True, output_dtype=x.dtype, block=1024)

    @staticmethod
    def rope_for(freqs):
        """Expand once inside each graph, then share the table across its blocks."""
        cos, sin = freqs
        cos2, sin2 = (x.float().repeat_interleave(2, -1).unsqueeze(-2) for x in freqs)

        def rotate(q, k, actual_cos, actual_sin, *, out_shape=None):
            if actual_cos is not cos or actual_sin is not sin:
                return rope_interleave(q, k, actual_cos, actual_sin, out_shape=out_shape)
            return (None if q is None else _rotate(q, cos2, sin2, out_shape),
                    _rotate(k, cos2, sin2, out_shape))
        return rotate
