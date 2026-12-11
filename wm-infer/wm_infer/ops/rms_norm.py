"""RMSNorm with native PyTorch mean and the original BF16 rounding boundary.

This implements ``(x.float() * rsqrt(mean(x.float()**2) + eps)).to(x.dtype)
* weight``. It does not implement WAN's multiply-before-cast variant. Unsupported
inputs and autograd retain that exact PyTorch expression.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _square(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, index < N, 0).to(tl.float32)
    tl.store(Y + index, x * x, index < N)


@triton.jit
def _finish(
    X, W, M, Y, N: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, index < N, 0).to(tl.float32)
    mean = tl.load(M + index // D, index < N, 0)
    weight = tl.load(W + index % D, index < N, 0).to(tl.float32)
    normalized = (x * tl.rsqrt(mean + EPS)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + index, normalized * weight, index < N)


def rms_norm(x, weight, eps):
    eligible = (
        not torch.is_grad_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim in (2, 3)
        and x.numel() > 0
        and x.is_contiguous()
        and weight.device == x.device
        and weight.dtype == x.dtype
        and weight.shape == (x.shape[-1],)
        and weight.is_contiguous()
    )
    if not eligible:
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(-1, keepdim=True) + eps
        )
        return normalized.to(x.dtype) * weight

    squared = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    output = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 256),)
    _square[grid](x, squared, x.numel(), 256, enable_fp_fusion=False)
    # Changing this reduction to a Triton sum changes rounding on some stacks.
    mean = squared.mean(-1, keepdim=True)
    _finish[grid](
        x,
        weight,
        mean,
        output,
        x.numel(),
        x.shape[-1],
        eps,
        256,
        enable_fp_fusion=False,
    )
    return output
