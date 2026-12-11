"""Fused modulation/residual with PyTorch's BF16/FP32 promotion and rounding.

Inputs are [B,S,D], with independent batch/token broadcasting for parameters.
Every eager BF16 intermediate rounds before the next operation; FMA is disabled.
Unsupported layouts and autograd use the original expression.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _kernel(
    X,
    A,
    B,
    O,
    N: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    XB: tl.constexpr,
    XS: tl.constexpr,
    AB: tl.constexpr,
    AS: tl.constexpr,
    BB: tl.constexpr,
    BS: tl.constexpr,
    MOD: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    ROUND_PRODUCT: tl.constexpr,
    ROUND_RESULT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch, row, col = i // (S * D), i // D % S, i % D
    x = tl.load(X + batch * XB + row * XS + col, i < N, 0).to(tl.float32)
    a = tl.load(A + batch * AB + row * AS + col, i < N, 0).to(tl.float32)
    b = tl.load(B + batch * BB + row * BS + col, i < N, 0).to(tl.float32)
    if MOD:
        scale = libdevice.add_rn(1.0, b)
        if ROUND_SCALE:
            scale = scale.to(B.dtype.element_ty).to(tl.float32)
        product = libdevice.mul_rn(x, scale)
        if ROUND_PRODUCT:
            product = product.to(tl.bfloat16).to(tl.float32)
        result = libdevice.add_rn(product, a)
    else:
        product = libdevice.mul_rn(a, b)
        if ROUND_PRODUCT:
            product = product.to(tl.bfloat16).to(tl.float32)
        result = libdevice.add_rn(x, product)
    if ROUND_RESULT:
        result = result.to(tl.bfloat16).to(tl.float32)
    tl.store(O + i, result, i < N)


def apply(x, a, b, *, modulate, output_dtype=None, block=256):
    native_dtype = torch.promote_types(torch.promote_types(x.dtype, b.dtype), a.dtype)
    dtype = native_dtype if output_dtype is None else output_dtype
    eligible = (
        not torch.is_grad_enabled()
        and x.is_cuda
        and x.ndim == 3
        and x.numel() > 0
        and all(
            t.ndim == 3
            and t.device == x.device
            and t.dtype in (torch.float32, torch.bfloat16)
            and t.stride(-1) == 1
            for t in (x, a, b)
        )
        and all(
            t.shape[-1] == x.shape[-1]
            and t.shape[0] in (1, x.shape[0])
            and t.shape[1] in (1, x.shape[1])
            for t in (a, b)
        )
    )
    if not eligible:
        return (x * (1 + b) + a if modulate else x + a * b).to(dtype)
    round_scale = b.dtype == torch.bfloat16
    round_product = (
        (x.dtype == b.dtype == torch.bfloat16)
        if modulate
        else (a.dtype == b.dtype == torch.bfloat16)
    )
    out = torch.empty(x.shape, device=x.device, dtype=dtype)

    def strides(t):
        return (
            0 if t.shape[0] == 1 else t.stride(0),
            0 if t.shape[1] == 1 else t.stride(1),
        )

    _kernel[(triton.cdiv(x.numel(), block),)](
        x,
        a,
        b,
        out,
        x.numel(),
        x.shape[1],
        x.shape[2],
        *strides(x),
        *strides(a),
        *strides(b),
        modulate,
        round_scale,
        round_product,
        native_dtype == torch.bfloat16 and dtype != torch.bfloat16,
        block,
        enable_fp_fusion=False,
    )
    return out


def modulate(x, shift, scale):
    return apply(x, shift, scale, modulate=True)


def gated_residual(x, gate, branch):
    return apply(x, gate, branch, modulate=False)
