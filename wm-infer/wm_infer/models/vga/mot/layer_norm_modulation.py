"""Fused AdaLN with the validated ATen CUDA LayerNorm evaluation order.

Reference: PyTorch cf30153c4c131c8164ee7798e5022d810682e2cb,
aten/src/ATen/native/cuda/layer_norm_kernel.cu. Inference-only D=1536/3072.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _merge(b_mean, b_m2, b_count, a_mean, a_m2, a_count):
    count = libdevice.add_rn(a_count, b_count)
    reciprocal = libdevice.div_rn(1.0, count)
    a_weight = libdevice.mul_rn(a_count, reciprocal)
    b_weight = libdevice.mul_rn(b_count, reciprocal)
    mean = libdevice.fma_rn(a_weight, a_mean, libdevice.mul_rn(b_weight, b_mean))
    delta = libdevice.sub_rn(b_mean, a_mean)
    square = libdevice.mul_rn(delta, delta)
    m2 = libdevice.fma_rn(libdevice.mul_rn(square, a_count), b_weight,
                        libdevice.add_rn(a_m2, b_m2))
    return mean, m2, count


@triton.jit
def _layer_mod(X, Shift, Scale, Y, Mean, Rstd, D: tl.constexpr, EPS: tl.constexpr,
               SEQ: tl.constexpr, CB: tl.constexpr, CS: tl.constexpr,
               SB: tl.constexpr, SS: tl.constexpr):
    row = tl.program_id(0)
    thread = tl.arange(0, 128)
    mean = tl.full((128,), 0.0, tl.float32)
    m2 = tl.full((128,), 0.0, tl.float32)
    count = tl.full((128,), 0.0, tl.float32)
    for vector in tl.static_range(D // 512):
        for element in tl.static_range(4):
            column = (thread + vector * 128) * 4 + element
            value = tl.load(X + row * D + column).to(tl.float32)
            delta = libdevice.sub_rn(value, mean)
            count = libdevice.add_rn(count, 1.0)
            mean = libdevice.fma_rn(delta, libdevice.div_rn(1.0, count), mean)
            m2 = libdevice.fma_rn(delta, libdevice.sub_rn(value, mean), m2)
    for power in tl.static_range(4, -1, -1):
        offset = 1 << power
        index = tl.where(thread % 32 + offset < 32, thread + offset, thread)
        mean, m2, count = _merge(mean, m2, count, tl.gather(mean, index, 0),
            tl.gather(m2, index, 0), tl.gather(count, index, 0))
    warp = tl.arange(0, 4)
    mean = tl.gather(mean, warp * 32, 0)
    m2 = tl.gather(m2, warp * 32, 0)
    count = tl.gather(count, warp * 32, 0)
    for power in tl.static_range(1, -1, -1):
        offset = 1 << power
        index = tl.minimum(warp + offset, 3)
        mean, m2, count = _merge(mean, m2, count, tl.gather(mean, index, 0),
            tl.gather(m2, index, 0), tl.gather(count, index, 0))
    first = tl.full((1,), 0, tl.int32)
    mean = tl.reshape(tl.gather(mean, first, 0), ())
    variance = libdevice.div_rn(tl.reshape(tl.gather(m2, first, 0), ()), float(D))
    rstd = tl.rsqrt(libdevice.add_rn(variance, EPS))
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    condition_row = (row // SEQ) % CB * SB + row % SEQ % CS * SS
    for vector in range(D // 128):
        column = thread + vector * 128
        value = tl.load(X + row * D + column).to(tl.float32)
        normalized = libdevice.mul_rn(libdevice.sub_rn(value, mean), rstd)
        scale = tl.load(Scale + condition_row + column)
        scale_one = libdevice.add_rn(1.0, scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
        shift = tl.load(Shift + condition_row + column).to(tl.float32)
        result = libdevice.add_rn(libdevice.mul_rn(normalized, scale_one), shift)
        tl.store(Y + row * D + column, result)


def exact_layer_mod(x, shift, scale, eps=1e-6):
    assert x.is_cuda and x.is_contiguous() and x.ndim == 3 and x.shape[-1] in (1536, 3072)
    assert x.dtype in (torch.bfloat16, torch.float32)
    assert shift.shape == scale.shape and shift.stride() == scale.stride()
    rows = x.numel() // x.shape[-1]
    out = torch.empty_like(x)
    mean = torch.empty(rows, device=x.device, dtype=torch.float32)
    rstd = torch.empty_like(mean)
    _layer_mod[(rows,)](x, shift, scale, out, mean, rstd, x.shape[-1], eps,
        x.shape[1], shift.shape[0], shift.shape[1], shift.stride(0), shift.stride(1),
        num_warps=4, enable_fp_fusion=False)
    return out, mean, rstd


@lru_cache(maxsize=16)
@torch.no_grad()
def matches_native_layer_norm(device):
    generator = torch.Generator(device=device).manual_seed(0)
    for width in (1536, 3072):
        x = torch.randn((1, 4, width), device=device, dtype=torch.float32, generator=generator)
        zeros = torch.zeros_like(x)
        actual = exact_layer_mod(x, zeros, zeros)
        expected = torch.native_layer_norm(x, (width,), None, None, 1e-6)
        if any(not torch.equal(a.flatten(), b.flatten()) for a, b in zip(actual, expected)):
            return False
    return True
