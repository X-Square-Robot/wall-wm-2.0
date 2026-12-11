"""Exact data movement and pointwise candidates for the inference VAE.

Convolutions and the original Torch vector-norm reduction stay unchanged.
This module is imported only by an explicitly selected fused CUDA engine.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@contextmanager
def enabled():
    from .core.models.wan_video_vae import INFERENCE_OPS
    import sys

    token = INFERENCE_OPS.set(sys.modules[__name__])
    try:
        yield
    finally:
        INFERENCE_OPS.reset(token)


@triton.jit
def _norm_tail(
    X,
    DENOM,
    GAMMA,
    BIAS,
    OUT,
    N: tl.constexpr,
    CHANNELS: tl.constexpr,
    SPATIAL: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = i // SPATIAL % CHANNELS
    pixel = i // (SPATIAL * CHANNELS) * SPATIAL + i % SPATIAL
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    denom = tl.load(DENOM + pixel, i < N, 1).to(tl.float32)
    gamma = tl.load(GAMMA + channel, i < N, 0).to(tl.float32)
    dtype = OUT.dtype.element_ty
    normalized = tl.div_rn(x, denom).to(dtype).to(tl.float32)
    scaled = (normalized * SCALE).to(dtype).to(tl.float32)
    weighted = (scaled * gamma).to(dtype).to(tl.float32)
    bias = tl.load(BIAS + channel, i < N, 0).to(tl.float32) if HAS_BIAS else 0.0
    tl.store(OUT + i, weighted + bias, i < N)


def rms_norm(module, x):
    if (
        not x.is_cuda
        or not x.is_contiguous()
        or x.ndim not in (4, 5)
        or not module.channel_first
        or x.dtype not in (torch.bfloat16, torch.float32)
        or module.gamma.dtype != x.dtype
        or not module.gamma.is_contiguous()
        or module.gamma.numel() != x.shape[1]
        or (
            isinstance(module.bias, torch.Tensor)
            and (module.bias.dtype != x.dtype or not module.bias.is_contiguous())
        )
    ):
        return (
            F.normalize(x, dim=1 if module.channel_first else -1)
            * module.scale
            * module.gamma
            + module.bias
        )
    # Preserve the original reduction tree, dtype, clamp and denominator.
    denom = x.norm(2, dim=1, keepdim=True).clamp_min(1e-12)
    # CUDA autocast promotes F.normalize and its denominator to FP32.
    out = torch.empty_like(x, dtype=denom.dtype)
    bias = module.bias if isinstance(module.bias, torch.Tensor) else module.gamma
    _norm_tail[(triton.cdiv(x.numel(), 256),)](
        x,
        denom,
        module.gamma,
        bias,
        out,
        x.numel(),
        x.shape[1],
        x.numel() // (x.shape[0] * x.shape[1]),
        module.scale,
        isinstance(module.bias, torch.Tensor),
        256,
        enable_fp_fusion=False,
    )
    return out


def upsample(module, x):
    # Nearest sampling only copies values; BF16 -> FP32 -> BF16 is redundant.
    return F.interpolate(
        x,
        size=module.size,
        scale_factor=module.scale_factor,
        mode=module.mode,
        align_corners=module.align_corners,
        recompute_scale_factor=module.recompute_scale_factor,
    )


@triton.jit
def _pad_cat(
    X,
    CACHE,
    OUT,
    N: tl.constexpr,
    C: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CT: tl.constexpr,
    PT: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    OT: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    XB: tl.constexpr,
    XC: tl.constexpr,
    XT: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    CB: tl.constexpr,
    CC: tl.constexpr,
    CST: tl.constexpr,
    CH: tl.constexpr,
    CW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w, h, t = i % OW - PW, i // OW % OH - PH, i // (OW * OH) % OT - PT
    c, b = i // (OW * OH * OT) % C, i // (OW * OH * OT * C)
    spatial = (w >= 0) & (w < W) & (h >= 0) & (h < H)
    current = (t >= CT) & (t < CT + T)
    v = tl.load(
        X + b * XB + c * XC + (t - CT) * XT + h * XH + w * XW,
        (i < N) & spatial & current,
        0,
    )
    if CT > 0:
        cached = tl.load(
            CACHE + b * CB + c * CC + t * CST + h * CH + w * CW,
            (i < N) & spatial & (t >= 0) & (t < CT),
            0,
        )
        v = tl.where(t < CT, cached, v)
    tl.store(OUT + i, v, i < N)


def causal_pad(module, x, cache):
    padding = list(module._padding)
    cache = cache.to(x.device) if cache is not None and padding[4] > 0 else None
    ct = 0 if cache is None else cache.shape[2]
    padding[4] -= ct
    if (
        not x.is_cuda
        or x.ndim != 5
        or not x.is_contiguous()
        or x.dtype not in (torch.bfloat16, torch.float32)
        or any(p < 0 for p in padding)
        or (
            cache is not None
            and (
                cache.dtype != x.dtype
                or cache.shape[:2] != x.shape[:2]
                or cache.shape[3:] != x.shape[3:]
            )
        )
    ):
        return F.pad(torch.cat([cache, x], dim=2) if cache is not None else x, padding)
    if not any(padding) and cache is None:
        return x
    b, c, t, h, w = x.shape
    pt, ph, pw = padding[4], padding[2], padding[0]
    ot, oh, ow = (
        t + ct + padding[4] + padding[5],
        h + padding[2] + padding[3],
        w + padding[0] + padding[1],
    )
    out = x.new_empty((b, c, ot, oh, ow))
    _pad_cat[(triton.cdiv(out.numel(), 256),)](
        x,
        cache if cache is not None else x,
        out,
        out.numel(),
        c,
        t,
        h,
        w,
        ct,
        pt,
        ph,
        pw,
        ot,
        oh,
        ow,
        *x.stride(),
        *(cache.stride() if cache is not None else x.stride()),
        256,
        enable_fp_fusion=False,
    )
    return out
