"""Specializations that preserve PyTorch 2.8 CUDA reduction order.

A mathematical reduction can round differently when its tree changes. These
inference-only BF16 kernels retain ATen's four-accumulator RMS reduction and
128-thread Welford LayerNorm, including intermediate BF16 rounding. Explicit
FMA is used only at the Welford updates where the native implementation uses it.

Algorithm references (PyTorch v2.8.0, BSD-3-Clause):
  aten/src/ATen/native/cuda/Reduce.cuh
  aten/src/ATen/native/SharedReduceOps.h
  aten/src/ATen/native/cuda/layer_norm_kernel.cu
Other versions/devices/layouts use the native-reduction fallback in
inference_ops.py. No model parameters or checkpoint keys are introduced.
"""

import torch


import triton


import triton.language as tl


@triton.jit
def _wan_norm_rope(
    Q,
    K,
    WQ,
    WK,
    C,
    S,
    OQ,
    OK,
    D: tl.constexpr,
    SEQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    CB: tl.constexpr,
    CS: tl.constexpr,
    CD: tl.constexpr,
    EQ: tl.constexpr,
    EK: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    which = tl.program_id(2)
    if which == 0:
        X = Q
        W = WQ
        Y = OQ
        SX = SQ
        EPS = EQ
    else:
        X = K
        W = WK
        Y = OK
        SX = SK
        EPS = EK
    lane = tl.arange(0, 32)
    a = tl.full((32,), 0, tl.float32)
    b = a
    c = a
    e = a
    for j in tl.static_range(D // 128):
        off = row * SX + j * 128 + lane * 4
        x0 = tl.load(X + off).to(tl.float32)
        x1 = tl.load(X + off + 1).to(tl.float32)
        x2 = tl.load(X + off + 2).to(tl.float32)
        x3 = tl.load(X + off + 3).to(tl.float32)
        a = a + x0 * x0
        b = b + x1 * x1
        c = c + x2 * x2
        e = e + x3 * x3
    total = ((a + b) + c) + e
    for bit in tl.static_range(5):
        total = total + _shfl_down(total, 1 << bit)
    mean = tl.sum(tl.where(lane == 0, total * (1.0 / D), 0.0), 0)
    inv = tl.rsqrt(mean + EPS)
    pair = part * BLOCK + tl.arange(0, BLOCK)
    col = 2 * pair
    mask = col < D
    x0 = tl.load(X + row * SX + col, mask, 0).to(tl.float32)
    x1 = tl.load(X + row * SX + col + 1, mask, 0).to(tl.float32)
    w0 = tl.load(W + col, mask, 0).to(tl.float32)
    w1 = tl.load(W + col + 1, mask, 0).to(tl.float32)
    n0 = ((x0 * inv).to(tl.bfloat16).to(tl.float32) * w0).to(tl.bfloat16).to(tl.float32)
    n1 = ((x1 * inv).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
    calc = tl.float64 if DOUBLE else tl.float32
    n0 = n0.to(calc)
    n1 = n1.to(calc)
    off = (row // SEQ) * CB + (row % SEQ) * CS + (pair % (HEAD_DIM // 2)) * CD
    co = tl.load(C + off, mask, 0)
    si = tl.load(S + off, mask, 0)
    tl.store(Y + row * D + col, (n0 * co - n1 * si).to(tl.float32), mask)
    tl.store(Y + row * D + col + 1, (n0 * si + n1 * co).to(tl.float32), mask)


def wan_norm_rope(attn, q, k, freqs, heads):
    c, s = freqs.real, freqs.imag
    if c.ndim == 3:
        cb, cs, cd = 0, 0 if c.shape[0] == 1 else c.stride(0), c.stride(2)
    else:
        cb = 0 if c.shape[0] == 1 else c.stride(0)
        cs, cd = 0 if c.shape[1] == 1 else c.stride(1), c.stride(3)
    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    block = 1024
    parts = triton.cdiv(q.shape[-1] // 2, block)
    _wan_norm_rope[(q.shape[0] * q.shape[1], parts, 2)](
        q,
        k,
        attn.norm_q.weight,
        attn.norm_k.weight,
        c,
        s,
        oq,
        ok,
        q.shape[-1],
        q.shape[1],
        q.shape[2] // heads,
        q.stride(1),
        k.stride(1),
        cb,
        cs,
        cd,
        attn.norm_q.eps,
        attn.norm_k.eps,
        c.dtype == torch.float64,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok


def supported(x, *, rms=False):
    """Only select the reduction specialization for the validated environment."""
    return (
        torch.__version__.split("+")[0] == "2.8.0"
        and torch.version.cuda == "12.8"
        and triton.__version__ == "3.4.0"
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.shape[-1] in (1536, 3072)
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.stride(-1) == 1
        and x.stride(0) == x.shape[1] * x.stride(1)
        and x.data_ptr() % 8 == 0
        and (not rms or x.shape[0] * x.shape[1] >= 16)
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    )


@triton.jit
def _shfl_down(x, OFFSET: tl.constexpr):
    return tl.inline_asm_elementwise(
        f"shfl.sync.down.b32 $0, $1, {OFFSET}, 31, -1;",
        constraints="=r,r",
        args=[x.to(tl.int32, bitcast=True)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.float32, bitcast=True)


@triton.jit
def _welford_merge(m, s, other_m, other_s, COUNT: tl.constexpr):
    delta = m - other_m
    new_m = tl.fma(0.5, m, 0.5 * other_m)
    d2 = delta * delta
    new_s = tl.fma(d2 * COUNT, 0.5, other_s + s)
    return new_m, new_s


@triton.jit
def _rms_ordered(
    X, W, Y, D: tl.constexpr, SX: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    lane = tl.arange(0, 32)
    a = tl.full((32,), 0, tl.float32)
    b = a
    c = a
    e = a
    for j in tl.static_range(D // 128):
        off = row * SX + j * 128 + lane * 4
        x0 = tl.load(X + off).to(tl.float32)
        x1 = tl.load(X + off + 1).to(tl.float32)
        x2 = tl.load(X + off + 2).to(tl.float32)
        x3 = tl.load(X + off + 3).to(tl.float32)
        a = a + x0 * x0
        b = b + x1 * x1
        c = c + x2 * x2
        e = e + x3 * x3
    s = ((a + b) + c) + e
    for bit in tl.static_range(5):
        s = s + _shfl_down(s, 1 << bit)
    mean = tl.sum(tl.where(lane == 0, s * (1.0 / D), 0.0), 0)
    inv = tl.rsqrt(mean + EPS)
    col = part * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * SX + col, col < D, other=0).to(tl.float32)
    w = tl.load(W + col, col < D, other=0).to(tl.float32)
    normalized = (x * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * D + col, normalized * w, col < D)


@triton.jit
def _ln_mod_ordered(
    X,
    SH,
    SC,
    Y,
    D: tl.constexpr,
    SEQ: tl.constexpr,
    SX: tl.constexpr,
    PB: tl.constexpr,
    PS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    tid = tl.arange(0, 128)
    m = tl.full((128,), 0, tl.float32)
    var = m
    for j in tl.static_range(D // 512):
        off = row * SX + j * 512 + tid * 4
        for k in tl.static_range(4):
            x = tl.load(X + off + k).to(tl.float32)
            delta = x - m
            m = tl.fma(delta, (1.0 / (j * 4 + k + 1)), m)
            var = tl.fma(delta, x - m, var)
    for bit in tl.static_range(5):
        bm = _shfl_down(m, 16 >> bit)
        bs = _shfl_down(var, 16 >> bit)
        m, var = _welford_merge(m, var, bm, bs, (D // 128) * (1 << bit))
    ms = tl.sum(tl.reshape(tl.where(tid % 32 == 0, m, 0.0), (4, 32)), 1)
    ss = tl.sum(tl.reshape(tl.where(tid % 32 == 0, var, 0.0), (4, 32)), 1)
    warp = tl.arange(0, 4)
    bm = tl.gather(ms, (warp + 2) % 4, 0)
    bs = tl.gather(ss, (warp + 2) % 4, 0)
    nms, nss = _welford_merge(ms, ss, bm, bs, D // 4)
    ms = tl.where(warp < 2, nms, ms)
    ss = tl.where(warp < 2, nss, ss)
    bm = tl.gather(ms, (warp + 1) % 4, 0)
    bs = tl.gather(ss, (warp + 1) % 4, 0)
    nms, nss = _welford_merge(ms, ss, bm, bs, D // 2)
    mean = tl.sum(tl.where(warp == 0, nms, 0.0), 0)
    variance = tl.div_rn(tl.sum(tl.where(warp == 0, nss, 0.0), 0), D)
    rstd = tl.rsqrt(variance + EPS)
    poff = (row // SEQ) * PB + (row % SEQ) * PS
    col = part * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * SX + col, col < D, other=0).to(tl.float32)
    sh = tl.load(SH + poff + col, col < D, other=0).to(tl.float32)
    sc = tl.load(SC + poff + col, col < D, other=0).to(tl.float32)
    n = ((x - mean) * rstd).to(tl.bfloat16).to(tl.float32)
    s1 = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
    product = (n * s1).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * D + col, product + sh, col < D)


def rmsnorm(x, weight, eps):
    """One reduction tree per row, split only the independent output channels."""
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rows = x.shape[0] * x.shape[1]
    # Narrow rows need more CTAs to occupy the GPU. Long prefixes benefit from
    # one-warp epilogues as well. Every CTA repeats the SAME native sum tree.
    split = 3 if rows <= 64 or rows >= 512 else 1
    warps = 1 if split == 3 else 4
    block = triton.next_power_of_2(triton.cdiv(x.shape[-1], split))
    parts = triton.cdiv(x.shape[-1], block)
    _rms_ordered[(rows, parts)](
        x,
        weight,
        y,
        x.shape[-1],
        x.stride(1),
        eps,
        block,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return y


def layernorm_modulate(x, shift, scale, eps):
    """Native-order Welford plus the original BF16 modulation boundaries."""
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    pb = shift.stride(0) if shift.shape[0] > 1 else 0
    ps = shift.stride(1) if shift.shape[1] > 1 else 0
    block = triton.next_power_of_2(x.shape[-1])
    _ln_mod_ordered[(x.shape[0] * x.shape[1], 1)](
        x,
        shift,
        scale,
        y,
        x.shape[-1],
        x.shape[1],
        x.stride(1),
        pb,
        ps,
        eps,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y
