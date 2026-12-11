"""Inference-only CUDA/BF16 kernels for VAP; no training or checkpoint state.

RoPE consumes [B,S,H,D] and cached [B,S,D/2] phases, preserving the
interleaved four-axis encoding. Each BF16 intermediate is rounded at the
same operation boundary as eager PyTorch; FMA contraction is disabled.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_pair(a, b, co, si):
    ac = (a * co).to(tl.bfloat16).to(tl.float32)
    bs = (b * si).to(tl.bfloat16).to(tl.float32)
    bc = (b * co).to(tl.bfloat16).to(tl.float32)
    ass = (a * si).to(tl.bfloat16).to(tl.float32)
    return ac - bs, bc + ass


@triton.jit
def _rope(
    Q,
    K,
    C,
    S,
    OQ,
    OK,
    N: tl.constexpr,
    SEQ: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    QB: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    KB: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    CB: tl.constexpr,
    CS: tl.constexpr,
    SINGLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pair = i % (D // 2)
    head = i // (D // 2) % HEADS
    seq = i // (D // 2 * HEADS) % SEQ
    batch = i // (D // 2 * HEADS * SEQ)
    mask = i < N
    co = tl.load(C + batch * CB + seq * CS + pair, mask, other=0).to(tl.float32)
    si = tl.load(S + batch * CB + seq * CS + pair, mask, other=0).to(tl.float32)
    qoff = batch * QB + seq * QS + head * QH + pair * 2
    a = tl.load(Q + qoff, mask, other=0).to(tl.float32)
    b = tl.load(Q + qoff + 1, mask, other=0).to(tl.float32)
    x, y = _rotate_pair(a, b, co, si)
    tl.store(OQ + i * 2, x, mask)
    tl.store(OQ + i * 2 + 1, y, mask)
    if not SINGLE:
        koff = batch * KB + seq * KS + head * KH + pair * 2
        a = tl.load(K + koff, mask, other=0).to(tl.float32)
        b = tl.load(K + koff + 1, mask, other=0).to(tl.float32)
        x, y = _rotate_pair(a, b, co, si)
        tl.store(OK + i * 2, x, mask)
        tl.store(OK + i * 2 + 1, y, mask)


def exact_rope(q, k, cos, sin):
    if (
        q.dtype != torch.bfloat16
        or not q.is_cuda
        or q.stride(-1) != 1
        or k.stride(-1) != 1
    ):
        raise ValueError(
            "fused VAP RoPE requires CUDA BF16 with contiguous head channels"
        )
    if cos.stride(-1) != 1 or sin.stride() != cos.stride():
        raise ValueError("RoPE phase layouts must match with contiguous frequencies")
    if (q.shape != k.shape or q.ndim != 4 or q.dtype != k.dtype
            or q.device != k.device or cos.device != q.device or sin.device != q.device
            or cos.dtype != q.dtype or sin.dtype != q.dtype
            or cos.shape != (q.shape[0], q.shape[1], q.shape[-1] // 2)
            or sin.shape != cos.shape or q.shape[-1] % 2):
        raise ValueError("Invalid exact BF16 RoPE tensor contract")
    if torch.is_grad_enabled():
        raise RuntimeError("Exact serving RoPE is inference-only")
    single = q is k
    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = oq if single else torch.empty_like(oq)
    n = q.numel() // 2
    _rope[(triton.cdiv(n, 256),)](
        q,
        k,
        cos,
        sin,
        oq,
        ok,
        n,
        q.shape[1],
        q.shape[2],
        q.shape[3],
        *q.stride()[:3],
        *k.stride()[:3],
        *cos.stride()[:2],
        single,
        256,
        enable_fp_fusion=False
    )
    return oq, ok

