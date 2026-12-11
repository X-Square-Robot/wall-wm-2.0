"""Exact BF16 prefill layout fusion; no weights, reductions or cached observations.

Inputs Q/K/V are [B,S,H,D]. RoPE writes joint [B,H,L,D] directly in
Text-I-A0-V0-A1 order; unpack writes [B,S,H*D] for each expert's O projection.
Every BF16 multiplication boundary matches exact_rope; FMA is disabled.
"""
import torch
import triton
import triton.language as tl

from .exact_rope import _rotate_pair

@triton.jit
def _rope_write(Q, K, V, C, S, OQ, OK, OV,
                N: tl.constexpr, SEQ: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr,
                KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr,
                VB: tl.constexpr, VS: tl.constexpr, VH: tl.constexpr,
                CB: tl.constexpr, CS: tl.constexpr,
                TOTAL: tl.constexpr, TEXT: tl.constexpr, INITIAL: tl.constexpr,
                ACTION: tl.constexpr, VIDEO: tl.constexpr, STREAM: tl.constexpr,
                BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pair = i % (D // 2)
    head = i // (D // 2) % H
    seq = i // (D // 2 * H) % SEQ
    batch = i // (D // 2 * H * SEQ)
    valid = i < N
    if STREAM == 0:
        destination = seq
    elif STREAM == 1:
        destination = TEXT + seq + tl.where(seq < INITIAL, 0, ((seq - INITIAL) // VIDEO + 1) * ACTION)
    else:
        destination = TEXT + INITIAL + (seq // ACTION) * (ACTION + VIDEO) + seq % ACTION
    out = ((batch * H + head) * TOTAL + destination) * D + pair * 2
    co = tl.load(C + batch * CB + seq * CS + pair, valid, other=0).to(tl.float32)
    si = tl.load(S + batch * CB + seq * CS + pair, valid, other=0).to(tl.float32)
    q = batch * QB + seq * QS + head * QH + pair * 2
    a = tl.load(Q + q, valid, other=0).to(tl.float32)
    b = tl.load(Q + q + 1, valid, other=0).to(tl.float32)
    x, y = _rotate_pair(a, b, co, si)
    tl.store(OQ + out, x, valid)
    tl.store(OQ + out + 1, y, valid)
    k = batch * KB + seq * KS + head * KH + pair * 2
    a = tl.load(K + k, valid, other=0).to(tl.float32)
    b = tl.load(K + k + 1, valid, other=0).to(tl.float32)
    x, y = _rotate_pair(a, b, co, si)
    tl.store(OK + out, x, valid)
    tl.store(OK + out + 1, y, valid)
    v = batch * VB + seq * VS + head * VH + pair * 2
    tl.store(OV + out, tl.load(V + v, valid, other=0), valid)
    tl.store(OV + out + 1, tl.load(V + v + 1, valid, other=0), valid)


def write_joint(q, k, v, cos, sin, outputs, stream, text_len, layout):
    if torch.is_grad_enabled():
        raise RuntimeError('Joint layout fusion is inference-only')
    if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or not q.is_cuda
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or q.device != k.device or q.device != v.device or q.shape[-1] % 2
            or any(x.stride(-1) != 1 for x in (q, k, v))):
        raise ValueError('Joint Q/K/V require matching CUDA BF16 [B,S,H,D]')
    expected_phase = (*q.shape[:2], q.shape[-1] // 2)
    if (cos.shape != expected_phase or sin.shape != expected_phase
            or cos.stride() != sin.stride() or cos.stride(-1) != 1
            or any(x.dtype != q.dtype or x.device != q.device for x in (cos, sin))):
        raise ValueError('Joint RoPE phases must match [B,S,D/2]')
    lengths = (text_len, layout.num_video_tokens, layout.num_action_tokens)
    shape = (q.shape[0], q.shape[2], text_len + layout.sequence_length, q.shape[-1])
    if (stream not in (0, 1, 2) or q.shape[1] != lengths[stream] or len(outputs) != 3
            or any(tuple(x.shape) != shape or not x.is_contiguous()
                   or x.dtype != q.dtype or x.device != q.device for x in outputs)):
        raise ValueError('Joint output buffers must match the logical layout')
    n = q.numel() // 2
    _rope_write[(triton.cdiv(n, 256),)](
        q, k, v, cos, sin, *outputs, n, q.shape[1], q.shape[2], q.shape[3],
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *cos.stride()[:2],
        outputs[0].shape[-2], text_len, layout.condition_video_tokens,
        layout.action_tokens_per_chunk, layout.video_tokens_per_chunk, stream, 256,
        enable_fp_fusion=False)


@triton.jit
def _unpack_heads(X, T, V, A, N: tl.constexpr, TOTAL: tl.constexpr,
                  TEXT: tl.constexpr, INITIAL: tl.constexpr, VIDEO: tl.constexpr,
                  ACTION: tl.constexpr, NV: tl.constexpr, NA: tl.constexpr,
                  H: tl.constexpr, D: tl.constexpr,
                  XB: tl.constexpr, XH: tl.constexpr, XS: tl.constexpr,
                  XD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = i % (H * D)
    seq = i // (H * D) % TOTAL
    batch = i // (H * D * TOTAL)
    value = tl.load(X + batch * XB + (channel // D) * XH + seq * XS + (channel % D) * XD,
                    i < N, other=0)
    generated = seq - TEXT - INITIAL
    cycle, within = generated // (ACTION + VIDEO), generated % (ACTION + VIDEO)
    is_text = seq < TEXT
    is_initial = (seq >= TEXT) & (seq < TEXT + INITIAL)
    is_action = (seq >= TEXT + INITIAL) & (within < ACTION)
    is_video = is_initial | ((seq >= TEXT + INITIAL) & (within >= ACTION))
    vseq = tl.where(is_initial, seq - TEXT, INITIAL + cycle * VIDEO + within - ACTION)
    aseq = cycle * ACTION + within
    tl.store(T + (batch * TEXT + seq) * (H * D) + channel, value, (i < N) & is_text)
    tl.store(V + (batch * NV + vseq) * (H * D) + channel, value, (i < N) & is_video)
    tl.store(A + (batch * NA + aseq) * (H * D) + channel, value, (i < N) & is_action)


def unpack_joint(output, text_len, layout):
    if (torch.is_grad_enabled() or not output.is_cuda or output.dtype != torch.bfloat16
            or output.ndim != 4 or output.shape[-2] != text_len + layout.sequence_length):
        raise ValueError('Joint unpack requires inference CUDA BF16 [B,H,L,D]')
    b, h, length, d = output.shape
    lengths = (text_len, layout.num_video_tokens, layout.num_action_tokens)
    parts = tuple(torch.empty((b, n, h*d), device=output.device, dtype=output.dtype) for n in lengths)
    n = output.numel()
    _unpack_heads[(triton.cdiv(n, 512),)](
        output, *parts, n, length, text_len, layout.condition_video_tokens,
        layout.video_tokens_per_chunk, layout.action_tokens_per_chunk,
        layout.num_video_tokens, layout.num_action_tokens, h, d, *output.stride(), 512)
    return parts
