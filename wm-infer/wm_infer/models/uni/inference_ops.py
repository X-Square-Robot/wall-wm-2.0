"""CUDA pointwise kernels preserving the eager operation's rounding points.

No reduction, GEMM, attention algorithm or precision is changed here. In
particular, Wan's complex128 RoPE keeps FP64 products and disables FMA.
Triton is imported only when a CUDA fusion engine is used.
"""

from wm_infer.ops.pointwise import gated_residual as gate, modulate

import torch
import triton
import triton.language as tl

cache_attention_masks = True


def validated_ordered(x):
    """Gate optimizations that can change a GEMM or attention dispatch."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and torch.__version__.split("+")[0] == "2.8.0"
        and torch.version.cuda == "12.8"
        and triton.__version__ == "3.4.0"
        and torch.cuda.get_device_capability(x.device) == (8, 0)
    )


def attention_mask(mask, dtype):
    if mask is None or mask.dtype != torch.bool or not mask.is_cuda:
        return mask
    # Match SDPA's bool conversion (0 / -inf in query dtype), but do it
    # once per request, retaining a non-null bias and the same backend.
    zero = torch.zeros((), device=mask.device, dtype=dtype)
    negative = torch.full((), float("-inf"), device=mask.device, dtype=dtype)
    return torch.where(mask, zero, negative)


@triton.jit
def _square(X, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    tl.store(OUT + i, x * x, i < N)


@triton.jit
def _rms_finish(
    X,
    MEAN,
    WEIGHT,
    OUT,
    N: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    mean = tl.load(MEAN + i // D, i < N, 0)
    weight = tl.load(WEIGHT + i % D, i < N, 0).to(tl.float32)
    scaled = x * tl.rsqrt(mean + EPS)
    rounded = scaled.to(OUT.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, rounded * weight, i < N)


def rms_norm(module, x):
    if (
        not x.is_cuda
        or not x.is_contiguous()
        or x.dtype not in (torch.float32, torch.bfloat16)
        or module.weight.dtype != x.dtype
        or not module.weight.is_contiguous()
        or module.weight.numel() != x.shape[-1]
    ):
        return module(x)
    squared = torch.empty_like(x, dtype=torch.float32)
    _square[(triton.cdiv(x.numel(), 256),)](
        x, squared, x.numel(), 256, enable_fp_fusion=False
    )
    # Keep PyTorch's original reduction tree, including its intermediate
    # rounding. Only pointwise work around this reduction is fused.
    mean = squared.mean(dim=-1, keepdim=True)
    out = torch.empty_like(x)
    _rms_finish[(triton.cdiv(x.numel(), 256),)](
        x,
        mean,
        module.weight,
        out,
        x.numel(),
        x.shape[-1],
        module.eps,
        256,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _rope_pair(
    Q,
    K,
    C,
    SINE,
    OQ,
    OK,
    N: tl.constexpr,
    SEQ: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    FB: tl.constexpr,
    FS: tl.constexpr,
    FD: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch, seq, pair = i // (SEQ * HEADS * HALF), i // (HEADS * HALF) % SEQ, i % HALF
    offset = batch * FB + seq * FS + pair * FD
    c = tl.load(C + offset, i < N, 0)
    s = tl.load(SINE + offset, i < N, 0)
    dtype = tl.float64 if DOUBLE else tl.float32
    q0 = tl.load(Q + 2 * i, i < N, 0).to(tl.float32).to(dtype)
    q1 = tl.load(Q + 2 * i + 1, i < N, 0).to(tl.float32).to(dtype)
    k0 = tl.load(K + 2 * i, i < N, 0).to(tl.float32).to(dtype)
    k1 = tl.load(K + 2 * i + 1, i < N, 0).to(tl.float32).to(dtype)
    # c10::BFloat16's CUDA constructor takes float, so eager's FP64 ->
    # BF16 copy rounds through FP32. Triton's direct FP64 -> BF16 cast
    # deliberately avoids double rounding and would change midpoint values.
    tl.store(OQ + 2 * i, (q0 * c - q1 * s).to(tl.float32), i < N)
    tl.store(OQ + 2 * i + 1, (q0 * s + q1 * c).to(tl.float32), i < N)
    tl.store(OK + 2 * i, (k0 * c - k1 * s).to(tl.float32), i < N)
    tl.store(OK + 2 * i + 1, (k0 * s + k1 * c).to(tl.float32), i < N)


def rope_pair(q, k, freqs, heads):
    if (
        not q.is_cuda
        or not q.is_contiguous()
        or not k.is_contiguous()
        or q.dtype not in (torch.float32, torch.bfloat16)
        or q.shape != k.shape
        or q.dtype != k.dtype
        or q.device != k.device
        or freqs.ndim not in (3, 4)
        or freqs.shape[-2] != 1
        or freqs.shape[-1] != q.shape[-1] // heads // 2
        or freqs.shape[-3] not in (1, q.shape[1])
        or (freqs.ndim == 4 and freqs.shape[0] not in (1, q.shape[0]))
    ):
        from .core.models.wan_video_dit import rope_apply

        return rope_apply(q, freqs, heads), rope_apply(k, freqs, heads)
    c, s = freqs.real, freqs.imag
    if c.ndim == 3:
        fb, fs, fd = 0, 0 if c.shape[0] == 1 else c.stride(0), c.stride(2)
    else:
        fb = 0 if c.shape[0] == 1 else c.stride(0)
        fs, fd = 0 if c.shape[1] == 1 else c.stride(1), c.stride(3)
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    n = q.numel() // 2
    _rope_pair[(triton.cdiv(n, 256),)](
        q,
        k,
        c,
        s,
        oq,
        ok,
        n,
        q.shape[1],
        heads,
        q.shape[2] // heads // 2,
        fb,
        fs,
        fd,
        c.dtype == torch.float64,
        256,
        enable_fp_fusion=False,
    )
    return oq, ok


@triton.jit
def _square_pair(Q, K, SQ, SK, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + i, i < N, 0).to(tl.float32)
    k = tl.load(K + i, i < N, 0).to(tl.float32)
    tl.store(SQ + i, q * q, i < N)
    tl.store(SK + i, k * k, i < N)


@triton.jit
def _norm_rope_pair(
    Q,
    K,
    MQ,
    MK,
    WQ,
    WK,
    C,
    SINE,
    OQ,
    OK,
    N: tl.constexpr,
    SEQ: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    FB: tl.constexpr,
    FS: tl.constexpr,
    FD: tl.constexpr,
    EQ: tl.constexpr,
    EK: tl.constexpr,
    DOUBLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // (HEADS * HALF)
    dim = 2 * i % (HEADS * HALF * 2)
    mq = tl.load(MQ + row, i < N, 0)
    mk = tl.load(MK + row, i < N, 0)
    rq, rk = tl.rsqrt(mq + EQ), tl.rsqrt(mk + EK)
    wq0 = tl.load(WQ + dim, i < N, 0).to(tl.float32)
    wq1 = tl.load(WQ + dim + 1, i < N, 0).to(tl.float32)
    wk0 = tl.load(WK + dim, i < N, 0).to(tl.float32)
    wk1 = tl.load(WK + dim + 1, i < N, 0).to(tl.float32)
    dtype = OQ.dtype.element_ty
    q0 = (tl.load(Q + 2 * i, i < N, 0).to(tl.float32) * rq).to(dtype).to(tl.float32)
    q1 = (tl.load(Q + 2 * i + 1, i < N, 0).to(tl.float32) * rq).to(dtype).to(tl.float32)
    k0 = (tl.load(K + 2 * i, i < N, 0).to(tl.float32) * rk).to(dtype).to(tl.float32)
    k1 = (tl.load(K + 2 * i + 1, i < N, 0).to(tl.float32) * rk).to(dtype).to(tl.float32)
    q0, q1 = (q0 * wq0).to(dtype).to(tl.float32), (q1 * wq1).to(dtype).to(tl.float32)
    k0, k1 = (k0 * wk0).to(dtype).to(tl.float32), (k1 * wk1).to(dtype).to(tl.float32)
    calc = tl.float64 if DOUBLE else tl.float32
    q0, q1, k0, k1 = q0.to(calc), q1.to(calc), k0.to(calc), k1.to(calc)
    batch, seq, pair = i // (SEQ * HEADS * HALF), i // (HEADS * HALF) % SEQ, i % HALF
    offset = batch * FB + seq * FS + pair * FD
    c = tl.load(C + offset, i < N, 0)
    s = tl.load(SINE + offset, i < N, 0)
    tl.store(OQ + 2 * i, (q0 * c - q1 * s).to(tl.float32), i < N)
    tl.store(OQ + 2 * i + 1, (q0 * s + q1 * c).to(tl.float32), i < N)
    tl.store(OK + 2 * i, (k0 * c - k1 * s).to(tl.float32), i < N)
    tl.store(OK + 2 * i + 1, (k0 * s + k1 * c).to(tl.float32), i < N)


def norm_rope_pair(attn, q, k, freqs, heads):
    nq, nk = attn.norm_q, attn.norm_k
    if (
        not q.is_cuda
        or not q.is_contiguous()
        or not k.is_contiguous()
        or q.dtype not in (torch.float32, torch.bfloat16)
        or q.shape != k.shape
        or q.dtype != k.dtype
        or q.device != k.device
        or any(
            w.dtype != q.dtype or not w.is_contiguous() or w.numel() != q.shape[-1]
            for w in (nq.weight, nk.weight)
        )
        or freqs.ndim not in (3, 4)
        or freqs.shape[-2] != 1
        or freqs.shape[-1] != q.shape[-1] // heads // 2
        or freqs.shape[-3] not in (1, q.shape[1])
        or (freqs.ndim == 4 and freqs.shape[0] not in (1, q.shape[0]))
    ):
        return rope_pair(rms_norm(nq, q), rms_norm(nk, k), freqs, heads)
    sq, sk = (
        torch.empty_like(q, dtype=torch.float32),
        torch.empty_like(k, dtype=torch.float32),
    )
    _square_pair[(triton.cdiv(q.numel(), 256),)](
        q, k, sq, sk, q.numel(), 256, enable_fp_fusion=False
    )
    # These reductions are deliberately identical to rms_norm's Torch means.
    mq, mk = sq.mean(dim=-1, keepdim=True), sk.mean(dim=-1, keepdim=True)
    c, s = freqs.real, freqs.imag
    if c.ndim == 3:
        fb, fs, fd = 0, 0 if c.shape[0] == 1 else c.stride(0), c.stride(2)
    else:
        fb = 0 if c.shape[0] == 1 else c.stride(0)
        fs, fd = 0 if c.shape[1] == 1 else c.stride(1), c.stride(3)
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    _norm_rope_pair[(triton.cdiv(q.numel() // 2, 256),)](
        q,
        k,
        mq,
        mk,
        nq.weight,
        nk.weight,
        c,
        s,
        oq,
        ok,
        q.numel() // 2,
        q.shape[1],
        heads,
        q.shape[2] // heads // 2,
        fb,
        fs,
        fd,
        nq.eps,
        nk.eps,
        c.dtype == torch.float64,
        256,
        enable_fp_fusion=False,
    )
    return oq, ok


class PackedVideoOps:
    """Pack only the validated large video GEMMs; keep action GEMMs separate.

    Packing action Q/K/V changes cuBLAS rounding on reference accelerator. Video packing is
    restricted to the BF16 shapes covered by full-weight trajectory checks.
    Cached tensors are refreshed in-place so existing graphs see new weights.
    """

    modulate = staticmethod(modulate)
    gate = staticmethod(gate)
    rms_norm = staticmethod(rms_norm)
    rope_pair = staticmethod(rope_pair)
    validated_ordered = staticmethod(validated_ordered)

    def __init__(self, fuse_norm_rope=True, cache_attention_masks=True):
        self.packed = {}
        self.fuse_norm_rope = fuse_norm_rope
        self.cache_attention_masks = cache_attention_masks

    def attention_mask(self, mask, dtype):
        return attention_mask(mask, dtype) if self.cache_attention_masks else mask

    def norm_rope_pair(self, attn, q, k, freqs, heads):
        if self.fuse_norm_rope:
            return norm_rope_pair(attn, q, k, freqs, heads)
        return rope_pair(
            rms_norm(attn.norm_q, q), rms_norm(attn.norm_k, k), freqs, heads
        )

    @staticmethod
    def _signature(attn):
        return tuple(
            (p.data_ptr(), p._version)
            for f in (attn.q, attn.k, attn.v)
            for p in (f.weight, f.bias)
        )

    def _update(self, attn):
        signature = self._signature(attn)
        old = self.packed.get(attn)
        if old is not None and old[0] == signature:
            return old[1:]
        weight = torch.cat([f.weight for f in (attn.q, attn.k, attn.v)])
        bias = torch.cat([f.bias for f in (attn.q, attn.k, attn.v)])
        if (
            old is not None
            and old[1].device == weight.device
            and old[1].dtype == weight.dtype
        ):
            old[1].copy_(weight)
            old[2].copy_(bias)
            weight, bias = old[1:]
        self.packed[attn] = (signature, weight, bias)
        return weight, bias

    def refresh(self):
        for attn in self.packed:
            self._update(attn)

    @staticmethod
    def can_pack_qkv(attn, x):
        projections = (attn.q, attn.k, attn.v)
        return (
            validated_ordered(x)
            and x.ndim == 3
            and x.shape[0] == 1
            and x.shape[1] in (240, 360, 600)
            and x.shape[2] == 3072
            and all(
                type(p) is torch.nn.Linear
                and p.in_features == 3072
                and p.out_features == 3072
                and p.bias is not None
                and p.weight.dtype == p.bias.dtype == x.dtype
                and p.weight.device == p.bias.device == x.device
                and p.weight.is_contiguous()
                and p.bias.is_contiguous()
                and not p._forward_hooks
                and not p._forward_pre_hooks
                and "forward" not in p.__dict__
                for p in projections
            )
        )

    def project_qkv(self, attn, x):
        if not self.can_pack_qkv(attn, x):
            return None
        q, k, v = torch.nn.functional.linear(x, *self._update(attn)).chunk(3, dim=-1)
        # RMSNorm's original reduction requires the original contiguous layout.
        return q.contiguous(), k.contiguous(), v


@triton.jit
def _modulation_add(A, B, Y, N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i % D, i < N, 0).to(tl.float32)
    b = tl.load(B + i, i < N, 0).to(tl.float32)
    tl.store(Y + i, a + b, i < N)


class OrderedVideoOps(PackedVideoOps):
    """Ordered reduction fusion for PyTorch 2.8; retain exact original fallback.

    Four-accumulator RMS and native Welford reduction order are retained.
    Wan complex RoPE retains its original FP64 arithmetic and FP32 cast.
    """

    def __init__(
        self,
        *args,
        ordered_norms=False,
        ordered_layernorm=False,
        fused_modulation_add=False,
        fused_ordered_rope=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ordered_norms = ordered_norms
        self.ordered_layernorm = ordered_layernorm
        self.fused_modulation_add = fused_modulation_add
        self.fused_ordered_rope = fused_ordered_rope

    def project_qkv(self, attn, x):
        from . import inference_ordered as ordered

        if (
            self.fused_ordered_rope
            and self.ordered_norms
            and ordered.supported(x, rms=True)
            and self.can_pack_qkv(attn, x)
        ):
            # The explicit ordered reduction accepts packed row strides, so no
            # intermediate contiguous Q/K copies are required.
            return torch.nn.functional.linear(x, *self._update(attn)).chunk(3, dim=-1)
        return super().project_qkv(attn, x)

    def modulation_add(self, a, b):
        if (
            not self.fused_modulation_add
            or not a.is_cuda
            or a.device != b.device
            or a.dtype != b.dtype
            or a.dtype not in (torch.bfloat16, torch.float32)
            or not a.is_contiguous()
            or not b.is_contiguous()
            or a.ndim != 3
            or a.shape[0] != 1
            or a.shape[1] != 6
            or b.ndim not in (3, 4)
            or tuple(b.shape[-2:]) != tuple(a.shape[-2:])
        ):
            return a + b
        out = torch.empty_like(b)
        _modulation_add[(triton.cdiv(b.numel(), 1024),)](
            a, b, out, b.numel(), a.numel(), 1024, enable_fp_fusion=False
        )
        return out

    def rms_norm(self, module, x):
        from . import inference_ordered as ordered

        if (
            self.ordered_norms
            and ordered.supported(x, rms=True)
            and module.weight.dtype == x.dtype
            and module.weight.is_contiguous()
            and module.weight.numel() == x.shape[-1]
            and module.weight.device == x.device
        ):
            return ordered.rmsnorm(x, module.weight, module.eps)
        return rms_norm(module, x)

    def norm_rope_pair(self, attn, q, k, freqs, heads):
        from . import inference_ordered as ordered

        weights = (attn.norm_q.weight, attn.norm_k.weight)
        if (
            self.ordered_norms
            and ordered.supported(q, rms=True)
            and ordered.supported(k, rms=True)
            and q.device == k.device
            and all(
                w.dtype == q.dtype
                and w.device == q.device
                and w.is_contiguous()
                and w.shape == (q.shape[-1],)
                for w in weights
            )
        ):
            if (
                self.fused_ordered_rope
                and q.shape == k.shape
                and q.dtype == k.dtype
                and heads > 0
                and q.shape[-1] % heads == 0
                and freqs.device == q.device
                and freqs.dtype in (torch.complex64, torch.complex128)
                and freqs.ndim in (3, 4)
                and freqs.shape[-2] == 1
                and freqs.shape[-1] == q.shape[-1] // heads // 2
                and freqs.shape[-3] in (1, q.shape[1])
                and (freqs.ndim == 3 or freqs.shape[0] in (1, q.shape[0]))
            ):
                return ordered.wan_norm_rope(attn, q, k, freqs, heads)
            return rope_pair(
                self.rms_norm(attn.norm_q, q),
                self.rms_norm(attn.norm_k, k),
                freqs,
                heads,
            )
        return super().norm_rope_pair(attn, q, k, freqs, heads)

    def layernorm_modulate(self, module, x, shift, scale):
        from . import inference_ordered as ordered

        if (
            self.ordered_layernorm
            and not torch.is_autocast_enabled("cuda")  # Eager layer_norm produces FP32 under autocast.
            and ordered.supported(x)
            and not module.elementwise_affine
            and shift.ndim == scale.ndim == 3
            and shift.shape == scale.shape
            and shift.stride() == scale.stride()
            and shift.stride(-1) == 1
            and shift.dtype == scale.dtype == x.dtype
            and shift.device == scale.device == x.device
            and shift.shape[-1] == x.shape[-1]
            and shift.shape[0] in (1, x.shape[0])
            and shift.shape[1] in (1, x.shape[1])
        ):
            return ordered.layernorm_modulate(x, shift, scale, module.eps)
        return modulate(module(x), shift, scale)


@triton.jit
def _decode_pixels(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    x = tl.minimum(tl.maximum(x, -1.0), 1.0)
    x = (x + 1.0) * 127.5
    tl.store(Y + i, x.to(tl.uint8), i < N)


def decode_pixels(x):
    """FP32 clamp/add/multiply followed by the original uint8 truncation."""
    if not (x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16):
        return ((x.float().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8)
    out = torch.empty(x.shape, device=x.device, dtype=torch.uint8)
    _decode_pixels[(triton.cdiv(x.numel(), 1024),)](
        x, out, x.numel(), 1024, enable_fp_fusion=False
    )
    return out
