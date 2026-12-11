"""Prepack immutable content K/V; update only Q and local-action scratch rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def _prefix(PK, PV, HK, HV, K, V, N: tl.constexpr, H: tl.constexpr,
            D: tl.constexpr, P: tl.constexpr, M: tl.constexpr, T: tl.constexpr,
            PK0: tl.constexpr, PK1: tl.constexpr, PV0: tl.constexpr, PV1: tl.constexpr,
            HK0: tl.constexpr, HK1: tl.constexpr, HV0: tl.constexpr, HV1: tl.constexpr,
            BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % (2 * D)
    s = i // (2 * D) % T
    h = i // (2 * D * T) % H
    b = i // (2 * D * T * H)
    use_plan = (i < N) & (s < P) & (d < D)
    use_history = (i < N) & (s >= P) & (s < P + M) & (d < D)
    pk = tl.load(PK + b * PK0 + s * PK1 + h * D + d, use_plan, 0)
    pv = tl.load(PV + b * PV0 + s * PV1 + h * D + d, use_plan, 0)
    hk = tl.load(HK + b * HK0 + (s - P) * HK1 + h * D + d, use_history, 0)
    hv = tl.load(HV + b * HV0 + (s - P) * HV1 + h * D + d, use_history, 0)
    tl.store(K + i, tl.where(use_plan, pk, hk), i < N)
    tl.store(V + i, tl.where(use_plan, pv, hv), i < N)


@triton.jit
def _tail(QC, QL, KA, VA, Q, K, V, N: tl.constexpr, H: tl.constexpr,
          D: tl.constexpr, S: tl.constexpr, T: tl.constexpr,
          QC0: tl.constexpr, QC1: tl.constexpr, QL0: tl.constexpr, QL1: tl.constexpr,
          KA0: tl.constexpr, KA1: tl.constexpr, VA0: tl.constexpr, VA1: tl.constexpr,
          BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % (2 * D)
    s = i // (2 * D) % S
    h = i // (2 * D * S) % H
    b = i // (2 * D * S * H)
    c = h * D + d % D
    first = (i < N) & (d < D)
    second = (i < N) & (d >= D)
    qc = tl.load(QC + b * QC0 + s * QC1 + c, first, 0)
    ql = tl.load(QL + b * QL0 + s * QL1 + c, second, 0)
    ka = tl.load(KA + b * KA0 + s * KA1 + c, second, 0)
    va = tl.load(VA + b * VA0 + s * VA1 + c, first, 0)
    tl.store(Q + i, tl.where(d < D, qc, ql), i < N)
    target = ((b * H + h) * T + T - S + s) * (2 * D) + d
    tl.store(K + target, ka, i < N)
    tl.store(V + target, va, i < N)


def _check(tensors):
    first = tensors[0]
    if torch.is_grad_enabled() or not first.is_cuda:
        raise ValueError("Packed content memory requires CUDA inference")
    if any(t.ndim != 3 or t.device != first.device or t.dtype != first.dtype
           or t.shape[0] != first.shape[0] or t.shape[-1] != first.shape[-1]
           or t.stride(-1) != 1 for t in tensors):
        raise ValueError("Expected compatible B,S,H*D tensors with contiguous channels")


def pack_memory_prefix(plan_k, plan_v, history_k, history_v, num_heads, query_tokens):
    """Return owned BHSD buffers; the final query_tokens rows are mutable scratch."""
    _check((plan_k, plan_v, history_k, history_v))
    if plan_k.shape != plan_v.shape or history_k.shape != history_v.shape:
        raise ValueError("K/V sequence lengths differ")
    if plan_k.shape[-1] % num_heads or query_tokens <= 0:
        raise ValueError("Invalid head or action geometry")
    d = plan_k.shape[-1] // num_heads
    total = plan_k.shape[1] + history_k.shape[1] + query_tokens
    k = plan_k.new_empty((plan_k.shape[0], num_heads, total, 2*d))
    v = torch.empty_like(k)
    strides = tuple(value for t in (plan_k, plan_v, history_k, history_v) for value in t.stride()[:2])
    _prefix[(triton.cdiv(k.numel(), 2048),)](plan_k, plan_v, history_k, history_v, k, v,
        k.numel(), num_heads, d, plan_k.shape[1], history_k.shape[1], total, *strides,
        2048, num_warps=4)
    return k, v


def pack_action_tail(q_content, q_local, k_local, v_action, k_memory, v_memory,
                     num_heads, *, packed_memory):
    """Same pack callback signature; memory comes from the checked prefix cache.

    K/V scratch belongs to the captured forward, not to the immutable cache
    source. The forward overwrites every byte of its action tail before use.
    """
    _check((q_content, q_local, k_local, v_action))
    if any(t.shape != q_content.shape for t in (q_local, k_local, v_action)):
        raise ValueError("Action projection shapes differ")
    k, v = packed_memory
    batch, tokens, width = q_content.shape
    d = width // num_heads
    if k.shape != v.shape or k.shape[:2] != (batch, num_heads) or k.shape[-1] != 2*d:
        raise ValueError("Packed memory geometry differs from the action")
    q = q_content.new_empty((batch, num_heads, tokens, 2*d))
    strides = tuple(value for t in (q_content, q_local, k_local, v_action) for value in t.stride()[:2])
    _tail[(triton.cdiv(q.numel(), 1024),)](q_content, q_local, k_local, v_action, q, k, v,
        q.numel(), num_heads, d, tokens, k.shape[2], *strides, 1024, num_warps=4)
    return q, k, v
