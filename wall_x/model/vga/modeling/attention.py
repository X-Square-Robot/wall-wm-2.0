"""
attention.py — VGA / WAN-DiT attention primitives.

Centralizes the attention logic shared across the WAN DiT stack so the model
modules (``wan_dit.py``, ``wan_image_encoder.py`` …) only
hold layer/module definitions:

- ``flash_attention``         — dense attention dispatcher (FA3 / FA4 / FA2 / SAGE / SDPA)
- ``build_cu_seqlens``        — varlen ``cu_seqlens`` builder for packed sequences
- ``_varlen_self_attn`` /
  ``_varlen_cross_attn``      — segment-isolated (block-diagonal) attention used by
                                the seg-isolated DiT forward (``seg_wan_forward`` in
                                ``wan_dit.py``)

Only pure functions + backend-availability flags live here — no ``nn.Module``
definitions — so this module has no dependency on ``wan_dit``
and introduces no import cycle.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.attention import SDPBackend, sdpa_kernel
from wall_x.model.core.ops.execution import native_ops_enabled

# ── backend availability ──
try:
    import flash_attn_interface

    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn

    # A `flash-attn-4` install makes `flash_attn` importable as an empty
    # namespace package (no `flash_attn_func`), so bare importability is not
    # enough to conclude FA2 is actually usable.
    FLASH_ATTN_2_AVAILABLE = hasattr(flash_attn, "flash_attn_func")
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

# `flash_attn.cute.interface` (FA4, CuTe-DSL) is a separate import path from
# both FA2's `flash_attn` and FA3's `flash_attn_interface`.
try:
    from flash_attn.cute.interface import flash_attn_func as _fa4_flash_attn_func

    FLASH_ATTN_4_AVAILABLE = True
except ImportError:
    _fa4_flash_attn_func = None
    FLASH_ATTN_4_AVAILABLE = False

try:
    from sageattention import sageattn

    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False

try:
    from flash_attn import flash_attn_varlen_func

    FLASH_ATTN_VARLEN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_VARLEN_AVAILABLE = False

from wall_x.model.core.ops import rope as ops_rope

# Importability doesn't mean a kernel can actually launch on this device: the
# installed FA3 wheel only ships cubins for selected older device families,
# with no PTX fallback. A capability outside the declared range therefore
# cannot launch the kernel. FA4 (CuTe-DSL) JIT-compiles per-device and declares
# support for the compute-capability majors listed below. Both
# 8-12 in its own top-level assert (`flash_attn/cute/interface.py`). Both
# kernel families also only accept fp16/bf16 (fp32 asserts inside FA4, and
# real FA3 kernels are fp16/bf16-only too) -- a dtype mismatch is the same
# "importable != usable" mistake as the compute-capability one.
_FA3_SUPPORTED_CUDA_MAJORS = (9,)
_FA4_SUPPORTED_CUDA_MAJORS = (8, 9, 10, 11, 12)
_FA_KERNEL_DTYPES = (torch.float16, torch.bfloat16)


def _fa_kernel_capable(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, supported_majors: Tuple[int, ...]
) -> bool:
    """Whether `q`/`k`/`v` are on a device whose CUDA compute-capability
    major version a backend declares support for, and in a dtype the kernel
    accepts."""
    device = q.device
    if device.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    if major not in supported_majors:
        return False
    return (
        q.dtype in _FA_KERNEL_DTYPES
        and k.dtype in _FA_KERNEL_DTYPES
        and v.dtype in _FA_KERNEL_DTYPES
    )


# ═══════════════════════════════════════════════════════════════════════
# Dense attention dispatcher
# ═══════════════════════════════════════════════════════════════════════


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    compatibility_mode=False,
    mask: Optional[torch.Tensor] = None,
):
    if native_ops_enabled():
        q, k, v = [rearrange(x, "b s (n d) -> b n s d", n=num_heads) for x in (q, k, v)]
        with sdpa_kernel(SDPBackend.MATH):
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return rearrange(x, "b n s d -> b s (n d)")
    if mask is not None:
        compatibility_mode = True
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE and _fa_kernel_capable(
        q, k, v, _FA3_SUPPORTED_CUDA_MAJORS
    ):
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_4_AVAILABLE and _fa_kernel_capable(
        q, k, v, _FA4_SUPPORTED_CUDA_MAJORS
    ):
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = _fa4_flash_attn_func(q, k, v, deterministic=True)
        if isinstance(x, tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE and q.is_cuda and q.dtype in _FA_KERNEL_DTYPES:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v, deterministic=True)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE and q.is_cuda and q.dtype in _FA_KERNEL_DTYPES:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


# ═══════════════════════════════════════════════════════════════════════
# Segment-isolated (block-diagonal varlen) attention primitives
# ═══════════════════════════════════════════════════════════════════════


def build_cu_seqlens(
    seg_lens: List[int],
    num_repeats: int,
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    """Build cumulative sequence lengths for flash_attn_varlen_func.

    The pattern ``seg_lens`` is repeated ``num_repeats`` times (once per
    B*V sample), producing ``num_repeats * len(seg_lens)`` independent
    attention groups.

    Returns (cu_seqlens, max_seqlen).
    """
    offsets = [0]
    for _ in range(num_repeats):
        for sl in seg_lens:
            offsets.append(offsets[-1] + sl)
    return torch.tensor(offsets, dtype=torch.int32, device=device), max(seg_lens)


def _sdpa_varlen(q, k, v, cu_q, cu_k):
    """Portable ``flash_attn_varlen_func`` replacement using per-group SDPA.

    q: [Tq, n, d], k/v: [Tk, n, d]. cu_q / cu_k are cumulative segment
    boundaries (build_cu_seqlens output). Calling SDPA once per group is
    mathematically identical to block-diagonal attention without allocating a
    potentially enormous ``[Tq, Tk]`` boolean mask.
    """
    dt = v.dtype
    q = q.to(dt)
    k = k.to(dt)
    cq = cu_q.tolist()
    ck = cu_k.tolist()
    if len(cq) != len(ck):
        raise ValueError(
            "cu_q and cu_k must describe the same number of attention groups, "
            f"got {len(cq) - 1} and {len(ck) - 1}"
        )

    outputs = []
    for q_start, q_end, k_start, k_end in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
        q_group = q[q_start:q_end].permute(1, 0, 2).unsqueeze(0)
        k_group = k[k_start:k_end].permute(1, 0, 2).unsqueeze(0)
        v_group = v[k_start:k_end].permute(1, 0, 2).unsqueeze(0)
        output = F.scaled_dot_product_attention(q_group, k_group, v_group)
        outputs.append(output.squeeze(0).permute(1, 0, 2))
    if not outputs:
        return q.new_empty(q.shape)
    return torch.cat(outputs, dim=0)


def _varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k):
    """Block-diagonal varlen attention dispatcher: prefer flash_attn_varlen_func
    (faster on packed sequences) when available, else the SDPA fallback. Both
    are exact block-diagonal attention so outputs match within kernel noise."""
    if native_ops_enabled():
        with sdpa_kernel(SDPBackend.MATH):
            return _sdpa_varlen(q, k, v, cu_q, cu_k)
    if FLASH_ATTN_VARLEN_AVAILABLE and q.is_cuda and q.dtype in _FA_KERNEL_DTYPES:
        dt = v.dtype
        return flash_attn_varlen_func(
            q.to(dt),
            k.to(dt),
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
        )
    return _sdpa_varlen(q, k, v, cu_q, cu_k)


def _varlen_self_attn(
    self_attn: nn.Module,
    x: torch.Tensor,
    freqs: Tuple[torch.Tensor, torch.Tensor],
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """SelfAttention with segment isolation via flash_attn_varlen_func.

    Uses cos/sin RoPE format compatible with wall-x's xcompute kernels.
    """
    n = self_attn.num_heads
    BV = x.shape[0]

    q, k, v = self_attn.project_qkv(x)

    cos_freqs, sin_freqs = freqs
    if cos_freqs.shape[0] != BV:
        cos_freqs = cos_freqs.expand(BV, -1, -1).contiguous()
        sin_freqs = sin_freqs.expand(BV, -1, -1).contiguous()
    q = rearrange(q, "b s (n d) -> b s n d", n=n)
    k = rearrange(k, "b s (n d) -> b s n d", n=n)
    # Native interleaved RoPE (2d, 2d+1). Do not reintroduce a [:half]/[half:]
    # fallback — that silently corrupted every seg-path forward.
    q, k = ops_rope(q, k, cos_freqs, sin_freqs, interleave=True)
    q = rearrange(q, "b s n d -> (b s) n d").contiguous()
    k = rearrange(k, "b s n d -> (b s) n d").contiguous()
    v = rearrange(v, "b s (n d) -> (b s) n d", n=n).contiguous()

    out = _varlen_attn(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
    return self_attn.o(rearrange(out, "(b s) n d -> b s (n d)", b=BV))


def _ulysses_sp_attn(
    attn_module: nn.Module,
    x: torch.Tensor,
    freqs: Tuple[torch.Tensor, torch.Tensor],
    kernel,
    *,
    seq_real: int,
    regroup=None,
) -> torch.Tensor:
    """Shared Ulysses sequence-parallel attention skeleton for the seg path.

    ``x`` is this rank's sequence shard. Project QKV, all-to-all to the
    head-sharded full sequence (like the dense ``SelfAttention`` SP branch),
    strip sp padding to ``seq_real``, optionally ``regroup``, apply RoPE, run
    ``kernel``, then reverse regroup/padding, all-to-all back, and output-project
    (``o`` mixes heads, so it needs all heads back).

    ``kernel(q, k, v, n_loc) -> out`` operates on ``[B, S, n_loc, d]`` (the seg
    self-attn wraps block-diagonal varlen; multi-view wraps dense per-frame
    flash). ``regroup`` is an optional ``(forward, inverse)`` pair of layout
    rearrangers applied around the kernel.
    """
    from wall_x.distributed import sp_all_to_all_4d, sp_all_gather_4d

    n = attn_module.num_heads
    q = attn_module.norm_q(attn_module.q(x))
    k = attn_module.norm_k(attn_module.k(x))
    v = attn_module.v(x)
    q = rearrange(q, "b s (n d) -> b s n d", n=n)
    k = rearrange(k, "b s (n d) -> b s n d", n=n)
    v = rearrange(v, "b s (n d) -> b s n d", n=n)

    # seq-shard -> head-shard: [BV, S_pad/sp, n, d] -> [BV, S_pad, n/sp, d]
    q = sp_all_to_all_4d(q)
    k = sp_all_to_all_4d(k)
    v = sp_all_to_all_4d(v)
    s_pad, n_loc = q.shape[1], q.shape[2]
    q, k, v = q[:, :seq_real], k[:, :seq_real], v[:, :seq_real]

    if regroup is not None:
        _fwd, _ = regroup
        q, k, v = _fwd(q), _fwd(k), _fwd(v)

    # RoPE on the full real sequence (post-a2a). Already [B, S, n_loc, d];
    # per-token freqs are head-agnostic, so the head subset needs no slicing.
    cos_freqs, sin_freqs = freqs
    if cos_freqs.shape[0] != q.shape[0]:
        cos_freqs = cos_freqs.expand(q.shape[0], -1, -1).contiguous()
        sin_freqs = sin_freqs.expand(q.shape[0], -1, -1).contiguous()
    q, k = ops_rope(q, k, cos_freqs, sin_freqs, interleave=True)

    out = kernel(q, k, v, n_loc)

    if regroup is not None:
        _, _inv = regroup
        out = _inv(out)
    if s_pad > seq_real:
        out = torch.cat(
            [out, out.new_zeros(out.shape[0], s_pad - seq_real, n_loc, out.shape[-1])],
            dim=1,
        )
    # head-shard -> seq-shard: [BV, S_pad, n/sp, d] -> [BV, S_pad/sp, n, d]
    out = sp_all_gather_4d(out)
    return attn_module.o(rearrange(out, "b s n d -> b s (n d)"))


def _varlen_self_attn_sp(
    self_attn: nn.Module,
    x: torch.Tensor,
    freqs: Tuple[torch.Tensor, torch.Tensor],
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    seq_real: int,
) -> torch.Tensor:
    """Ulysses-SP variant of ``_varlen_self_attn`` (block-diagonal self-attn)."""

    def _kernel(q, k, v, n_loc):
        b = q.shape[0]
        qf = rearrange(q, "b s n d -> (b s) n d").contiguous()
        kf = rearrange(k, "b s n d -> (b s) n d").contiguous()
        vf = rearrange(v, "b s n d -> (b s) n d").contiguous()
        out = _varlen_attn(qf, kf, vf, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen)
        return rearrange(out, "(b s) n d -> b s n d", b=b)

    return _ulysses_sp_attn(self_attn, x, freqs, _kernel, seq_real=seq_real)


def _seg_view_attn_sp(
    view_attn: nn.Module,
    x_loc: torch.Tensor,
    view_freqs: Tuple[torch.Tensor, torch.Tensor],
    v: int,
    f: int,
    h: int,
    w: int,
    seq_real: int,
) -> torch.Tensor:
    """Ulysses-SP multi-view (per-frame, cross-view) attention for the seg path.

    View attention is frame-local, so the full sequence is regrouped frame-major
    ``(b v)(f h w) -> (b f)(v h w)`` for a dense per-frame cross-view attention.
    """

    def _regroup_fwd(t):
        return rearrange(
            t, "(b v) (f h w) n d -> (b f) (v h w) n d", v=v, f=f, h=h, w=w
        )

    def _regroup_inv(t):
        return rearrange(
            t, "(b f) (v h w) n d -> (b v) (f h w) n d", v=v, f=f, h=h, w=w
        )

    def _kernel(q, k, val, n_loc):
        if FLASH_ATTN_2_AVAILABLE:
            return flash_attn.flash_attn_func(
                q.to(val.dtype), k.to(val.dtype), val, deterministic=True
            )
        return (
            F.scaled_dot_product_attention(
                q.to(val.dtype).permute(0, 2, 1, 3),
                k.to(val.dtype).permute(0, 2, 1, 3),
                val.permute(0, 2, 1, 3),
            )
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    return _ulysses_sp_attn(
        view_attn,
        x_loc,
        view_freqs,
        _kernel,
        seq_real=seq_real,
        regroup=(_regroup_fwd, _regroup_inv),
    )


def _varlen_action_cross_attn(
    cross_attn: nn.Module,
    x: torch.Tensor,
    video_tokens: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
) -> torch.Tensor:
    """Action-head video CrossAttention with per-segment (block-diagonal) context.

    Mirrors the dense ``CrossAttention.forward`` of the action head
    (``has_image_input=False``, no RoPE on q): q from action tokens, k/v from the
    flattened video tokens. The only change is that attention is block-diagonal —
    action segment i attends only to video segment i — via ``cu_q`` (action
    per-segment boundaries) and ``cu_k`` (video per-segment token counts).

    ``video_tokens`` is already reordered so each segment's video tokens (across
    all views) are contiguous, matching the segment order of ``cu_q``.
    """
    n = cross_attn.num_heads
    BV = x.shape[0]

    q = cross_attn.norm_q(cross_attn.q(x))
    q_pk = rearrange(q, "b s (n d) -> (b s) n d", n=n).contiguous()

    k = rearrange(
        cross_attn.norm_k(cross_attn.k(video_tokens)), "b s (n d) -> (b s) n d", n=n
    ).contiguous()
    v = rearrange(
        cross_attn.v(video_tokens), "b s (n d) -> (b s) n d", n=n
    ).contiguous()

    out = _varlen_attn(q_pk, k, v, cu_q, cu_k, max_q, max_k)
    return cross_attn.o(rearrange(out, "(b s) n d -> b s (n d)", b=BV))


def _varlen_cross_attn(
    cross_attn: nn.Module,
    x: torch.Tensor,
    packed_text: torch.Tensor,
    packed_clip: Optional[torch.Tensor],
    cu_q: torch.Tensor,
    cu_k_text: torch.Tensor,
    cu_k_clip: Optional[torch.Tensor],
    max_q: int,
    max_k_text: int,
    max_k_clip: Optional[int],
) -> torch.Tensor:
    """CrossAttention with per-segment context via flash_attn_varlen_func.

    Text and image (CLIP) cross-attentions run separately then sum,
    mirroring the original ``CrossAttention.forward`` logic.
    """
    n = cross_attn.num_heads
    BV = x.shape[0]

    q = cross_attn.norm_q(cross_attn.q(x))
    q_pk = rearrange(q, "b s (n d) -> (b s) n d", n=n).contiguous()

    # ── text cross-attention ──
    k_t, v_t = cross_attn.project_kv(packed_text)
    k_t = rearrange(
        cross_attn.norm_k(k_t), "s (n d) -> s n d", n=n
    ).contiguous()
    v_t = rearrange(v_t, "s (n d) -> s n d", n=n).contiguous()
    out = _varlen_attn(q_pk, k_t, v_t, cu_q, cu_k_text, max_q, max_k_text)

    # ── image cross-attention (optional) ──
    if cross_attn.has_image_input and packed_clip is not None:
        k_i, v_i = cross_attn.project_img_kv(packed_clip)
        k_i = rearrange(
            cross_attn.norm_k_img(k_i),
            "s (n d) -> s n d",
            n=n,
        ).contiguous()
        v_i = rearrange(v_i, "s (n d) -> s n d", n=n).contiguous()
        out = out + _varlen_attn(q_pk, k_i, v_i, cu_q, cu_k_clip, max_q, max_k_clip)

    return cross_attn.o(rearrange(out, "(b s) n d -> b s (n d)", b=BV))
