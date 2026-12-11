"""Interleaved RoPE for the MoT path, without the per-call overhead of
``wall_x.model.core.ops.rope``'s pure-PyTorch fallback.

Every MoT attention (video q/k, action q/k, visual-obs keys) rotates with
``interleave=True`` and a full rotary dim. When the shared ``rope`` op has
its CUDA kernel, this module simply delegates to it. When it does not (the
case on every box where ``wall_x.model.core.ops._cuda_wrappers`` is absent),
``rope._pytorch_fallback`` costs ~10 small kernels per call -- two
``repeat_interleave`` on cos/sin, fp32 up-casts, a strided even/odd split,
``stack`` + ``flatten``, two multiplies, an add and a down-cast, for q AND
k -- which at production scale (30 layers x 3 rotations x (K+1) forwards)
is one of the largest costs of an action-only forward. This module keeps
the fallback's exact fp32 arithmetic (same ops, same order, so the eager
path is bit-identical to ``rope._pytorch_fallback``), but:

- on CUDA, runs it through ``torch.compile`` so the whole rotation is one or
  two fused kernels (compiled lazily, once per dtype; any compile failure
  falls back to eager);
- rotates a key-only input once instead of twice (the obs-K/V route has
  only a key to rotate);
- never expands cos/sin to the batch (broadcasting is free on the PyTorch
  path; the expand+contiguous copy exists only for the CUDA kernel).

The eager path is pinned bit for bit to ``rope._pytorch_fallback``.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from wall_x.model.core.ops import rope as _rope_op
from wall_x.model.core.ops.execution import native_ops_enabled

logger = logging.getLogger(__name__)


def _rope_cuda_kernel_available() -> bool:
    try:
        return _rope_op._get_cuda_kernel() is not None
    except Exception:  # pragma: no cover - defensive, mirrors RoPEOp's own guard
        return False


_HAS_ROPE_KERNEL = _rope_cuda_kernel_available()


def _rotate_interleave_fp32(
    x: torch.Tensor,
    cos2: torch.Tensor,
    sin2: torch.Tensor,
    out_shape: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Exactly ``rope._pytorch_fallback``'s interleave branch for one tensor:
    ``x.float() * cos + rotate_interleave(x.float()) * sin`` in fp32, cast
    back to ``x.dtype``. ``cos2``/``sin2`` are the fallback's own
    ``repeat_interleave(2, dim=-1).unsqueeze(-2)`` form, ``[.., S, 1, R]``
    with ``R`` the rotary dim; when ``R < head_dim`` (partial rotary -- the
    3D tables' pair counts need not sum to ``head_dim // 2``) the trailing
    ``head_dim - R`` dims pass through unrotated, cast-then-concatenated
    exactly as the fallback does. ``out_shape``, when given, returns a fresh
    (non-view) tensor in that shape -- see ``rope_interleave``."""
    rotary_dim = cos2.shape[-1]
    head_dim = x.shape[-1]
    partial = rotary_dim < head_dim
    xf = x.float()
    x_rot = xf[..., :rotary_dim] if partial else xf
    x_even = x_rot[..., ::2]
    x_odd = x_rot[..., 1::2]
    rot = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    out = x_rot * cos2 + rot * sin2
    if partial:
        out = torch.cat([out.to(x.dtype), x[..., rotary_dim:]], dim=-1)
        if out_shape is not None:
            return out.reshape(out_shape).clone()
        return out
    if out_shape is not None:
        return out.reshape(out_shape).to(x.dtype, copy=True)
    return out.to(x.dtype)


_compiled_rotate = None
_compile_failed = False


def _rotate(
    x: torch.Tensor,
    cos2: torch.Tensor,
    sin2: torch.Tensor,
    out_shape: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    global _compiled_rotate, _compile_failed
    if x.is_cuda and not native_ops_enabled() and not _compile_failed:
        if _compiled_rotate is None:
            try:
                _compiled_rotate = torch.compile(_rotate_interleave_fp32, dynamic=True)
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.warning(
                    "rope_fast: torch.compile unavailable (%s); using eager", exc
                )
                _compile_failed = True
        if _compiled_rotate is not None:
            try:
                return _compiled_rotate(x, cos2, sin2, out_shape)
            except Exception as exc:  # pragma: no cover - environment dependent
                logger.warning("rope_fast: compiled rope failed (%s); using eager", exc)
                _compile_failed = True
    return _rotate_interleave_fp32(x, cos2, sin2, out_shape)


def rope_interleave(
    q: Optional[torch.Tensor],
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    out_shape: Optional[Tuple[int, ...]] = None,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Interleaved, full-rotary-dim RoPE on ``q`` (optional) and ``k``, both
    ``[B, S, H, D]``; ``cos``/``sin`` are ``[1 or B, S, D // 2]`` fp32 (the
    half-dim tables ``precompute_freqs_cis`` produces). Returns
    ``(q_rotated or None, k_rotated)`` in the inputs' own dtypes.

    Semantics are exactly ``wall_x.model.core.ops.rope(q, k, cos, sin,
    interleave=True)``; see the module docstring for what is faster.

    ``out_shape`` (e.g. ``(B, S, H*D)``): return the rotated tensors already
    reshaped, as FRESH tensors rather than views. The MoT step functions
    return a block's post-RoPE ``k`` from that block's ``forward``, and
    FSDP2 warns about a returned view (an in-place op on it would silently
    drop the pre-backward hook); doing the reshape before the final dtype
    cast costs nothing extra. On the CUDA-kernel path the reshape is a
    plain ``reshape`` of the kernel's output.
    """
    if cos.shape[-1] * 2 > k.shape[-1]:
        raise ValueError(
            f"rotary_dim ({cos.shape[-1] * 2}) > head_dim ({k.shape[-1]}): cos last "
            f"dim ({cos.shape[-1]}) is too large for k."
        )
    if _HAS_ROPE_KERNEL and k.is_cuda and not native_ops_enabled():
        batch_size = k.shape[0]
        if cos.shape[0] != batch_size:
            cos = cos.expand(batch_size, -1, -1).contiguous()
            sin = sin.expand(batch_size, -1, -1).contiguous()
        if q is None:
            _, k_out = _rope_op(k, k, cos, sin, interleave=True)
            q_out = None
        else:
            q_out, k_out = _rope_op(q, k, cos, sin, interleave=True)
        if out_shape is not None:
            k_out = k_out.reshape(out_shape)
            q_out = None if q_out is None else q_out.reshape(out_shape)
        return q_out, k_out

    cos2 = cos.float().repeat_interleave(2, dim=-1).unsqueeze(-2)
    sin2 = sin.float().repeat_interleave(2, dim=-1).unsqueeze(-2)
    k_out = _rotate(k, cos2, sin2, out_shape)
    if q is None:
        return None, k_out
    return _rotate(q, cos2, sin2, out_shape), k_out


__all__ = ["rope_interleave"]
