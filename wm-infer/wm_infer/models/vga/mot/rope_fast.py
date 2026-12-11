"""Interleaved MoT RoPE with FP32 rotation and optional CUDA compilation."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _rotate_interleave_fp32(
    x: torch.Tensor,
    cos2: torch.Tensor,
    sin2: torch.Tensor,
    out_shape: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Rotate one tensor using the interleaved PyTorch expression:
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
    if x.is_cuda and not _compile_failed:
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

    Semantics are exactly ``wm_infer.ops.rope(q, k, cos, sin,
    interleave=True)``; see the module docstring for what is faster.

    ``out_shape`` (e.g. ``(B, S, H*D)``): return the rotated tensors already
    reshaped, as FRESH tensors rather than views. The MoT step functions
    return a block's post-RoPE ``k`` from that block's ``forward``, and
    FSDP2 warns about a returned view (an in-place op on it would silently
    drop the pre-backward hook); doing the reshape before the final dtype
    cast costs nothing extra.
    """
    if cos.shape[-1] * 2 > k.shape[-1]:
        raise ValueError(
            f"rotary_dim ({cos.shape[-1] * 2}) > head_dim ({k.shape[-1]}): cos last "
            f"dim ({cos.shape[-1]}) is too large for k."
        )
    cos2 = cos.float().repeat_interleave(2, dim=-1).unsqueeze(-2)
    sin2 = sin.float().repeat_interleave(2, dim=-1).unsqueeze(-2)
    k_out = _rotate(k, cos2, sin2, out_shape)
    if q is None:
        return None, k_out
    return _rotate(q, cos2, sin2, out_shape), k_out


__all__ = ["rope_interleave"]
