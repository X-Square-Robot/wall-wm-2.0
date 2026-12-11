"""Unified SYRK backend dispatch — the single entry point for Newton-Schulz.

Sits above the concrete kernels:

    syrk_dispatch()
      ├── SyrkBackend.QUACK   → syrk_quack.syrk     (capability 90+, soft dep)
      ├── SyrkBackend.CUTE    → syrk_cute kernel    (capability 80/87)
      ├── SyrkBackend.CUBLAS  → torch.mm / addmm    (universal)
      └── SyrkBackend.COMPILE → torch.compile wrap  (reserved, post-MVP)

``kernel="auto"`` picks the best backend for the current device at
import time; users may override via the ``backend=`` argument or the
``DMUON_NS_KERNEL`` env var.

This module owns backend selection and keeps optional kernels behind soft
dependency checks.
"""

from __future__ import annotations

import logging
import os
from enum import Enum
from typing import Optional

import torch
from torch import Tensor

from dmuon.kernels import syrk_quack

_logger = logging.getLogger(__name__)


class SyrkBackend(str, Enum):
    """Level-2 kernel backend selector (see NewtonSchulz ``kernel=`` arg)."""

    AUTO = "auto"
    QUACK = "quack"
    CUTE = "cute"
    CUBLAS = "cublas"
    COMPILE = "compile"  # reserved: torch.compile-wrapped cublas; not MVP


# ---------------------------------------------------------------------------
# Hardware detection (filled at import time)
# ---------------------------------------------------------------------------
_CAPABILITY_VERSION: int = 0
if torch.cuda.is_available():
    _cap = torch.cuda.get_device_capability()
    _CAPABILITY_VERSION = _cap[0] * 10 + _cap[1]

# Try importing the CuteDSL kernel. Matches the probe pattern that
# ``syrk_dispatch`` (legacy) uses so we stay bit-compatible during the
# backend transition.
_HAS_CUTE = False
_syrk_cute_fn = None
try:
    from dmuon.kernels.syrk_cute import syrk_cute as _syrk_cute_fn

    _HAS_CUTE = True
except ImportError:  # pragma: no cover — env-dependent
    pass


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------
def detect_best_backend(capability_version: Optional[int] = None) -> SyrkBackend:
    """Pick the best available backend for ``capability_version``.

    Priority:
        * Capability 90+ with quack installed → QUACK
        * Capability 80 / 87 with cute built  → CUTE
        * Anything else                       → CUBLAS
    """
    if capability_version is None:
        capability_version = _CAPABILITY_VERSION
    if capability_version >= 90:
        if syrk_quack.is_supported(capability_version):
            return SyrkBackend.QUACK
        return SyrkBackend.CUBLAS
    if 80 <= capability_version < 90:
        if _HAS_CUTE:
            return SyrkBackend.CUTE
        return SyrkBackend.CUBLAS
    return SyrkBackend.CUBLAS


def _quack_unsupport_hint() -> str:
    """Return a user-facing hint explaining why quack can't run right now."""
    if _CAPABILITY_VERSION < 90:
        return (
            "quack requires compute capability 90+. On a capability 8.x "
            "accelerator, use kernel='cute' or kernel='auto'."
        )
    if not syrk_quack.HAS_QUACK:
        return "Install via `pip install dmuon[quack]`."
    if not syrk_quack.ADAPTER_READY:
        return (
            "The quack adapter has been disabled via the ADAPTER_READY "
            "circuit breaker (see dmuon.kernels.syrk_quack).  Flip it "
            "back to True to re-enable, or pass kernel='auto' for a "
            "working cuBLAS fallback."
        )
    return "Unknown quack unavailability reason."


def resolve_backend(user_choice: SyrkBackend) -> SyrkBackend:
    """Resolve ``SyrkBackend.AUTO`` to a concrete backend; pass others through.

    If the caller explicitly requested a backend that isn't available on
    this device (e.g. ``QUACK`` below capability 90, or ``QUACK`` with
    quack not installed), we raise a clear error so the failure doesn't creep
    into the SYRK hot path.
    """
    if user_choice == SyrkBackend.AUTO:
        return detect_best_backend()
    if user_choice == SyrkBackend.QUACK and not syrk_quack.is_supported(_CAPABILITY_VERSION):
        hint = _quack_unsupport_hint()
        raise RuntimeError(
            f"kernel='quack' requested but not usable: capability={_CAPABILITY_VERSION}, "
            f"HAS_QUACK={syrk_quack.HAS_QUACK}, "
            f"ADAPTER_READY={syrk_quack.ADAPTER_READY}.\n{hint}"
        )
    if user_choice == SyrkBackend.CUTE and not _HAS_CUTE:
        raise RuntimeError(
            "kernel='cute' requested but dmuon.kernels.syrk_cute "
            "failed to import.  Check your CuteDSL installation."
        )
    if user_choice == SyrkBackend.COMPILE:
        raise NotImplementedError(
            "kernel='compile' is reserved for post-MVP; use 'cublas' for now."
        )
    return user_choice


def get_backend_status() -> dict:
    """Introspection: all the facts a user might want to see about NS kernels.

    Returns a plain dict so it JSON-serialises cleanly for logging.
    """
    return {
        "capability_version": _CAPABILITY_VERSION,
        "auto_choice": detect_best_backend().value,
        "quack_available": syrk_quack.HAS_QUACK,
        "cute_available": _HAS_CUTE,
        "cublas_always_available": True,
    }


# ---------------------------------------------------------------------------
# Dispatch — the single SYRK call-point
# ---------------------------------------------------------------------------
def _cublas_syrk(
    A: Tensor,
    D: Tensor,
    *,
    B: Optional[Tensor] = None,
    C: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    diag_add: float = 0.0,
) -> None:
    """``D = alpha · A @ Bᵀ + beta · C + diag_add · I`` via ``torch.mm`` /
    ``torch.addmm``.  ``B is None`` means ``B = A`` (true SYRK semantics).

    ``torch.mm`` ignores alpha, so the no-C path applies alpha in-place
    after the matmul — the previous ``syrk_or_cublas`` silently dropped
    alpha here, which was safe because callers only ever pass alpha=1.0
    without C.  The new contract is stricter.
    """
    BT = A.T if B is None else B.T
    if C is not None:
        torch.addmm(C, A, BT, alpha=alpha, beta=beta, out=D)
    else:
        torch.mm(A, BT, out=D)
        if alpha != 1.0:
            D.mul_(alpha)
    if diag_add != 0.0:
        D.diagonal().add_(diag_add)


def syrk_dispatch(
    A: Tensor,
    D: Tensor,
    *,
    B: Optional[Tensor] = None,
    C: Optional[Tensor] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    diag_add: float = 0.0,
    backend: SyrkBackend = SyrkBackend.AUTO,
    # cute-specific tile knobs (forwarded by the autotune layer)
    tile_m: Optional[int] = None,
    tile_k: Optional[int] = None,
    num_stages: Optional[int] = None,
    _symmetric: bool = False,
) -> None:
    """Dispatch ``D = alpha · A @ Bᵀ + beta · C + diag_add · I`` to the
    configured backend.

    The autotune layer (``dmuon.optim.syrk_dispatch``) is responsible for
    choosing the tile config for CuteDSL backends; the raw dispatch
    function forwards whatever it receives.  When ``backend=AUTO`` we
    resolve on every call — the detection result itself is cached at
    module import, so this is effectively free.
    """
    resolved = resolve_backend(backend)

    if resolved == SyrkBackend.CUBLAS:
        _cublas_syrk(A, D, B=B, C=C, alpha=alpha, beta=beta, diag_add=diag_add)
        return

    if resolved == SyrkBackend.CUTE:
        assert _syrk_cute_fn is not None  # gated by _HAS_CUTE
        _syrk_cute_fn(
            A,
            D,
            B=B,
            C=C,
            alpha=alpha,
            beta=beta,
            diag_add=diag_add,
            tile_m=tile_m,
            tile_k=tile_k,
            num_stages=num_stages,
            _symmetric=_symmetric,
        )
        return

    if resolved == SyrkBackend.QUACK:
        syrk_quack.syrk(
            A, D, B=B, C=C, alpha=alpha, beta=beta, diag_add=diag_add
        )
        return

    raise RuntimeError(f"Unreachable backend: {resolved!r}")


# ---------------------------------------------------------------------------
# Env-var override for the auto choice (consumed by NewtonSchulz in B4)
# ---------------------------------------------------------------------------
def resolve_env_kernel() -> Optional[SyrkBackend]:
    """If ``DMUON_NS_KERNEL`` is set, return the parsed backend (or raise
    ``ValueError`` for an unknown value).  Returns ``None`` when unset."""
    raw = os.environ.get("DMUON_NS_KERNEL")
    if raw is None:
        return None
    try:
        return SyrkBackend(raw)
    except ValueError as exc:  # pragma: no cover — user error path
        valid = ", ".join(b.value for b in SyrkBackend)
        raise ValueError(
            f"DMUON_NS_KERNEL={raw!r} is not a valid backend; "
            f"choose one of: {valid}"
        ) from exc
