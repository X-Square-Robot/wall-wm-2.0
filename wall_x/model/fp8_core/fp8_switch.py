"""Precision-path switch for the VAP model.

Two paths must stay reachable at all times:

  bf16   -- the historical path: every linear stays nn.Linear. This is the
            default until MXFP8 measures faster end to end.
  mxfp8  -- DeepGEMM MXFP8 (e8m0, 128-block) on the selected projections.

Selection order (first one that is set wins):
  VAP_PRECISION_PATH   bf16 | mxfp8      (explicit, recommended)
  VAP_ENABLE_FP8       0 | 1             (legacy alias: 1 -> mxfp8)
  default                                bf16

Anything else raises, so a typo can never silently train a different path than
the one the operator asked for.
"""
from __future__ import annotations

import importlib.util
import os

PATH_BF16 = "bf16"
PATH_MXFP8 = "mxfp8"
VALID_PATHS = (PATH_BF16, PATH_MXFP8)
DEFAULT_PATH = PATH_BF16

BACKEND_DEEPGGEMM = "deepgemm"
DEFAULT_MX_BLOCK = 128


def resolve_precision_path(environ=None) -> str:
    env = os.environ if environ is None else environ
    explicit = (env.get("VAP_PRECISION_PATH") or "").strip().lower()
    if explicit:
        if explicit not in VALID_PATHS:
            raise ValueError(
                f"VAP_PRECISION_PATH must be one of {VALID_PATHS}, got {explicit!r}"
            )
        return explicit

    legacy = (env.get("VAP_ENABLE_FP8") or "").strip().lower()
    if legacy in ("1", "true", "on", "yes"):
        return PATH_MXFP8
    if legacy in ("0", "false", "off", "no"):
        return PATH_BF16
    if legacy:
        raise ValueError(
            f"VAP_ENABLE_FP8 must be 0/1, got {legacy!r}; "
            "prefer VAP_PRECISION_PATH=bf16|mxfp8"
        )
    return DEFAULT_PATH


def mxfp8_backend(environ=None) -> str:
    env = os.environ if environ is None else environ
    backend = (env.get("VAP_FP8_BACKEND") or BACKEND_DEEPGGEMM).strip().lower()
    if backend != BACKEND_DEEPGGEMM:
        raise ValueError(
            f"only {BACKEND_DEEPGGEMM!r} is wired in this repo, got {backend!r}"
        )
    return backend


def mxfp8_block(environ=None) -> int:
    env = os.environ if environ is None else environ
    raw = (env.get("VAP_FP8_MX_BLOCK") or str(DEFAULT_MX_BLOCK)).strip()
    try:
        block = int(raw)
    except ValueError as exc:
        raise ValueError(f"VAP_FP8_MX_BLOCK must be an integer, got {raw!r}") from exc
    if block not in (32, 64, 128):
        raise ValueError(f"VAP_FP8_MX_BLOCK must be 32, 64 or 128, got {block}")
    return block


def require_mxfp8_support():
    """Fail clearly when the optional MXFP8 implementation is not shipped."""
    if importlib.util.find_spec("wall_x.model.fp8_core.vap_integration") is None:
        raise RuntimeError(
            "VAP MXFP8 is not included in this public source distribution. "
            "Use the default VAP_PRECISION_PATH=bf16 recipe."
        )


def describe(environ=None) -> str:
    env = os.environ if environ is None else environ
    path = resolve_precision_path(env)
    if path == PATH_BF16:
        return "[VAP-PRECISION] path=bf16 (DeepGEMM MXFP8 disabled)"
    return (
        f"[VAP-PRECISION] path=mxfp8 backend={mxfp8_backend(env)} "
        f"mx_block={mxfp8_block(env)}"
    )


def is_mxfp8(environ=None) -> bool:
    return resolve_precision_path(environ) == PATH_MXFP8
