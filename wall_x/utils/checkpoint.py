"""Conditional activation checkpointing helper (``maybe_checkpoint``).

Thin wrapper around ``torch.utils.checkpoint.checkpoint`` that lets callers
toggle ckpt per-call via an ``enabled`` kwarg instead of writing if/else at
every call site. Selection policy (which layers ckpt, every-Nth, etc.)
stays with the caller — this helper only does the conditional dispatch.

Defaults follow the wall-x convention:
- ``use_reentrant=False`` — required by the current FSDP2 nested
  ``fully_shard`` wrap layout. The reentrant path is incompatible there and can
  increase memory sharply; do not switch to True or port Megatron
  CheckpointFunction, which uses the same reentrant mechanism.
- ``preserve_rng_state=False`` — our recomputed forward has no RNG ops
  (dropout=0, no stochastic depth), so the RNG state save/restore is just
  overhead.
"""

from __future__ import annotations

from typing import Any, Callable

import torch.utils.checkpoint as _ckpt


def maybe_checkpoint(
    func: Callable[..., Any],
    *args: Any,
    enabled: bool = True,
    use_reentrant: bool = False,  # Required by the current FSDP2 wrap layout; see module docstring
    preserve_rng_state: bool = False,
    **kwargs: Any,
) -> Any:
    """Call ``func`` via ``torch.utils.checkpoint`` when ``enabled``, else direct.

    Args:
        func: The function to run (and recompute on backward when enabled).
        *args, **kwargs: Forwarded to ``func``.
        enabled: When False, calls ``func(*args, **kwargs)`` directly with no
            checkpointing — the activation stays in memory.
        use_reentrant: Forwarded to ``torch.utils.checkpoint``. Default False;
            True is incompatible with FSDP2 nested fully_shard and OOMs; see
            module docstring. Do not switch.
        preserve_rng_state: Forwarded to ``torch.utils.checkpoint``. Default
            False — our forward paths have no RNG ops.

    Returns:
        Whatever ``func`` returns.
    """
    if not enabled:
        return func(*args, **kwargs)
    return _ckpt.checkpoint(
        func,
        *args,
        use_reentrant=use_reentrant,
        preserve_rng_state=preserve_rng_state,
        **kwargs,
    )
