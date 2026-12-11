"""Shared helpers for action_keys handling across processors and filters.

The single source of truth for translating "did this action_key get real raw
data" into the per-key boolean mask consumed by ``ActionNormalizerBase``.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Sequence


def build_present_mask(
    action_keys: Sequence[str],
    action_data: Mapping[str, Any],
) -> List[bool]:
    """Per-key presence flag.

    ``True``  -- ``action_data`` has real values for this key (will be normalized).
    ``False`` -- the key is absent and the caller will NaN-pad this column.

    Passing the result to ``normalizer.normalize(..., key_present_mask=mask)``
    distinguishes:

    * **B (real-data + missing stats)** -- a configuration bug; the normalizer
      will warn (default) or raise (``strict_stats=True``).
    * **A (NaN-padded + missing stats)** -- legitimate, e.g. open datasets that
      simply lack certain DOFs; the normalizer silently uses fallback values
      that are then overwritten by NaN downstream so they never reach the loss.
    """
    return [k in action_data for k in action_keys]


__all__ = ["build_present_mask"]
