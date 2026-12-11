"""Opt-in, forward-local phase sharing; never cache layer-specific Q/K.

FP32 phases are built outside the block/checkpoint loop and retained as FP32
throughout the forward. The public implementation applies the usual
Q/K-dtype conversion at application
time. ``VAP_ROPE_FP32_CACHE`` is a compatibility no-op: FP32 is always used.
Only this forward's closures retain the tables, including GC recomputation.
No module buffers, state-dict entries, RNG use or cross-batch cache are added.
"""

import os

import torch

from wall_x.model.vap.runtime.rope import build_rope_4d_cache


def rope_forward_cache_enabled():
    value = os.environ.get("VAP_ROPE_FORWARD_CACHE", "0").strip().lower()
    if value not in {"0", "1", "false", "true", "off", "on"}:
        raise ValueError("VAP_ROPE_FORWARD_CACHE must be 0/1, false/true or off/on")
    return value in {"1", "true", "on"}


class ForwardRoPECache:
    def __init__(self, *, text, video, action, head_dim, axes_dim):
        self._positions = dict(text=text, video=video, action=action)
        self._phases = {}
        with torch.no_grad():
            for name, positions in self._positions.items():
                if positions.requires_grad:
                    raise ValueError("Forward RoPE cache requires fixed position IDs")
                self._phases[name] = build_rope_4d_cache(
                    positions, head_dim=head_dim, axes_dim=axes_dim,
                    dtype=torch.float32,
                )

    def for_stream(self, name, q, k, positions):
        if positions is not self._positions[name]:
            raise ValueError("Forward RoPE cache used with different position IDs")
        if q.dtype != k.dtype:
            raise ValueError("Forward RoPE cache requires matching Q/K dtype")
        phase = self._phases[name]
        if phase.cos.dtype != torch.float32 or phase.sin.dtype != torch.float32:
            raise ValueError("Forward RoPE cache must preserve FP32 phases")
        # Never round the cached phases to Q/K precision; the public
        # implementation retains FP32 tables and converts at apply time.
        return phase
