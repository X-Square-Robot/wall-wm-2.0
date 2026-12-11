"""Algorithm-pluggable schema for ReplayBuffer.

ReplayBuffer is now schema-driven: instantiation takes a ``TransitionSchema``
describing every field (name → shape + dtype) and the ring capacity. The buffer
allocates internal numpy arrays per schema and validates ``push_batch`` against
it. RLT and other algorithms (DPPO / QAM / QSM / RLDP / ...) each
instantiate their own schema; the ReplayBuffer class itself never hardcodes
``z_rl`` / ``proprio`` / any RLT-centric field name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class FieldSpec:
    """Per-field shape + dtype for one schema entry.

    ``shape`` is the per-transition tensor shape WITHOUT the batch/time leading
    dimension (the buffer allocates ``(max_size,) + shape`` internally). Use
    ``shape=()`` for scalars (e.g. reward, done).
    """

    dtype: np.dtype
    shape: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # Normalize dtype (accept np.float32 / "float32" / np.dtype(...) equally).
        # frozen=True forbids self.dtype = ...; bypass via object.__setattr__.
        object.__setattr__(self, "dtype", np.dtype(self.dtype))
        object.__setattr__(self, "shape", tuple(int(d) for d in self.shape))
        for d in self.shape:
            if d <= 0:
                raise ValueError(
                    f"FieldSpec.shape entries must be > 0, got {self.shape}"
                )


@dataclass(frozen=True)
class TransitionSchema:
    """Algorithm-pluggable transition schema for ReplayBuffer.

    ReplayBuffer no longer hardcodes
    field names; each algorithm constructs its own TransitionSchema.
    RLT TD3 uses a (z_rl, proprio, action_chunk)-centric schema; other
    algorithms (e.g. QAM / QSM operating directly on raw obs dict) construct
    their own.
    """

    fields: Dict[str, FieldSpec]
    capacity: int
    extras: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError(
                f"TransitionSchema.capacity must be > 0, got {self.capacity}"
            )
        if not self.fields:
            raise ValueError("TransitionSchema.fields must have at least one entry")
        # Defensive: snapshot dicts into a fresh dict so caller mutations don't leak in.
        object.__setattr__(self, "fields", dict(self.fields))
        object.__setattr__(self, "extras", dict(self.extras))
