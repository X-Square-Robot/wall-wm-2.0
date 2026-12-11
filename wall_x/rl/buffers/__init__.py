"""RL replay buffer + Monte-Carlo return helper.

Public API (schema-driven):

    TransitionSchema, FieldSpec
        Caller-defined schema passed to ``ReplayBuffer(schema=...)``. Each
        algorithm constructs its own schema; ReplayBuffer hardcodes no
        algorithm-specific field names.

    ReplayBuffer
        Schema-driven thread-safe ring buffer. Supports PER + recency +
        importance-sampling weights + multi-source mixing
        (``ReplayBuffer.dual_sample`` / ``mix_sample``). Buffer is
        episode-unaware; MC returns live in ``mc_returns.py`` as a pure
        function operating on the caller-side transition sequence.

    ReplayPersistence
        Rank-local replay snapshot, WAL/delta, recovery, and asynchronous
        compaction. Keeps filesystem and crash-recovery behavior out of the
        in-memory ReplayBuffer and trainer implementation.

    ReplayBufferMetrics, NoopMetrics
        Optional metrics callback Protocol + no-op fallback (5 hooks).

    compute_mc_returns_from_transitions
        Pure helper: compute MC returns from a transition-level
        ``(rewards, dones)`` pair given ``gamma`` + ``stride``. Caller invokes
        this between ``build_transitions`` and ``push_batch``.
"""

from wall_x.rl.buffers.mc_returns import compute_mc_returns_from_transitions
from wall_x.rl.buffers.metrics import (
    NoopMetrics,
    ReplayBufferMetrics,
)
from wall_x.rl.buffers.replay_buffer import ReplayBuffer
from wall_x.rl.buffers.replay_persistence import ReplayPersistence, ReplayRecovery
from wall_x.rl.buffers.transition_schema import (
    FieldSpec,
    TransitionSchema,
)

__all__ = [
    "ReplayBuffer",
    "ReplayPersistence",
    "ReplayRecovery",
    "ReplayBufferMetrics",
    "NoopMetrics",
    "TransitionSchema",
    "FieldSpec",
    "compute_mc_returns_from_transitions",
]
