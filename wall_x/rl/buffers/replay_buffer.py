"""Schema-driven thread-safe ring buffer for RL transitions.

Schema-driven design:
  - ``__init__`` accepts a ``TransitionSchema`` — no hardcoded field names.
  - Multi-source mixing API (``dual_sample`` / ``mix_sample``) on the class.

Buffer semantics:
  - Buffer is episode-unaware: no internal ``episode_id`` / ``step_in_episode``
    counters, no ``precompute_mc_returns`` method. MC returns are computed
    by the caller on the transition sequence (see ``mc_returns.py``) and
    pushed as an ordinary ``mc_return`` field. This makes the buffer correct
    under multi-thread / out-of-order ingest where frames from different
    episodes interleave in slot order.
  - ``push_batch`` validates ALL schema fields are present with matching
    leading dim + per-field shape + dtype, all-or-nothing before any write.
  - Thread-safety is on by default (reserve-then-write under an RLock).
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from wall_x.rl.buffers.metrics import NoopMetrics
from wall_x.rl.buffers.transition_schema import TransitionSchema


class ReplayBuffer:
    """Fixed-size ring buffer for off-policy RL transitions.

    Allocation is schema-driven. The buffer treats
    every transition as an opaque dict of fields named by ``schema.fields``
    keys; nothing about episode boundaries, MC returns, or RLT-specific
    semantics lives inside this class.

    Sampling supports plain uniform, priority (PER ``alpha``), recency
    (exponential half-life), and importance-sampling weight emission
    (PER ``beta``). Multi-source mixing across two or N buffers is exposed
    via ``dual_sample`` / ``mix_sample`` class methods.

    Thread-safety: ``push_batch`` reserves a contiguous slot range under an
    internal ``RLock`` (mutating only ``_ptr`` / ``_size`` / ``priority``
    init / ``_insert_order``), then writes per-field arrays at the reserved
    disjoint indices outside the lock. Concurrent ingest threads do not
    collide. ``sample`` and ``update_priorities`` are likewise lock-protected.
    Durable snapshot and WAL behavior lives in ``replay_persistence.py``.
    """

    def __init__(self, schema: TransitionSchema, metrics: Optional[Any] = None):
        self._schema = schema
        self.max_size = schema.capacity
        self._lock = threading.RLock()
        self._ptr = 0  # next write position
        self._size = 0  # current occupancy
        self._insert_counter = 0  # monotonic global counter for recency

        # Allocate ring arrays per schema. Also expose each as an attribute on
        # self for backward-friendly access (caller can do buf.z_rl etc.).
        self._fields: Dict[str, np.ndarray] = {}
        for name, spec in schema.fields.items():
            arr = np.zeros((self.max_size,) + spec.shape, dtype=spec.dtype)
            self._fields[name] = arr
            setattr(self, name, arr)

        # Internal book-keeping (NOT part of schema, never pushed by caller).
        self._insert_order = np.zeros(self.max_size, dtype=np.int64)
        self.priority = np.ones(self.max_size, dtype=np.float32)

        self._metrics = metrics if metrics is not None else NoopMetrics()

    def __len__(self) -> int:
        return self._size

    @property
    def schema(self) -> TransitionSchema:
        return self._schema

    @property
    def field_names(self) -> Tuple[str, ...]:
        return tuple(self._schema.fields.keys())

    # ── Push ──

    def push_batch(self, **transitions) -> None:
        """Push N >= 1 transitions.

        All schema fields must be present with matching leading batch dim N
        and per-field shape/dtype. Validation runs before any state mutation
        (all-or-nothing: invalid input raises without partial writes).

        Single-transition convenience: caller wraps each field in a leading
        dim 1 (``z_rl=z_rl[None, ...]``), not a special-case codepath.
        """
        coerced, n = self._validate_and_coerce(transitions)

        # Reserve and fully populate N ring slots atomically. Publishing _size
        # before field writes lets a sampler observe half-written rows; holding
        # the lock through the writes is the simple correct contract for this
        # single-writer trainer and remains safe for general concurrent callers.
        with self._lock:
            start = self._ptr
            indices = (start + np.arange(n)) % self.max_size
            self._ptr = (start + n) % self.max_size
            self._size = min(self._size + n, self.max_size)

            # PER: init new slots to current max priority (≥ 1.0).
            max_p = (
                float(self.priority[: max(self._size, 1)].max())
                if self._size > 0
                else 1.0
            )
            init_p = max(max_p, 1.0)
            self.priority[indices] = init_p

            # Recency: monotonic per-slot insertion counter.
            self._insert_order[indices] = np.arange(
                self._insert_counter, self._insert_counter + n
            )
            self._insert_counter += n
            for name in self._schema.fields:
                self._fields[name][indices] = coerced[name]
            # If the schema carries an explicit "priority" field, use it to seed
            # the internal PER weights. Older schemas keep max-priority init.
            if "priority" in coerced:
                p = np.asarray(coerced["priority"], dtype=np.float32).reshape(-1)
                self.priority[indices] = np.maximum(p, 1e-6)
            current_size = self._size

        self._metrics.on_push(n=n, current_size=current_size, max_size=self.max_size)

    def _validate_and_coerce(
        self, transitions: Dict[str, Any]
    ) -> Tuple[Dict[str, np.ndarray], int]:
        """Validate every schema field present + matching n + correct shape/dtype.

        Returns ``(coerced_arrays_dict, n)``. Raises KeyError / ValueError
        BEFORE touching buffer state on any mismatch.
        """
        if not transitions:
            raise ValueError("push_batch called with no fields")

        schema_keys = set(self._schema.fields.keys())
        input_keys = set(transitions.keys())

        missing = schema_keys - input_keys
        unknown = input_keys - schema_keys
        if missing or unknown:
            parts: List[str] = []
            if missing:
                parts.append(f"missing required fields: {sorted(missing)}")
            if unknown:
                parts.append(f"unknown fields (typo?): {sorted(unknown)}")
            raise KeyError(
                "push_batch field-set mismatch — "
                + "; ".join(parts)
                + f". schema fields are: {sorted(schema_keys)}"
            )

        # Infer n from the first schema field (insertion order, stable on py3.7+).
        first_name = next(iter(self._schema.fields))
        first_val = np.asarray(transitions[first_name])
        if first_val.ndim == 0:
            raise ValueError(
                f"push_batch field {first_name!r} must have a leading batch dim "
                f"(use ``arr[None, ...]`` for a single transition); got 0-D array"
            )
        n = int(first_val.shape[0])
        if n == 0:
            raise ValueError("push_batch called with empty batch (n=0)")

        coerced: Dict[str, np.ndarray] = {}
        for name, spec in self._schema.fields.items():
            val = np.asarray(transitions[name])
            if val.ndim == 0:
                raise ValueError(
                    f"push_batch field {name!r} must have a leading batch dim; got 0-D"
                )
            if int(val.shape[0]) != n:
                raise ValueError(
                    f"push_batch field {name!r} has leading dim {val.shape[0]} but "
                    f"first field {first_name!r} has {n}; all fields must share n"
                )
            expected = (n,) + spec.shape
            if val.shape != expected:
                raise ValueError(
                    f"push_batch field {name!r}: expected shape {expected}, got {val.shape}"
                )
            # ``same_kind``: allow float64→float32 (precision loss OK, value-preserving),
            # but reject float→int / complex→float (would silently truncate / drop imag).
            if not np.can_cast(val.dtype, spec.dtype, casting="same_kind"):
                raise ValueError(
                    f"push_batch field {name!r}: cannot safely cast dtype "
                    f"{val.dtype} to schema dtype {spec.dtype}"
                )
            coerced[name] = val.astype(spec.dtype, copy=False)
        return coerced, n

    # ── Sample ──

    def _sampling_weights(
        self,
        pool: np.ndarray,
        recency_half_life: int,
        per_alpha: float,
    ) -> Optional[np.ndarray]:
        if pool.size == 0:
            return None
        weights = np.ones(pool.shape[0], dtype=np.float64)
        if per_alpha > 0:
            weights *= self.priority[pool].astype(np.float64) ** float(per_alpha)
        if recency_half_life > 0:
            ages = self._insert_counter - self._insert_order[pool]
            weights *= np.exp(-ages * (np.log(2) / recency_half_life))
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            return None
        return weights / total

    def sample(
        self,
        batch_size: int,
        recency_half_life: int = 0,
        per_alpha: float = 0.0,
        per_beta: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Sample a batch as a dict of torch tensors.

        Optional bias controls:
          ``per_alpha > 0`` — PER prioritized sampling (priority^alpha)
          ``recency_half_life > 0`` — exponential recency bias (composes with PER)
          ``per_beta`` — if not None, also emits ``"is_weights"`` for PER
            importance-sampling correction (Schaul et al. 2016).

        Always emits ``"indices"`` so the caller can later call
        ``update_priorities``.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        # Select and copy sampled rows under the same lock used by push. Once
        # the ring is full, a concurrent push may overwrite any slot, so a size
        # snapshot alone is not sufficient to protect array reads.
        with self._lock:
            if self._size == 0:
                raise ValueError("Cannot sample from empty buffer")
            snapshot_size = self._size
            all_pool = np.arange(snapshot_size, dtype=np.int64)
            weights = self._sampling_weights(all_pool, recency_half_life, per_alpha)
            indices = np.random.choice(
                all_pool, size=batch_size, replace=True, p=weights
            )
            sampled_priority = self.priority[indices].copy()
            if per_beta is not None:
                if weights is not None:
                    probs_sampled = weights[indices]
                else:
                    probs_sampled = np.full(batch_size, 1.0 / snapshot_size)
                is_weights = (snapshot_size * probs_sampled) ** (-float(per_beta))
                is_weights = is_weights / is_weights.max()
            else:
                is_weights = None
            sampled_fields = {
                name: arr[indices].copy() for name, arr in self._fields.items()
            }

        batch: Dict[str, torch.Tensor] = {}
        for name, values in sampled_fields.items():
            batch[name] = torch.from_numpy(values)
        batch["indices"] = torch.from_numpy(indices.copy())
        if is_weights is not None:
            batch["is_weights"] = torch.from_numpy(is_weights.astype(np.float32))

        mean_priority = (
            float(sampled_priority.mean()) if sampled_priority.size > 0 else 0.0
        )
        self._metrics.on_sample(
            batch_size=int(batch_size),
            mean_priority=mean_priority,
            mean_recency=0.0,  # phase 1 placeholder
        )
        return batch

    # ── Update priorities ──

    def update_priorities(self, indices, td_errors, epsilon: float = 1e-6) -> None:
        """PER priority update: ``priority = |td_error| + epsilon``."""
        indices_arr = np.asarray(indices, dtype=np.int64)
        td_arr = np.asarray(td_errors, dtype=np.float32)
        if indices_arr.shape != td_arr.shape:
            raise ValueError(
                f"indices.shape {indices_arr.shape} != td_errors.shape {td_arr.shape}"
            )
        abs_td = np.abs(td_arr)
        with self._lock:
            self.priority[indices_arr] = abs_td + epsilon
        mean_td = float(abs_td.mean()) if abs_td.size > 0 else 0.0
        max_td = float(abs_td.max()) if abs_td.size > 0 else 0.0
        self._metrics.on_priority_update(
            n=int(abs_td.size), mean_td_error=mean_td, max_td_error=max_td
        )

    # ── Multi-source mixing ──

    @classmethod
    def dual_sample(
        cls,
        buf_a: "ReplayBuffer",
        buf_b: "ReplayBuffer",
        batch_size: int,
        ratio: float,
        **sample_kwargs,
    ) -> Dict[str, torch.Tensor]:
        """Mix-sample from two buffers with a given ``ratio`` (= fraction from ``buf_b``).

        Schemas of the two buffers must match (same field names + same per-field
        shape/dtype). Canonical RLT usage: warmup_buf + online_buf with
        ratio = online/(warmup+online).

        Returned batch concatenates per-field tensors along dim 0 (size
        ``batch_size``). The ``indices`` of each source are emitted as two
        separate keys ``indices_a`` and ``indices_b`` so the caller can route
        ``update_priorities`` back to the correct buffer.

        ``ratio = 0.0`` or ``1.0`` degenerates to single-buffer sampling.
        """
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"ratio must be in [0, 1], got {ratio}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        cls._check_schema_compat([buf_a, buf_b])

        n_b = int(round(batch_size * ratio))
        n_a = batch_size - n_b
        return cls._mix_two(buf_a, buf_b, n_a, n_b, **sample_kwargs)

    @classmethod
    def mix_sample(
        cls,
        buffers: Sequence["ReplayBuffer"],
        batch_size: int,
        weights: Sequence[float],
        **sample_kwargs,
    ) -> Dict[str, torch.Tensor]:
        """N-buffer mixing. ``weights`` (per-buffer fraction) must sum to 1.0.

        Emits ``indices_0`` ... ``indices_{N-1}`` for per-source priority
        update routing.
        """
        if len(buffers) != len(weights):
            raise ValueError(
                f"buffers ({len(buffers)}) / weights ({len(weights)}) length mismatch"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        w = np.asarray(weights, dtype=np.float64)
        if w.min() < 0:
            raise ValueError(f"weights must be non-negative, got {weights}")
        if not np.isclose(w.sum(), 1.0):
            raise ValueError(f"weights must sum to 1.0, got sum={w.sum()}")
        cls._check_schema_compat(list(buffers))

        # Apportion batch_size by largest-remainder (preserves total exactly).
        raw = w * batch_size
        ns = np.floor(raw).astype(int)
        remainder = batch_size - ns.sum()
        if remainder > 0:
            order = np.argsort(-(raw - ns))
            for i in order[:remainder]:
                ns[i] += 1

        out: Dict[str, torch.Tensor] = {}
        per_buf_indices: List[torch.Tensor] = []
        any_nonempty = False
        for buf, n_i in zip(buffers, ns):
            if n_i <= 0:
                per_buf_indices.append(torch.empty(0, dtype=torch.int64))
                continue
            sub = buf.sample(int(n_i), **sample_kwargs)
            per_buf_indices.append(sub.pop("indices"))
            for key, val in sub.items():
                out.setdefault(key, []).append(val)
            any_nonempty = True

        if not any_nonempty:
            raise ValueError("mix_sample: all buffers received 0 samples")

        out = {k: torch.cat(v, dim=0) for k, v in out.items()}
        for i, idx in enumerate(per_buf_indices):
            out[f"indices_{i}"] = idx
        return out

    @staticmethod
    def _mix_two(
        buf_a: "ReplayBuffer",
        buf_b: "ReplayBuffer",
        n_a: int,
        n_b: int,
        **sample_kwargs,
    ) -> Dict[str, torch.Tensor]:
        sub_a = buf_a.sample(n_a, **sample_kwargs) if n_a > 0 else None
        sub_b = buf_b.sample(n_b, **sample_kwargs) if n_b > 0 else None
        sources = [s for s in (sub_a, sub_b) if s is not None]
        if not sources:
            raise ValueError("dual_sample: both halves are empty")

        idx_a = (
            sub_a.pop("indices")
            if sub_a is not None
            else torch.empty(0, dtype=torch.int64)
        )
        idx_b = (
            sub_b.pop("indices")
            if sub_b is not None
            else torch.empty(0, dtype=torch.int64)
        )

        out: Dict[str, torch.Tensor] = {}
        for src in sources:
            for key, val in src.items():
                out.setdefault(key, []).append(val)
        out = {k: torch.cat(v, dim=0) for k, v in out.items()}
        out["indices_a"] = idx_a
        out["indices_b"] = idx_b
        return out

    @staticmethod
    def _check_schema_compat(buffers: List["ReplayBuffer"]) -> None:
        ref = buffers[0]._schema
        for i, b in enumerate(buffers[1:], start=1):
            if set(b._schema.fields.keys()) != set(ref.fields.keys()):
                raise ValueError(
                    f"schema field-name mismatch: buf[0]={sorted(ref.fields.keys())} "
                    f"vs buf[{i}]={sorted(b._schema.fields.keys())}"
                )
            for name, spec_ref in ref.fields.items():
                spec_other = b._schema.fields[name]
                if (
                    spec_other.dtype != spec_ref.dtype
                    or spec_other.shape != spec_ref.shape
                ):
                    raise ValueError(
                        f"schema spec mismatch for field {name!r}: "
                        f"buf[0]={spec_ref} vs buf[{i}]={spec_other}"
                    )
