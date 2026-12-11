"""Durable snapshot and WAL persistence for :class:`ReplayBuffer`.

The replay buffer owns only its in-memory ring and sampling behavior. This
module owns the persistence format, atomic file publication, crash recovery,
and asynchronous snapshot compaction used by online off-policy training.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from wall_x.rl.buffers.replay_buffer import ReplayBuffer


_SNAPSHOT_VERSION = "v3"
_DELTA_VERSIONS = {"delta-v1", "delta-v2"}


@dataclass(frozen=True)
class ReplayRecovery:
    """State recovered in addition to replay transition rows."""

    pending_consumed_ids: tuple[str, ...] = ()


class ReplayPersistence:
    """Persist and recover one rank-local replay buffer.

    A full snapshot contains the current in-memory ring. Between snapshots,
    each ingest round writes one immutable delta (WAL). A delta also carries
    episode IDs whose Data Service consumed acknowledgement is pending, so the
    trainer can safely commit those IDs only after the delta is durable.
    """

    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        *,
        save_root: str,
        load_path: Optional[str] = None,
        rank: int = 0,
        world_size: int = 1,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(
                f"invalid replay persistence rank={rank}, world_size={world_size}"
            )
        self.replay_buffer = replay_buffer
        self.save_root = os.fspath(save_root)
        self.load_path = os.fspath(load_path) if load_path else None
        self.rank = rank
        self.world_size = world_size
        self.logger = logger or logging.getLogger(__name__)

        self._last_delta_sequence = -1
        self._compact_pool: Optional[ThreadPoolExecutor] = None
        self._compact_future: Optional[Future] = None
        self._compact_watermark = -1
        self._compact_step = -1
        self._compact_path: Optional[str] = None
        self._compact_started = 0.0
        self._compact_snapshot_copy_s = 0.0

    @property
    def last_delta_sequence(self) -> int:
        return self._last_delta_sequence

    @property
    def shard_snapshot_path(self) -> str:
        return os.path.join(
            self.save_root,
            f"buffer_cache_shard_r{self.rank}w{self.world_size}.npz",
        )

    def delta_dir(self, root: Optional[str] = None) -> str:
        return os.path.join(
            os.fspath(root) if root is not None else self.save_root,
            "buffer_cache_deltas",
            f"r{self.rank}w{self.world_size}",
        )

    def list_delta_files(self, root: Optional[str] = None) -> List[tuple[int, str]]:
        paths = glob.glob(os.path.join(self.delta_dir(root), "delta_*.npz"))
        parsed = []
        for path in paths:
            match = re.fullmatch(r"delta_(\d+)\.npz", os.path.basename(path))
            if match:
                parsed.append((int(match.group(1)), path))
        parsed.sort(key=lambda item: item[0])
        return parsed

    def _validate_cache_semantics(self, data: Any, *, path: str) -> None:
        schema = self.replay_buffer.schema
        expected = str(schema.extras.get("cache_semantics_version", ""))
        if not expected:
            return
        if "_schema_semantics_version" not in data.files:
            raise ValueError(
                "load: ckpt has no schema semantics version but current schema "
                f"requires {expected!r}; rebuild the replay cache"
            )

        stored = str(data["_schema_semantics_version"].item())
        if stored == expected:
            return
        raise ValueError(
            "load: ckpt schema semantics "
            f"{stored!r} != required {expected!r}; rebuild the replay cache"
        )

    @staticmethod
    def _atomic_write_npz(
        path: str,
        payload: Dict[str, np.ndarray],
        *,
        compressed: bool,
    ) -> None:
        """Atomically publish one fsync'ed NPZ file and its directory entry."""
        directory = os.path.dirname(os.path.abspath(path)) or "."
        os.makedirs(directory, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=directory
        )
        try:
            # Snapshot and WAL readers may run under a different Unix uid.
            os.fchmod(fd, 0o644)
            stream = os.fdopen(fd, "wb")
            fd = -1  # stream now owns and closes the original descriptor
            with stream:
                writer = np.savez_compressed if compressed else np.savez
                writer(stream, **payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            try:
                directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            except (AttributeError, OSError):
                directory_fd = None
            if directory_fd is not None:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        except Exception:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def snapshot_payload(
        self,
        *,
        wal_applied_sequence: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Copy one point-in-time replay snapshot under the buffer lock."""
        buffer = self.replay_buffer
        with buffer._lock:
            n = buffer._size
            payload: Dict[str, np.ndarray] = {
                name: arr[:n].copy() for name, arr in buffer._fields.items()
            }
            payload["_ptr"] = np.array(buffer._ptr, dtype=np.int64)
            payload["_size"] = np.array(n, dtype=np.int64)
            payload["_insert_order"] = buffer._insert_order[:n].copy()
            payload["_insert_counter"] = np.array(
                buffer._insert_counter, dtype=np.int64
            )
            payload["_sampling_priority"] = buffer.priority[:n].copy()
            payload["_field_names"] = np.array(list(buffer._fields.keys()))
            payload["_ckpt_version"] = np.array(_SNAPSHOT_VERSION)
            payload["_schema_semantics_version"] = np.array(
                str(buffer.schema.extras.get("cache_semantics_version", ""))
            )
            if wal_applied_sequence is not None:
                payload["_wal_applied_sequence"] = np.array(
                    wal_applied_sequence, dtype=np.int64
                )
        return payload

    def save_snapshot_payload(
        self,
        path: str,
        payload: Dict[str, np.ndarray],
        *,
        compressed: bool = True,
    ) -> None:
        """Persist an immutable payload captured by :meth:`snapshot_payload`."""
        self._atomic_write_npz(path, payload, compressed=compressed)
        self.replay_buffer._metrics.on_save(path=str(path), size=int(payload["_size"]))

    def save_snapshot(
        self,
        path: str,
        *,
        wal_applied_sequence: Optional[int] = None,
        compressed: bool = True,
    ) -> None:
        """Dump occupied replay entries and metadata to an atomic NPZ."""
        payload = self.snapshot_payload(wal_applied_sequence=wal_applied_sequence)
        self.save_snapshot_payload(path, payload, compressed=compressed)

    def save_delta(
        self,
        path: str,
        transitions: Dict[str, Any],
        *,
        sequence: int,
        pending_consumed_ids: Optional[Sequence[str]] = None,
    ) -> int:
        """Atomically persist one immutable transition and consumed-ID delta."""
        if sequence < 0:
            raise ValueError("delta sequence must be non-negative")
        pending_ids = list(dict.fromkeys(map(str, pending_consumed_ids or [])))
        if transitions:
            coerced, n = self.replay_buffer._validate_and_coerce(transitions)
        elif pending_ids:
            coerced, n = {}, 0
        else:
            raise ValueError("delta must contain transitions or pending episode IDs")
        payload: Dict[str, np.ndarray] = {
            name: value.copy() for name, value in coerced.items()
        }
        payload["_size"] = np.array(n, dtype=np.int64)
        payload["_field_names"] = np.array(list(self.replay_buffer._fields.keys()))
        payload["_ckpt_version"] = np.array("delta-v2")
        payload["_schema_semantics_version"] = np.array(
            str(self.replay_buffer.schema.extras.get("cache_semantics_version", ""))
        )
        payload["_wal_sequence"] = np.array(sequence, dtype=np.int64)
        payload["_pending_consumed_ids"] = np.asarray(pending_ids, dtype=np.str_)
        # WAL latency is on the consumed critical path. Deltas are bounded to
        # one ingest round, so full-snapshot compression is counterproductive.
        self._atomic_write_npz(path, payload, compressed=False)
        return n

    def load_delta(
        self,
        path: str,
        *,
        include_pending_consumed_ids: bool = False,
    ) -> tuple[int, int] | tuple[int, int, List[str]]:
        """Replay one immutable delta and optionally return pending episode IDs."""
        buffer = self.replay_buffer
        with np.load(path, allow_pickle=False) as data:
            version = str(data["_ckpt_version"].item())
            if version not in _DELTA_VERSIONS:
                raise ValueError(
                    f"load_delta: unsupported version {version!r} at {path}"
                )
            stored = set(map(str, data["_field_names"].tolist()))
            schema = set(buffer._fields.keys())
            if stored != schema:
                raise ValueError(
                    f"load_delta: fields {sorted(stored)} != schema fields "
                    f"{sorted(schema)}"
                )
            self._validate_cache_semantics(data, path=path)
            sequence = int(data["_wal_sequence"])
            expected_rows = int(data["_size"])
            if expected_rows > 0 or version == "delta-v1":
                transitions = {name: data[name] for name in buffer._fields}
                actual_rows = int(next(iter(transitions.values())).shape[0])
                if actual_rows != expected_rows:
                    raise ValueError(
                        f"load_delta: size metadata {expected_rows} != rows "
                        f"{actual_rows} at {path}"
                    )
                if actual_rows > 0:
                    buffer.push_batch(**transitions)
            else:
                actual_rows = 0
            pending_ids = (
                list(map(str, data["_pending_consumed_ids"].tolist()))
                if version == "delta-v2"
                else []
            )
        if include_pending_consumed_ids:
            return sequence, actual_rows, pending_ids
        return sequence, actual_rows

    def load_snapshot(
        self,
        path: str,
        *,
        shard_rank: int = 0,
        shard_world_size: int = 1,
    ) -> int:
        """Restore a snapshot, optionally selecting one distributed shard."""
        if shard_world_size < 1 or not (0 <= shard_rank < shard_world_size):
            raise ValueError(
                f"load: invalid shard (rank={shard_rank}, "
                f"world_size={shard_world_size})"
            )
        buffer = self.replay_buffer
        with np.load(path, allow_pickle=False) as data:
            if "_field_names" not in data.files:
                raise ValueError(
                    f"load: ckpt at {path} missing _field_names key; "
                    "only schema-driven v2/v3 ckpts are supported"
                )
            stored = set(map(str, data["_field_names"].tolist()))
            schema = set(buffer._fields.keys())
            if stored != schema:
                raise ValueError(
                    f"load: ckpt fields {sorted(stored)} != schema fields "
                    f"{sorted(schema)}"
                )
            for name in buffer._fields:
                if name not in data.files:
                    raise KeyError(f"load: ckpt missing schema field {name!r}")

            self._validate_cache_semantics(data, path=path)
            n = int(data["_size"])
            if shard_world_size > 1:
                selected = np.arange(shard_rank, n, shard_world_size, dtype=np.int64)
            else:
                selected = np.arange(n, dtype=np.int64)
            selected = selected[
                np.argsort(np.asarray(data["_insert_order"])[selected], kind="stable")
            ]
            if selected.shape[0] > buffer.max_size:
                selected = selected[-buffer.max_size :]
            loaded_size = int(selected.shape[0])

            with buffer._lock:
                for name in buffer._fields:
                    buffer._fields[name][:loaded_size] = data[name][selected]
                sampling_priority_key = (
                    "_sampling_priority"
                    if "_sampling_priority" in data.files
                    else "priority"
                )
                buffer.priority[:loaded_size] = np.asarray(data[sampling_priority_key])[
                    selected
                ]
                buffer._insert_order[:loaded_size] = np.arange(
                    loaded_size, dtype=np.int64
                )
                buffer._insert_counter = loaded_size
                buffer._size = loaded_size
                buffer._ptr = loaded_size % buffer.max_size
            watermark = (
                int(data["_wal_applied_sequence"])
                if "_wal_applied_sequence" in data.files
                else -1
            )
        buffer._metrics.on_load(path=str(path), size=loaded_size)
        return watermark

    def _resolve_load(self) -> tuple[Optional[str], bool, bool]:
        """Return ``(path, is_exact_rank_shard, explicit)`` for restore."""
        explicit = self.load_path is not None
        root = self.load_path if explicit else self.save_root
        assert root is not None

        if os.path.isdir(root):
            shard = os.path.join(
                root,
                f"buffer_cache_shard_r{self.rank}w{self.world_size}.npz",
            )
            if os.path.isfile(shard):
                return shard, True, explicit
            merged = os.path.join(root, "buffer_cache.npz")
            if os.path.isfile(merged):
                return merged, False, explicit
            return None, False, explicit

        if os.path.isfile(root):
            is_shard = os.path.basename(root).startswith("buffer_cache_shard_r")
            return root, is_shard, explicit
        return None, False, explicit

    def restore(self) -> ReplayRecovery:
        """Restore the latest snapshot, then replay unmerged rank-local WAL."""
        path, is_exact_shard, explicit = self._resolve_load()
        root = self.load_path if explicit else self.save_root
        assert root is not None
        if os.path.isfile(root):
            root = os.path.dirname(root)
        deltas = self.list_delta_files(root)
        if path is None and not deltas:
            if explicit:
                raise FileNotFoundError(
                    "explicit rl.buffer_cache_load_path contains neither "
                    f"rank shard r{self.rank}w{self.world_size}, "
                    "buffer_cache.npz, nor replay deltas: "
                    f"{self.load_path}"
                )
            return ReplayRecovery()

        snapshot_watermark = -1
        try:
            if path is not None:
                if is_exact_shard:
                    snapshot_watermark = self.load_snapshot(path)
                    detail = "exact rank shard"
                else:
                    snapshot_watermark = self.load_snapshot(
                        path,
                        shard_rank=self.rank,
                        shard_world_size=self.world_size,
                    )
                    detail = f"merged cache shard rank {self.rank}/{self.world_size}"
                self.logger.info(
                    "[ReplayPersistence] loaded replay buffer from %s (%s, "
                    "local=%d transitions, delta_watermark=%d)",
                    path,
                    detail,
                    len(self.replay_buffer),
                    snapshot_watermark,
                )
        except (ValueError, KeyError) as exc:
            if explicit:
                raise RuntimeError(
                    f"explicit replay cache failed schema validation: {path}: {exc}"
                ) from exc
            self.logger.warning(
                "[ReplayPersistence] replay cache at %s failed to load: %s. "
                "Falling back to ingest.",
                path,
                exc,
            )
            return ReplayRecovery()

        replayed_rows = 0
        replayed_files = 0
        recovered_pending_ids: List[str] = []
        highest_sequence = snapshot_watermark
        try:
            for sequence, delta_path in deltas:
                highest_sequence = max(highest_sequence, sequence)
                if sequence <= snapshot_watermark:
                    continue
                stored_sequence, rows, pending_ids = self.load_delta(
                    delta_path,
                    include_pending_consumed_ids=True,
                )
                if stored_sequence != sequence:
                    raise ValueError(
                        f"delta filename sequence {sequence} != payload "
                        f"sequence {stored_sequence}: {delta_path}"
                    )
                replayed_rows += rows
                replayed_files += 1
                recovered_pending_ids.extend(pending_ids)
        except (ValueError, KeyError) as exc:
            raise RuntimeError(
                f"replay delta recovery failed for rank {self.rank}: {exc}"
            ) from exc
        self._last_delta_sequence = highest_sequence
        pending_ids = tuple(dict.fromkeys(recovered_pending_ids))
        if replayed_files:
            self.logger.info(
                "[ReplayPersistence] replayed %d buffer delta(s), rows=%d, "
                "local=%d, last_sequence=%d, pending_consumed=%d",
                replayed_files,
                replayed_rows,
                len(self.replay_buffer),
                highest_sequence,
                len(pending_ids),
            )
        return ReplayRecovery(pending_consumed_ids=pending_ids)

    def write_delta(
        self,
        batch: Dict[str, Any],
        *,
        local_rows: int,
        union_rows: int,
        pending_consumed_ids: Sequence[str],
    ) -> None:
        """Persist one rank's new rows and pending IDs before consumed commit."""
        pending_ids = list(pending_consumed_ids)
        if local_rows <= 0 and not pending_ids:
            return

        sequence = self._last_delta_sequence + 1
        delta_dir = self.delta_dir()
        os.makedirs(delta_dir, exist_ok=True)
        path = os.path.join(delta_dir, f"delta_{sequence:020d}.npz")
        if os.path.exists(path):
            raise RuntimeError(f"refusing to overwrite replay delta: {path}")
        saved_rows = self.save_delta(
            path,
            batch,
            sequence=sequence,
            pending_consumed_ids=pending_ids,
        )
        if saved_rows != local_rows:
            raise RuntimeError(
                f"replay delta row mismatch: expected={local_rows} "
                f"saved={saved_rows}"
            )
        self._last_delta_sequence = sequence
        self.logger.info(
            "[ReplayPersistence] saved replay delta -> %s (local_rows=%d, "
            "union_rows=%d, pending_consumed=%d)",
            path,
            local_rows,
            union_rows,
            len(pending_ids),
        )

    def _ensure_compact_pool(self) -> ThreadPoolExecutor:
        if self._compact_pool is None:
            self._compact_pool = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=f"replay-compact-r{self.rank}",
            )
        return self._compact_pool

    def finalize_compaction(self, *, block: bool = False) -> bool:
        """Publish completion state and retire only WAL covered by a snapshot."""
        future = self._compact_future
        if future is None or (not block and not future.done()):
            return False

        watermark = self._compact_watermark
        global_step = self._compact_step
        path = self._compact_path
        started = self._compact_started
        snapshot_copy_s = self._compact_snapshot_copy_s
        try:
            future.result()
        except Exception:
            self.logger.exception(
                "[ReplayPersistence] asynchronous replay compaction failed at "
                "step %d; retaining WAL through sequence %d",
                global_step,
                watermark,
            )
            self._compact_future = None
            self._compact_path = None
            return False

        deleted = 0
        delta_dir = self.delta_dir()
        for sequence, delta_path in self.list_delta_files():
            if sequence <= watermark:
                try:
                    os.unlink(delta_path)
                except FileNotFoundError:
                    continue
                else:
                    deleted += 1
        if deleted and os.path.isdir(delta_dir):
            try:
                directory_fd = os.open(delta_dir, os.O_RDONLY | os.O_DIRECTORY)
            except (AttributeError, OSError):
                directory_fd = None
            if directory_fd is not None:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        self.logger.info(
            "[ReplayPersistence] completed asynchronous replay compaction at "
            "step %d -> %s (watermark=%d, deleted_deltas=%d, "
            "snapshot_copy_s=%.3f, background_s=%.1f, elapsed_s=%.1f)",
            global_step,
            path,
            watermark,
            deleted,
            snapshot_copy_s,
            time.perf_counter() - started - snapshot_copy_s,
            time.perf_counter() - started,
        )
        self._compact_future = None
        self._compact_path = None
        return True

    def compact(self, global_step: int) -> bool:
        """Schedule a non-blocking full snapshot for currently durable WAL rows."""
        self.finalize_compaction()
        if self._compact_future is not None:
            self.logger.info(
                "[ReplayPersistence] compaction from step %d is still running; "
                "keeping newer WAL for a later checkpoint",
                self._compact_step,
            )
            return False

        watermark = self._last_delta_sequence
        pending_deltas = [
            item for item in self.list_delta_files() if item[0] <= watermark
        ]
        if not pending_deltas:
            return False

        started = time.perf_counter()
        payload = self.snapshot_payload(wal_applied_sequence=watermark)
        snapshot_copy_s = time.perf_counter() - started
        path = self.shard_snapshot_path
        self._compact_watermark = watermark
        self._compact_step = global_step
        self._compact_path = path
        self._compact_started = started
        self._compact_snapshot_copy_s = snapshot_copy_s
        self._compact_future = self._ensure_compact_pool().submit(
            self.save_snapshot_payload,
            path,
            payload,
            compressed=True,
        )
        self.logger.info(
            "[ReplayPersistence] scheduled asynchronous replay compaction at "
            "step %d (local=%d, watermark=%d, pending_deltas=%d, "
            "snapshot_copy_s=%.3f)",
            global_step,
            len(self.replay_buffer),
            watermark,
            len(pending_deltas),
            snapshot_copy_s,
        )
        return True

    def shutdown(self) -> None:
        """Drain the final snapshot after the training loop has stopped."""
        pool = self._compact_pool
        if pool is None:
            return
        self.finalize_compaction(block=True)
        pool.shutdown(wait=True)
        self._compact_pool = None
