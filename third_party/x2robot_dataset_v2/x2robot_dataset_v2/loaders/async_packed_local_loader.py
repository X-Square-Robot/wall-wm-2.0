"""Local-buffer process backend for AsyncPackedDataLoader.

Each batch worker materializes samples, owns one packing buffer, performs greedy
packing, and emits fully collated batches.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional

import torch.multiprocessing as mp
from torch._utils import ExceptionWrapper

from x2robot_dataset_v2.loaders.async_packed_loader import (
    AsyncPackedDataLoader,
    _Candidate,
    _IndexLease,
    _MainProcessIndexDispatcher,
    _ProcessConfig,
    _WorkerBatch,
    _WorkerDone,
    _WorkerError,
    _attach_pack_stats,
    _buffer_raw_tokens,
    _buffer_ready_to_pack,
    _configure_worker_runtime,
    _load_candidate,
    _pop_selected_batch,
)


class AsyncPackedLocalDataLoader(AsyncPackedDataLoader):
    """Async packed loader with one packing buffer per batch worker."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["packing_backend"] = "local"
        super().__init__(*args, **kwargs)


class _StreamingEpochView:
    """A fixed-length window over a persistent streaming engine.

    Yields exactly ``steps_per_epoch`` batches then raises StopIteration so the
    trainer ends its (bookkeeping) epoch — WITHOUT tearing the engine down. The
    engine (workers + buffer + infinite sampler) keeps streaming; the next
    epoch's view resumes pulling from the same continuous stream. This is what
    lets the trainer stay epoch-based and unchanged while the data path never
    hits an epoch-boundary flush."""

    def __init__(self, engine: "_AsyncPackedLocalProcessIterator", steps_per_epoch: int):
        self._engine = engine
        self._n = int(steps_per_epoch)
        self._i = 0

    def __iter__(self) -> "_StreamingEpochView":
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._i >= self._n:
            raise StopIteration
        self._i += 1
        return next(self._engine)  # engine never raises StopIteration in streaming

    def __len__(self) -> int:
        return self._n


class _AsyncPackedLocalProcessIterator:
    def __init__(self, loader: AsyncPackedDataLoader, streaming: bool = False) -> None:
        self.loader = loader
        self.streaming = bool(streaming)
        self._emitted = 0
        self._closed = False
        self._done_workers = 0
        self._ctx = mp.get_context(loader.multiprocessing_context)
        self._done_event = self._ctx.Event()
        self._result_queue = self._ctx.Queue(maxsize=loader.ready_batch_queue_size)
        self._index_queues = [
            self._ctx.Queue(maxsize=loader.index_queue_size)
            for _ in range(loader.num_batch_workers)
        ]
        for q in self._index_queues:
            q.cancel_join_thread()

        process_cfg = loader._process_config()
        self._workers = []
        for worker_id, index_queue in enumerate(self._index_queues):
            proc = self._ctx.Process(
                target=_batch_worker_loop,
                args=(
                    worker_id,
                    loader.dataset,
                    process_cfg,
                    index_queue,
                    self._result_queue,
                    self._done_event,
                ),
                daemon=True,
            )
            proc.start()
            self._workers.append(proc)

        self._dispatcher = _MainProcessIndexDispatcher(
            sampler=loader.sampler,
            index_lease_size=loader.index_lease_size,
            index_queues=self._index_queues,
            done_event=self._done_event,
        )
        # Feed leases AND the end-of-input sentinels from a dedicated thread so
        # worker liveness never depends on the consumer polling __next__.
        # DESIGN NOTE: previously the dispatcher only made progress inside
        # __next__; in a distributed trainer the consumer leaves __next__ for
        # training-step collectives, and at the epoch TAIL (where per-producer
        # packed batch counts diverge) ranks wait on each other — the paused
        # pump then starves workers of the exhaustion sentinel, they never
        # drain their buffers or send Done, next() never returns => deadlock.
        self._feeder_error: list[BaseException] = []
        self._feeder = threading.Thread(
            target=self._feeder_loop, name="packed-index-feeder", daemon=True
        )
        self._feeder.start()

    def _feeder_loop(self) -> None:
        try:
            while not self._done_event.is_set():
                self._dispatcher.try_put(
                    max_leases=len(self._index_queues)
                    * self.loader.index_queue_size
                )
                if self._dispatcher.done:
                    return
                time.sleep(0.05)
        except BaseException as exc:  # surfaced by __next__'s watchdog path
            self._feeder_error.append(exc)

    def __iter__(self) -> "_AsyncPackedLocalProcessIterator":
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._closed:
            raise StopIteration
        if (
            self.loader._max_batches is not None
            and self._emitted >= self.loader._max_batches
        ):
            self.close()
            raise StopIteration

        # Watchdog: a worker that is alive-but-wedged (e.g. a lock inherited
        # across fork inside a decoder) previously hung __next__ forever —
        # _raise_if_process_failed only detects DEAD processes. Convert eternal
        # distributed hangs into a loud, diagnosable failure instead.
        stall_timeout_s = float(
            getattr(self.loader, "next_stall_timeout_s", 0) or 600.0
        )
        last_progress = time.perf_counter()
        while self._done_workers < len(self._workers):
            if self._feeder_error:
                self.close()
                raise RuntimeError(
                    "AsyncPackedDataLoader index feeder thread failed"
                ) from self._feeder_error[0]
            try:
                item = self._result_queue.get(timeout=0.2)
            except queue.Empty:
                self._raise_if_process_failed()
                if time.perf_counter() - last_progress > stall_timeout_s:
                    states = ", ".join(
                        f"worker{i}(pid={p.pid} alive={p.is_alive()})"
                        for i, p in enumerate(self._workers)
                        if p is not None
                    )
                    self.close()
                    raise RuntimeError(
                        "AsyncPackedDataLoader stalled: no worker message for "
                        f"{stall_timeout_s:.0f}s "
                        f"(done={self._done_workers}/{len(self._workers)}, "
                        f"emitted={self._emitted}). Worker states: {states}"
                    )
                continue
            last_progress = time.perf_counter()
            if isinstance(item, _WorkerBatch):
                self._emitted += 1
                return item.batch
            if isinstance(item, _WorkerDone):
                self._done_workers += 1
                continue
            if isinstance(item, _WorkerError):
                self.close()
                item.exc.reraise()
            raise RuntimeError(f"Unknown AsyncPackedDataLoader message: {item!r}")

        self.close()
        raise StopIteration

    def _try_put_indices(self) -> None:
        try:
            self._dispatcher.try_put(
                max_leases=len(self._index_queues) * self.loader.index_queue_size
            )
        except BaseException:
            self.close()
            raise

    def _raise_if_process_failed(self) -> None:
        procs = list(self._workers)
        failed = [
            p
            for p in procs
            if p is not None and p.exitcode is not None and p.exitcode != 0
        ]
        if not failed:
            return
        desc = ", ".join(f"pid={p.pid} exitcode={p.exitcode}" for p in failed)
        self.close()
        raise RuntimeError(f"AsyncPackedDataLoader subprocess exited: {desc}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._done_event.set()
        feeder = getattr(self, "_feeder", None)
        if (
            feeder is not None
            and feeder.is_alive()
            and threading.current_thread() is not feeder
        ):
            # Skip the join when close() is reached FROM the feeder thread itself
            # (e.g. via __del__ during interpreter shutdown) — a thread cannot
            # join itself. done_event is already set above, so the feeder loop
            # exits on its own next tick regardless.
            feeder.join(timeout=2.0)
        for q in self._index_queues:
            try:
                q.put_nowait(None)
            except Exception:
                pass

        timeout = self.loader.worker_shutdown_timeout_s
        for proc in self._workers:
            if proc is None:
                continue
            proc.join(timeout=timeout)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=timeout)

        for q in self._index_queues:
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:
                pass
        try:
            self._result_queue.close()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()


class _PackedBatchWorker:
    def __init__(
        self,
        *,
        worker_id: int,
        dataset: Any,
        cfg: _ProcessConfig,
        index_queue: Any,
        result_queue: Any,
        done_event: Any,
    ) -> None:
        self.worker_id = int(worker_id)
        self.dataset = dataset
        self.cfg = cfg
        self.index_queue = index_queue
        self.result_queue = result_queue
        self.done_event = done_event
        self._buffer: List[_Candidate] = []
        self._pending: List[tuple[int, int]] = []
        self._input_exhausted = False
        self._loaded_samples = 0
        self._load_s = 0.0
        self._fill_s = 0.0
        self._select_s = 0.0
        self._collate_s = 0.0
        self._put_s = 0.0
        self._emitted_batches = 0
        self._emitted_samples = 0
        self._emitted_tokens = 0
        self._started_at = time.perf_counter()

    def run(self) -> None:
        try:
            while not self.done_event.is_set():
                fill_t0 = time.perf_counter()
                self._fill_buffer_until_ready()
                fill_s = time.perf_counter() - fill_t0
                self._fill_s += fill_s
                if not self._buffer:
                    break
                buffer_size_before_select = len(self._buffer)
                buffer_raw_before_select = _buffer_raw_tokens(self._buffer)
                select_t0 = time.perf_counter()
                selected = self._select_batch()
                select_s = time.perf_counter() - select_t0
                self._select_s += select_s
                if not selected:
                    break
                buffer_size_after_select = len(self._buffer)
                buffer_raw_after_select = _buffer_raw_tokens(self._buffer)
                samples = [c.sample for c in selected]
                collate_t0 = time.perf_counter()
                batch = self.dataset.collate_fn(samples)
                collate_s = time.perf_counter() - collate_t0
                self._collate_s += collate_s
                _attach_pack_stats(
                    batch,
                    selected,
                    buffer_size_before_select=buffer_size_before_select,
                    buffer_size_after_select=buffer_size_after_select,
                    buffer_raw_tokens_before_select=buffer_raw_before_select,
                    buffer_raw_tokens_after_select=buffer_raw_after_select,
                    input_exhausted=self._input_exhausted,
                )
                if isinstance(batch, dict):
                    batch["_packed_batch_worker_id"] = self.worker_id
                    batch["_packed_loader_fill_s"] = float(fill_s)
                    batch["_packed_loader_select_s"] = float(select_s)
                    batch["_packed_loader_collate_s"] = float(collate_s)
                put_t0 = time.perf_counter()
                ok = self._put(_WorkerBatch(self.worker_id, batch))
                put_s = time.perf_counter() - put_t0
                self._put_s += put_s
                if not ok:
                    break
                self._emitted_batches += 1
                self._emitted_samples += len(selected)
                self._emitted_tokens += sum(int(c.token_len) for c in selected)
                self._maybe_log_stats()
        except BaseException:
            self._put(
                _WorkerError(
                    self.worker_id,
                    ExceptionWrapper(
                        where=(
                            "in AsyncPackedDataLoader worker process "
                            f"{self.worker_id}"
                        )
                    ),
                )
            )
        finally:
            self._maybe_log_stats(force=True)
            self._put(_WorkerDone(self.worker_id))
            while not self.done_event.is_set():
                self.done_event.wait(0.2)

    def _next_item(self) -> Optional[tuple[int, int]]:
        if self._pending:
            return self._pending.pop(0)
        if self._input_exhausted:
            return None
        while not self.done_event.is_set():
            try:
                lease = self.index_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if lease is None:
                self._input_exhausted = True
                return None
            if not isinstance(lease, _IndexLease):
                raise RuntimeError(f"Unexpected index lease payload: {lease!r}")
            self._pending.extend(
                (int(idx), int(lease.base_order) + offset)
                for offset, idx in enumerate(lease.tagged_indices)
            )
            if self._pending:
                return self._pending.pop(0)
        return None

    def _fill_buffer_until_ready(self) -> None:
        while (
            not _buffer_ready_to_pack(
                self._buffer,
                self.cfg,
                input_exhausted=self._input_exhausted,
            )
            and len(self._buffer) < self.cfg.buffer_capacity_samples
            and not self._input_exhausted
            and not self.done_event.is_set()
        ):
            item = self._next_item()
            if item is None:
                break
            tagged_idx, order = item
            candidate = _load_candidate(
                self.dataset,
                tagged_idx,
                order,
                pack_cutoff=self.cfg.pack_cutoff,
                allow_oversize_single=self.cfg.allow_oversize_single,
            )
            if candidate is not None:
                self._buffer.append(candidate)
                self._loaded_samples += 1
                self._load_s += float(candidate.timings.get("total_s", 0.0))

    def _select_batch(self) -> List[_Candidate]:
        return _pop_selected_batch(self._buffer, self.cfg)

    def _put(self, item: Any) -> bool:
        while not self.done_event.is_set():
            try:
                self.result_queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        interval = int(self.cfg.pack_stats_interval)
        if interval <= 0 or self._emitted_batches <= 0:
            return
        if not force and self._emitted_batches % interval != 0:
            return
        elapsed = max(time.perf_counter() - self._started_at, 1e-9)
        avg = lambda value: value / max(self._emitted_batches, 1)
        print(
            "[AsyncPackedDataLoader][local-pack "
            f"worker={self.worker_id} pid={os.getpid()}] "
            f"batches={self._emitted_batches} "
            f"samples={self._emitted_samples} "
            f"raw_tokens={self._emitted_tokens} "
            f"batch/s={self._emitted_batches / elapsed:.3f} "
            f"sample/s={self._emitted_samples / elapsed:.1f} "
            f"load_avg_ms={self._load_s / max(self._loaded_samples, 1) * 1000.0:.2f} "
            f"fill_avg_ms={avg(self._fill_s) * 1000.0:.2f} "
            f"select_avg_ms={avg(self._select_s) * 1000.0:.2f} "
            f"collate_avg_ms={avg(self._collate_s) * 1000.0:.2f} "
            f"put_avg_ms={avg(self._put_s) * 1000.0:.2f} "
            f"buffer={len(self._buffer)}",
            flush=True,
        )


def _batch_worker_loop(
    worker_id: int,
    dataset: Any,
    cfg: _ProcessConfig,
    index_queue: Any,
    result_queue: Any,
    done_event: Any,
) -> None:
    _configure_worker_runtime(cfg)
    worker = _PackedBatchWorker(
        worker_id=worker_id,
        dataset=dataset,
        cfg=cfg,
        index_queue=index_queue,
        result_queue=result_queue,
        done_event=done_event,
    )
    worker.run()




__all__ = ["AsyncPackedLocalDataLoader"]
