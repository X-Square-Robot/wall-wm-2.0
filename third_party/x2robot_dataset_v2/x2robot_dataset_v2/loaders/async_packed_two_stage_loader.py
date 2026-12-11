"""Two-stage process backend for AsyncPackedDataLoader.

Sample workers materialize samples and measure exact token lengths. Pack workers
own the candidate buffers, run greedy packing, and emit fully collated batches.
"""

from __future__ import annotations

import os
import queue
import time
from typing import Any, Dict, List, Optional, Sequence

import torch.multiprocessing as mp
from torch._utils import ExceptionWrapper

from x2robot_dataset_v2.loaders.async_packed_loader import (
    AsyncPackedDataLoader,
    _Candidate,
    _IndexLease,
    _MainProcessIndexDispatcher,
    _ProcessConfig,
    _SampleWorkerDone,
    _WorkerBatch,
    _WorkerDone,
    _WorkerError,
    _attach_pack_stats,
    _buffer_raw_tokens,
    _buffer_ready_to_pack,
    _configure_worker_runtime,
    _load_candidate,
    _pop_selected_batch,
    _put_candidate,
)


class AsyncPackedTwoStageDataLoader(AsyncPackedDataLoader):
    """Async packed loader with separate sample and pack worker processes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["packing_backend"] = "two_stage"
        super().__init__(*args, **kwargs)


class _AsyncPackedTwoStageProcessIterator:
    def __init__(self, loader: AsyncPackedDataLoader) -> None:
        self.loader = loader
        self._emitted = 0
        self._closed = False
        self._done_pack_workers = 0
        self._ctx = mp.get_context(loader.multiprocessing_context)
        self._done_event = self._ctx.Event()
        self._result_queue = self._ctx.Queue(maxsize=loader.ready_batch_queue_size)
        self._index_queues = [
            self._ctx.Queue(maxsize=loader.index_queue_size)
            for _ in range(loader.num_sample_workers)
        ]
        self._candidate_queues = [
            self._ctx.Queue(maxsize=loader.candidate_queue_size)
            for _ in range(loader.num_pack_workers)
        ]
        for q in [*self._index_queues, *self._candidate_queues]:
            q.cancel_join_thread()

        process_cfg = loader._process_config()
        self._sample_workers = []
        for worker_id, index_queue in enumerate(self._index_queues):
            proc = self._ctx.Process(
                target=_sample_worker_loop,
                args=(
                    worker_id,
                    loader.dataset,
                    process_cfg,
                    index_queue,
                    self._candidate_queues,
                    self._done_event,
                ),
                daemon=True,
            )
            proc.start()
            self._sample_workers.append(proc)

        self._pack_workers = []
        for worker_id, candidate_queue in enumerate(self._candidate_queues):
            proc = self._ctx.Process(
                target=_pack_worker_loop,
                args=(
                    worker_id,
                    loader.dataset,
                    process_cfg,
                    candidate_queue,
                    loader.num_sample_workers,
                    self._result_queue,
                    self._done_event,
                ),
                daemon=True,
            )
            proc.start()
            self._pack_workers.append(proc)

        self._dispatcher = _MainProcessIndexDispatcher(
            sampler=loader.sampler,
            index_lease_size=loader.index_lease_size,
            index_queues=self._index_queues,
            done_event=self._done_event,
        )
        self._try_put_indices()

    def __iter__(self) -> "_AsyncPackedTwoStageProcessIterator":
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

        while self._done_pack_workers < len(self._pack_workers):
            self._try_put_indices()
            try:
                item = self._result_queue.get(timeout=0.2)
            except queue.Empty:
                self._try_put_indices()
                self._raise_if_process_failed()
                continue
            if isinstance(item, _WorkerBatch):
                self._emitted += 1
                self._try_put_indices()
                return item.batch
            if isinstance(item, _WorkerDone):
                self._done_pack_workers += 1
                self._try_put_indices()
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
        procs = [*self._sample_workers, *self._pack_workers]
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
        for q in self._index_queues:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        for q in self._candidate_queues:
            try:
                q.put_nowait(_SampleWorkerDone(-1))
            except Exception:
                pass

        timeout = self.loader.worker_shutdown_timeout_s
        for proc in [*self._sample_workers, *self._pack_workers]:
            if proc is None:
                continue
            proc.join(timeout=timeout)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=timeout)

        for q in [*self._index_queues, *self._candidate_queues]:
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


class _SampleWorker:
    def __init__(
        self,
        *,
        worker_id: int,
        dataset: Any,
        cfg: _ProcessConfig,
        index_queue: Any,
        candidate_queues: Sequence[Any],
        done_event: Any,
    ) -> None:
        self.worker_id = int(worker_id)
        self.dataset = dataset
        self.cfg = cfg
        self.index_queue = index_queue
        self.candidate_queues = list(candidate_queues)
        self.done_event = done_event
        self._pending: List[tuple[int, int]] = []
        self._input_exhausted = False
        self._started_at = time.perf_counter()
        self._candidates = 0
        self._dataset_get_s = 0.0
        self._measure_s = 0.0
        self._candidate_put_s = 0.0
        self._last_logged_candidates = 0

    def run(self) -> None:
        try:
            while not self.done_event.is_set():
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
                if candidate is None:
                    continue
                queue_id = int(candidate.order) % len(self.candidate_queues)
                put_t0 = time.perf_counter()
                ok = _put_candidate(
                    self.candidate_queues[queue_id],
                    candidate,
                    self.done_event,
                )
                self._candidate_put_s += time.perf_counter() - put_t0
                self._candidates += 1
                self._dataset_get_s += float(
                    candidate.timings.get("dataset_get_s", 0.0)
                )
                self._measure_s += float(candidate.timings.get("measure_s", 0.0))
                self._maybe_log_stats()
                if not ok:
                    break
        except BaseException:
            error = _WorkerError(
                self.worker_id,
                ExceptionWrapper(
                    where=(
                        "in AsyncPackedDataLoader sample worker process "
                        f"{self.worker_id}"
                    )
                ),
            )
            for q in self.candidate_queues:
                _put_candidate(q, error, self.done_event)
        finally:
            self._maybe_log_stats(force=True)
            done = _SampleWorkerDone(self.worker_id)
            for q in self.candidate_queues:
                _put_candidate(q, done, self.done_event)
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

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        interval = int(self.cfg.sample_stats_interval)
        if interval <= 0 or self._candidates <= 0:
            return
        if (
            not force
            and self._candidates - self._last_logged_candidates < interval
        ):
            return
        self._last_logged_candidates = self._candidates
        elapsed = max(time.perf_counter() - self._started_at, 1e-9)
        avg = lambda value: value / max(self._candidates, 1)
        print(
            "[AsyncPackedDataLoader][sample "
            f"worker={self.worker_id} pid={os.getpid()}] "
            f"candidates={self._candidates} "
            f"candidate/s={self._candidates / elapsed:.1f} "
            f"dataset_get_avg_ms={avg(self._dataset_get_s) * 1000.0:.2f} "
            f"measure_avg_ms={avg(self._measure_s) * 1000.0:.2f} "
            f"queue_put_avg_ms={avg(self._candidate_put_s) * 1000.0:.2f}",
            flush=True,
        )


class _PackWorker:
    def __init__(
        self,
        *,
        worker_id: int,
        dataset: Any,
        cfg: _ProcessConfig,
        candidate_queue: Any,
        num_sample_workers: int,
        result_queue: Any,
        done_event: Any,
    ) -> None:
        self.worker_id = int(worker_id)
        self.dataset = dataset
        self.cfg = cfg
        self.candidate_queue = candidate_queue
        self.num_sample_workers = int(num_sample_workers)
        self.result_queue = result_queue
        self.done_event = done_event
        self._buffer: List[_Candidate] = []
        self._sample_workers_done = 0
        self._input_exhausted = False
        self._started_at = time.perf_counter()
        self._fill_s = 0.0
        self._select_s = 0.0
        self._collate_s = 0.0
        self._put_s = 0.0
        self._emitted_batches = 0
        self._emitted_samples = 0
        self._emitted_tokens = 0
        self._last_logged_batches = 0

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
                    batch["_packed_pack_worker_id"] = self.worker_id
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
                            "in AsyncPackedDataLoader pack worker process "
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

    def _next_candidate(self) -> Optional[_Candidate]:
        if self._input_exhausted:
            return None
        while not self.done_event.is_set():
            try:
                item = self.candidate_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if isinstance(item, _Candidate):
                return item
            if isinstance(item, _SampleWorkerDone):
                if item.worker_id >= 0:
                    self._sample_workers_done += 1
                else:
                    self._sample_workers_done = self.num_sample_workers
                if self._sample_workers_done >= self.num_sample_workers:
                    self._input_exhausted = True
                    return None
                continue
            if isinstance(item, _WorkerError):
                self._put(item)
                self._input_exhausted = True
                return None
            raise RuntimeError(f"Unexpected candidate queue payload: {item!r}")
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
            candidate = self._next_candidate()
            if candidate is None:
                break
            self._buffer.append(candidate)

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
        if (
            not force
            and self._emitted_batches - self._last_logged_batches < interval
        ):
            return
        self._last_logged_batches = self._emitted_batches
        elapsed = max(time.perf_counter() - self._started_at, 1e-9)
        avg = lambda value: value / max(self._emitted_batches, 1)
        print(
            "[AsyncPackedDataLoader][pack "
            f"worker={self.worker_id} pid={os.getpid()}] "
            f"batches={self._emitted_batches} "
            f"samples={self._emitted_samples} "
            f"raw_tokens={self._emitted_tokens} "
            f"batch/s={self._emitted_batches / elapsed:.3f} "
            f"sample/s={self._emitted_samples / elapsed:.1f} "
            f"fill_avg_ms={avg(self._fill_s) * 1000.0:.2f} "
            f"select_avg_ms={avg(self._select_s) * 1000.0:.2f} "
            f"collate_avg_ms={avg(self._collate_s) * 1000.0:.2f} "
            f"put_avg_ms={avg(self._put_s) * 1000.0:.2f} "
            f"buffer={len(self._buffer)} "
            f"sample_workers_done={self._sample_workers_done}",
            flush=True,
        )


def _sample_worker_loop(
    worker_id: int,
    dataset: Any,
    cfg: _ProcessConfig,
    index_queue: Any,
    candidate_queues: Sequence[Any],
    done_event: Any,
) -> None:
    _configure_worker_runtime(cfg)
    worker = _SampleWorker(
        worker_id=worker_id,
        dataset=dataset,
        cfg=cfg,
        index_queue=index_queue,
        candidate_queues=candidate_queues,
        done_event=done_event,
    )
    worker.run()


def _pack_worker_loop(
    worker_id: int,
    dataset: Any,
    cfg: _ProcessConfig,
    candidate_queue: Any,
    num_sample_workers: int,
    result_queue: Any,
    done_event: Any,
) -> None:
    _configure_worker_runtime(cfg)
    worker = _PackWorker(
        worker_id=worker_id,
        dataset=dataset,
        cfg=cfg,
        candidate_queue=candidate_queue,
        num_sample_workers=num_sample_workers,
        result_queue=result_queue,
        done_event=done_event,
    )
    worker.run()




__all__ = ["AsyncPackedTwoStageDataLoader"]
