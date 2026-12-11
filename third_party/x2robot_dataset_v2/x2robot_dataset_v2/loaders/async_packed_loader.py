"""Process-based length-aware packed dataloader for Dataset V2.

The regular PyTorch DataLoader fixes batch indices before workers see exact
post-epilogue token lengths.  This loader keeps PyTorch's main-process sampler
ownership, then moves sample materialization, length measurement, packing, and
final ``collate_fn`` into subprocesses so the training process only receives
ready-to-train batches.
"""

from __future__ import annotations

import math
import os
import queue
import time
from collections import abc
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import torch
import torch.multiprocessing as mp
from torch._utils import ExceptionWrapper

from x2robot_dataset_v2.datasets.x2robot_dataset import (
    _BadSample,
    _attach_compact_key_indices,
    _collate_nested,
)
from x2robot_dataset_v2.loaders.cost_model import get_cost_model


def _lcm(a: int, b: int) -> int:
    a = max(1, int(a))
    b = max(1, int(b))
    return abs(a * b) // math.gcd(a, b)


@dataclass
class PackBalanceConfig:
    """Load-balanced ("rho-matching") packing config for AsyncPackedDataLoader.

    Passed as ``AsyncPackedDataLoader(pack_balance=PackBalanceConfig(...))``. Leaving the
    loader's ``pack_balance=None`` means uniform packing (cost == token_len), which is
    byte-identical to the padding-min greedy.

    Values are normalised in ``__post_init__`` so every consumer gets the same
    guarantees and a bad value fails next to the caller that supplied it.
    """

    cost_model: str = "uniform"
    cost_model_kwargs: Optional[Dict[str, Any]] = None
    # gloo/CPU process group for cross-DP cost-per-bin target sync (None = local).
    # NOT picklable -- must never be placed in _ProcessConfig.
    sync_group: Any = None
    sync_interval: int = 64
    ema: float = 0.5

    def __post_init__(self) -> None:
        self.cost_model = str(self.cost_model or "uniform")
        self.cost_model_kwargs = dict(self.cost_model_kwargs or {})
        self.sync_interval = max(1, int(self.sync_interval))
        self.ema = min(1.0, max(0.0, float(self.ema)))


@dataclass
class _PackBalanceState:
    """Mutable runtime state of the balance loop (NOT configuration).

    Kept separate from :class:`PackBalanceConfig` so the config stays a read-only
    value object; ``target`` is a shared ``mp.Value`` the workers read.
    """

    target: Any = None  # mp.Value("d") shared cost-per-bin, None -> worker-local
    cost_accum: float = 0.0
    tok_accum: int = 0
    count: int = 0

    def reset_window(self) -> None:
        self.cost_accum = 0.0
        self.tok_accum = 0
        self.count = 0


@dataclass
class _Candidate:
    order: int
    tagged_idx: int
    sample: Dict[str, Any]
    token_len: int
    timings: Dict[str, float]
    cost: float = -1.0   # per-sample CostModel scalar; computed lazily at selection


@dataclass
class _ProcessConfig:
    pack_cutoff: int
    allow_oversize_single: bool
    pack_when_ready: bool
    pack_buffer_size: int
    buffer_capacity_samples: int
    flush_min_fill_ratio: float
    index_lease_size: int
    sample_stats_interval: int
    pack_stats_interval: int
    worker_num_threads: int
    # Load-balanced packing: score samples by CostModel cost and keep each bin's
    # cost/token near the buffer average (rho-matching). Default "uniform"
    # (cost == token_len) is byte-identical to the padding-min greedy.
    cost_model_name: str = "uniform"
    cost_model_kwargs: Optional[Dict[str, Any]] = None
    # Optional shared target (mp.Value 'd' = synced cost-per-bin) written by the
    # main process; None -> each worker uses its LOCAL buffer average.
    pack_balance_target: Any = None


@dataclass
class _IndexLease:
    lease_id: int
    base_order: int
    tagged_indices: List[int]


@dataclass
class _WorkerBatch:
    worker_id: int
    batch: Dict[str, Any]


@dataclass
class _WorkerDone:
    worker_id: int


@dataclass
class _WorkerError:
    worker_id: int
    exc: ExceptionWrapper


@dataclass
class _SampleWorkerDone:
    worker_id: int


def _packing_bin_assembler(
    dataset,
    batch,
    *,
    requested_batch_size,
    bad_samples,
    profiling,
    debug_log_dir,
    debug_worker_id,
    debug_source_types,
    debug_source_names,
):
    """Bin assembly for the async packed loader: concat pre-materialized bins.

    Injected onto ``dataset._bin_assembler`` by :meth:`_configure_epilogue` so
    ``X2RobotDataset.collate_fn`` stays packing-agnostic. Every sample in the bin
    carries a finalized ``_materialized`` dict (stashed at measure time), so the
    bin is assembled by concatenation -- no re-collation, no re-run of the
    (stochastic) epilogue -- and the measured pack length cannot desync from the
    assembled length.

    There is deliberately no fallback to the default assembler: that fallback
    used to silently reinstate the measure-then-reassemble double run, which is
    the very failure mode this path exists to remove.
    """
    epilogue = dataset.epilogue
    missing = [
        i
        for i, s in enumerate(batch)
        if not (isinstance(s, abc.Mapping) and "_materialized" in s)
    ]
    if missing or len(batch) == 0:
        raise RuntimeError(
            "AsyncPackedDataLoader bin is not fully materialized "
            f"(size={len(batch)}, unmaterialized at {missing[:8]}). Every "
            "sample must carry '_materialized' from _measure_sample_len; the "
            "legacy measure-then-reassemble fallback has been removed."
        )
    timed = profiling or debug_log_dir is not None
    t0 = time.perf_counter() if timed else None
    # Deliberately does NOT consult epilogue.collate_samples: packed bins are
    # assembled by concatenating pre-materialized samples (collation happened
    # at measure time), so the epilogue-level collation hook does not apply.
    collated = epilogue.concat_packed_bin([s["_materialized"] for s in batch])
    if isinstance(collated, dict) and bad_samples:
        collated["_requested_batch_size"] = requested_batch_size
        collated["_bad_sample_count"] = len(bad_samples)
    epilogue_dur = (time.perf_counter() - t0) if timed else 0.0
    return collated, 0.0, epilogue_dur


class AsyncPackedDataLoader:
    """Iterator-compatible process-only online packed dataloader.

    Args:
        dataset: Dataset V2 object. It must expose ``collate_fn`` and an
            ``epilogue`` with ``materialize_sample(batch)`` + ``concat_packed_bin(list)``.
        sampler: Iterable of tagged sample indices. Like PyTorch DataLoader,
            iteration happens in the main iterator process, which dispatches
            bounded index leases to workers.
        pack_cutoff: Target maximum raw token count per packed batch. In the
            default fixed-padding mode, this is also the exact final packed
            sequence length.
        pack_multiple_of: Advanced dynamic-padding multiple. It is ignored by
            the default ``fixed_pad_to_cutoff=True`` path so the final length
            stays exactly ``pack_cutoff``.
        fixed_pad_to_cutoff: Whether the final packed row is padded exactly to
            ``pack_cutoff``. This is the expected long-context training mode.
        parallel_degree: Explicit CP/SP degree. In fixed-padding mode it
            validates that ``pack_cutoff`` splits evenly across CP/SP ranks.
        packing_backend: ``"local"`` keeps one packing buffer in every batch
            worker. ``"two_stage"`` splits sample materialization workers from
            fewer pack/collate workers so buffer count is controlled by
            ``num_pack_workers``.
        num_workers: Backward-compatible worker count. For ``local`` it aliases
            ``num_batch_workers``. For ``two_stage`` it aliases
            ``num_sample_workers``.
        num_batch_workers: Backward-compatible alias for local batch workers or
            two-stage pack workers.
        num_sample_workers: Two-stage sample worker subprocesses. These run
            ``dataset[idx]`` and exact length measurement, then send candidates
            to pack workers.
        num_pack_workers: Two-stage pack/collate worker subprocesses. These own
            the candidate buffers and call ``dataset.collate_fn``.
        ready_batch_queue_size: Maximum number of fully collated batches
            buffered between worker processes and the trainer iterator.
        prefetch_factor: Number of index leases queued per batch worker.
        index_lease_size: Number of sampler indices per IPC lease.
        index_queue_size: Maximum queued leases per batch worker.
        multiprocessing_context: PyTorch multiprocessing start method. ``fork``
            matches PyTorch's Linux DataLoader default; use ``spawn`` or
            ``forkserver`` when all dataset components are picklable and CUDA
            fork-safety matters more than startup cost.
        worker_shutdown_timeout_s: Join timeout before a stuck worker is
            terminated during iterator close.
        pack_buffer_size: High-water candidate-buffer size before selecting a
            packed batch. Workers wait for this many candidates unless the
            current epoch input is exhausted, in which case they flush the
            remaining buffer.
        buffer_capacity_samples: Hard candidate-buffer capacity per worker.
        flush_min_fill_ratio: Stop greedy bin filling once
            ``raw_tokens >= pack_cutoff * flush_min_fill_ratio``.
        pack_when_ready: Emit as soon as the current buffer can produce a
            sufficiently filled packed batch. When false, workers wait for the
            configured high-water ``pack_buffer_size`` to preserve more
            lookahead for bin packing.
        sample_stats_interval: Print cumulative per-sample-worker timing every
            N materialized candidates. ``0`` disables worker stats.
        pack_stats_interval: Print cumulative per-pack-worker timing every N
            emitted packed batches. ``0`` disables worker stats.
        worker_num_threads: Intra-op CPU threads per worker process. PyTorch's
            DataLoader workers use one thread by default; doing the same here
            avoids CPU oversubscription when many packed workers resize images
            and tokenize concurrently. ``0`` leaves thread pools untouched.
        max_batches: Optional debug hard cap on emitted batches. ``None`` lets
            the epoch end only after sampler exhaustion and worker buffer flush.
        allow_oversize_single: Allow a single sample whose measured length
            exceeds ``pack_cutoff`` to be emitted alone instead of raising.
        pack_balance: Optional :class:`PackBalanceConfig` enabling load-balanced
            ("rho-matching") packing. ``None`` -> uniform (padding-min greedy).
    """

    def __init__(
        self,
        dataset: Any,
        sampler: Iterable[int],
        *,
        pack_cutoff: Optional[int] = None,
        pack_multiple_of: Any = "auto_cp",
        fixed_pad_to_cutoff: bool = True,
        parallel_degree: int = 1,
        packing_backend: str = "local",
        num_workers: Optional[int] = None,
        num_batch_workers: Optional[int] = None,
        num_sample_workers: Optional[int] = None,
        num_pack_workers: Optional[int] = None,
        ready_batch_queue_size: int = 2,
        prefetch_factor: int = 2,
        index_lease_size: int = 128,
        index_queue_size: Optional[int] = None,
        candidate_queue_size: Optional[int] = None,
        multiprocessing_context: str = "fork",
        worker_shutdown_timeout_s: float = 2.0,
        buffer_capacity_samples: int = 2048,
        pack_buffer_size: Optional[int] = None,
        flush_min_fill_ratio: float = 0.98,
        pack_when_ready: bool = False,
        sample_stats_interval: int = 0,
        pack_stats_interval: int = 0,
        worker_num_threads: int = 1,
        max_batches: Optional[int] = None,
        allow_oversize_single: bool = False,
        streaming: bool = False,
        steps_per_epoch: Optional[int] = None,
        pack_balance: Optional[PackBalanceConfig] = None,
    ) -> None:
        self.dataset = dataset
        self.sampler = sampler
        # Load-balanced packing: "uniform" (default) reproduces padding-min exactly.
        # Cross-DP-group target sync. When a process group is injected (by the
        # build layer, which owns parallel_state), the main process periodically
        # all-reduces per-bin cost/token over it into a SHARED target so every
        # DP group's workers pack toward the same cost -- see _observe_bin_for_
        # balance. None -> each worker uses its LOCAL buffer average (still
        # balances well for statistically-similar shards). Must be a gloo/CPU
        # group; the reduce is a 2-scalar all_reduce every `interval` bins.
        self._pack_balance = pack_balance or PackBalanceConfig()
        self._pack_balance_state = _PackBalanceState()
        if self._pack_balance.sync_group is not None:
            _ctx = mp.get_context(str(multiprocessing_context or "fork"))
            self._pack_balance_state.target = _ctx.Value("d", 0.0)
        self.streaming = bool(streaming)
        self.steps_per_epoch = (
            int(steps_per_epoch) if steps_per_epoch is not None else None
        )
        # Persistent streaming engine (created lazily, reused across per-epoch
        # views, torn down by close()). Non-streaming leaves this None.
        self._engine = None
        self.packing_backend = str(packing_backend or "local").strip().lower()
        if self.packing_backend not in {"local", "two_stage", "two-stage"}:
            raise ValueError(
                "AsyncPackedDataLoader packing_backend must be 'local' or "
                f"'two_stage', got {self.packing_backend!r}"
            )
        if self.packing_backend == "two-stage":
            self.packing_backend = "two_stage"
        self.num_batch_workers = max(
            1,
            int(
                num_batch_workers
                if num_batch_workers is not None
                else (1 if num_workers is None else num_workers)
            ),
        )
        self.num_sample_workers = max(
            1,
            int(
                num_sample_workers
                if num_sample_workers is not None
                else (
                    num_workers
                    if num_workers is not None
                    else self.num_batch_workers
                )
            ),
        )
        self.num_pack_workers = max(
            1,
            int(
                num_pack_workers
                if num_pack_workers is not None
                else self.num_batch_workers
            ),
        )
        self.ready_batch_queue_size = max(1, int(ready_batch_queue_size))
        self.prefetch_factor = max(1, int(prefetch_factor))
        self.index_lease_size = max(1, int(index_lease_size))
        self.index_queue_size = max(
            1,
            int(index_queue_size)
            if index_queue_size is not None
            else self.prefetch_factor,
        )
        self.candidate_queue_size = max(
            1,
            int(candidate_queue_size)
            if candidate_queue_size is not None
            else self.prefetch_factor * self.num_sample_workers,
        )
        self.multiprocessing_context = str(multiprocessing_context or "fork")
        self.worker_shutdown_timeout_s = max(0.1, float(worker_shutdown_timeout_s))
        self.buffer_capacity_samples = max(1, int(buffer_capacity_samples))
        self.flush_min_fill_ratio = float(flush_min_fill_ratio)
        self.pack_when_ready = bool(pack_when_ready)
        self.sample_stats_interval = max(0, int(sample_stats_interval))
        self.pack_stats_interval = max(0, int(pack_stats_interval))
        self.worker_num_threads = max(0, int(worker_num_threads))
        self.allow_oversize_single = bool(allow_oversize_single)
        self.batch_size = int(getattr(sampler, "batch_size", 1) or 1)
        self.parallel_degree = max(1, int(parallel_degree))
        self.fixed_pad_to_cutoff = bool(fixed_pad_to_cutoff)

        self.pack_cutoff = self._resolve_pack_cutoff(pack_cutoff)
        self._validate_fixed_pad_cutoff()
        self.pack_multiple_of = self._resolve_pack_multiple_of(pack_multiple_of)
        if pack_buffer_size is None:
            pack_buffer_size = self.buffer_capacity_samples
        self.pack_buffer_size = min(
            self.buffer_capacity_samples,
            max(1, int(pack_buffer_size)),
        )

        self._max_batches = (
            None if max_batches is None else max(0, int(max_batches))
        )
        if self.streaming:
            # CP-packed streaming: the loader presents a FIXED-length per-epoch
            # view over a never-ending stream. Enforce the pairing (the rest —
            # "infinite sampler must NOT be used without streaming" and
            # "SP degree > 1" — is checked in the wall-x loader-build factory).
            if self.steps_per_epoch is None or self.steps_per_epoch <= 0:
                raise ValueError(
                    "AsyncPackedDataLoader(streaming=True) requires a positive "
                    "steps_per_epoch."
                )
            if not getattr(sampler, "requires_cp_packed_loader", False):
                raise ValueError(
                    "AsyncPackedDataLoader(streaming=True) requires an infinite "
                    "CP-packed sampler (marker requires_cp_packed_loader=True, "
                    "e.g. InfinitePretrainSampler). Got "
                    f"{type(sampler).__name__}. A finite sampler would hit an "
                    "epoch-boundary flush — exactly what streaming removes."
                )
            if self._max_batches is not None:
                raise ValueError(
                    "AsyncPackedDataLoader(streaming=True) is incompatible with "
                    "max_batches (epoch length is steps_per_epoch)."
                )
            # Fixed-length view -> trainer takes the plain fixed-length path.
            self._num_batches_estimate = self.steps_per_epoch
            self.num_batches_is_estimate = False
        else:
            try:
                num_batches_estimate = len(sampler) // max(1, self.batch_size)
            except TypeError:
                num_batches_estimate = None
            self._num_batches_estimate = (
                self._max_batches
                if self._max_batches is not None
                else num_batches_estimate
            )
            self.num_batches_is_estimate = self._max_batches is None

        self._configure_epilogue()
        self._validate_multiprocessing_context()
        self._configure_multiprocessing_runtime()

    def _resolve_pack_cutoff(self, value: Optional[int]) -> int:
        if value is not None:
            return int(value)
        epilogue = getattr(self.dataset, "epilogue", None)
        params = getattr(epilogue, "params", {}) if epilogue is not None else {}
        cutoff = params.get("pack_cutoff")
        if cutoff is None:
            cutoff = params.get("max_seq_length")
        if cutoff is None:
            raise ValueError(
                "AsyncPackedDataLoader requires pack_cutoff, either in "
                "dataset.dataloader.pack_cutoff or epilogue.params.pack_cutoff."
            )
        return int(cutoff)

    def _validate_fixed_pad_cutoff(self) -> None:
        if not self.fixed_pad_to_cutoff:
            return
        if self.pack_cutoff <= 0:
            raise ValueError("AsyncPackedDataLoader requires pack_cutoff > 0.")
        if self.pack_cutoff % self.parallel_degree != 0:
            raise ValueError(
                "AsyncPackedDataLoader fixed padding requires pack_cutoff to be "
                "divisible by parallel_degree so every CP/SP rank receives an "
                "equal shard: "
                f"pack_cutoff={self.pack_cutoff} parallel_degree={self.parallel_degree}"
            )

    def _resolve_pack_multiple_of(self, value: Any) -> int:
        if self.fixed_pad_to_cutoff:
            return 1
        epilogue = getattr(self.dataset, "epilogue", None)
        params = getattr(epilogue, "params", {}) if epilogue is not None else {}
        base = int(params.get("pack_multiple_of", 1) or 1)
        if value is None or value == "epilogue":
            return max(1, base)
        if isinstance(value, str):
            if value == "auto_cp":
                return _lcm(base, self.parallel_degree)
            return int(value)
        return int(value)

    def _configure_epilogue(self) -> None:
        epilogue = getattr(self.dataset, "epilogue", None)
        if epilogue is None:
            raise ValueError("AsyncPackedDataLoader requires dataset.epilogue.")
        epilogue.params["packing"] = True
        epilogue.params["pack_cutoff"] = (
            self.pack_cutoff if self.fixed_pad_to_cutoff else None
        )
        epilogue.params["pack_multiple_of"] = self.pack_multiple_of

        # A wall-x epilogue must already BE the materialize/concat packing
        # variant; this loader validates, it does not promote. The legacy
        # measure-then-reassemble double run re-rolls the stochastic epilogue
        # steps (state_drop_prob / state_augmentation_prob in
        # _prepare_proprioception) between the two runs, so the measured length
        # can differ from the assembled one and the packed row over/underflows
        # pack_cutoff. Selecting the variant is the config's job (the epilogue
        # registry already exposes it as ``wallx_packing``) -- doing it here by
        # mutating an object this loader does not own hid exactly this failure
        # behind a silent fallback for any unrecognised subclass.
        from x2robot_dataset_v2.processors.epilogue.wallx_epilogue import (
            WallxEpilogueProcessor,
        )
        from x2robot_dataset_v2.processors.epilogue.wallx_packing_epilogue import (
            WallxPackingEpilogue,
        )

        if isinstance(epilogue, WallxEpilogueProcessor) and not isinstance(
            epilogue, WallxPackingEpilogue
        ):
            raise ValueError(
                "AsyncPackedDataLoader with a wall-x epilogue requires the "
                "materialize/concat packing variant; got "
                f"{type(epilogue).__name__}. The plain epilogue would be run "
                "twice per bin (measure, then reassemble) and its stochastic "
                "steps re-roll in between, so the measured pack length can "
                "disagree with the assembled one. Set "
                "`epilogue.type: wallx_packing` in the data config."
            )

        # Generic contract for every epilogue family: this loader only supports
        # materialize-once/concat-many. The legacy measure_pack_lengths path is
        # gone, so an epilogue that cannot materialize is rejected up front
        # rather than failing later inside a worker.
        for required in ("materialize_sample", "concat_packed_bin"):
            if not hasattr(epilogue, required):
                raise ValueError(
                    "AsyncPackedDataLoader requires the epilogue to implement "
                    f"{required}(); {type(epilogue).__name__} does not. "
                    "The measure-then-reassemble path has been removed."
                )

        # Route bin assembly through the packing (materialize/concat) variant.
        # collate_fn reads dataset._bin_assembler; a module-level function keeps
        # it picklable into the pack/collate worker subprocesses.
        self.dataset._bin_assembler = _packing_bin_assembler

    def _validate_multiprocessing_context(self) -> None:
        methods = mp.get_all_start_methods()
        if self.multiprocessing_context not in methods:
            raise ValueError(
                "AsyncPackedDataLoader multiprocessing_context must be one of "
                f"{methods}, got {self.multiprocessing_context!r}"
            )

    def _configure_multiprocessing_runtime(self) -> None:
        from x2robot_dataset_v2.common.torch_multiprocessing import (
            configure_torch_multiprocessing_sharing,
        )

        configure_torch_multiprocessing_sharing()

    def __len__(self) -> int:
        if self.streaming:
            return self.steps_per_epoch
        if self._num_batches_estimate is None:
            raise TypeError("AsyncPackedDataLoader length is unknown")
        return self._num_batches_estimate

    def _ensure_engine(self):
        """Create the persistent streaming engine once; reuse across epochs."""
        if self._engine is None:
            if self.packing_backend == "two_stage":
                raise NotImplementedError(
                    "streaming is only implemented for packing_backend='local'"
                )
            from x2robot_dataset_v2.loaders.async_packed_local_loader import (
                _AsyncPackedLocalProcessIterator,
            )

            self._engine = _AsyncPackedLocalProcessIterator(self, streaming=True)
        return self._engine

    def close(self) -> None:
        """Tear down the persistent streaming engine (end of training)."""
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        # Distributed synchronization must not happen while the framework is
        # still deciding whether this rank-local batch exists on every rank.
        # The trainer acknowledges globally accepted batches through
        # commit_packed_batch() instead.
        return self._raw_iter()

    def _raw_iter(self) -> Iterator[Dict[str, Any]]:
        if self.streaming:
            # One long-lived engine; each iter() is a fixed-length per-epoch
            # VIEW that yields steps_per_epoch batches then StopIteration —
            # WITHOUT tearing the engine down (the stream continues).
            from x2robot_dataset_v2.loaders.async_packed_local_loader import (
                _StreamingEpochView,
            )

            return _StreamingEpochView(self._ensure_engine(), self.steps_per_epoch)

        if self.packing_backend == "two_stage":
            from x2robot_dataset_v2.loaders.async_packed_two_stage_loader import (
                _AsyncPackedTwoStageProcessIterator,
            )

            return _AsyncPackedTwoStageProcessIterator(self)

        from x2robot_dataset_v2.loaders.async_packed_local_loader import (
            _AsyncPackedLocalProcessIterator,
        )

        return _AsyncPackedLocalProcessIterator(self)

    def commit_packed_batch(self, batch: Dict[str, Any]) -> None:
        """Acknowledge a packed batch accepted by every distributed rank.

        Frameworks using ``PackBalanceConfig.sync_group`` must call this only
        after their cross-rank have-next/exhaustion agreement succeeds. Keeping
        the collective out of ``__next__`` prevents a rank with another local
        bin from entering the pack-balance group while an exhausted peer enters
        the training group's exhaustion collective.

        The method is an inexpensive no-op when cross-rank target sync is off.
        """
        if (
            self._pack_balance_state.target is None
            or self._pack_balance.sync_group is None
        ):
            return
        self._observe_bin_for_pack_balance(batch)

    def _observe_bin_for_pack_balance(self, batch: Dict[str, Any]) -> None:
        """Accumulate this bin's cost/token; every ``interval`` bins all-reduce
        across DP groups into the shared per-bin target (EMA-smoothed).

        ``commit_packed_batch`` is the public coordination boundary: its caller
        guarantees that every member of the sync group commits the same number
        of globally accepted bins in the same order.
        """
        if not isinstance(batch, dict):
            return
        state = self._pack_balance_state
        state.cost_accum += float(batch.get("_packed_total_cost", 0.0) or 0.0)
        state.tok_accum += int(batch.get("_packed_raw_total_tokens", 0) or 0)
        state.count += 1
        if state.count < self._pack_balance.sync_interval:
            return
        import torch.distributed as dist

        stats = torch.tensor(
            [float(state.cost_accum), float(state.tok_accum)],
            dtype=torch.float64,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, group=self._pack_balance.sync_group)
        g_cost, g_tok = float(stats[0].item()), float(stats[1].item())
        if g_tok > 0.0:
            new_target = (g_cost / g_tok) * float(self.pack_cutoff)
            old = float(state.target.value)
            ema = self._pack_balance.ema
            state.target.value = (
                new_target if old <= 0.0 else ema * new_target + (1.0 - ema) * old
            )
        state.reset_window()

    def state_dict(self) -> dict:
        return {
            "format_version": 2,
            "pack_cutoff": self.pack_cutoff,
            "pack_multiple_of": self.pack_multiple_of,
            "fixed_pad_to_cutoff": self.fixed_pad_to_cutoff,
            "parallel_degree": self.parallel_degree,
            "packing_backend": self.packing_backend,
            "num_batch_workers": self.num_batch_workers,
            "num_sample_workers": self.num_sample_workers,
            "num_pack_workers": self.num_pack_workers,
            "pack_when_ready": self.pack_when_ready,
            "pack_buffer_size": self.pack_buffer_size,
            "buffer_capacity_samples": self.buffer_capacity_samples,
            "index_lease_size": self.index_lease_size,
            "index_queue_size": self.index_queue_size,
            "candidate_queue_size": self.candidate_queue_size,
            "multiprocessing_context": self.multiprocessing_context,
            "sample_stats_interval": self.sample_stats_interval,
            "pack_stats_interval": self.pack_stats_interval,
            "worker_num_threads": self.worker_num_threads,
        }

    def _process_config(self) -> _ProcessConfig:
        return _ProcessConfig(
            pack_cutoff=self.pack_cutoff,
            allow_oversize_single=self.allow_oversize_single,
            pack_when_ready=self.pack_when_ready,
            pack_buffer_size=self.pack_buffer_size,
            buffer_capacity_samples=self.buffer_capacity_samples,
            flush_min_fill_ratio=self.flush_min_fill_ratio,
            index_lease_size=self.index_lease_size,
            sample_stats_interval=self.sample_stats_interval,
            pack_stats_interval=self.pack_stats_interval,
            worker_num_threads=self.worker_num_threads,
            # Hand-picked on purpose: this crosses the process boundary, and
            # PackBalanceConfig.sync_group (a gloo PG) must NOT be sent to workers.
            cost_model_name=self._pack_balance.cost_model,
            cost_model_kwargs=self._pack_balance.cost_model_kwargs,
            pack_balance_target=self._pack_balance_state.target,
        )


class _MainProcessIndexDispatcher:
    """Own sampler iteration and feed bounded index queues from the iterator."""

    def __init__(
        self,
        *,
        sampler: Iterable[int],
        index_lease_size: int,
        index_queues: Sequence[Any],
        done_event: Any,
    ) -> None:
        self._sampler_iter = iter(sampler)
        self._index_lease_size = max(1, int(index_lease_size))
        self._index_queues = list(index_queues)
        self._done_event = done_event
        self._next_queue_id = 0
        self._lease_id = 0
        self._base_order = 0
        self._pending_lease: Optional[_IndexLease] = None
        self._sampler_exhausted = False
        self._sentinel_sent = [False for _ in self._index_queues]

    @property
    def done(self) -> bool:
        return self._sampler_exhausted and all(self._sentinel_sent)

    def try_put(self, max_leases: int) -> None:
        if self._done_event.is_set() or not self._index_queues:
            return
        max_leases = max(1, int(max_leases))
        leases_put = 0
        while leases_put < max_leases and not self._done_event.is_set():
            if self._sampler_exhausted:
                self._try_put_sentinels()
                return
            if self._pending_lease is None:
                self._pending_lease = self._next_lease()
                if self._pending_lease is None:
                    self._sampler_exhausted = True
                    self._try_put_sentinels()
                    return
            if not self._try_put_pending_lease():
                return
            leases_put += 1

    def _next_lease(self) -> Optional[_IndexLease]:
        indices: List[int] = []
        while len(indices) < self._index_lease_size:
            try:
                indices.append(int(next(self._sampler_iter)))
            except StopIteration:
                break
        if not indices:
            return None
        lease = _IndexLease(
            lease_id=self._lease_id,
            base_order=self._base_order,
            tagged_indices=indices,
        )
        self._lease_id += 1
        self._base_order += len(indices)
        return lease

    def _try_put_pending_lease(self) -> bool:
        if self._pending_lease is None:
            return True
        num_queues = len(self._index_queues)
        for offset in range(num_queues):
            queue_id = (self._next_queue_id + offset) % num_queues
            try:
                self._index_queues[queue_id].put_nowait(self._pending_lease)
            except queue.Full:
                continue
            self._pending_lease = None
            self._next_queue_id = (queue_id + 1) % num_queues
            return True
        return False

    def _try_put_sentinels(self) -> None:
        for queue_id, sent in enumerate(self._sentinel_sent):
            if sent:
                continue
            try:
                self._index_queues[queue_id].put_nowait(None)
            except queue.Full:
                continue
            self._sentinel_sent[queue_id] = True


def _put_candidate(candidate_queue: Any, item: Any, done_event: Any) -> bool:
    while not done_event.is_set():
        try:
            candidate_queue.put(item, timeout=0.2)
            return True
        except queue.Full:
            continue
    return False


def _configure_worker_runtime(cfg: _ProcessConfig) -> None:
    num_threads = int(getattr(cfg, "worker_num_threads", 0) or 0)
    if num_threads > 0:
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ.setdefault(name, str(num_threads))
        try:
            torch.set_num_threads(num_threads)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass

    # HuggingFace fast tokenizers can create a Rayon pool per process. Disable
    # that pool inside data workers; parallelism already comes from processes.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        import cv2  # type: ignore

        cv2.setNumThreads(0)
    except Exception:
        pass


def _load_candidate(
    dataset: Any,
    tagged_idx: int,
    order: int,
    *,
    pack_cutoff: int,
    allow_oversize_single: bool,
) -> Optional[_Candidate]:
    total_t0 = time.perf_counter()
    get_t0 = total_t0
    sample = dataset[tagged_idx]
    get_s = time.perf_counter() - get_t0
    if isinstance(sample, _BadSample):
        return None
    measure_t0 = time.perf_counter()
    length = _measure_sample_len(dataset, sample)
    measure_s = time.perf_counter() - measure_t0
    if length <= 0:
        return None
    if length > pack_cutoff and not allow_oversize_single:
        raise ValueError(
            "AsyncPackedDataLoader candidate exceeds pack_cutoff: "
            f"tagged_idx={tagged_idx} token_len={length} "
            f"pack_cutoff={pack_cutoff}"
        )
    return _Candidate(
        order=int(order),
        tagged_idx=int(tagged_idx),
        sample=sample,
        token_len=int(length),
        timings={
            "dataset_get_s": float(get_s),
            "measure_s": float(measure_s),
            "total_s": float(time.perf_counter() - total_t0),
        },
    )


def _measure_sample_len(dataset: Any, sample: Dict[str, Any]) -> int:
    collated = _collate_nested([sample])
    _attach_compact_key_indices(collated, [sample])
    epilogue = dataset.epilogue
    # Materialize/concat packing: finalize the sample ONCE now (stochastic steps
    # baked in) and stash the dict on the sample so collate_fn can concatenate it
    # without re-running the epilogue. token_len is exact and matches assembly.
    materialized = epilogue.materialize_sample(collated)
    sample["_materialized"] = materialized
    return int(materialized["token_len"])


def _attach_pack_stats(
    batch: Dict[str, Any],
    selected: List[_Candidate],
    *,
    buffer_size_before_select: Optional[int] = None,
    buffer_size_after_select: Optional[int] = None,
    buffer_raw_tokens_before_select: Optional[int] = None,
    buffer_raw_tokens_after_select: Optional[int] = None,
    input_exhausted: Optional[bool] = None,
) -> None:
    raw_total = int(sum(c.token_len for c in selected))
    measured_lens = [int(c.token_len) for c in selected]
    _assert_pack_lengths_match(batch, measured_lens)
    padded_total = None
    input_ids = batch.get("input_ids") if isinstance(batch, dict) else None
    if torch.is_tensor(input_ids) and input_ids.ndim >= 2:
        padded_total = int(input_ids.shape[1])

    batch["_packed_sample_count"] = int(len(selected))
    batch["_packed_token_lens"] = measured_lens
    batch["_packed_tagged_indices"] = [int(c.tagged_idx) for c in selected]
    batch["_packed_raw_total_tokens"] = raw_total
    # bin's total CostModel cost (>=0 once selection computed it) -> the main
    # process' balance sync averages this across DP groups into the shared target.
    batch["_packed_total_cost"] = float(sum(max(0.0, c.cost) for c in selected))
    if buffer_size_before_select is not None:
        batch["_packed_buffer_size_before_select"] = int(buffer_size_before_select)
    if buffer_size_after_select is not None:
        batch["_packed_buffer_size_after_select"] = int(buffer_size_after_select)
    if buffer_raw_tokens_before_select is not None:
        batch["_packed_buffer_raw_tokens_before_select"] = int(
            buffer_raw_tokens_before_select
        )
    if buffer_raw_tokens_after_select is not None:
        batch["_packed_buffer_raw_tokens_after_select"] = int(
            buffer_raw_tokens_after_select
        )
    if input_exhausted is not None:
        batch["_packed_input_exhausted"] = bool(input_exhausted)
    if padded_total is not None:
        batch["_packed_padded_total_tokens"] = padded_total
        batch["_packed_fill_ratio"] = (
            float(raw_total) / float(padded_total) if padded_total > 0 else 0.0
        )


def _assert_pack_lengths_match(
    batch: Dict[str, Any],
    measured_lens: List[int],
) -> None:
    actual_lens = _extract_pack_seq_lens(batch)
    if actual_lens is None:
        return
    if actual_lens != measured_lens:
        raise RuntimeError(
            "AsyncPackedDataLoader measured lengths drifted before final "
            "collate. This usually means a length-affecting stochastic "
            "epilogue transform is enabled. "
            f"measured={measured_lens} actual={actual_lens}"
        )


def _extract_pack_seq_lens(batch: Dict[str, Any]) -> Optional[List[int]]:
    candidates: List[Any] = []
    positional_masks = batch.get("positional_masks") if isinstance(batch, dict) else None
    if isinstance(positional_masks, dict):
        candidates.append(positional_masks.get("pack_seq_lens"))
    if isinstance(batch, dict):
        candidates.append(batch.get("pack_seq_lens"))

    for value in candidates:
        if value is None:
            continue
        if torch.is_tensor(value):
            value = value.detach().cpu().tolist()
        if (
            isinstance(value, (list, tuple))
            and len(value) == 1
            and isinstance(value[0], (list, tuple))
        ):
            return [int(v) for v in value[0]]
        if isinstance(value, (list, tuple)) and all(
            isinstance(v, (int, float)) for v in value
        ):
            return [int(v) for v in value]
    return None


def _buffer_raw_tokens(buffer: Sequence[_Candidate]) -> int:
    return int(sum(int(c.token_len) for c in buffer))


_COST_MODEL_CACHE: Dict[Any, Any] = {}


def _cost_model_for(cfg: _ProcessConfig):
    """Instantiate (and cache per worker process) the configured CostModel."""
    key = (cfg.cost_model_name, tuple(sorted((cfg.cost_model_kwargs or {}).items())))
    cm = _COST_MODEL_CACHE.get(key)
    if cm is None:
        cm = get_cost_model(cfg.cost_model_name, **(cfg.cost_model_kwargs or {}))
        _COST_MODEL_CACHE[key] = cm
    return cm


def _candidate_cost(cand: _Candidate, cost_model) -> float:
    """Per-sample cost from the materialized ``_cost_features`` (cached on cand).

    Falls back to token_len (uniform-equivalent) for epilogues that don't emit
    cost features, so a mixed/legacy pipeline stays padding-min.
    """
    if cand.cost >= 0.0:
        return cand.cost
    mat = cand.sample.get("_materialized") if isinstance(cand.sample, dict) else None
    feat = (mat or {}).get("_cost_features") if isinstance(mat, dict) else None
    if not feat:
        feat = {"token_len": cand.token_len, "len": cand.token_len}
    cand.cost = float(cost_model.cost(feat))
    return cand.cost


def _select_positions(
    buffer: Sequence[_Candidate],
    cfg: _ProcessConfig,
) -> List[int]:
    """Greedily fill a bin to ~cutoff while keeping its cost/token near the buffer
    (or globally-synced) average -- "rho-matching" load balancing.

    With ``cost_model="uniform"`` this is byte-identical to the padding-min
    "biggest-token-first" greedy: cost == token_len makes proj_rho == rho* == 1
    for every candidate, so the balance term is a constant tie and selection falls
    through to (token_len, -order) exactly as before.
    """
    cutoff = int(cfg.pack_cutoff)
    if not buffer:
        return []

    cost_model = _cost_model_for(cfg)
    for cand in buffer:
        _candidate_cost(cand, cost_model)

    # rho* = target cost-per-token. Prefer the globally-synced per-bin target
    # (shared across DP groups) when set; else the local buffer average.
    shared = cfg.pack_balance_target
    shared_val = float(shared.value) if shared is not None else 0.0
    if shared_val > 0.0:
        rho_star = shared_val / cutoff
    else:
        buf_tok = sum(int(c.token_len) for c in buffer)
        buf_cost = sum(float(c.cost) for c in buffer)
        rho_star = (buf_cost / buf_tok) if buf_tok > 0 else 0.0

    selected_positions: List[int] = []
    selected_set: set = set()
    total = 0
    total_cost = 0.0
    while True:
        remaining = cutoff - total
        best_pos = None
        best_key = None
        for pos, cand in enumerate(buffer):
            if pos in selected_set:
                continue
            fits = cand.token_len <= remaining or not selected_positions
            if not fits:
                continue
            proj_rho = (total_cost + cand.cost) / (total + cand.token_len)
            # primary: keep bin intensity near rho* (balance); secondary: bigger
            # fill (padding-min); tertiary: earlier order (stable legacy tie-break)
            key = (-abs(proj_rho - rho_star), cand.token_len, -cand.order)
            if best_key is None or key > best_key:
                best_key = key
                best_pos = pos
        if best_pos is None:
            break
        selected_positions.append(best_pos)
        selected_set.add(best_pos)
        total += int(buffer[best_pos].token_len)
        total_cost += float(buffer[best_pos].cost)
        if total >= cutoff * cfg.flush_min_fill_ratio:
            break
        if total >= cutoff:
            break

    return selected_positions


def _selected_raw_tokens(
    buffer: Sequence[_Candidate],
    positions: Sequence[int],
) -> int:
    return int(sum(int(buffer[pos].token_len) for pos in positions))


def _buffer_ready_to_pack(
    buffer: Sequence[_Candidate],
    cfg: _ProcessConfig,
    *,
    input_exhausted: bool,
) -> bool:
    if not buffer:
        return False
    if input_exhausted:
        return True

    positions = _select_positions(buffer, cfg)
    if cfg.pack_when_ready and positions:
        selected_total = _selected_raw_tokens(buffer, positions)
        if selected_total >= int(cfg.pack_cutoff) * float(cfg.flush_min_fill_ratio):
            return True

    # If the target fill cannot be reached from the current candidate mix,
    # fall back to the configured high-water mark to preserve epoch progress.
    return len(buffer) >= int(cfg.pack_buffer_size)


def _pop_selected_batch(
    buffer: List[_Candidate],
    cfg: _ProcessConfig,
) -> List[_Candidate]:
    selected_positions = _select_positions(buffer, cfg)
    if not selected_positions:
        return []

    selected = [buffer[pos] for pos in selected_positions]
    for pos in sorted(selected_positions, reverse=True):
        del buffer[pos]
    selected.sort(key=lambda c: c.order)
    return selected


__all__ = ["AsyncPackedDataLoader"]
