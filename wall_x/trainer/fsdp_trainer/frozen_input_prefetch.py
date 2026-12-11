"""One-batch-ahead prefetch of the frozen half of a training step.

The MoT step's input build -- camera mosaic, the three WAN VAE encodes
(main window, history frames, chunk obs), the T5 prompt encode and the
RoPE position bookkeeping (``wall_x.model.vga.mot.build_training_inputs``)
-- depends on the batch and on FROZEN modules only, never on a trainable
parameter, so it need not sit on the critical path. This wrapper takes it
off: while the main CUDA stream runs step ``i``'s forward/backward,
a side stream moves batch ``i+1`` to the device and builds its inputs;
``__next__`` hands the trainer batch ``i+1`` with the built inputs attached
under ``PREFETCHED_INPUTS_KEY`` after making the main stream wait on the
side stream's completion event.

What this deliberately does NOT touch:

- Anything that reads a trainable parameter (the history K/V prefix, the
  towers): running those ahead would use the previous step's weights.
- The order batches are delivered in, and the dataset's consumed-sample
  accounting: the trainer counts a batch as consumed only after it has
  trained on it (``pending_dataset_samples`` -> ``_advance_dataset``), so a
  batch that was prefetched but not yet trained when a checkpoint is saved
  is simply fetched again after resume -- the same situation the
  DataLoader's own ``prefetch_factor`` batches are always in.
- Numerics: the build runs under the trainer's own autocast context and
  ``torch.no_grad()`` (the encoders are frozen; nothing here ever carried a
  grad_fn), on the same device, so the tensors are the ones the in-line
  build would have produced. Stream order changes only allocation timing.

With asynchronous=True, deterministic encoding is submitted on a background
host thread; prepare_fn must draw any random masks on the training thread.
defer_until_backward prepares that batch at the same time but waits for
start_encoding() after forward before submitting the frozen GPU work.
The legacy synchronous submission remains available for comparisons. Call
close() when stopping early, and synchronize() before reusing frozen modules
for preview or saving state.

Every rank prefetches its own batch on its own side stream; there is no
cross-rank communication in here, so multi-node training is unaffected --
the FSDP2/NCCL streams, the main compute stream and this side stream simply
run concurrently. Memory: one extra batch on the device (its raw frames
plus the built latents) and the encoders' transient activations, which
overlap the step's own peak instead of preceding it.
"""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Optional

import torch

from wall_x.trainer.fsdp_trainer.batch_guard import is_all_bad_batch
from wall_x.trainer.utils.data import move_batch_to_device
from wall_x.utils.profile_zones import zone, Z

#: Key under which the prefetcher attaches the built model inputs to the
#: batch dict it yields. ``ModelAdapter.forward`` pops it and passes the
#: value as the model's ``inputs=`` (skipping the in-line build).
PREFETCHED_INPUTS_KEY = "_prefetched_model_inputs"


def _map_tensors(obj: Any, fn: Callable[[torch.Tensor], Any]) -> None:
    """Apply ``fn`` to every tensor in a dict/list/tuple tree (for side
    effects such as ``record_stream``); returns nothing."""
    if isinstance(obj, torch.Tensor):
        fn(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            _map_tensors(value, fn)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _map_tensors(value, fn)


class FrozenInputPrefetcher:
    """Iterate ``iterable`` (a DataLoader) one batch ahead, building each
    batch's frozen model inputs on a side CUDA stream.

    ``encode_fn(device_batch) -> inputs``: the frozen input build (e.g.
    ``WanTrainingModule.mot_forward_preprocess``). ``context_fn()`` returns
    the context the build must run under (the trainer's autocast context);
    ``torch.no_grad()`` is always added. ``device`` is the CUDA device the
    trainer runs on.

    The yielded object is the device-side batch dict (a rebuilt copy, the
    DataLoader's CPU batch is not mutated) with ``PREFETCHED_INPUTS_KEY``
    added. Tensors were allocated on the side stream; ``__next__`` records
    them on the main stream so the caching allocator will not hand their
    memory back to the side stream while the main stream still reads it.
    """

    def __init__(
        self,
        iterable: Iterable[Any],
        *,
        device: torch.device,
        encode_fn: Callable[[Any], Any],
        context_fn: Optional[Callable[[], Any]] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        asynchronous: bool = False,
        prepare_fn: Optional[Callable[[Any], Any]] = None,
        defer_until_backward: bool = False,
        timing=None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("FrozenInputPrefetcher requires CUDA")
        self._device = torch.device(device)
        if self._device.type != "cuda":
            raise ValueError(
                f"FrozenInputPrefetcher requires a CUDA device, got {device}"
            )
        if defer_until_backward and not asynchronous:
            raise ValueError("deferred frozen encoding requires asynchronous=True")
        self._timing = timing
        self._iterator = iter(iterable)
        self._defer_until_backward = defer_until_backward
        self._queued = None
        self._encode_fn = encode_fn
        self._prepare_fn = prepare_fn
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="frozen-input")
            if asynchronous else None
        )
        self._future = None
        self._closed = False
        self._context_fn = context_fn or contextlib.nullcontext
        self._stream = torch.cuda.Stream(device=self._device)
        self._pending: Optional[tuple] = None
        self._exhausted = False
        # The CPU batch handed out one call ago: kept one extra step so its
        # pinned buffers outlive every async copy that read them.
        self._retired_cpu_batch: Any = None
        self.num_prefetched = 0
        if log_fn is not None:
            log_fn(
                "[FrozenInputPrefetch] enabled: frozen input build runs one batch "
                f"ahead on a side stream of {self._device}; "
                f"background_submit={asynchronous}; after_forward={defer_until_backward}"
            )

    def __iter__(self):
        return self

    def _launch(self) -> Optional[tuple]:
        """Fetch the next CPU batch and enqueue its device move + frozen
        build on the side stream. Returns ``None`` when the loader is done."""
        if self._exhausted:
            return None
        try:
            frame = self._timing.capture() if self._timing is not None else None
            with self._timing.span("prefetch_loader_wait", frame) if self._timing is not None else contextlib.nullcontext():
                cpu_batch = next(self._iterator)
        except StopIteration:
            self._exhausted = True
            return None
        ready = None
        if self._prepare_fn is not None and not is_all_bad_batch(cpu_batch):
            cpu_batch = self._prepare_fn(cpu_batch)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self._device))
        return self._encode(cpu_batch, ready, frame)

    def _encode(self, cpu_batch, ready_event=None, timing_frame=None) -> tuple:
        # CUDA/autocast/grad contexts are thread-local. The submitter records
        # readiness for any device tensors produced by prepare_fn (e.g. masks).
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream), zone(Z.FROZEN_INPUT_BUILD):
            if ready_event is not None:
                self._stream.wait_event(ready_event)
            _map_tensors(cpu_batch, lambda t: t.record_stream(self._stream) if t.is_cuda else None)
            with self._timing.span("prefetch_h2d", timing_frame, cuda=True) if self._timing is not None else contextlib.nullcontext():
                device_batch = move_batch_to_device(
                    cpu_batch, self._device, non_blocking=True
                )
            inputs = None
            if not is_all_bad_batch(cpu_batch):
                with torch.no_grad(), self._context_fn():
                    with self._timing.span("prefetch_frozen_build", timing_frame, cuda=True) if self._timing is not None else contextlib.nullcontext():
                        inputs = self._encode_fn(device_batch)
            event = torch.cuda.Event()
            event.record(self._stream)
        if not is_all_bad_batch(cpu_batch):
            self.num_prefetched += 1
        return (cpu_batch, device_batch, inputs, event)

    def _submit(self, *, defer=False):
        if self._queued is not None:
            self.start_encoding()
            return
        if self._exhausted or self._closed:
            return
        try:
            frame = self._timing.capture() if self._timing is not None else None
            with self._timing.span("prefetch_loader_wait", frame) if self._timing is not None else contextlib.nullcontext():
                cpu_batch = next(self._iterator)
        except StopIteration:
            self._exhausted = True
            return
        # Fetch and all random decisions stay on the training thread, in the
        # same order as synchronous prefetch. Only deterministic frozen encode
        # runs in the worker; never use global RNG state from that worker.
        if self._prepare_fn is not None and not is_all_bad_batch(cpu_batch):
            cpu_batch = self._prepare_fn(cpu_batch)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self._device))
        if frame is not None:
            with self._timing.lock:
                frame["open"] += 1
        self._queued = (cpu_batch, ready, frame)
        if not defer:
            self.start_encoding()

    def start_encoding(self):
        """Submit the prepared next batch, optionally after the current forward.

        Fetch and RNG preparation still happen in __next__, preserving their
        ordering. Delaying only deterministic encoding avoids competing with
        the Python-heavy forward; backward can overlap the frozen GPU work.
        """
        if self._queued is not None:
            cpu_batch, ready, frame = self._queued
            self._queued = None

            def encode_reserved():
                try:
                    return self._encode(cpu_batch, ready, frame)
                finally:
                    if frame is not None:
                        with self._timing.lock:
                            frame["open"] -= 1

            self._future = self._executor.submit(encode_reserved)

    def synchronize(self):
        """Quiesce the frozen modules before preview/checkpoint reuses them."""
        self.start_encoding()
        if self._future is not None:
            self._future.result()[3].synchronize()
        if self._pending is not None:
            self._pending[3].synchronize()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.synchronize()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            self._future = None
            self._queued = None
            self._pending = None
            self._retired_cpu_batch = None

    def __next__(self):
        if self._closed:
            raise StopIteration
        if self._executor is not None:
            if self._future is None:
                self._submit()
            if self._future is None:
                self.close()
                raise StopIteration
            self._pending = self._future.result()
            self._future = None
        if self._pending is None:
            # First batch (or nothing in flight): build it now, no overlap.
            self._pending = self._launch()
        if self._pending is None:
            raise StopIteration
        cpu_batch, device_batch, inputs, event = self._pending
        self._pending = None
        main_stream = torch.cuda.current_stream(self._device)
        main_stream.wait_event(event)
        _map_tensors(device_batch, lambda t: t.record_stream(main_stream))
        _map_tensors(inputs, lambda t: t.record_stream(main_stream))
        if not isinstance(device_batch, dict):
            raise TypeError(
                "FrozenInputPrefetcher expects dict batches, got "
                f"{type(device_batch).__name__}"
            )
        if not is_all_bad_batch(device_batch):
            device_batch[PREFETCHED_INPUTS_KEY] = inputs
        self._retired_cpu_batch = cpu_batch
        # Now overlap: the NEXT batch's build runs while the caller trains
        # on this one.
        if self._executor is not None:
            self._submit(defer=self._defer_until_backward)
        else:
            self._pending = self._launch()
        return device_batch


__all__ = ["FrozenInputPrefetcher", "PREFETCHED_INPUTS_KEY"]
