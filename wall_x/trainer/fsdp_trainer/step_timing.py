"""Sample rank-local wall/CUDA-stream timings without synchronizing ranks/GPUs.

CUDA elapsed times include stream stalls and host submission gaps, not just
kernel execution. Prefetch spans overlap training and must not be summed with
the top-level phases. Background submissions retain their originating frame.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import threading
import time
from collections import deque

import torch


class StepTiming:
    def __init__(self, *, every=0, first=3, device="cpu", rank=0, local_rank=0,
                 world_size=1, logger=None):
        self.every = max(0, int(every))
        self.first = max(0, int(first))
        self.device = torch.device(device)
        self.cuda = self.every > 0 and self.device.type == "cuda"
        self.logger = logger
        self.identity = dict(host=socket.gethostname(), pid=os.getpid(), rank=rank,
                             local_rank=local_rank, world_size=world_size,
                             node_rank=os.environ.get("NODE_RANK"))
        self.current = None
        self.pending = deque()
        self.startup_steps = 0
        self.lock = threading.Lock()

    def _event(self):
        if not self.cuda:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def begin(self, step, micro_step=0):
        if not self.every:
            return
        self.poll()
        # A scalar previous step is enough; do not retain a 50k-step set.
        if getattr(self, "last_step", None) != step:
            self.startup_steps += 1
            self.last_step = step
        self.current = None
        if self.startup_steps > self.first and step % self.every:
            return
        self.current = dict(step=int(step), micro_step=int(micro_step),
                            started_unix_s=time.time(), start=time.perf_counter(),
                            wall_s={}, span_counts={}, spans=[], open=0, phase=None)
        self.mark("next_batch")

    def mark(self, name):
        frame = self.current
        if frame is None:
            return
        now, event = time.perf_counter(), self._event()
        prior = frame["phase"]
        if prior is not None:
            key, start, begin = prior
            frame["wall_s"][key] = frame["wall_s"].get(key, 0.0) + now - start
            if begin is not None:
                frame["spans"].append((key, begin, event))
        frame["phase"] = (name, now, event) if name is not None else None

    def capture(self):
        return self.current

    @contextlib.contextmanager
    def span(self, name, frame, *, cuda=False):
        if frame is None:
            yield
            return
        with self.lock:
            frame["open"] += 1
        start, begin = time.perf_counter(), self._event() if cuda else None
        try:
            yield
        finally:
            end = self._event() if cuda else None
            elapsed = time.perf_counter() - start
            with self.lock:
                frame["wall_s"][name] = frame["wall_s"].get(name, 0.0) + elapsed
                frame["span_counts"][name] = frame["span_counts"].get(name, 0) + 1
                if begin is not None:
                    frame["spans"].append((name, begin, end))
                frame["open"] -= 1

    def finish(self, outcome="trained"):
        frame = self.current
        if frame is None:
            return
        self.mark(None)
        frame["total_wall_s"] = time.perf_counter() - frame["start"]
        frame["outcome"] = outcome
        self.current = None
        self.pending.append(frame)
        self.poll()

    def poll(self):
        # query(), never synchronize(): read completed events on later steps.
        with self.lock:
            while self.pending:
                frame = self.pending[0]
                if frame["open"]:
                    break
                ready = all(end.query() for _, _, end in frame["spans"])
                if not ready and len(self.pending) < 32:
                    break
                self.pending.popleft()
                stream_ms = {}
                if ready:
                    for name, begin, end in frame["spans"]:
                        stream_ms[name] = stream_ms.get(name, 0.0) + begin.elapsed_time(end)
                payload = dict(self.identity, step=frame["step"], micro_step=frame["micro_step"],
                               started_unix_s=frame["started_unix_s"], outcome=frame["outcome"],
                               total_wall_s=round(frame["total_wall_s"], 6),
                               wall_s={k: round(v, 6) for k, v in frame["wall_s"].items()},
                               span_counts=dict(frame["span_counts"]),
                               cuda_stream_ms={k: round(v, 3) for k, v in stream_ms.items()},
                               cuda_ready=ready)
                line = "[StepTiming] " + json.dumps(payload, sort_keys=True)
                if self.logger is not None:
                    self.logger.info(line)
                # DistributedLogger's stdout is global-rank-0-only. Also show
                # one line per sampled microstep on every other node terminal.
                if self.identity["local_rank"] == 0 and self.identity["rank"] != 0:
                    print(line, flush=True)

    def iterate(self, iterable, progress):
        if not self.every:
            yield from iterable
            return
        iterator = None
        while True:
            self.begin(*progress())
            try:
                if iterator is None:
                    iterator = iter(iterable)
                batch = next(iterator)
            except StopIteration:
                self.finish("exhausted")
                return
            self.mark("batch_guard")
            yield batch
            self.finish()
