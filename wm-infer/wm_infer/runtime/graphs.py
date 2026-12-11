"""Bounded CUDA graphs with fresh inputs and independently owned outputs.

Factories bind static tensor storage, then return a deterministic, capture-safe
forward. Callers include non-tensor model state in the tag or clear the cache
when it changes. Graphs never own semantic history between requests.
"""

from collections import Counter, OrderedDict
from threading import Lock, get_ident

import torch
from torch.utils._pytree import tree_flatten, tree_map

from .tensors import own, refresh, signature


def _clone(tree):
    return tree_map(
        lambda item: item.clone() if isinstance(item, torch.Tensor) else item, tree
    )


def _cuda_inputs(inputs):
    leaves, _ = tree_flatten(inputs)
    tensors = [item for item in leaves if isinstance(item, torch.Tensor)]
    if (
        torch.is_grad_enabled()
        or not tensors
        or any(not item.is_cuda for item in tensors)
    ):
        raise ValueError("Graph requires no_grad and CUDA tensors")
    device = tensors[0].device
    if any(item.device != device for item in tensors):
        raise ValueError("Graph tensors must share one device")
    return device


class CapturedGraph:
    def __init__(self, inputs, factory, *, batch_copy=True, priority=0):
        device = _cuda_inputs(inputs)
        self.inputs = own(inputs)
        self.batch_copy = batch_copy
        forward = factory(self.inputs)
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device, priority=priority)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                reference = forward()
            reference = _clone(reference)
        current.wait_stream(stream)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = forward()
        current.wait_stream(stream)
        self.graph.replay()
        current.synchronize()
        expected, expected_spec = tree_flatten(reference)
        actual, actual_spec = tree_flatten(self.outputs)
        if expected_spec != actual_spec or not all(
            torch.equal(left, right)
            if isinstance(left, torch.Tensor)
            else left == right
            for left, right in zip(expected, actual)
        ):
            self.graph.reset()
            raise RuntimeError("Graph eager/replay numerical mismatch")

    def run(self, inputs, *, clone_output=True):
        refresh(self.inputs, inputs, batched=self.batch_copy)
        self.graph.replay()
        return _clone(self.outputs) if clone_output else self.outputs


class GraphCache:
    def __init__(self, max_entries=2, *, batch_copy=True):
        if max_entries < 1:
            raise ValueError("Graph capacity must be positive")
        self.capacity, self.batch_copy = max_entries, batch_copy
        self.entries, self.stats = OrderedDict(), Counter()
        self.lock, self.thread = Lock(), None

    def run(self, tag, factory, inputs, *, capture_priority=0, clone_output=True):
        _cuda_inputs(inputs)  # Training cannot reuse a captured inference graph.
        if self.thread not in (None, get_ident()) or not self.lock.acquire(
            blocking=False
        ):
            raise RuntimeError(
                "Graph cache requires one non-reentrant inference worker"
            )
        self.thread = get_ident()
        try:
            key = (tag, signature(inputs), capture_priority)
            if key not in self.entries:
                if len(self.entries) == self.capacity:
                    _, old = self.entries.popitem(last=False)
                    old.graph.reset()
                    self.stats["evictions"] += 1
                self.entries[key] = CapturedGraph(
                    inputs, factory, batch_copy=self.batch_copy, priority=capture_priority
                )
                self.stats["captures"] += 1
            self.entries.move_to_end(key)
            result = self.entries[key].run(inputs, clone_output=clone_output)
            self.stats["replays"] += 1
            return result
        finally:
            self.lock.release()

    def clear(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Cannot clear a running graph cache")
        try:
            for entry in self.entries.values():
                entry.graph.reset()
            self.entries.clear()
            self.thread = None
        finally:
            self.lock.release()

    def metadata(self):
        return {
            "entries": len(self.entries),
            "capacity": self.capacity,
            "stats": dict(self.stats),
        }
