"""Exact, fixed-shape CUDA Graph replay for VGA inference."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch


def _tensor_signature(tensor):
    return (
        tuple(tensor.shape),
        tensor.dtype,
        tensor.device,
        tuple(tensor.stride()),
    )


def _tree_signature(value):
    if isinstance(value, torch.Tensor):
        return ("tensor", _tensor_signature(value))
    if isinstance(value, tuple):
        return ("tuple", tuple(_tree_signature(item) for item in value))
    raise TypeError(f"CUDA Graph values must be tensors or tuples, got {type(value)}")


def _clone_tree(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    return tuple(_clone_tree(item) for item in value)


def _copy_tree(destination, source):
    if isinstance(destination, torch.Tensor):
        destination.copy_(source)
        return
    for destination_item, source_item in zip(destination, source, strict=True):
        _copy_tree(destination_item, source_item)


def _equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    return all(
        _equal_tree(left_item, right_item)
        for left_item, right_item in zip(left, right, strict=True)
    )


def _max_abs_diff(left, right):
    if isinstance(left, torch.Tensor):
        if left.numel() == 0:
            return 0.0
        return float((left.float() - right.float()).abs().max())
    return max(
        (
            _max_abs_diff(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        ),
        default=0.0,
    )


@dataclass
class _GraphEntry:
    graph: torch.cuda.CUDAGraph
    inputs: tuple
    output: object

    def reset(self):
        reset = getattr(self.graph, "reset", None)
        if reset is not None:
            reset()


class ExactCudaGraph:
    """Capture a tensor-only callable and reject any non-identical replay."""

    def __init__(self, function, *, name, max_entries=2, log_fn=None):
        if not callable(function):
            raise TypeError("CUDA Graph function must be callable")
        if not isinstance(name, str) or not name:
            raise ValueError("CUDA Graph name must be a non-empty string")
        if isinstance(max_entries, bool) or not isinstance(max_entries, int):
            raise TypeError("CUDA Graph max_entries must be an integer")
        if max_entries < 1:
            raise ValueError("CUDA Graph max_entries must be positive")
        self.function = function
        self.name = name
        self.max_entries = max_entries
        self.log_fn = log_fn
        self._entries = OrderedDict()
        self._failures = {}
        self.captures = 0
        self.replays = 0

    def _log(self, message, *args):
        if self.log_fn is not None:
            self.log_fn(message, *args)

    @staticmethod
    def _validate_inputs(inputs):
        signature = _tree_signature(inputs)
        tensors = []

        def collect(value):
            if isinstance(value, torch.Tensor):
                tensors.append(value)
            else:
                for item in value:
                    collect(item)

        collect(inputs)
        if not tensors:
            raise ValueError("CUDA Graph requires at least one tensor input")
        if any(tensor.device.type != "cuda" for tensor in tensors):
            raise ValueError("CUDA Graph inputs must all be CUDA tensors")
        devices = {tensor.device for tensor in tensors}
        if len(devices) != 1:
            raise ValueError("CUDA Graph inputs must be on one CUDA device")
        return signature, tensors[0].device

    def _capture(self, key, inputs, reference, device):
        static_inputs = _clone_tree(inputs)
        current = torch.cuda.current_stream(device)
        warmup_stream = torch.cuda.Stream(device=device)
        warmup_stream.wait_stream(current)
        with torch.cuda.stream(warmup_stream):
            self.function(*static_inputs)
        current.wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_output = self.function(*static_inputs)
        _tree_signature(static_output)

        graph.replay()
        current.synchronize()
        if not _equal_tree(reference, static_output):
            difference = _max_abs_diff(reference, static_output)
            graph.reset()
            reason = f"precision guard failed (max_abs_diff={difference:.9g})"
            self._failures[key] = reason
            self._log("%s disabled: %s", self.name, reason)
            return None

        while len(self._entries) >= self.max_entries:
            _, removed = self._entries.popitem(last=False)
            removed.reset()
        entry = _GraphEntry(graph=graph, inputs=static_inputs, output=static_output)
        self._entries[key] = entry
        self.captures += 1
        self._log("%s captured with exact eager parity", self.name)
        return entry

    def __call__(self, *inputs):
        signature, device = self._validate_inputs(inputs)
        key = signature
        if key in self._failures:
            return self.function(*inputs)

        entry = self._entries.get(key)
        if entry is None:
            reference = _clone_tree(self.function(*inputs))
            try:
                entry = self._capture(key, inputs, reference, device)
            except (RuntimeError, ValueError) as error:
                reason = f"capture failed: {error}"
                self._failures[key] = reason
                self._log("%s disabled: %s", self.name, reason)
                return reference
            if entry is None:
                return reference
        else:
            self._entries.move_to_end(key)
            _copy_tree(entry.inputs, inputs)
            entry.graph.replay()

        self.replays += 1
        return _clone_tree(entry.output)

    @property
    def metadata(self):
        return {
            "captures": self.captures,
            "replays": self.replays,
            "entries": len(self._entries),
            "failures": tuple(self._failures.values()),
        }

    def clear(self):
        for entry in self._entries.values():
            entry.reset()
        self._entries.clear()
        self._failures.clear()
        self.captures = 0
        self.replays = 0


__all__ = ["ExactCudaGraph"]
