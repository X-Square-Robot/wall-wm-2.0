"""Owned graph inputs and checked, optionally batched, tensor copies.

Trees contain tensors, dictionaries, lists, tuples and immutable metadata.
Expanded dimensions keep their zero strides. Aliased destinations/sources use
sequential copy order; only independent contiguous CUDA buffers use foreach.
"""

from collections import defaultdict

import torch


def signature(value):
    """Shape/stride identity, excluding tensor values that refresh every replay."""
    if isinstance(value, torch.Tensor):
        return (
            "tensor",
            tuple(value.shape),
            tuple(value.stride()),
            value.dtype,
            value.device,
        )
    if isinstance(value, dict):
        return (dict, tuple((key, signature(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(signature(item) for item in value))
    return value


def own(value):
    """Copy a tree into independent storage without changing tensor strides."""
    if isinstance(value, torch.Tensor):
        unique = value
        for axis in reversed(range(value.ndim)):
            if value.stride(axis) == 0 and value.shape[axis] > 1:
                unique = unique.select(axis, 0)
        storage = torch.empty_strided(
            unique.shape, unique.stride(), dtype=value.dtype, device=value.device
        )
        storage.copy_(unique)
        return storage.as_strided(value.shape, value.stride())
    if isinstance(value, dict):
        return {key: own(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(own(item) for item in value)
    return value


def _collect(destination, source, pairs):
    if isinstance(destination, torch.Tensor):
        if (
            not isinstance(source, torch.Tensor)
            or destination.shape != source.shape
            or destination.dtype != source.dtype
            or destination.device != source.device
        ):
            raise ValueError("Graph tensor shape, dtype or device changed")
        for axis in reversed(range(destination.ndim)):
            if destination.stride(axis) == 0 and destination.shape[axis] > 1:
                if source.stride(axis) != 0:
                    raise ValueError("Graph broadcast pattern changed")
                destination, source = (
                    destination.select(axis, 0),
                    source.select(axis, 0),
                )
        pairs.append((destination, source))
    elif isinstance(destination, dict):
        if not isinstance(source, dict) or destination.keys() != source.keys():
            raise ValueError("Graph dictionary changed")
        for key in destination:
            _collect(destination[key], source[key], pairs)
    elif isinstance(destination, (tuple, list)):
        if type(destination) is not type(source) or len(destination) != len(source):
            raise ValueError("Graph sequence changed")
        for left, right in zip(destination, source):
            _collect(left, right, pairs)
    elif destination != source:
        raise ValueError("Graph static metadata changed")


def _storage(tensor):
    return tensor.device, tensor.untyped_storage().data_ptr()


def _view(tensor):
    return (
        tensor.device,
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _independent(pairs):
    stores = {_storage(destination) for destination, _ in pairs}
    if any(_storage(source) in stores for _, source in pairs):
        return False
    destinations = {}
    for destination, source in pairs:
        key = _storage(destination)
        value = (_view(destination), _view(source))
        if key in destinations and destinations[key] != value:
            return False
        destinations[key] = value
    return True


def refresh(destination, source, *, batched=True):
    """Validate the entire tree before writing; preserve copy_ alias semantics."""
    pairs = []
    _collect(destination, source, pairs)
    if not batched or not _independent(pairs):
        for left, right in pairs:
            left.copy_(right)
        return

    groups = defaultdict(list)
    seen = set()
    for left, right in pairs:
        identity = _view(left)
        if identity in seen:
            continue
        seen.add(identity)
        if (
            left.is_cuda
            and left.is_contiguous()
            and right.is_contiguous()
            and not left.is_complex()
        ):
            groups[(left.device, left.dtype)].append((left, right))
        else:
            left.copy_(right)
    for group in groups.values():
        if len(group) == 1:
            group[0][0].copy_(group[0][1])
        else:
            torch._foreach_copy_(
                [left for left, _ in group], [right for _, right in group]
            )
