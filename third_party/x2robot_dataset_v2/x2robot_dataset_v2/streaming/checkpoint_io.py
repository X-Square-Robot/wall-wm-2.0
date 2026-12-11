"""Durable, type-preserving scheduler/conveyor training checkpoints.

An exact checkpoint is committed by one manifest.  Its marked scheduler base
and tensor payload are written first and verified by SHA256 and size before
that manifest is published.  The base is required on restore; ordinary crash
snapshots deliberately cannot stand in for it.

Only CPU tensors, NumPy arrays and the streaming dataclasses are accepted.
Unsupported application objects fail rather than being silently stringified
or executed from a pickle.  Filesystem durability requires a filesystem with
atomic rename and fsync semantics.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import tempfile
from typing import Any

import numpy as np
import torch

from .client import BatchDescriptor, SampleSpec
from .conveyor import StreamOutcome
from .conveyor import _scheduler_digest
from .scheduler.state import SchedulerState

CHECKPOINT_FORMAT = "x2robot.streaming.training_checkpoint"
CHECKPOINT_VERSION = 1
MANIFEST = "manifest.json"
TRAINING_COMPLETE = "TRAINING_COMPLETED"
TRAINING_COMPLETE_FORMAT = "x2robot.streaming.training_checkpoint_complete"
BASE = "scheduler-base.npz"
PAYLOAD = "payload.npz"
_ARTIFACTS = {BASE, PAYLOAD}
_DATACLASSES = {
    cls.__name__: cls for cls in (BatchDescriptor, SampleSpec, StreamOutcome)
}
_LIMIT = 512 * 1024 * 1024


def _digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _write(path: str, data: bytes) -> None:
    with open(path, "xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_json(path: str, value: dict) -> None:
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
        os.unlink(tmp)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


SCHEDULER_EXCHANGE_FORMAT = "x2robot.streaming.scheduler_exchange"
EXCHANGE_BASE = "scheduler-base.npz"
EXCHANGE_PAYLOAD = "scheduler.npz"
EXCHANGE_READY = "READY.json"


def save_scheduler_exchange(directory: str, base_view: dict, scheduler: dict) -> str:
    """Publish one scheduler checkpoint for concurrent per-rank capture.

    Rank 0 only. The directory must not exist; non-zero ranks read it after
    the caller's rendezvous. This exchange is temporary and is removed before
    the parent streaming checkpoint is published.
    """
    if os.path.exists(directory):
        raise FileExistsError(directory)
    os.mkdir(directory)
    base_path = os.path.join(directory, EXCHANGE_BASE)
    SchedulerState.write_snapshot(base_view, base_path, training_checkpoint=True)
    with open(base_path, "rb") as stream:
        os.fsync(stream.fileno())
    entries = {}
    encoded = {"scheduler": _encode(scheduler, entries, "scheduler")}
    payload_path = os.path.join(directory, EXCHANGE_PAYLOAD)
    tmp = os.path.join(directory, ".scheduler.tmp.npz")
    with open(tmp, "xb") as stream:
        np.savez(stream, tree_json=np.frombuffer(json.dumps(
            encoded, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode("utf-8"), dtype=np.uint8), **entries)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, payload_path)
    artifacts = {name: {"sha256": _digest(os.path.join(directory, name)),
                        "size": os.path.getsize(os.path.join(directory, name))}
                 for name in (EXCHANGE_BASE, EXCHANGE_PAYLOAD)}
    _atomic_json(os.path.join(directory, EXCHANGE_READY), {
        "format": SCHEDULER_EXCHANGE_FORMAT, "version": 1,
        "artifacts": artifacts})
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return os.path.join(directory, EXCHANGE_READY)


def load_scheduler_exchange(directory: str) -> tuple:
    """Read and verify the rank-0 scheduler exchange written for capture."""
    with open(os.path.join(directory, EXCHANGE_READY), "rb") as stream:
        ready = json.loads(stream.read(_LIMIT + 1))
    if not isinstance(ready, dict) \
            or ready.get("format") != SCHEDULER_EXCHANGE_FORMAT \
            or ready.get("version") != 1 \
            or not isinstance(ready.get("artifacts"), dict) \
            or set(ready["artifacts"]) != {EXCHANGE_BASE, EXCHANGE_PAYLOAD}:
        raise ValueError("Invalid scheduler exchange marker")
    for name, metadata in ready["artifacts"].items():
        path = os.path.join(directory, name)
        if not isinstance(metadata, dict) \
                or set(metadata) != {"sha256", "size"} \
                or not isinstance(metadata["size"], int) \
                or isinstance(metadata["size"], bool) or metadata["size"] < 0 \
                or not isinstance(metadata["sha256"], str) \
                or len(metadata["sha256"]) != 64 \
                or os.path.getsize(path) != metadata["size"] \
                or _digest(path) != metadata["sha256"]:
            raise ValueError("Scheduler exchange artifact verification failed")
    base = SchedulerState.load(os.path.join(directory, EXCHANGE_BASE))
    if not base.training_checkpoint_pending:
        raise ValueError("Scheduler exchange base lacks its exact marker")
    with np.load(os.path.join(directory, EXCHANGE_PAYLOAD), allow_pickle=False) as arrays:
        tree = json.loads(bytes(arrays["tree_json"]).decode("utf-8"))
        if not isinstance(tree, dict) or set(tree) != {"scheduler"}:
            raise ValueError("Invalid scheduler exchange payload")
        scheduler = _decode(tree["scheduler"], arrays, "scheduler")
    if not isinstance(scheduler, dict):
        raise ValueError("Invalid scheduler exchange root")
    return base, scheduler


def _encode(value: Any, entries: dict, path: str) -> Any:
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        if not np.isfinite(value):
            raise ValueError(f"Non-finite checkpoint scalar at {path}")
        return value
    if kind in (list, tuple):
        return {kind.__name__: [_encode(item, entries, f"{path}.{index}")
                                for index, item in enumerate(value)]}
    if isinstance(value, random.Random):
        return {"random": _encode(value.getstate(), entries, f"{path}.state")}
    if kind is dict:
        items = []
        for index, (key, item) in enumerate(value.items()):
            if type(key) not in (str, int):
                raise ValueError(f"Unsupported checkpoint dictionary key at {path}")
            items.append([
                _encode(key, entries, f"{path}.key{index}"),
                _encode(item, entries, f"{path}.value{index}")])
        # Integer scheduler lease IDs must not become JSON string keys.
        return {"items": items}
    if dataclasses.is_dataclass(value) and kind in _DATACLASSES.values():
        return {"dataclass": kind.__name__, "fields": {
            field.name: _encode(getattr(value, field.name), entries,
                                f"{path}.{field.name}")
            for field in dataclasses.fields(value)}}
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.layout != torch.strided \
                or value.is_quantized or value.requires_grad:
            raise ValueError(f"Unsupported checkpoint tensor at {path}")
        if value.dtype in (torch.bfloat16, torch.float8_e4m3fn,
                           torch.float8_e5m2):
            array = value.detach().view(torch.uint8).numpy()
            encoding = "tensor_bytes"
        else:
            array = value.detach().numpy()
            encoding = "tensor"
        key = f"tensor_{len(entries)}"
        entries[key] = array
        return {encoding: key, "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, np.ndarray):
        if not value.dtype.hasobject:
            key = f"array_{len(entries)}"
            entries[key] = value
            return {"array": key}
    if isinstance(value, np.generic):
        return {"scalar": str(value.dtype), "value": _encode(
            value.item(), entries, path)}
    raise TypeError(f"Unsupported checkpoint value {kind.__name__} at {path}")


def _decode(value: Any, arrays: Any, path: str) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if not isinstance(value, dict) or len(value) not in (1, 2, 3, 4):
        raise ValueError(f"Invalid checkpoint value at {path}")
    if "random" in value:
        if len(value) != 1:
            raise ValueError(f"Invalid checkpoint random state at {path}")
        state = _decode(value["random"], arrays, f"{path}.state")
        result = random.Random()
        result.setstate(state)
        return result
    if "list" in value or "tuple" in value:
        if len(value) != 1:
            raise ValueError(f"Invalid checkpoint sequence at {path}")
        kind = list if "list" in value else tuple
        items = value.get("list", value.get("tuple"))
        if not isinstance(items, list):
            raise ValueError(f"Invalid checkpoint sequence at {path}")
        return kind(_decode(item, arrays, f"{path}.{index}")
                    for index, item in enumerate(items))
    if "items" in value:
        if len(value) != 1 or not isinstance(value["items"], list):
            raise ValueError(f"Invalid checkpoint dictionary at {path}")
        result = {}
        for index, item in enumerate(value["items"]):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"Invalid checkpoint dictionary entry at {path}")
            key = _decode(item[0], arrays, f"{path}.key{index}")
            if type(key) not in (str, int):
                raise ValueError(f"Invalid checkpoint dictionary key at {path}")
            result[key] = _decode(item[1], arrays, f"{path}.value{index}")
        return result
    if "dataclass" in value:
        name = value["dataclass"]
        fields = value.get("fields")
        if len(value) != 2 or name not in _DATACLASSES \
                or not isinstance(fields, dict):
            raise ValueError(f"Invalid checkpoint dataclass at {path}")
        cls = _DATACLASSES[name]
        expected = {field.name for field in dataclasses.fields(cls)}
        if set(fields) != expected:
            raise ValueError(f"Invalid checkpoint dataclass fields at {path}")
        return cls(**{key: _decode(item, arrays, f"{path}.{key}")
                      for key, item in fields.items()})
    if "tensor" in value or "tensor_bytes" in value:
        key = value.get("tensor", value.get("tensor_bytes"))
        dtype_name = value.get("dtype")
        shape = value.get("shape")
        if len(value) != 3 or not isinstance(key, str) or key not in arrays \
                or not isinstance(dtype_name, str) \
                or not dtype_name.startswith("torch.") \
                or not isinstance(shape, list):
            raise ValueError(f"Invalid checkpoint tensor at {path}")
        try:
            dtype = getattr(torch, dtype_name[6:])
        except AttributeError as exc:
            raise ValueError(f"Unsupported checkpoint dtype at {path}") from exc
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Unsupported checkpoint dtype at {path}")
        array = arrays[key]
        if "tensor_bytes" in value and array.dtype != np.uint8:
            raise ValueError(f"Invalid checkpoint tensor bytes at {path}")
        if array.dtype.hasobject:
            raise ValueError(f"Object checkpoint tensor at {path}")
        tensor = torch.from_numpy(array.copy())
        if "tensor_bytes" in value:
            tensor = tensor.view(dtype)
        elif tensor.dtype != dtype:
            raise ValueError(f"Checkpoint tensor dtype mismatch at {path}")
        return tensor.reshape(shape)
    if "array" in value:
        key = value["array"]
        if len(value) != 1 or not isinstance(key, str) or key not in arrays \
                or arrays[key].dtype.hasobject:
            raise ValueError(f"Invalid checkpoint array at {path}")
        return arrays[key].copy()
    if "scalar" in value:
        if len(value) != 2:
            raise ValueError(f"Invalid checkpoint scalar at {path}")
        return np.dtype(value["scalar"]).type(_decode(
            value["value"], arrays, path))
    raise ValueError(f"Invalid checkpoint value at {path}")


def _training_files(directory: str) -> dict:
    """Enumerate the whole training payload, rejecting links and special files."""
    if os.path.islink(directory) or not os.path.isdir(directory):
        raise ValueError("A real training checkpoint directory is required")
    files = {}
    for root, dirs, names in os.walk(directory, followlinks=False):
        dirs.sort()
        for name in sorted(dirs + names):
            path = os.path.join(root, name)
            if os.path.islink(path):
                raise ValueError("Training checkpoint contains a symbolic link")
        for name in sorted(names):
            path = os.path.join(root, name)
            relative = os.path.relpath(path, directory).replace(os.sep, "/")
            if relative == TRAINING_COMPLETE:
                continue
            if not os.path.isfile(path):
                raise ValueError("Training checkpoint contains a non-regular file")
            files[relative] = path
    return files


def _required_training_files(component_names) -> set:
    required = {
        "config.yml", "seed.pth", "global_step.pth", "current_epoch.pth",
        "world_size.pth", "rng_state_rank_0.pt",
        os.path.join("streaming", MANIFEST).replace(os.sep, "/"),
    }
    if component_names is None:
        required.update(("model.safetensors", "optimizer.pt", "scheduler.pt"))
        return required
    required.update(("components.json", "sampling.json", "data_rank_0.pt"))
    for name in component_names:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Invalid training component name")
        required.update((f"{name}.safetensors", f"{name}_optimizer.pt",
                         f"{name}_scheduler.pt"))
    return required


def publish_training_checkpoint(directory: str, *, component_names=None) -> str:
    """Durably bind model, optimizer, RNG and exact streaming artifacts.

    The caller publishes the parent directory only after this marker exists.
    Merely having a valid streaming sub-manifest is not a training checkpoint.
    """
    files = _training_files(directory)
    manifest_path = os.path.join(directory, "streaming", MANIFEST)
    if not os.path.isfile(manifest_path):
        raise ValueError("Exact streaming checkpoint manifest is missing")
    required = _required_training_files(component_names)
    missing = sorted(required - files.keys())
    if missing:
        raise ValueError(f"Training checkpoint omits required files: {missing}")
    artifacts = {}
    for relative, path in sorted(files.items()):
        with open(path, "rb") as stream:
            os.fsync(stream.fileno())
        artifacts[relative] = {"sha256": _digest(path),
                               "size": os.path.getsize(path)}
    value = {"format": TRAINING_COMPLETE_FORMAT, "version": 1,
             "manifest_sha256": _digest(manifest_path), "artifacts": artifacts}
    marker = os.path.join(directory, TRAINING_COMPLETE)
    _atomic_json(marker, value)
    return marker


def verify_training_checkpoint_complete(directory: str) -> None:
    """Reject incomplete, substituted, or damaged training checkpoints."""
    path = os.path.join(directory, TRAINING_COMPLETE)
    try:
        with open(path, "rb") as stream:
            value = json.loads(stream.read(_LIMIT + 1))
        if not isinstance(value, dict) \
                or value.get("format") != TRAINING_COMPLETE_FORMAT \
                or value.get("version") != 1 \
                or not isinstance(value.get("manifest_sha256"), str) \
                or len(value["manifest_sha256"]) != 64 \
                or not isinstance(value.get("artifacts"), dict):
            raise ValueError("Invalid training checkpoint completion marker")
        manifest_path = os.path.join(directory, "streaming", MANIFEST)
        if value["manifest_sha256"] != _digest(manifest_path):
            raise ValueError("Training checkpoint completion binding failed")
        files = _training_files(directory)
        if set(files) != set(value["artifacts"]):
            raise ValueError("Training checkpoint file set differs from publication")
        for relative, metadata in value["artifacts"].items():
            if not isinstance(relative, str) or relative.startswith("/") \
                    or ".." in relative.split("/") or relative not in files \
                    or not isinstance(metadata, dict) \
                    or set(metadata) != {"sha256", "size"} \
                    or type(metadata["size"]) is not int \
                    or metadata["size"] < 0 \
                    or not isinstance(metadata["sha256"], str) \
                    or len(metadata["sha256"]) != 64 \
                    or os.path.getsize(files[relative]) != metadata["size"] \
                    or _digest(files[relative]) != metadata["sha256"]:
                raise ValueError("Training checkpoint artifact verification failed")
    except FileNotFoundError as exc:
        raise ValueError("Streaming training checkpoint is not fully published") from exc


def _dataset_identity(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("A non-empty dataset identity is required")
    return value


def save_streaming_training_checkpoint(directory: str, base_view: dict,
                                       payload: dict, *,
                                       dataset_identity: str) -> str:
    """Write a new directory and atomically expose its committed manifest.

    The scheduler callback must quiesce the service before ``base_view`` is
    obtained.  This function cannot infer or mutate the conveyor frontier.
    """
    if not isinstance(payload, dict) or set(payload) != {"scheduler", "conveyor"}:
        raise ValueError("A scheduler and conveyor payload are required")
    digest = _scheduler_digest(payload["scheduler"])
    if digest != payload["conveyor"].get("scheduler_sha256"):
        raise ValueError("Conveyor and scheduler checkpoints do not match")
    os.mkdir(directory)
    try:
        SchedulerState.write_snapshot(base_view, os.path.join(directory, BASE),
                                      training_checkpoint=True)
        with open(os.path.join(directory, BASE), "rb") as stream:
            os.fsync(stream.fileno())
        entries = {}
        encoded = {"scheduler": _encode(payload["scheduler"], entries, "scheduler"),
                   "conveyor": _encode(payload["conveyor"], entries, "conveyor")}
        tmp = os.path.join(directory, ".payload.tmp.npz")
        with open(tmp, "xb") as stream:
            np.savez(stream, tree_json=np.frombuffer(json.dumps(
                encoded, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode("utf-8"), dtype=np.uint8), **entries)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, os.path.join(directory, PAYLOAD))
        artifacts = {name: {"sha256": _digest(os.path.join(directory, name)),
                            "size": os.path.getsize(os.path.join(directory, name))}
                     for name in sorted(_ARTIFACTS)}
        manifest = {"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION,
                    "dataset_identity": _dataset_identity(dataset_identity),
                    "artifacts": artifacts}
        _atomic_json(os.path.join(directory, MANIFEST), manifest)
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return os.path.join(directory, MANIFEST)
    except BaseException:
        for name in (*_ARTIFACTS, MANIFEST, ".payload.tmp.npz"):
            try:
                os.unlink(os.path.join(directory, name))
            except FileNotFoundError:
                pass
        os.rmdir(directory)
        raise


def read_streaming_checkpoint_identity(directory: str) -> str:
    """Read and structurally validate a published streaming manifest identity."""
    if os.path.islink(directory):
        raise ValueError("Checkpoint directory must not be a symlink")
    with open(os.path.join(directory, MANIFEST), "rb") as stream:
        manifest = json.loads(stream.read(_LIMIT + 1))
    if not isinstance(manifest, dict) \
            or manifest.get("format") != CHECKPOINT_FORMAT \
            or manifest.get("version") != CHECKPOINT_VERSION \
            or not isinstance(manifest.get("dataset_identity"), str) \
            or not isinstance(manifest.get("artifacts"), dict) \
            or set(manifest["artifacts"]) != _ARTIFACTS:
        raise ValueError("Unsupported streaming training checkpoint")
    return _dataset_identity(manifest["dataset_identity"])


def load_streaming_training_checkpoint(directory: str, *,
                                       dataset_identity: str) -> tuple:
    """Verify the dataset identity and committed artifacts before restoring."""
    if os.path.islink(directory):
        raise ValueError("Checkpoint directory must not be a symlink")
    manifest_path = os.path.join(directory, MANIFEST)
    with open(manifest_path, "rb") as stream:
        manifest = json.loads(stream.read(_LIMIT + 1))
    if not isinstance(manifest, dict) \
            or manifest.get("format") != CHECKPOINT_FORMAT \
            or manifest.get("version") != CHECKPOINT_VERSION \
            or not isinstance(manifest.get("artifacts"), dict) \
            or set(manifest["artifacts"]) != _ARTIFACTS:
        raise ValueError("Unsupported streaming training checkpoint")
    if not isinstance(manifest, dict) \
            or manifest.get("format") != CHECKPOINT_FORMAT \
            or manifest.get("version") != CHECKPOINT_VERSION \
            or not isinstance(manifest.get("dataset_identity"), str) \
            or not isinstance(manifest.get("artifacts"), dict) \
            or set(manifest["artifacts"]) != _ARTIFACTS:
        raise ValueError("Unsupported streaming training checkpoint")
    if manifest["dataset_identity"] != _dataset_identity(dataset_identity):
        raise ValueError("Streaming checkpoint belongs to another dataset or anchor mode")
    for name, metadata in manifest["artifacts"].items():
        path = os.path.join(directory, name)
        if not isinstance(metadata, dict) or set(metadata) != {"sha256", "size"} \
                or not isinstance(metadata["size"], int) \
                or isinstance(metadata["size"], bool) or metadata["size"] < 0 \
                or not isinstance(metadata["sha256"], str) \
                or len(metadata["sha256"]) != 64 \
                or os.path.getsize(path) != metadata["size"] \
                or _digest(path) != metadata["sha256"]:
            raise ValueError("Streaming checkpoint artifact verification failed")
    base = SchedulerState.load(os.path.join(directory, BASE))
    if not base.training_checkpoint_pending:
        raise ValueError("Streaming checkpoint base lacks its exact marker")
    with np.load(os.path.join(directory, PAYLOAD), allow_pickle=False) as arrays:
        tree = json.loads(bytes(arrays["tree_json"]).decode("utf-8"))
        if not isinstance(tree, dict) or set(tree) != {"scheduler", "conveyor"}:
            raise ValueError("Invalid streaming training payload")
        payload = {name: _decode(tree[name], arrays, name)
                   for name in ("scheduler", "conveyor")}
    if not isinstance(payload["scheduler"], dict) \
            or not isinstance(payload["conveyor"], dict):
        raise ValueError("Invalid streaming training payload roots")
    digest = _scheduler_digest(payload["scheduler"])
    if digest != payload["conveyor"].get("scheduler_sha256"):
        raise ValueError("Conveyor and scheduler checkpoints do not match")
    return base, payload
