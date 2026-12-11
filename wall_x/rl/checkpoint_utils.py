"""Checkpoint I/O and identity utilities. Independent of FSDP/DDP/serving."""

import hashlib
import os
import tempfile
from typing import Dict

import torch


def atomic_torch_save(payload, destination: str, *, mode: int = 0o644) -> None:
    """Durably publish an RL torch artifact with an atomic filesystem replace."""
    directory = os.path.dirname(destination) or "."
    fd, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(destination)}.",
        suffix=".tmp",
        dir=directory,
    )
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_frozen_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Load a frozen-module state dict, dispatching on file extension.

    ``torch.load`` cannot read the ``.safetensors`` container format (returns
    bytes / fails opaquely). Without this helper, ``load_state_dict(strict=False)``
    would silently no-op and the frozen module would end up random-initialized.

    - ``.safetensors`` → ``safetensors.torch.load_file``
    - other → ``torch.load(..., weights_only=True)``
    """
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file as safe_load_file

        return safe_load_file(path, device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def compute_ckpt_model_hash(path: str) -> str:
    """Compute a path-independent content hash for torch or JAX checkpoints."""
    if os.path.isfile(path):
        entries = [("", path)]
    else:
        root = os.path.join(path, "params")
        if not os.path.isdir(root):
            root = path
        entries = sorted(
            (os.path.relpath(os.path.join(dp, fn), root), os.path.join(dp, fn))
            for dp, _, filenames in os.walk(root)
            for fn in filenames
        )
    if not entries:
        raise FileNotFoundError(f"no checkpoint files to hash at {path!r}")
    digest = hashlib.sha256()
    for relative_path, file_path in entries:
        digest.update(relative_path.encode())
        with open(file_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()
