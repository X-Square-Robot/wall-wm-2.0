"""Indexed JSONL reader for random-access multimodal samples."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, Iterable, Tuple

import numpy as np
from PIL import Image


def _resolve_jsonl_paths(path: str) -> Tuple[str, str, str]:
    """Return ``(data_jsonl, data_index, manifest)`` for a JSONL topic/path."""
    if os.path.isdir(path):
        root = path
        jsonl_path = os.path.join(root, "data.jsonl")
    else:
        jsonl_path = path
        root = os.path.dirname(os.path.abspath(path))
    return (
        jsonl_path,
        os.path.join(root, "data.index"),
        os.path.join(root, "manifest.json"),
    )


@lru_cache(maxsize=128)
def _load_jsonl_index(index_path: str) -> np.ndarray:
    """Memory-map the uint64 byte-offset index."""
    return np.memmap(index_path, dtype="<u8", mode="r")


@lru_cache(maxsize=128)
def _load_jsonl_manifest(manifest_path: str) -> Dict[str, Any]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_indexed_jsonl_sample_count(path: str) -> int:
    """Return sample count for an indexed JSONL topic or data.jsonl path."""
    _jsonl_path, index_path, manifest_path = _resolve_jsonl_paths(path)
    try:
        manifest = _load_jsonl_manifest(manifest_path)
        if "num_samples" in manifest:
            return int(manifest["num_samples"])
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return int(os.path.getsize(index_path) // 8)


def load_indexed_jsonl_item(path: str, sample_idx: int) -> Dict[str, Any]:
    """Load one JSON object by sample index using ``data.index`` offsets."""
    jsonl_path, index_path, _manifest_path = _resolve_jsonl_paths(path)
    offsets = _load_jsonl_index(index_path)
    if sample_idx < 0 or sample_idx >= len(offsets):
        raise IndexError(
            f"sample_idx {sample_idx} out of bounds for {jsonl_path} "
            f"(len={len(offsets)})"
        )
    offset = int(offsets[sample_idx])
    with open(jsonl_path, "rb") as f:
        f.seek(offset)
        line = f.readline()
    if not line:
        raise ValueError(f"empty JSONL line at offset {offset} in {jsonl_path}")
    return json.loads(line.decode("utf-8"))


def load_indexed_jsonl_items(
    path: str,
    sample_indices: Iterable[int],
) -> Tuple[Dict[int, Any], Dict[int, Exception]]:
    """Load multiple JSONL samples with one file open.

    Returns ``(items, errors)`` keyed by sample index.  Per-sample errors are
    isolated so callers can reject only the bad sample instead of failing the
    whole chunk.
    """
    jsonl_path, index_path, _manifest_path = _resolve_jsonl_paths(path)
    offsets = _load_jsonl_index(index_path)
    items: Dict[int, Any] = {}
    errors: Dict[int, Exception] = {}
    indices = list(sample_indices)
    if not indices:
        return items, errors

    with open(jsonl_path, "rb") as f:
        for sample_idx in indices:
            try:
                if sample_idx < 0 or sample_idx >= len(offsets):
                    raise IndexError(
                        f"sample_idx {sample_idx} out of bounds for {jsonl_path} "
                        f"(len={len(offsets)})"
                    )
                offset = int(offsets[sample_idx])
                f.seek(offset)
                line = f.readline()
                if not line:
                    raise ValueError(
                        f"empty JSONL line at offset {offset} in {jsonl_path}"
                    )
                items[sample_idx] = json.loads(line.decode("utf-8"))
            except Exception as exc:
                errors[sample_idx] = exc
    return items, errors


def resolve_jsonl_image_path(image_ref: str, data_jsonl_path: str) -> str:
    """Resolve an image reference from an indexed JSONL sample."""
    if os.path.isabs(image_ref):
        return image_ref
    jsonl_path, _index_path, _manifest_path = _resolve_jsonl_paths(data_jsonl_path)
    base_dir = os.path.dirname(os.path.abspath(jsonl_path))
    return os.path.normpath(os.path.join(base_dir, image_ref))


def load_jsonl_image(image_ref: str, data_jsonl_path: str) -> Image.Image:
    """Load a PIL image referenced by one JSONL sample."""
    image_path = resolve_jsonl_image_path(image_ref, data_jsonl_path)
    with Image.open(image_path) as img:
        return img.copy()


__all__ = [
    "get_indexed_jsonl_sample_count",
    "load_indexed_jsonl_item",
    "load_indexed_jsonl_items",
    "load_jsonl_image",
    "resolve_jsonl_image_path",
]
