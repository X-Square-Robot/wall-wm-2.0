"""In-process shared loading of episode metadata json.

``<ep>.json`` (MB-sized, with per-frame actions) used to be fully loaded by
discovery / static.slice / static.apply (times N sub-episodes in event mode)
within one probe; a path-keyed lru collapses that to once per process, the
same pattern as ``_load_instruction_file`` on the caption side.

Contract:
- **Never mutate the returned object** (shared by the cache).  Consumers
  that transform in place (e.g. velocity injection) shallow-copy with
  ``dict(...)`` first.
- The key is the path, mtime is ignored — this assumes data files are
  immutable; should metadata ever be rewritten in place, switch to a
  (path, mtime) key.
- maxsize is small and bounded: concurrency beyond maxsize only degrades to
  repeated loads; the memory bound is ≈ maxsize × the parsed size of one
  file (a few MB).
"""
from __future__ import annotations

import functools
import json
import os
from typing import Dict, List, Optional

import numpy as np

__all__ = ["load_episode_json", "load_keyed_frames",
           "load_action_array_legacy", "episode_json_path"]


def episode_json_path(episode_path: str) -> str:
    """Episode dir -> the canonical path of its metadata json (<dirname>.json)."""
    ep_name = os.path.basename(episode_path.rstrip("/"))
    return os.path.join(episode_path, f"{ep_name}.json")


@functools.lru_cache(maxsize=16)
def _load_episode_json_ok(json_path: str) -> dict:
    """Cached only on success (lru_cache never caches exceptions): a bad /
    truncated file becomes visible once fixed, and the "immutable file"
    assumption need only hold for files that parsed successfully."""
    with open(json_path, "r") as f:
        return json.load(f)


def load_episode_json(json_path: str) -> Optional[dict]:
    """Load and parse one metadata json in full; a bad file / IO error
    returns None (not cached).

    Catches ValueError rather than JSONDecodeError: a file truncated inside
    a multi-byte UTF-8 sequence raises UnicodeDecodeError (also a
    ValueError); narrowing would let it through to the transient retry."""
    try:
        return _load_episode_json_ok(json_path)
    except (ValueError, OSError):
        return None


@functools.lru_cache(maxsize=16)
def _load_keyed_frames_ok(json_path: str) -> dict:
    raw = _load_episode_json_ok(json_path)
    if "data" in raw and isinstance(raw.get("data"), list):
        frames = raw["data"]
        if not frames:
            raise ValueError("empty data list")
        flat: Dict[str, list] = {}
        for key in frames[0].keys():
            flat[key] = [frame.get(key) for frame in frames]
        return flat
    return raw


def load_keyed_frames(json_path: str) -> Optional[dict]:
    """Parse + transpose the nested format: ``{"data": [{k: v}, ...]}`` ->
    ``{k: [v, ...]}``.

    The transpose is a pure function of the file (independent of filter
    config) and the second-largest part of the static_frame load cost after
    json.load — caching it lets slice/apply/N event sub-episodes share it.
    The non-nested format returns the underlying dict as is (the same
    object as load_episode_json; do not mutate).
    """
    try:
        return _load_keyed_frames_ok(json_path)
    except (ValueError, OSError):
        return None


@functools.lru_cache(maxsize=16)
def _load_action_array_legacy_ok(json_path: str) -> Optional[np.ndarray]:
    raw = _load_episode_json_ok(json_path)
    data_list = raw.get("data", [])
    if not data_list:
        return None

    rows: List[np.ndarray] = []
    for frame_dict in data_list:
        parts: List[float] = []
        for key, value in frame_dict.items():
            if isinstance(value, list) and value and isinstance(
                    value[0], (int, float)):
                parts.extend(value)
            elif isinstance(value, (int, float)):
                parts.append(float(value))
        if parts:
            rows.append(np.array(parts, dtype=np.float32))

    if not rows:
        return None

    max_dim = max(r.shape[0] for r in rows)
    padded = np.zeros((len(rows), max_dim), dtype=np.float32)
    for i, r in enumerate(rows):
        padded[i, : r.shape[0]] = r

    padded.setflags(write=False)      # shared by the cache; guard against in-place edits
    return padded


def load_action_array_legacy(json_path: str) -> Optional[np.ndarray]:
    """Concatenated-array build for the legacy (no-normalizer) path,
    byte-identical semantics (the body of the former
    StaticFrameFilter._load_action_array, moved here)."""
    try:
        return _load_action_array_legacy_ok(json_path)
    except (ValueError, OSError):
        return None
