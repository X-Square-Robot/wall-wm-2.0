"""Central path identity and dataset-type resolution helpers.

The dataset accepts several physical layouts.  This module is the only place
that understands those layouts; discovery, metadata, and text processors should
not slice path components independently.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence, Tuple

from x2robot_dataset_v2.common.constants import (
    _ACTION_DATASET_NAMES,
    _MULTIMODAL_DATASET_NAMES,
)
from x2robot_utils.constants.registry import registry_list, registry_mapping

logger = logging.getLogger(__name__)

# Optional legacy robot-id metadata, supplied by the deployment.
DEFAULT_ROBOT_TYPE_MAP_FILE = os.environ.get("ROBOT_TYPE_MAP_FILE") or None

_COLLECTION_MARKER = "collection"
_COLLECTION_ROOT_SEGMENTS = ("x2robot_data", _COLLECTION_MARKER)
_OPEN_ACTION_MARKER = "Open_Action_datasets_as_mp4"


class EpisodeIdentityError(ValueError):
    """Raised when a recognized path layout is structurally incomplete."""


@dataclass(frozen=True)
class ResolvedEpisodeIdentity:
    """Path-derived identity that is independent of storage mount prefixes."""

    layout: str
    collection_id: Optional[str]
    robot_type: Optional[str]
    robot_id: Optional[str]
    topic_id: str
    episode_id: str
    uid_prefix: str


def _path_parts(path: str) -> Tuple[str, ...]:
    normalized = os.path.normpath(os.path.expanduser(str(path)))
    return tuple(part for part in normalized.split(os.sep) if part)


def _last_marker_index(parts: Sequence[str], marker: str) -> Optional[int]:
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == marker:
            return idx
    return None


def _last_sequence_index(
    parts: Sequence[str], sequence: Sequence[str]
) -> Optional[int]:
    """Return the last exact path-segment sequence match."""
    width = len(sequence)
    if width == 0:
        return None
    for idx in range(len(parts) - width, -1, -1):
        if tuple(parts[idx : idx + width]) == tuple(sequence):
            return idx
    return None


def robot_type_map_file_from_config(data_config: Any = None) -> Optional[str]:
    """Resolve the optional robot-id mapping file from dataset config."""
    if isinstance(data_config, dict):
        identity_cfg = data_config.get("identity")
        if isinstance(identity_cfg, dict) and "robot_type_map_file" in identity_cfg:
            value = identity_cfg.get("robot_type_map_file")
            return None if value is None else str(value)
    elif data_config is not None:
        identity_cfg = getattr(data_config, "identity", None)
        if isinstance(identity_cfg, dict) and "robot_type_map_file" in identity_cfg:
            value = identity_cfg.get("robot_type_map_file")
            return None if value is None else str(value)
    return DEFAULT_ROBOT_TYPE_MAP_FILE


@lru_cache(maxsize=8)
def load_robot_type_map(file_path: Optional[str]) -> Mapping[str, str]:
    """Load ``robot_id -> raw robot type`` once; a missing file is non-fatal."""
    if not file_path:
        return {}
    expanded = os.path.realpath(os.path.expanduser(file_path))
    try:
        with open(expanded, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        logger.warning("Cannot load robot type map %s: %s", expanded, exc)
        return {}
    if not isinstance(raw, dict):
        logger.warning("Robot type map %s is not a JSON object", expanded)
        return {}
    return {
        str(robot_id): str(robot_type)
        for robot_id, robot_type in raw.items()
        if robot_id is not None and robot_type is not None
    }


def canonicalize_dataset_type(raw_type: Optional[str]) -> Optional[str]:
    """Map a report/path robot type to the processor-facing dataset type."""
    if raw_type is None:
        return None
    raw_type = str(raw_type)
    canonical = registry_mapping("raw_to_canonical_dataset_type").get(raw_type)
    if canonical is not None:
        return canonical
    if (
        raw_type in _ACTION_DATASET_NAMES
        or raw_type in registry_list("action_dataset_names")
        or raw_type in _MULTIMODAL_DATASET_NAMES
    ):
        return raw_type
    return None


def _resolve_identity(
    path: str,
    *,
    is_episode: bool,
    robot_type_map: Optional[Mapping[str, str]],
) -> ResolvedEpisodeIdentity:
    parts = _path_parts(path)
    episode_id = parts[-1] if is_episode and parts else ""

    collection_root_idx = _last_sequence_index(
        parts, _COLLECTION_ROOT_SEGMENTS
    )
    if collection_root_idx is not None:
        collection_idx = collection_root_idx + 1
        required = 5 if is_episode else 4
        available = len(parts) - collection_idx - 1
        if available != required:
            raise EpisodeIdentityError(
                "Malformed collection path; expected "
                "x2robot_data/collection/<collection_id>/<robot_type>/"
                "<robot_id>/<topic>"
                f"{'/<episode>' if is_episode else ''}, got {path!r}"
            )
        collection_id = parts[collection_idx + 1]
        robot_type = parts[collection_idx + 2]
        robot_id = parts[collection_idx + 3]
        topic_id = parts[collection_idx + 4]
        if is_episode:
            episode_id = parts[collection_idx + 5]
        return ResolvedEpisodeIdentity(
            layout="collection",
            collection_id=collection_id,
            robot_type=robot_type,
            robot_id=robot_id,
            topic_id=topic_id,
            episode_id=episode_id,
            uid_prefix=robot_id,
        )

    open_idx = _last_marker_index(parts, _OPEN_ACTION_MARKER)
    if open_idx is not None:
        required = 3 if is_episode else 2
        available = len(parts) - open_idx - 1
        if available < required:
            raise EpisodeIdentityError(
                "Malformed Open Action path; expected "
                "Open_Action_datasets_as_mp4/<dataset_family>/<topic>"
                f"{'/<episode>' if is_episode else ''}, got {path!r}"
            )
        dataset_family = parts[open_idx + 1]
        topic_id = parts[open_idx + 2]
        if is_episode:
            episode_id = parts[open_idx + 3]
        return ResolvedEpisodeIdentity(
            layout="open_action",
            collection_id=None,
            robot_type=dataset_family,
            robot_id=None,
            topic_id=topic_id,
            episode_id=episode_id,
            # Preserve the historical UID prefix for open datasets.
            uid_prefix=dataset_family,
        )

    if is_episode:
        topic_id = parts[-2] if len(parts) >= 2 else ""
        robot_id = parts[-3] if len(parts) >= 3 else None
    else:
        topic_id = parts[-1] if parts else ""
        robot_id = parts[-2] if len(parts) >= 2 else None
    if robot_type_map is None:
        robot_type_map = load_robot_type_map(DEFAULT_ROBOT_TYPE_MAP_FILE)
    mapping = robot_type_map
    robot_type = mapping.get(robot_id or "")
    return ResolvedEpisodeIdentity(
        layout="legacy",
        collection_id=None,
        robot_type=robot_type,
        robot_id=robot_id,
        topic_id=topic_id,
        episode_id=episode_id,
        uid_prefix=robot_id or "",
    )


def resolve_topic_identity(
    topic_path: str,
    *,
    robot_type_map: Optional[Mapping[str, str]] = None,
) -> ResolvedEpisodeIdentity:
    return _resolve_identity(
        topic_path, is_episode=False, robot_type_map=robot_type_map
    )


def resolve_episode_identity(
    episode_path: str,
    *,
    robot_type_map: Optional[Mapping[str, str]] = None,
) -> ResolvedEpisodeIdentity:
    return _resolve_identity(
        episode_path, is_episode=True, robot_type_map=robot_type_map
    )


def build_episode_uid(episode_path: str) -> str:
    """Build the stable, backward-compatible UID for an episode path."""
    # UID construction never depends on the legacy robot-type mapping.
    identity = resolve_episode_identity(episode_path, robot_type_map={})
    return f"{identity.uid_prefix}_{identity.episode_id}"


__all__ = [
    "DEFAULT_ROBOT_TYPE_MAP_FILE",
    "EpisodeIdentityError",
    "ResolvedEpisodeIdentity",
    "build_episode_uid",
    "canonicalize_dataset_type",
    "load_robot_type_map",
    "resolve_episode_identity",
    "resolve_topic_identity",
    "robot_type_map_file_from_config",
]
