"""Where the native stack's Wan weights are, and how to find them.

A Wan artifact is named in the config as ``model_id:origin_file_pattern`` and
resolved against a model root, which may come from the config or from
HARRIX_MODEL_ROOT. That is entirely a fact about how this engine loads its
video backbone -- another engine track for the same family would name its
weights some other way -- so it lives here rather than in the family's config
module, where it used to sit and where ``spec.py`` had to know about it.

Kept free of torch so the family package stays importable without a backend.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from glob import glob
from typing import Any


@dataclass
class WanArtifactConfig:
    path: str | list[str] | None = None
    model_id: str | None = None
    origin_file_pattern: str | None = None
    local_model_path: str | None = None

    def resolve_path(self) -> None:
        if self.path is not None:
            return
        if self.model_id is None:
            raise ValueError(
                "No valid model files. Set path or model_id plus origin_file_pattern."
            )

        if not self.origin_file_pattern:
            self.origin_file_pattern = ""
        pattern = self.origin_file_pattern
        is_folder = pattern == "" or (
            isinstance(pattern, str) and pattern.endswith("/")
        )
        if self.local_model_path is None:
            self.local_model_path = os.environ.get("HARRIX_MODEL_ROOT")
            if self.local_model_path is None:
                raise ValueError(
                    "VGA model root is required; set local_model_path or "
                    "HARRIX_MODEL_ROOT"
                )
            if not self.local_model_path:
                raise ValueError("HARRIX_MODEL_ROOT must not be empty")
        elif not isinstance(self.local_model_path, str) or not self.local_model_path:
            raise ValueError("local_model_path must be a non-empty string")

        artifact_path = os.path.join(self.local_model_path, self.model_id, pattern)
        self.path = artifact_path if is_folder else glob(artifact_path)
        if isinstance(self.path, list) and len(self.path) == 1:
            self.path = self.path[0]


def build_model_artifacts(
    model_options: Mapping[str, Any], *, model_root: str | None
) -> tuple[WanArtifactConfig, ...]:
    """Read the artifact entries out of the checkpoint's model section."""

    entries = model_options.get("model_id_with_origin_paths")
    if not isinstance(entries, list) or not entries:
        raise ValueError("VGA model_id_with_origin_paths must be a non-empty list")
    artifacts = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, str) or ":" not in entry:
            raise ValueError(
                f"VGA model artifact {index} must have format 'model_id:pattern'"
            )
        model_id, origin_pattern = entry.split(":", 1)
        if not model_id or not origin_pattern:
            raise ValueError(
                f"VGA model artifact {index} must have a non-empty model ID and pattern"
            )
        artifacts.append(
            WanArtifactConfig(
                model_id=model_id,
                origin_file_pattern=origin_pattern,
                local_model_path=model_root,
            )
        )
    return tuple(artifacts)


__all__ = ["WanArtifactConfig", "build_model_artifacts"]
