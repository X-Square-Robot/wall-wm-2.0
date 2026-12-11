"""Locate a camera mp4: the episode directory first, then an optional topic.

``video_root`` is an optional per-topic directory (sources yaml). It is not
read from a side table. When the field is removed, callers only see ``path``.
"""
from __future__ import annotations

import os
import stat
from typing import Optional


def usable_mp4(path: str) -> bool:
    """A regular file with bytes (one stat: these run per camera on FUSE)."""
    try:
        st = os.stat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def normalize_video_root(raw) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def resolve_cam_mp4(episode, cam_name: str) -> str:
    """Path to open for ``cam_name``.

    Prefer ``episode.path/<cam>.mp4`` when that file has bytes. Otherwise, if
    ``episode.video_root`` is set, use ``video_root/<episode name>/<cam>.mp4``
    when that file has bytes. If neither is present, return the original
    path so existing missing-file checks still fail.
    """
    local = os.path.join(episode.path, f"{cam_name}.mp4")
    if usable_mp4(local):
        return local
    root = normalize_video_root(getattr(episode, "video_root", None))
    if root:
        alt = os.path.join(
            root, os.path.basename(str(episode.path).rstrip("/")),
            f"{cam_name}.mp4")
        if usable_mp4(alt):
            return alt
    return local
