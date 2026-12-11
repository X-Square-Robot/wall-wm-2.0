"""ffprobe wrapper used by RejectFilter for frame-count verification.

Kept as a separate module so tests can patch the probe functions without
touching the filter logic itself.
"""

from __future__ import annotations

import os
import shutil
import subprocess


class FFprobeError(RuntimeError):
    """Raised when ffprobe fails to produce a parseable frame count."""


class FFprobeNotFoundError(FFprobeError):
    """The configured public executable is unavailable, not missing metadata."""


def _ffprobe_executable() -> str:
    executable = os.environ.get("FFPROBE", "ffprobe")
    if shutil.which(executable) is None:
        raise FFprobeNotFoundError(f"ffprobe executable not found: {executable}")
    return executable


def probe_metadata_frame_count(path: str, timeout: int = 10) -> int:
    """Return the container metadata frame count of a video file.

    Uses ``stream=nb_frames`` without ``-count_frames``. This is much cheaper
    than decoded counting because ffprobe only reads container metadata. Some
    files legitimately lack this field; callers should treat
    :class:`FFprobeError` as "metadata unavailable" rather than corruption.
    """
    cmd = [
        _ffprobe_executable(),
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames",
        "-of", "csv=p=0",
        path,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise FFprobeError(f"ffprobe metadata timeout after {timeout}s: {path}") from exc
    if result.returncode != 0:
        last = (result.stderr or "").strip().splitlines()[-1:] or [""]
        raise FFprobeError(f"ffprobe metadata failed for {path}: {last[0]}")

    for raw in result.stdout.splitlines():
        raw = raw.strip()
        if not raw or raw == "N/A":
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    raise FFprobeError(f"ffprobe produced no nb_frames metadata for {path}")


def probe_frame_count(path: str, timeout: int = 60) -> int:
    """Return the decoded frame count of a video file.

    Uses ``ffprobe -count_frames -show_entries stream=nb_read_frames``.
    Slower than the container's ``nb_frames`` field but accurate even
    when the metadata is wrong (which is the failure mode we are
    trying to catch).
    """
    cmd = [
        _ffprobe_executable(),
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries", "stream=nb_read_frames",
        "-of", "csv=p=0",
        path,
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise FFprobeError(f"ffprobe timeout after {timeout}s: {path}") from exc
    if result.returncode != 0:
        last = (result.stderr or "").strip().splitlines()[-1:] or [""]
        raise FFprobeError(f"ffprobe failed for {path}: {last[0]}")
    raw = result.stdout.strip()
    if not raw or raw == "N/A":
        raise FFprobeError(f"ffprobe produced no nb_read_frames for {path}")
    try:
        return int(raw)
    except ValueError as exc:
        raise FFprobeError(
            f"ffprobe returned non-integer nb_read_frames {raw!r} for {path}"
        ) from exc
