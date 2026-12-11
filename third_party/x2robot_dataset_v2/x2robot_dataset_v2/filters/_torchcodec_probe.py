"""torchcodec frame counting for RejectFilter's v1-parity alignment backend.

Kept as a separate module (mirroring ``_ffprobe``) so tests can patch the
probe function without touching the filter logic itself. torch/torchcodec
are imported lazily inside the probe so the filter layer stays import-light
unless the backend is actually selected.
"""

from __future__ import annotations


class TorchcodecProbeError(RuntimeError):
    """Raised when torchcodec fails to produce a frame count."""


def probe_frame_count_torchcodec(path: str) -> int:
    """Return the frame count via a torchcodec metadata scan.

    Byte-for-byte the x2robot_dataset v1 ``check_mode`` call
    (``VideoDecoder(path, device="cpu").metadata.num_frames``): torchcodec's
    default exact seek mode demuxes the whole file to build its frame index,
    so the count is accurate even when container metadata is wrong — without
    decoding pixels and without a subprocess timeout.  Measured on the same
    CPFS mp4: ~0.44s vs ~33.5s for ``ffprobe -count_frames`` (~1/76 the
    cost).
    """
    try:
        from torchcodec.decoders import VideoDecoder
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TorchcodecProbeError(
            f"torchcodec unavailable for frame probing: {exc}"
        ) from exc

    try:
        decoder = VideoDecoder(path, device="cpu")
        num_frames = decoder.metadata.num_frames
        del decoder
    except Exception as exc:
        raise TorchcodecProbeError(
            f"failed to read frame count of {path}: {exc}"
        ) from exc

    if num_frames is None:
        raise TorchcodecProbeError(
            f"torchcodec produced no frame count for {path}"
        )
    return int(num_frames)


def probe_frame_count_header(path: str) -> int:
    """Cheap frame count from the CONTAINER HEADER only (no decode/scan).

    Uses torchcodec seek_mode="approximate" so only the container header
    is read (num_frames_from_header) -- measured ~30ms vs ~0.44s for the
    exact metadata scan (and ~33s for ffprobe -count_frames). Validated on
    native x2robot ego (CFR h264@20fps): header count == exact decode count
    100% over 250 episodes, VFR 0%, nb_frames never missing. Opt-in via
    frame_alignment_backend="header"; only safe for sources with reliable
    CFR containers -- VFR / header-less sources must use torchcodec/ffprobe.
    """
    try:
        from torchcodec.decoders import VideoDecoder
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TorchcodecProbeError(
            f"torchcodec unavailable for frame probing: {exc}"
        ) from exc
    try:
        meta = VideoDecoder(path, seek_mode="approximate").metadata
        num_frames = meta.num_frames_from_header
    except Exception as exc:
        raise TorchcodecProbeError(
            f"failed to read header frame count of {path}: {exc}"
        ) from exc
    if not num_frames:
        raise TorchcodecProbeError(
            f"container header has no frame count for {path} "
            f"(missing/zero -- source may be VFR or header-less)"
        )
    return int(num_frames)
