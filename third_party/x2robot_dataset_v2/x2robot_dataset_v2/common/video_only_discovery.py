"""Streaming discovery for explicitly video-only sources (no action JSON needed)."""
import os
from .caption_utils import _load_instruction_file


def caption_info(paths, name):
    """Merge episode fields across topic aliases, first file wins per field.

    Never splice intervals from different versions of the same timeline.
    """
    result = {}
    for path in ([paths] if isinstance(paths, str) else (paths or [])):
        info = (_load_instruction_file(path) or {}).get(name)
        if isinstance(info, dict):
            for key, value in info.items():
                result.setdefault(key, value)
    return result


def caption_admits(path, fields):
    if not fields.get("caption_only", False):
        return True
    caption = fields.get("caption_path")
    name = os.path.basename(path.rstrip("/"))
    return any(name in (_load_instruction_file(p) or {}) for p in
               ([caption] if isinstance(caption, str) else (caption or [])))


def discover_video(path, cam_mapping, horizon):
    import av
    cameras, lengths = {}, []
    for camera, view in cam_mapping.items():
        filename = os.path.join(path, camera + ".mp4")
        if not os.path.isfile(filename) or os.path.getsize(filename) == 0:
            continue
        try:
            with av.open(filename) as container:
                stream = container.streams.video[0]
                # Do not guess duration * fps; unknown counts require a decode count.
                count = stream.frames or sum(1 for _ in container.decode(stream))
        except (OSError, ValueError, IndexError):
            continue
        if count > horizon:
            cameras[camera] = view
            lengths.append(count)
    if not lengths:
        return None
    total = min(lengths)
    return dict(path=path, length=total, num_frames=total, st_frame=0,
                ed_frame=total, cam_mapping=cameras)
