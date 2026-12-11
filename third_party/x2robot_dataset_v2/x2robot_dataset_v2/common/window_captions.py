"""One non-overlapping caption timeline, on the original video frame axis."""
from bisect import bisect_left
import os

from .caption_utils import load_event_instruction_info, normalize_caption_text
from .task_state import event_timeline


def load_timeline(episode, instruction_path, sources):
    info = load_event_instruction_info(
        episode, instruction_path=instruction_path, hq_caption=episode.hq_caption
    ) or {}
    info = info.get(os.path.basename(episode.path.rstrip("/")), info)
    return event_timeline(info, sources)


def window_captions(timeline, start, end):
    """Inclusive observed/target span. Require complete annotation coverage.

    Canonical captions only: adjacent duplicate descriptions are collapsed;
    repeated non-adjacent events retain their place in the plan.
    """
    cursor = start
    captions = []
    for a, b, text in timeline:
        if b <= start or a > end:
            continue
        if a > cursor:
            raise ValueError("fixed caption window crosses an annotation gap")
        text = normalize_caption_text(text)
        if not captions or captions[-1] != text:
            captions.append(text)
        cursor = max(cursor, b)
    if cursor <= end or not captions:
        raise ValueError("fixed caption window has incomplete captions")
    return captions


def frame_sequence(episode):
    return (episode.no_static_frames if episode.no_static_frames is not None
            else range(episode.st_frame, episode.ed_frame))


def window_endpoint(episode, frame, horizon):
    frames = frame_sequence(episode)
    index = bisect_left(frames, frame)
    if index >= len(frames) or frames[index] != frame or index + horizon >= len(frames):
        raise ValueError("fixed caption window needs a full real future horizon")
    return frames[index + horizon]
