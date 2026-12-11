"""Loss-only event-state labels; no elapsed-time label is a completion label."""
from bisect import bisect_left


def event_timeline(info, sources=("action_caption", "segment_caption", "human_segment_caption")):
    """Select ONE annotation level. Never mix nested action/segment timelines.

    Ambiguous overlapping intervals invalidate that level rather than creating
    spurious transitions. Adjacent identical descriptions are merged.
    """
    for source in sources:
        entries = []
        for interval, text in (info.get(source) or {}).items():
            try:
                start, end = map(int, interval.split())
            except (ValueError, AttributeError):
                continue
            if isinstance(text, list):
                text = next((v for v in text if isinstance(v, str) and v.strip()), "")
            if not isinstance(text, str) or not text.strip() or end <= start:
                continue
            entries.append((start, end, text.strip()))
        entries.sort()
        if not entries or any(a[1] > b[0] for a, b in zip(entries, entries[1:])):
            continue
        merged = []
        for start, end, text in entries:
            if merged and merged[-1][1] == start and merged[-1][2] == text:
                merged[-1] = (merged[-1][0], end, text)
            else:
                merged.append((start, end, text))
        return merged
    return []


def state_labels(timeline, frame, horizon_end):
    out = {"phase": -100, "boundary": -100, "current_caption": "", "next_caption": ""}
    for i, (start, end, caption) in enumerate(timeline):
        if not start <= frame < end:
            continue
        out["phase"] = min(2, (3 * (frame - start)) // (end - start))
        out["current_caption"] = caption
        following = timeline[i + 1] if i + 1 < len(timeline) else None
        if following is not None and following[0] == end:
            out["next_caption"] = following[2]
        if horizon_end is not None:
            if horizon_end < end:
                out["boundary"] = 0
            elif following is not None and following[0] == end:
                out["boundary"] = 1
        break
    return out


def chunk_endpoint(episode, frame, chunk_size):
    frames = episode.no_static_frames
    if frames is None:
        endpoint = frame + chunk_size
        return endpoint if endpoint < episode.ed_frame else None
    index = bisect_left(frames, frame)
    if index >= len(frames) or frames[index] != frame or index + chunk_size >= len(frames):
        return None
    return frames[index + chunk_size]
