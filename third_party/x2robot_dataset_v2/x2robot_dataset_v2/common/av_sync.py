"""Source-level video/action alignment.

All discovery, filter, and sampling coordinates stay in the video domain.
Raw action arrays are indexed with ``video_index + lag`` only at read time.

Table layout (``av_sync.table_path``)::

    {"_meta": "... corrected_action[t]=action[t+lag] ...",
     "/configured-volume/<...>/<topic>": [lag, confidence],     # per topic (exact match)
     "_defaults": {                                           # optional fallbacks, tried in order
         "device_month": {"<device>/<YYYYMM>": [lag, confidence, n]},
         "device":       {"<device>": [lag, confidence, n]},
         "domain":       {"<episode_type>": [lag, confidence, n]}}}

A topic entry wins; a topic the table has never seen (a new recording, a domain
that was only sampled) falls back to its device-month, then its device, then
its domain, so a calibration that measured a few episodes per device-month
(``calibrate_video_action_lag.py``)
covers every topic of that device. ``<device>`` is the topic path's parent
directory name and ``<YYYYMM>`` the topic name's leading six digits -- the same
grouping the calibration uses. ``source_anchor`` may be one anchor or a list
(a source list that mixes multiple explicitly configured volume anchors).
"""

import json
import os
import re
from functools import lru_cache

from x2robot_dataset_v2.common.yaml_env import resolve_dataset_path


AV_SYNC_LAG_CONVENTION = "corrected_action[t]=action[t+lag]"
DEFAULT_AV_SYNC_CONFIDENCE_MIN = 0.6


def av_sync_config_from_data_config(data_config):
    if hasattr(data_config, "get"):
        raw_config = data_config.get("av_sync")
    else:
        raw_config = getattr(data_config, "av_sync", None)
    if raw_config is None or raw_config is False:
        return None
    if not hasattr(raw_config, "get"):
        raise ValueError("av_sync must be a mapping")
    if not raw_config.get("enabled", True):
        return None

    table_path = raw_config.get("table_path")
    if not table_path:
        raise ValueError("av_sync.table_path is required")

    min_confidence = float(
        raw_config.get("min_confidence", DEFAULT_AV_SYNC_CONFIDENCE_MIN)
    )
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("av_sync.min_confidence must be between 0 and 1")

    source_anchor = raw_config.get("source_anchor")
    if not source_anchor:
        raise ValueError("av_sync.source_anchor is required")
    anchors = [source_anchor] if isinstance(source_anchor, str) else list(source_anchor)
    if not anchors or not all(isinstance(a, str) and os.path.isabs(a) for a in anchors):
        raise ValueError("av_sync.source_anchor must be an absolute path or a list of them")

    return {
        "table_path": resolve_dataset_path(table_path, os.getcwd()),
        "min_confidence": min_confidence,
        # the first anchor keeps the historical single-string field (cache
        # identities hash it); the full list drives the lookup
        "source_anchor": os.path.normpath(anchors[0]),
        "source_anchors": [os.path.normpath(a) for a in anchors],
    }


def canonical_source_path(topic_path, source_anchor):
    topic_path = os.fspath(topic_path).replace("\\", "/").rstrip("/")
    source_anchor = os.fspath(source_anchor).replace("\\", "/").rstrip("/")
    start = topic_path.find(source_anchor)
    while start >= 0:
        end = start + len(source_anchor)
        if end == len(topic_path) or topic_path[end] == "/":
            return topic_path[start:]
        start = topic_path.find(source_anchor, start + 1)
    return None


@lru_cache(maxsize=8)
def load_av_sync_table(table_path):
    with open(table_path, "r", encoding="utf-8") as f:
        table = json.load(f)
    if not isinstance(table, dict):
        raise ValueError("av_sync table must be a mapping")

    # Deployment packaging is not a topic lookup or fallback entry.
    table.pop("_packaging", None)

    meta = table.get("_meta")
    meta_text = meta if isinstance(meta, str) else json.dumps(meta, sort_keys=True)
    if AV_SYNC_LAG_CONVENTION not in "".join(meta_text.split()):
        raise ValueError(
            "av_sync table _meta must declare "
            f"{AV_SYNC_LAG_CONVENTION!r}"
        )
    return table


def _usable_lag(entry, min_confidence):
    """The integer lag of a ``[lag, confidence, ...]`` entry, or ``None``."""
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        return None
    lag, confidence = entry[:2]
    if lag is None or isinstance(lag, bool) or not isinstance(lag, int):
        return None
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return None
    if not 0.0 <= confidence <= 1.0 or confidence < min_confidence:
        return None
    return lag


def topic_group_keys(topic_path):
    """``(device_month, device)`` of a topic path, the calibration's grouping."""
    parts = os.fspath(topic_path).replace("\\", "/").rstrip("/").split("/")
    device = parts[-2] if len(parts) >= 2 else ""
    match = re.match(r"(\d{6})", parts[-1] if parts else "")
    month = match.group(1) if match else "unknown"
    return f"{device}/{month}", device


def resolve_av_sync_lag(topic_path, data_config, episode_type=None):
    config = av_sync_config_from_data_config(data_config)
    if config is None:
        return 0
    table = load_av_sync_table(config["table_path"])
    min_confidence = config["min_confidence"]

    for anchor in config.get("source_anchors") or [config["source_anchor"]]:
        source = canonical_source_path(topic_path, anchor)
        if source is None:
            continue
        lag = _usable_lag(table.get(source), min_confidence)
        if lag is not None:
            return lag
        break  # the topic is under this anchor: an unusable entry falls through to the defaults

    defaults = table.get("_defaults")
    if not isinstance(defaults, dict):
        return 0
    device_month, device = topic_group_keys(topic_path)
    for level, key in (("device_month", device_month), ("device", device), ("domain", episode_type)):
        if key is None:
            continue
        lag = _usable_lag((defaults.get(level) or {}).get(key), min_confidence)
        if lag is not None:
            return lag
    return 0


def apply_av_sync_to_episode_dict(episode, lag):
    """Crop the nominal episode range so shifted action indices stay valid."""
    length = int(episode["length"])
    lag = int(lag)
    if length <= 0 or abs(lag) >= length:
        lag = 0

    video_start = max(int(episode["st_frame"]), -lag, 0)
    video_end = min(int(episode["ed_frame"]), length - lag, length)
    video_end = max(video_start, video_end)

    episode["av_sync_lag"] = lag
    episode["st_frame"] = video_start
    episode["ed_frame"] = video_end
    frames = episode.get("no_static_frames")
    if frames is None:
        episode["num_frames"] = video_end - video_start
    else:
        episode["no_static_frames"] = [
            frame for frame in frames if video_start <= frame < video_end
        ]
        episode["num_frames"] = len(episode["no_static_frames"])


def video_to_action_indices(video_indices, lag):
    return [int(index) + int(lag) for index in video_indices]
