"""MetadataProcessor -- adds uid / dataset_name / frame / _source_type to the data dict."""

from __future__ import annotations

from typing import Any, Dict

from x2robot_dataset_v2.common.episode_identity import build_episode_uid
from x2robot_dataset_v2.processors.base import Processor


class MetadataProcessor(Processor):
    """Compute standard metadata fields from context keys.

    Reads ``_episode``, ``_source_type``, ``_frame_local_idx`` from the
    flowing data dict, writes ``uid``, ``dataset_name``, ``frame``,
    ``_source_type``.

    Also computes ``frame_idx`` from ``_frame_local_idx`` if no upstream
    processor (e.g. VisionProcessor) has set it already.
    """

    def __init__(self) -> None:
        super().__init__()
        self._output_keys = frozenset({
            "uid", "dataset_name", "frame", "_source_type", "episode_path",
        })

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        if episode is None:
            return data

        # Compute frame_idx if not set by upstream processors
        if "frame_idx" not in data:
            frame_local_idx = data.get("_frame_local_idx", 0)
            if episode.no_static_frames is not None:
                data["frame_idx"] = episode.no_static_frames[
                    episode.iter_st + frame_local_idx
                ]
            else:
                data["frame_idx"] = (
                    episode.st_frame + episode.iter_st + frame_local_idx
                )

        data.setdefault("uid", build_episode_uid(episode.path))
        data['episode_path'] = str(episode.path)
        data["dataset_name"] = episode.episode_type
        data.setdefault("frame", data["frame_idx"])
        data["_source_type"] = data.get("_source_type", "action")
        return data
