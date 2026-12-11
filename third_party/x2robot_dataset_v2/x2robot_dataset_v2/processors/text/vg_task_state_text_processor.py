"""Task instruction conditioning with separately collated v4 supervision."""
import os

from x2robot_dataset_v2.common.task_state import event_timeline, state_labels, chunk_endpoint
from .base import register_text_processor
from .vg_event_task_caption_text_processor import VGEventTaskCaptionTextProcessor


@register_text_processor("vg_task_state")
class VGTaskStateTextProcessor(VGEventTaskCaptionTextProcessor):
    def __init__(self, *, state_chunk_size=32, state_sources=None, **kwargs):
        super().__init__(**kwargs)
        self.state_chunk_size = int(state_chunk_size)
        if self.state_chunk_size <= 0:
            raise ValueError("state_chunk_size must be positive")
        self.state_sources = tuple(state_sources or ["action_caption", "segment_caption", "human_segment_caption"])
        self._output_keys |= frozenset("task_state_" + k for k in
                                      ("phase", "boundary", "current_caption", "next_caption"))

    def process(self, episode, sample_name=None, frame_idx=0, **kwargs):
        info = self._qc_info(episode) or {}
        name = sample_name or os.path.basename(episode.path.rstrip("/"))
        info = info.get(name, info)
        timeline = event_timeline(info, self.state_sources)
        targets = state_labels(timeline, frame_idx, chunk_endpoint(episode, frame_idx, self.state_chunk_size))
        kwargs.pop("event_caption", None)
        result = super().process(episode, sample_name=sample_name, frame_idx=frame_idx,
                                 event_caption=targets["current_caption"], **kwargs)
        result.update({"task_state_" + k: v for k, v in targets.items()})
        return result

    def __call__(self, data):
        # BaseTextProcessor forwards only its established output contract. Keep
        # the optional extension local instead of teaching every processor v4.
        result = self.process(data["_episode"], frame_idx=data.get("frame_idx", 0),
                              rng=data.get("_rng"), is_train=data.get("_is_train", True))
        data.update(result)
        return data
