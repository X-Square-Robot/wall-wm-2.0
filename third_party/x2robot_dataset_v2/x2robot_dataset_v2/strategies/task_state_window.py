"""Whole-episode fixed geometry with optional event-boundary oversampling.

No event clipping: future actions can cross a boundary. Selection takes place
after the task/episode has been chosen, so it does not change task balancing.
"""
from bisect import bisect_left
import os
import random

from ..common.caption_utils import load_event_instruction_info
from ..common.task_state import event_timeline
from .event_chunk_window import EventChunkWindowStrategy
from .window_strategy import SparseHistoryWindowStrategy, register_strategy


@register_strategy("task_state_window")
class TaskStateWindowStrategy(EventChunkWindowStrategy):
    def __init__(self, params=None, post_process=None, **kwargs):
        super().__init__(params, post_process, **kwargs)
        self.boundary_fraction = float(self.params.get("boundary_fraction", 0.3))
        self.instruction_path = self.params.get("state_instruction_path")
        self.sources = self.params.get("state_sources", ["action_caption", "segment_caption", "human_segment_caption"])
        self._timelines = {}
        if not 0 <= self.boundary_fraction <= 1 or not self.instruction_path:
            raise ValueError("task_state_window needs state_instruction_path and boundary_fraction in [0,1]")

    def prepare_sample(self, data):
        data = SparseHistoryWindowStrategy.prepare_sample(self, data)
        ep = data["_episode"]
        if ep.event_bounds is not None or ep.iter_st:
            raise ValueError("task_state_window requires whole episodes, remove event_clip")
        frames = ep.no_static_frames
        if frames is None:
            frames = range(ep.st_frame, ep.ed_frame)
        last = len(frames) - self.chunk_size - 1
        if last < 0:
            raise ValueError("task_state_window needs a full real action chunk")
        rng = data.get("_rng") or random
        key = (ep.path, ep.hq_caption)
        if key not in self._timelines:
            if len(self._timelines) >= 4096:
                self._timelines.clear()
            info = load_event_instruction_info(ep, instruction_path=self.instruction_path, hq_caption=ep.hq_caption) or {}
            info = info.get(os.path.basename(ep.path.rstrip("/")), info)
            self._timelines[key] = event_timeline(info, self.sources)
        timeline = self._timelines[key]
        boundaries = [bisect_left(frames, a[1]) for a, b in zip(timeline, timeline[1:]) if a[1] == b[0]]
        ranges = [(max(0, p - self.chunk_size), min(last, p - 1)) for p in boundaries]
        ranges = [(a, b) for a, b in ranges if a <= b]
        for _ in range(32):
            if ranges and rng.random() < self.boundary_fraction:
                lo, hi = rng.choice(ranges)
                anchor = rng.randint(lo, hi)
            else:
                anchor = rng.randint(0, last)
            end = frames[min(len(frames) - 1, anchor + self.action_horizon)]
            if not any(frames[anchor] < f <= end for f in (ep.scene_change_frames or [])):
                data["_frame_local_idx"] = anchor
                return data
        raise ValueError("no task-state window without a scene-change crossing")
