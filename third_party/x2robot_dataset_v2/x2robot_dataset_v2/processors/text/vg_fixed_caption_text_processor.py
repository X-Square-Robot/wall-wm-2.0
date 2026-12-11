"""Prompt with every event intersecting the full future window, in time order."""
import random

from ...common.window_captions import load_timeline, window_captions, window_endpoint
from .base import register_text_processor
from .vg_text_processor import VGTextProcessor


@register_text_processor("vg_fixed_caption")
class VGFixedCaptionTextProcessor(VGTextProcessor):
    def __init__(self, *, caption_horizon=128, caption_sources=None, caption_joiner="; ", **kwargs):
        super().__init__(**kwargs)
        self.caption_horizon = int(caption_horizon)
        self.caption_sources = caption_sources or ["action_caption", "segment_caption", "human_segment_caption"]
        self.caption_joiner = caption_joiner
        self._timelines = {}
        if self.caption_horizon < 1 or not self.instruction_path:
            raise ValueError("vg_fixed_caption needs instruction_path and positive caption_horizon")

    def process(self, episode, sample_name=None, frame_idx=0, rng=None, **kwargs):
        key = (episode.path, episode.hq_caption)
        if key not in self._timelines:
            if len(self._timelines) >= 4096:
                self._timelines.clear()
            timeline = load_timeline(episode, self.instruction_path, self.caption_sources)
            if not timeline:
                raise ValueError("no event caption timeline available yet")
            self._timelines[key] = timeline
        end = window_endpoint(episode, frame_idx, self.caption_horizon)
        if any(frame_idx < f <= end for f in (episode.scene_change_frames or [])):
            raise ValueError("fixed caption window crosses a scene change")
        caption = self.caption_joiner.join(window_captions(self._timelines[key], frame_idx, end))
        ratio = self._compute_cfg_ratio(episode)
        if kwargs.get("is_train", True) and ratio > 0 and (rng or random).random() < ratio:
            caption = ""
        return dict(instruction_text=caption, prefix_text=caption, postfix_text="", cfg_ratio=ratio)
