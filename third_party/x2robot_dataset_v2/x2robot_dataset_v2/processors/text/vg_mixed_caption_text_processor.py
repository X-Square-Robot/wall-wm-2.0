"""Window event plan with an explicit whole-task fallback and prompt scope."""
import os
import random

from ...common.caption_utils import (_load_instruction_file, load_event_instruction_info,
                                     normalize_caption_text, is_nonempty_caption)
from ...common.task_state import event_timeline
from ...common.window_captions import window_captions, window_endpoint
from ...common.video_only_discovery import caption_info
from .base import register_text_processor
from .vg_text_processor import VGTextProcessor


@register_text_processor("vg_mixed_caption")
class VGMixedCaptionTextProcessor(VGTextProcessor):
    def __init__(self, *, caption_horizon=128, caption_sources=None, caption_joiner="; ",
                 event_templates=None, task_templates=None, event_augmentation_config=None,
                 caption_selection="window", require_event_caption=False, **kwargs):
        super().__init__(**kwargs)
        from ...common.event_caption_augmentation import EventCaptionAugmentation
        self.event_augmentation = (EventCaptionAugmentation(event_augmentation_config)
                                   if event_augmentation_config else None)
        self.caption_horizon = int(caption_horizon)
        self.caption_sources = caption_sources or ["action_caption", "segment_caption", "human_segment_caption"]
        self.caption_joiner = caption_joiner
        if caption_selection not in ("window", "current_next"):
            raise ValueError("caption_selection must be window or current_next")
        self.caption_selection = caption_selection
        self.require_event_caption = bool(require_event_caption)
        self.event_templates = event_templates or [
            "The events in the current video window are: {text}",
            "The current sequence of events is: {text}"]
        self.task_templates = task_templates or [
            "The whole task instruction is: {text}", "The overall task is: {text}"]
        for templates in (self.event_templates, self.task_templates):
            if isinstance(templates, str) or not templates:
                raise ValueError("prompt templates must be a nonempty list")
            for template in templates:
                if "{text}" not in template:
                    raise ValueError("each prompt template must contain {text}")
                template.format(text="test")
        if self.caption_horizon < 1:
            raise ValueError("caption_horizon must be positive")
        self._task_cache = {}

    def _task_text(self, episode, name, info, chooser, train):
        """Sample only enabled task fields; event captions keep priority."""
        weights = self.instruction_key_prob or {"instruction": 1.0}
        paths = episode.caption_path
        cache_key = (episode.path, name, tuple([paths] if isinstance(paths, str) else (paths or [])),
                     episode.instruction)
        if cache_key not in self._task_cache:
            if len(self._task_cache) >= 4096:
                self._task_cache.clear()
            merged = {k:info[k] for k in weights if k in info}
            if not is_nonempty_caption(merged.get("instruction")) and is_nonempty_caption(episode.instruction):
                merged["instruction"] = episode.instruction
            local = _load_instruction_file(os.path.join(episode.path, "instruction.json")) or {}
            local = local.get(name, local) if isinstance(local, dict) else {}
            for source in (local,):
                if isinstance(source, dict):
                    for k, v in source.items():
                        if k not in weights:
                            continue
                        if not is_nonempty_caption(merged.get(k)):
                            merged[k] = v
            if not any(isinstance(merged.get(k), str) and is_nonempty_caption(merged[k]) for k in weights):
                fallback = load_event_instruction_info(episode) or {}
                fallback = fallback.get(name, fallback)
                if isinstance(fallback, dict):
                    for k, v in fallback.items():
                        if k not in weights:
                            continue
                        if not is_nonempty_caption(merged.get(k)):
                            merged[k] = v
            self._task_cache[cache_key] = merged
        merged = self._task_cache[cache_key]
        candidates = {k: w for k, w in weights.items()
                      if w > 0 and isinstance(merged.get(k), str) and is_nonempty_caption(merged[k])}
        if not candidates:
            return ""
        if train:
            key = chooser.choices(list(candidates), weights=list(candidates.values()), k=1)[0]
        else:
            key = "instruction" if "instruction" in candidates else next(iter(candidates))
        return merged[key]

    def process(self, episode, sample_name=None, frame_idx=0, rng=None, **kwargs):
        single = episode.single_event_window
        if single:
            if not episode.event_bounds:
                raise ValueError('single-event text requires event bounds')
            end = min(frame_idx + self.caption_horizon, episode.ed_frame - 1)
            if not episode.event_bounds[0] <= frame_idx <= end < episode.event_bounds[1]:
                raise ValueError('single-event window escaped its annotation bounds')
        else:
            end = window_endpoint(episode, frame_idx, self.caption_horizon)
        if any(frame_idx < f <= end for f in (episode.scene_change_frames or [])):
            raise ValueError("mixed caption window crosses a scene change")
        name = sample_name or os.path.basename(episode.path.rstrip("/"))
        info = caption_info(episode.caption_path, name)
        timeline = event_timeline(info, self.caption_sources)
        if single:
            timeline = event_timeline(info, [episode.event_caption_source])
            timeline = [entry for entry in timeline if list(entry[:2]) == episode.event_bounds]
            if len(timeline) != 1:
                raise ValueError('single-event caption missing or changed since sampling')
        train = kwargs.get("is_train", True)
        chooser = rng or random
        text = ""
        if self.caption_selection == "current_next":
            if single:
                raise ValueError("current_next is incompatible with single-event windows")
            matches = [i for i, (a, b, _) in enumerate(timeline) if a <= frame_idx < b]
            if len(matches) != 1:
                raise ValueError("current_next requires an annotated current action; no task fallback")
            i = matches[0]
            active = timeline[i:i + 2]
            if len(active) == 2 and active[0][1] != active[1][0]:
                raise ValueError("current_next crosses an annotation gap")
            # Serving uses current + next even if next lies beyond the video horizon.
            if train and self.event_augmentation is not None:
                source = next(s for s in self.caption_sources if event_timeline(info, [s]))
                active = self.event_augmentation.apply(
                    active, info, episode.caption_path, name, source, chooser)
            captions = list(dict.fromkeys(normalize_caption_text(t) for _, _, t in active))
            text = self.caption_joiner.join(captions)
        elif timeline:
            try:
                captions = window_captions(timeline, frame_idx, end)
                if train and self.event_augmentation is not None:
                    source = next(s for s in self.caption_sources if event_timeline(info, [s]))
                    active = [(a, b, t) for a, b, t in timeline if b > frame_idx and a <= end]
                    augmented = self.event_augmentation.apply(
                        active, info, episode.caption_path, name, source, chooser)
                    captions = window_captions(augmented, frame_idx, end)
                text = self.caption_joiner.join(captions)
            except ValueError:
                if single:
                    raise
                pass  # incomplete/overlapping annotation is not a task description
        templates = self.event_templates
        if not text:
            if self.require_event_caption:
                raise ValueError('caption-only sample has no complete event caption; task fallback disabled')
            templates = self.task_templates
            text = self._task_text(episode, name, info, chooser, train)
            if not isinstance(text, str) or not is_nonempty_caption(text):
                raise ValueError("no usable window caption or task instruction")
        text = normalize_caption_text(text)
        prompt = (chooser.choice(templates) if train else templates[0]).format(text=text)
        ratio = self._compute_cfg_ratio(episode)
        if train and ratio > 0 and chooser.random() < ratio:
            prompt = ""  # drop the scope prefix too
        return dict(instruction_text=prompt, prefix_text=prompt, postfix_text="", cfg_ratio=ratio)
