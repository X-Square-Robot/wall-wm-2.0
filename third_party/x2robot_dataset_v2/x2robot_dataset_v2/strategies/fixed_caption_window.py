"""Full future horizon across annotated events, without scene-change crossings."""
from bisect import bisect_left
import random

from ..common.window_captions import frame_sequence, load_timeline
from .event_chunk_window import EventChunkWindowStrategy
from .window_strategy import SparseHistoryWindowStrategy, register_strategy


class _MissingCaptionTimeline(ValueError):
    pass


@register_strategy("fixed_caption_window")
class FixedCaptionWindowStrategy(EventChunkWindowStrategy):
    single_anchor = False

    def __init__(self, params=None, post_process=None, **kwargs):
        super().__init__(params, post_process, **kwargs)
        self.instruction_path = self.params.get("caption_instruction_path")
        self.sources = self.params.get("caption_sources", ["action_caption", "segment_caption", "human_segment_caption"])
        self.anchors_per_episode = int(self.params.get("anchors_per_episode", 1))
        if self.anchors_per_episode < 1:
            raise ValueError("anchors_per_episode must be positive")
        self._timelines = {}
        if not self.instruction_path or self.right_padding:
            raise ValueError("fixed_caption_window needs caption_instruction_path and right_padding=false")

    @property
    def right_margin(self):
        return self.action_horizon

    @property
    def required_margins(self):
        return (0, self.action_horizon)

    @property
    def min_episode_frames(self):
        return self.action_horizon + 1

    def _anchor_ranges(self, ep):
        """Legal starts on the filtered frame axis, independent of slot metadata."""
        if ep.event_bounds is not None:
            raise ValueError("fixed_caption_window requires whole episodes; remove event_clip")
        frames = frame_sequence(ep)
        key = (ep.path, ep.hq_caption)
        if key not in self._timelines:
            if len(self._timelines) >= 4096:
                self._timelines.clear()
            timeline = load_timeline(ep, self.instruction_path, self.sources)
            if not timeline:
                raise _MissingCaptionTimeline("no event caption timeline available yet")
            self._timelines[key] = timeline
        # Merge touching event intervals into continuously annotated spans.
        spans = []
        for start, end, _ in self._timelines[key]:
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        ranges = []
        cuts = sorted(set(ep.scene_change_frames or []))
        for start, end in spans:
            edges = [start] + [c for c in cuts if start < c < end] + [end]
            for a, b in zip(edges, edges[1:]):
                lo = bisect_left(frames, a)
                hi = bisect_left(frames, b) - self.action_horizon - 1
                if hi >= lo:
                    ranges.append((lo, hi))
        return ranges

    def sampling_anchor_count(self, ep):
        """Expose virtual slots, not frame indices, to indexed/streaming samplers.

        Eligibility is checked before leasing. Missing captions are not cached,
        so a subsequent probe can observe newly available annotations.
        """
        try:
            ranges = self._anchor_ranges(ep)
        except _MissingCaptionTimeline:
            return 0
        return min(self.anchors_per_episode, sum(b - a + 1 for a, b in ranges))

    def prepare_sample(self, data):
        data = SparseHistoryWindowStrategy.prepare_sample(self, data)
        ranges = self._anchor_ranges(data["_episode"])
        total = sum(b - a + 1 for a, b in ranges)
        if not total:
            raise ValueError("no complete fixed caption window without gaps or scene cuts")
        count = min(self.anchors_per_episode, total)
        slot = int(data.get("_frame_local_idx", 0))
        if not 0 <= slot < count:
            raise ValueError(f"fixed caption anchor slot {slot} outside [0, {count})")
        # Disjoint strata guarantee distinct starts across slots, even though
        # each slot has an independent RNG. Gaps in the raw timeline stay out.
        lo, hi = total * slot // count, total * (slot + 1) // count
        draw = (data.get("_rng") or random).randrange(lo, hi)
        for a, b in ranges:
            if draw <= b - a:
                data["_frame_local_idx"] = a + draw
                return data
            draw -= b - a + 1
        raise AssertionError("unreachable anchor selection")
