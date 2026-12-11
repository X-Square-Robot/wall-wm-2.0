"""Dense 128-step windows: captions are conditioning, not an admission gate."""
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import replace
import math
import os
import random

from ..common.task_state import event_timeline
from ..common.video_only_discovery import caption_info

from .fixed_caption_window import FixedCaptionWindowStrategy
from .window_strategy import register_strategy


@register_strategy("mixed_caption_window")
class MixedCaptionWindowStrategy(FixedCaptionWindowStrategy):
    def __init__(self, params=None, **kwargs):
        params = dict(params or {})
        # Parent's sampler/stratification machinery is shared, not its caption gate.
        params.setdefault("caption_instruction_path", {"hq": ["/unused"]})
        super().__init__(params=params, **kwargs)
        self.min_motion_frames = int(params.get("min_motion_frames", 4))
        self.takeover_command_margin = int(params.get("takeover_command_margin", 0))
        self.single_event_probability = float(params.get("video_only_single_event_probability", 0.0))
        self.caption_only = bool(params.get("caption_only", False))
        self.single_event_all_supervision = bool(params.get("single_event_all_supervision", False))
        self.require_cross_event = bool(params.get("require_cross_event", False))
        self.eligible_mode_sampling = bool(params.get("eligible_mode_sampling", False))
        self._cross_ranges_cache = OrderedDict()
        if not math.isfinite(self.single_event_probability) or not 0 <= self.single_event_probability <= 1:
            raise ValueError("video_only_single_event_probability must be in [0,1]")
        if self.takeover_command_margin < 0:
            raise ValueError("takeover_command_margin must be nonnegative")
        if self.min_motion_frames < 1:
            raise ValueError("min_motion_frames must be positive")

    def prepare_sample(self, data):
        data = super().prepare_sample(data)
        ep = data['_episode']
        if (ep.action_supervised and not self.single_event_all_supervision) or not data.get('_is_train', True) or self.single_event_probability == 0:
            return self._fixed_event_sample(data)
        info = caption_info(ep.caption_path, os.path.basename(ep.path.rstrip('/')))
        timeline = event_timeline(info, self.sources)
        # One complete VAE group spans four sampled frames. Align the real
        # prefix so no supervised latent contains synthetic trailing frames.
        quantum = 4 * int(self.params.get('future_interval', 2))
        minimum = self.chunk_size
        candidates = []
        for a, b, text in timeline:
            lo, hi = max(a, ep.st_frame), min(b, ep.ed_frame)
            if ep.is_takeover_data:
                lo = max(lo, ep.st_frame + self.takeover_command_margin)
                hi = min(hi, ep.ed_frame - self.takeover_command_margin)
            if hi - lo <= minimum or any(lo < c < hi for c in (ep.scene_change_frames or [])):
                continue
            if not self.eligible_mode_sampling:
                candidates.append((a, b, lo, hi - minimum, hi))
                continue
            # Pick only anchors with enough motion, not a random anchor that
            # the worker will immediately reject and have to refill.
            run = None
            for anchor in range(lo, hi - minimum):
                steps = min(self.action_horizon, ((hi - 1 - anchor) // quantum) * quantum)
                good = not self.caption_only or ep.motion_frames is None or (
                    bisect_right(ep.motion_frames, anchor + steps)
                    - bisect_right(ep.motion_frames, anchor) >= self.min_motion_frames)
                if good and run is None:
                    run = anchor
                if run is not None and (not good or anchor == hi - minimum - 1):
                    candidates.append((a, b, run, anchor + 1 if good else anchor, hi))
                    run = None
        cross_ranges = (self._cross_event_ranges(ep)
                        if self.require_cross_event and self.eligible_mode_sampling else None)
        if not candidates:
            if self.caption_only:
                if cross_ranges:
                    return self._fixed_event_sample(data, cross_ranges)
                raise ValueError('caption-only episode has no eligible single-event span')
            return data
        rng = data.get('_rng') or random
        if rng.random() >= self.single_event_probability and (
                not self.require_cross_event or not self.eligible_mode_sampling or cross_ranges):
            return self._fixed_event_sample(data, cross_ranges)
        a, b, lo, stop, hi = rng.choice(candidates)
        anchor = rng.randrange(lo, stop)
        future_steps = min(self.action_horizon, ((hi - 1 - anchor) // quantum) * quantum)
        if future_steps < quantum:
            raise ValueError('single event window has no complete VAE group')
        if self.caption_only and ep.motion_frames is not None and (
            bisect_right(ep.motion_frames, anchor + future_steps) - bisect_right(ep.motion_frames, anchor)
        ) < self.min_motion_frames:
            raise ValueError('single-event window has insufficient motion')
        source = next(s for s in self.sources if event_timeline(info, [s]))
        data['_episode'] = replace(ep, ed_frame=anchor + future_steps + 1,
                                   num_frames=anchor + future_steps + 1 - ep.st_frame,
                                   no_static_frames=(None if ep.no_static_frames is None else
                                       [f for f in ep.no_static_frames if f <= anchor + future_steps]),
                                   event_bounds=[a, b], event_caption_source=source,
                                   single_event_window=True)
        data['_frame_local_idx'] = anchor - ep.st_frame
        return data

    def _fixed_event_sample(self, data, candidates=None):
        if not self.require_cross_event:
            return data
        ep = data['_episode']
        candidates = self._cross_event_ranges(ep) if candidates is None else candidates
        total = sum(b - a + 1 for a, b in candidates)
        if not total:
            raise ValueError('no fully captioned cross-event window')
        draw = (data.get('_rng') or random).randrange(total)
        for a, b in candidates:
            if draw <= b - a:
                data['_frame_local_idx'] = a + draw
                return data
            draw -= b - a + 1
        raise AssertionError('unreachable cross-event anchor')

    def _cross_event_ranges(self, ep):
        key = (ep.path, ep.st_frame, ep.ed_frame, ep.is_takeover_data,
               tuple(ep.motion_frames) if ep.motion_frames is not None else None,
               tuple(ep.scene_change_frames or ()))
        if key in self._cross_ranges_cache:
            self._cross_ranges_cache.move_to_end(key)
            return self._cross_ranges_cache[key]
        info = caption_info(ep.caption_path, os.path.basename(ep.path.rstrip('/')))
        timeline = event_timeline(info, self.sources)
        boundaries = [b for (_, b, _), (a, _, _) in zip(timeline, timeline[1:]) if b == a]
        candidates = []
        for lo, hi in self._anchor_ranges(ep):
            for boundary in boundaries:
                a = max(lo, boundary - ep.st_frame - self.action_horizon)
                b = min(hi, boundary - ep.st_frame - 1)
                if a <= b:
                    candidates.append((a, b))
        # Merge overlapping ranges so multi-boundary windows are not oversampled.
        merged = []
        for a, b in sorted(candidates):
            if merged and a <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        self._cross_ranges_cache[key] = merged
        if len(self._cross_ranges_cache) > 32:
            self._cross_ranges_cache.popitem(last=False)
        return merged

    def _anchor_ranges(self, ep):
        dense = ep.no_static_frames
        if ep.event_bounds is not None or (dense is not None and dense != list(range(ep.st_frame, ep.ed_frame))):
            raise ValueError("mixed_caption_window requires an uncompressed episode timeline")
        cuts = [ep.st_frame] + sorted({c for c in (ep.scene_change_frames or [])
                                     if ep.st_frame < c < ep.ed_frame}) + [ep.ed_frame]
        ranges = []
        for start, end in zip(cuts, cuts[1:]):
            # Commands may be shifted relative to observations by master/follower
            # alignment. Both timelines must remain inside human correction.
            if ep.is_takeover_data:
                start = max(start, ep.st_frame + self.takeover_command_margin)
                end = min(end, ep.ed_frame - self.takeover_command_margin)
            run = None
            for anchor in range(start, end - self.action_horizon):
                active = ep.motion_frames
                good = active is None or (
                    bisect_right(active, anchor + self.action_horizon)
                    - bisect_right(active, anchor) >= self.min_motion_frames)
                if good and run is None:
                    run = anchor
                if run is not None and (not good or anchor == end - self.action_horizon - 1):
                    last = anchor if good else anchor - 1
                    ranges.append((run - ep.st_frame, last - ep.st_frame))
                    run = None
        if self.caption_only:
            from ..common.window_captions import window_captions
            info = caption_info(ep.caption_path, os.path.basename(ep.path.rstrip('/')))
            timeline = event_timeline(info, self.sources)
            if not timeline:
                return []
            filtered = []
            for lo, hi in ranges:
                run = None
                for local in range(lo, hi + 1):
                    anchor = ep.st_frame + local
                    try:
                        window_captions(timeline, anchor, anchor + self.action_horizon)
                        good = True
                    except ValueError:
                        good = False
                    if good and run is None:
                        run = local
                    if run is not None and (not good or local == hi):
                        filtered.append((run, local if good else local - 1))
                        run = None
            return filtered
        return ranges
