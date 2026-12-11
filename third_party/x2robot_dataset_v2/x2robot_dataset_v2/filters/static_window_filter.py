"""Reuse action motion thresholds as window landmarks, never delete timestamps."""
from dataclasses import replace
from .static_frame_filter import StaticFrameFilter


class StaticWindowFilter(StaticFrameFilter):
    filter_type = "static_window"

    @classmethod
    def cache_key_params(cls, params):
        # All selection parameters matter for this new, isolated cache namespace.
        return dict(params)

    def slice_data(self, episode):
        if not episode.action_supervised:
            return [episode]  # vision processor checks motion after decode
        if episode.no_static_frames is not None:
            raise ValueError("static_window cannot reuse a compressed frame axis")
        active, cuts = self._compute(episode, list(range(episode.st_frame, episode.ed_frame)))
        if active is None:
            raise ValueError("action-supervised static_window requires motion data")
        return [replace(episode, motion_frames=[f for f in active if f > episode.st_frame],
                        scene_change_frames=cuts or episode.scene_change_frames)]

    def apply_data(self, episode, frame_indices=None):
        return frame_indices  # keep the original dense video/action axis
