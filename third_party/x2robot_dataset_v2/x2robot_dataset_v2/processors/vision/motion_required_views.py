"""Conservative video-only static-window gate; no timestamp removal.

Translation compensation is a heuristic, not an optical-flow/action oracle.
Small local changes are measured by patch maxima rather than whole-image mean.
"""
import numpy as np
import cv2
from .base import register_vision_processor
from .video_vision_required_views import RequiredViewsVideoVisionProcessor


def motion_pairs(frames, threshold=0.015, sample_stride=8):
    sampled = list(frames[::sample_stride])
    if len(frames) > 1 and (len(frames)-1) % sample_stride:
        sampled.append(frames[-1])
    gray = [cv2.resize(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY), (96, 72)).astype(np.float32) / 255
            for f in sampled]
    active = 0
    for a, b in zip(gray, gray[1:]):
        shift, response = cv2.phaseCorrelate(a, b)
        if response > 0.25 and max(abs(shift[0]), abs(shift[1])) < 12:
            b = cv2.warpAffine(b, np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]]),
                               (96, 72), borderMode=cv2.BORDER_REFLECT)
        # Crop registration borders, suppress sensor noise and global brightness shifts.
        delta = (b - a)[12:-12, 12:-12]
        delta -= np.median(delta)
        delta = np.abs(delta)
        patches = delta.reshape(6, 8, 9, 8).mean(axis=(1, 3))
        active += int(patches.max() > threshold)
    return active


@register_vision_processor("motion_required_views")
class MotionRequiredViewsProcessor(RequiredViewsVideoVisionProcessor):
    def __init__(self, *, motion_threshold=0.015, min_motion_pairs=2, motion_sample_stride=8, **kwargs):
        super().__init__(**kwargs)
        self.motion_threshold = float(motion_threshold)
        self.min_motion_pairs = int(min_motion_pairs)
        self.motion_sample_stride = int(motion_sample_stride)
        if self.motion_threshold <= 0 or self.min_motion_pairs < 1 or self.motion_sample_stride < 1:
            raise ValueError("motion gate parameters must be positive")

    def __call__(self, data):
        result = super().__call__(data)
        if data["_episode"].motion_frames is None:
            activity = 0
            for obs, future, valid in zip(result["image_observations"], result["image_future"], result["camera_valid_mask"]):
                if valid:
                    real_future = list(future)
                    if data['_episode'].single_event_window:
                        stride = int(data['_window_strategy'].params['future_interval'])
                        count = (data['_episode'].ed_frame - 1 - data['frame_idx']) // stride
                        real_future = real_future[:count]
                    activity = max(activity, motion_pairs([obs[-1]] + real_future,
                                   self.motion_threshold, self.motion_sample_stride))
            if activity < self.min_motion_pairs:
                raise ValueError("static video window: insufficient visual motion")
        return result
