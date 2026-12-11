"""Single source of truth for the ``action_video_kv_window`` string
(``"first_frame"`` or ``"full_window"``) every MoT action-tower entry point
consumes. Kept a leaf module (no dependency on the rest of
``wall_x.model.vga.mot``) so every caller can import it without a circular
dependency.
"""

from __future__ import annotations

ACTION_VIDEO_KV_WINDOWS = ("first_frame", "full_window")


def resolve_action_video_kv_window(synchronous_denoising: bool) -> str:
    """Which video-KV window the action expert reads: the whole window under
    synchronous denoising (the action tower conditions on video generated in
    the same step, already fully denoised), otherwise just the first frame
    (video generation for this window is still in flight, so only its
    anchor frame's K/V is settled).
    """
    return "full_window" if synchronous_denoising else "first_frame"


__all__ = ["ACTION_VIDEO_KV_WINDOWS", "resolve_action_video_kv_window"]
