"""Window strategies for multi-frame sequence output.

Provides a registry-based strategy system for computing which video frame
indices to decode for a given anchor frame.  Different training scenarios
(VLA fixed window, action-chunk aligned, RTC random sampling) are expressed
as interchangeable strategy objects.
"""

from x2robot_dataset_v2.strategies.window_strategy import (
    STRATEGY_REGISTRY,
    ActionChunkStrategy,
    FixedWindowStrategy,
    WindowStrategy,
    RTCStrategy,
    SparseHistoryWindowStrategy,
    register_strategy,
)
from x2robot_dataset_v2.strategies.event_chunk_window import (  # noqa: E402  (registers "event_chunk_window")
    EventChunkWindowStrategy,
)
from x2robot_dataset_v2.strategies.task_state_window import TaskStateWindowStrategy
from x2robot_dataset_v2.strategies.fixed_caption_window import FixedCaptionWindowStrategy
from x2robot_dataset_v2.strategies.mixed_caption_window import MixedCaptionWindowStrategy

__all__ = [
    "STRATEGY_REGISTRY",
    "register_strategy",
    "WindowStrategy",
    "FixedWindowStrategy",
    "ActionChunkStrategy",
    "RTCStrategy",
    "SparseHistoryWindowStrategy",
    "EventChunkWindowStrategy",
    "TaskStateWindowStrategy",
    "FixedCaptionWindowStrategy",
]
