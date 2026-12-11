"""Composable filter system for x2robot_dataset_v2.

All filters share the same interface: ``apply(episode, frame_indices) -> FilterResult``.
Use :class:`FilterChain` to compose multiple filters with automatic priority ordering.
Indices always use video coordinates. Action-backed filters must convert
indices through the alignment helpers inherited from
:class:`BaseFilter`; they must not inspect ``episode.av_sync_lag`` directly.

Quick start::

    from x2robot_dataset_v2.filters import (
        FilterChain,
        RejectFilter,
        StaticFrameFilter,
        TakeoverFilter,
        AngleOutlierFilter,
        EventClipFilter,
    )

    chain = FilterChain([
        RejectFilter(),
        StaticFrameFilter(mode="strict", threshold=0.004),
        EventClipFilter(min_length=5, max_length=61),
    ])
    result = chain.apply(episode)

``ReportFilter`` is kept as an alias for :class:`RejectFilter`
(backward compatibility — the class was renamed).
"""

from .base_filter import (
    BaseFilter,
    FilterChain,
    FilterResult,
    FILTER_PRIORITY,
    register_filter_type_alias,
)
from .reject_filter import RejectFilter

# Configs serialized before the ReportFilter -> RejectFilter rename carry
# ``type: report``; keep them resolving to the same class.
register_filter_type_alias("report", RejectFilter)
from .static_frame_filter import StaticFrameFilter
from .static_window_filter import StaticWindowFilter
from .takeover_filter import TakeoverFilter
from .angle_outlier_filter import AngleOutlierFilter
from .event_clip_filter import EventClipFilter
from .window_margin_filter import WindowMarginFilter


class ReportFilter(RejectFilter):
    """Deprecated alias for :class:`RejectFilter` — kept for compatibility.

    The class was renamed because *RejectFilter* describes the actual
    behavior (reject entire episodes) more accurately. Constructing
    ``ReportFilter`` is functionally identical to ``RejectFilter`` and
    produces the same cache key, but emits a one-shot ``FutureWarning``
    so users are guided to update their code.

    Set the env var ``X2_SUPPRESS_RENAME_WARNINGS=1`` to silence.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("_legacy_name", "ReportFilter")
        super().__init__(*args, **kwargs)

__all__ = [
    # Base
    "BaseFilter",
    "FilterChain",
    "FilterResult",
    "FILTER_PRIORITY",
    # Concrete filters
    "RejectFilter",
    "ReportFilter",  # alias (deprecated name, retained for compatibility)
    "StaticFrameFilter",
    "TakeoverFilter",
    "AngleOutlierFilter",
    "EventClipFilter",
    "WindowMarginFilter",
]
