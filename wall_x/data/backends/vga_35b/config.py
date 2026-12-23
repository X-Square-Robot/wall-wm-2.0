"""Typed event-manifest data configuration for VGA-35B."""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from wall_x.config.data_config import DataConfig
from wall_x.config.registry import register_data_config


def _default_layouts() -> Dict[str, Dict[str, Any]]:
    return {
        "triple_main_top": {
            "canvas": [576, 512],
            "tiles": {
                "face_view": [0, 0, 384, 512],
                "left_wrist_view": [384, 0, 192, 256],
                "right_wrist_view": [384, 256, 192, 256],
            },
        },
        "single_face": {"canvas": [384, 512], "tiles": {"face_view": [0, 0, 384, 512]}},
    }


@register_data_config("vga_35b_events")
@dataclass
class VGA35BEventsDataConfig(DataConfig):
    """Event manifests of VGA-35B training.

    ``sources`` entries are ``{manifest, weight}``; each event is drawn from a source chosen by
    weight.  The relative paths inside manifest rows are resolved against ``video_root``.
    """

    dataset_type: str = "vga_35b_events"
    sources: List[Dict[str, Any]] = field(default_factory=list)
    video_root: str = ""
    decoder_backend: str = "av"
    layouts: Dict[str, Dict[str, Any]] = field(default_factory=_default_layouts)
    min_frames: int = 13
    max_frames: int = 158
    max_tokens_per_pack: int = 65000
    max_events_per_pack: int = 16
    slot_stats: str = ""
    num_workers: int = 0
    prefetch_factor: int = 2

    def __post_init__(self):
        if not self.sources:
            raise ValueError("data.sources is required for vga_35b_events")
        if not 1 <= self.max_events_per_pack <= 16:
            raise ValueError("data.max_events_per_pack must be between 1 and 16")
