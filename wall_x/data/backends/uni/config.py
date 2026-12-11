"""Typed NPZ data configuration for uni."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from wall_x.config.data_config import DataConfig
from wall_x.config.registry import register_data_config


@register_data_config("uni_npz")
@dataclass
class UniDataConfig(DataConfig):
    dataset_type: str = "uni_npz"
    manifest: str = ""
    image_size: List[int] = field(default_factory=lambda: [384, 320])
    action_normalization: Any = "identity"
    task_mix: Dict[str, int] = field(default_factory=lambda: {"ti2va": 1})
    instruction_table: Optional[str] = None
    instruction_sha256: Optional[str] = None
    source_fps: float = 24.0
    prefetch_workers: int = 0
    prefetch_factor: int = 2
    pin_memory: bool = True
    prefetch_frozen_inputs: bool = False
    prefetch_frozen_inputs_async: bool = False
    prefetch_frozen_inputs_after_forward: bool = False

    def __post_init__(self):
        if not self.manifest:
            raise ValueError("data.manifest is required for uni_npz")
        if len(self.image_size) != 2 or any(int(v) <= 0 for v in self.image_size):
            raise ValueError("data.image_size must be [height, width] with positive values")
        if not 0 <= self.prefetch_workers <= 8:
            raise ValueError("data.prefetch_workers must be between 0 and 8")
        if (self.instruction_table is None) != (self.instruction_sha256 is None):
            raise ValueError("instruction_table and instruction_sha256 must be set together")
        if self.source_fps <= 0:
            raise ValueError("data.source_fps must be positive")
