"""Typed configuration for the x2robot_dataset_v2-backed synthetic VAP benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from wall_x.config.data_config import DataConfig
from wall_x.config.registry import register_data_config


@register_data_config("x2robot_v2_synthetic")
@dataclass
class SyntheticVAPDataConfig(DataConfig):
    """Deterministic contract-level benchmark data.

    The backend deliberately imports the copied ``x2robot_dataset_v2`` source
    tree and verifies its location.  Sample tensors follow the same VGA batch
    contract as that backend, but are generated in memory so a clean job
    container can run model/FSDP/DMuon performance tests before a private
    RoboDojo manifest is mounted.
    """

    dataset_type: str = "x2robot_v2_synthetic"
    dataset_source_root: Optional[str] = None
    samples_per_gpu: int = 64
    seed: int = 10233
    instruction: str = "pick up the object and place it in the box"
    height: int = 256
    width: int = 320
    image_horizon: int = 32
    future_image_length: int = 32
    future_image_interval: int = 2
    image_history_length: int = 1
    action_history_length: int = 0
    num_workers: int = 2
    prefetch_factor: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    h2d_prefetch: bool = True
    build_val_dataset: bool = False


__all__ = ["SyntheticVAPDataConfig"]
