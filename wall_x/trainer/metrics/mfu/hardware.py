"""Explicit reference throughput for optional model utilization metrics.

Peak rates belong to the deployment, not to the source distribution. Missing
rates disable utilization calculations without disabling timing or training.
"""

from __future__ import annotations

import math
import os
from typing import NamedTuple, Optional


class GpuSpecs(NamedTuple):
    gpu_name: str
    peak_flops: float  # FLOPs/s
    mem_bw_gbs: float

    @property
    def ops_byte_ratio(self) -> float:
        if self.peak_flops <= 0 or self.mem_bw_gbs <= 0:
            return 0.0
        return self.peak_flops / (self.mem_bw_gbs * 1e9)


def _positive_float(name: str) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return 0.0
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return result


def resolve_gpu_specs(gpu_name: Optional[str] = None) -> GpuSpecs:
    """Return neutral metadata and deployment-supplied reference rates.

    Set both ``WALLX_MFU_PEAK_TFLOPS`` and ``WALLX_MFU_MEM_BW_GBS`` before
    enabling utilization metrics. Zero means unavailable, not a reference
    device with an assumed throughput. Device names are never auto-discovered.
    """
    return GpuSpecs(
        gpu_name if gpu_name is not None else "accelerator",
        _positive_float("WALLX_MFU_PEAK_TFLOPS") * 1e12,
        _positive_float("WALLX_MFU_MEM_BW_GBS"),
    )
