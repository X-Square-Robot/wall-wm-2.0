"""Per-model MFU calculators + shared GPU hardware specs.

One module per model family (``vga_mfu``; pi0/qwen still live in their
adapters). ``hardware`` holds the shared peak-FLOPS / bandwidth tables.
"""

from wall_x.trainer.metrics.mfu.hardware import GpuSpecs, resolve_gpu_specs
from wall_x.trainer.metrics.mfu.common import (
    build_mfu_info,
    mfu_info_from_module_payload,
    normalize_mfu_info,
    resolve_mfu_info,
)

__all__ = [
    "GpuSpecs", "resolve_gpu_specs", "build_mfu_info",
    "mfu_info_from_module_payload", "normalize_mfu_info", "resolve_mfu_info",
]
