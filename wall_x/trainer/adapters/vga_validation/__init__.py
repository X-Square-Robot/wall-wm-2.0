"""VGA validation utilities — private to VGAAdapter.run_validation.

These four modules (vga_val, vga_video_action, vga_openloop, vga_validation)
implement the video-generation + action-metric + openloop validation
pipeline. They have exactly one caller — ``VGAAdapter.run_validation`` —
and live in this adapter-internal package to make the ownership explicit.

The function signatures still expect an ``accelerator``-shaped object
(``is_main_process``, ``process_index``, ``num_processes``, ``device``).
``VGAAdapter.run_validation`` constructs a minimal duck-typed shim from
the ``(rank, world_size, device)`` interface it receives from the
trainer. A future pass may rewrite each function's signature to accept
those four values directly; for now the shim is the documented
boundary.
"""

from wall_x.trainer.adapters.vga_validation.vga_val import (
    validate_and_log,
    validate_video,
)
from wall_x.trainer.adapters.vga_validation.vga_openloop import (
    validate_and_log_openloop,
)
from wall_x.trainer.adapters.vga_validation.vga_video_action import (
    validate_video_action,
)

__all__ = [
    "validate_and_log",
    "validate_video",
    "validate_and_log_openloop",
    "validate_video_action",
]
