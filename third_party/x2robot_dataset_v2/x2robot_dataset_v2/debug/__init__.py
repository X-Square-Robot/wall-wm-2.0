"""Debug utilities for inspecting dataset batches."""

from __future__ import annotations


def visualize_dataset_batches(*args, **kwargs):
    from x2robot_dataset_v2.debug.batch_visualizer import (
        visualize_dataset_batches as _impl,
    )

    return _impl(*args, **kwargs)

__all__ = ["visualize_dataset_batches"]
