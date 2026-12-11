"""Synthetic VAP benchmark backend rooted in the copied x2robot_dataset_v2 tree."""

import sys

from wall_x.data._registry import register_module

from .build import build, build_vga_train_data

register_module("x2robot_v2_synthetic", sys.modules[__name__])

__all__ = ["build", "build_vga_train_data"]
