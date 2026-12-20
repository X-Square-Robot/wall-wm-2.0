#!/usr/bin/env python3
"""Run tools.train with the repo wall_x and an external x2robot_dataset_v2."""
import inspect
import runpy
from pathlib import Path

import x2robot_dataset_v2 as dataset
import x2robot_dataset_v2.common as common

_REPO = Path(__file__).resolve().parents[2]
_COMMON = _REPO / "third_party/x2robot_dataset_v2/x2robot_dataset_v2/common"
if str(_COMMON) not in common.__path__:
    common.__path__.append(str(_COMMON))

_cls = dataset.X2RobotDataset
_base = _cls.from_config
if "training_checkpoint" not in inspect.signature(_base).parameters:
    def _indexed(cls, config, *, training_checkpoint=None, **kwargs):
        if training_checkpoint is not None:
            raise ValueError(
                "This smoke uses indexed weights-only SFT, not streaming resume"
            )
        return _base(config, **kwargs)

    _cls.from_config = classmethod(_indexed)

if __name__ == "__main__":
    runpy.run_module("tools.train", run_name="__main__")
