"""Compatibility exports for VAP training and parent adapter APIs."""
from wall_x.model.vap.runtime.backbone import load_wan22_5b_video_base
from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter
from wall_x.trainer.adapters.vap_model_adapter import VAPAdapter
from wall_x.model.vap.training import VAPTrainingModel

__all__ = ["VAPBaseAdapter", "VAPAdapter", "VAPTrainingModel", "load_wan22_5b_video_base"]
