"""Typed VGA-35B model configuration."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from wall_x.config.model_config import ModelConfig
from wall_x.config.registry import register_model_config

STAGES = ("video_lora", "action_expert")


@register_model_config("vga_35b")
@dataclass
class VGA35BModelConfig(ModelConfig):
    """Stage ``video_lora`` trains LoRA adapters on the video DiT; stage
    ``action_expert`` freezes the video DiT with the stage A adapters and
    trains the layer-paired action expert."""

    stage: str = "video_lora"
    base_dir: str = ""
    silence_latents: str = ""
    lora_rank: int = 384
    lora_init_seed: int = 0
    lora_strength: float = 1.0
    video_lora_path: Optional[str] = None
    action_init_seed: int = 0
    # Sigma shift of the video (stage A) and action (stage B) timesteps.
    shift: float = 12.0
    # Uniform range of the video noise level in stage B.
    video_sigma: List[float] = field(default_factory=lambda: [0.28333333333333355, 0.3833333333333335])
    text_dropout: float = 0.05
    text_dropout_seed: int = 0
    # {boxes: {layout: {level: [[y0, x0, y1, x1], ...]}}, levels: {level: factor},
    #  episode_type_levels: {episode_type: {level: factor}},
    #  match_levels: [{episode_type, topic_prefix?, camera_raw_names?, levels}]}
    region_weight: Optional[Dict[str, Any]] = None
    # True: no robot-stat normalizer (the events backend emits normalized actions).
    mot_enabled: bool = True
    # Checkpoints keep only the trainable parameters and their EMA; the frozen weights are
    # rebuilt from base_dir (and video_lora_path) when a run starts or resumes.
    save_trainable_only: bool = False

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"model.stage must be one of {STAGES}")
        if self.stage == "action_expert" and not self.video_lora_path:
            raise ValueError("model.video_lora_path is required for the action_expert stage")
