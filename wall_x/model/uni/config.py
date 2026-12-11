"""Typed uni model and model-local optimization configuration."""

from dataclasses import dataclass, field
from typing import Optional

from wall_x.config.model_config import ModelConfig
from wall_x.config.registry import register_model_config


@dataclass
class UniOptimizationConfig:
    """Performance-only switches; none changes the uni task contract."""

    compile_mot: bool = False
    fuse_qkv: bool = False
    checkpoint_attention: bool = True
    cache_static_action_rope: bool = False
    prompt_cache_size: int = 0
    vae_latent_cache_size: int = 0
    fsdp_reshard_after_forward: Optional[bool] = None


@register_model_config("uni")
@dataclass
class UniModelConfig(ModelConfig):
    architecture: str = "wan22_5b"
    action_dim: int = 26
    action_horizon: int = 32
    video_frames: int = 9
    video_stride: int = 4
    dtype: str = "bf16"
    asset_dir: str = "assets/wan22"
    tokenizer_max_len: int = 128
    action_dit_pretrained_path: Optional[str] = None
    benchmark_random_codecs: bool = False
    use_gradient_checkpointing: bool = True
    num_history_frames: int = 0
    history_interval: int = 32
    action_video_read_mode: str = "current_only"
    history_trainable: bool = False
    history_attention_mode: str = "causal"
    history_sampling: str = "sparse"
    # uni owns its normalization in the NPZ backend, just like MoT owns
    # its bridge. This skips Wall-X's unrelated robot-stat normalizer builder.
    mot_enabled: bool = True
    optimizations: UniOptimizationConfig = field(
        default_factory=UniOptimizationConfig
    )

    def __post_init__(self):
        if self.action_dim <= 0:
            raise ValueError("model.action_dim must be positive")
        if self.action_horizon != 32 or self.video_frames != 9 or self.video_stride != 4:
            raise ValueError("uni requires action_horizon=32, video_frames=9 and video_stride=4")
        if self.dtype not in ("fp32", "bf16"):
            raise ValueError("model.dtype must be fp32 or bf16")
        if self.num_history_frames not in (0, 5):
            raise ValueError("model.num_history_frames must be 0 or 5")
        if self.num_history_frames and self.history_interval != 32:
            raise ValueError("uni H5 requires history_interval=32")
        if self.optimizations.prompt_cache_size < 0 or self.optimizations.vae_latent_cache_size < 0:
            raise ValueError("uni encoder cache sizes must be non-negative")

    def legacy_model_dict(self) -> dict:
        """Translate to the untouched runtime's original flat model mapping."""
        value = {
            "architecture": self.architecture,
            "action_dim": self.action_dim,
            "action_horizon": self.action_horizon,
            "video_frames": self.video_frames,
            "video_stride": self.video_stride,
            "dtype": self.dtype,
            "asset_dir": self.asset_dir,
            "tokenizer_max_len": self.tokenizer_max_len,
            "action_dit_pretrained_path": self.action_dit_pretrained_path,
            "benchmark_random_codecs": self.benchmark_random_codecs,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "num_history_frames": self.num_history_frames,
            "history_interval": self.history_interval,
            "action_video_read_mode": self.action_video_read_mode,
            "history_trainable": self.history_trainable,
            "history_attention_mode": self.history_attention_mode,
            "history_sampling": self.history_sampling,
        }
        for name in (
            "compile_mot", "fuse_qkv", "checkpoint_attention",
            "cache_static_action_rope", "prompt_cache_size",
            "vae_latent_cache_size", "fsdp_reshard_after_forward",
        ):
            value[name] = getattr(self.optimizations, name)
        return value
