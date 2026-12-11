"""Independent model family; old VAP configuration and defaults are untouched."""

from copy import copy
from dataclasses import dataclass

from wall_x.config.registry import register_model_config
from wall_x.model.vap.runtime.config import VAPModelConfig as RuntimeVAPModelConfig


@register_model_config("vap")
@dataclass
class VAPModelConfig(RuntimeVAPModelConfig):
    architecture_version: str = "vap.qwen_joint_ivava.v2"
    text_encoder_backend: str = "qwen35_online"
    text_projector_output_dim: int = 3072
    # VAP keeps the Video Expert at Wan width but uses a narrower Action
    # Expert to reduce optimizer/FSDP state and activation cost.
    action_expert_dim: int = 1024
    text_injection_mode: str = "joint_ivava_prefix"
    condition_attention_mode: str = "bidirectional"
    condition_timestep_mode: str = "fixed_clean"
    text_position_mode: str = "negative_time_4d"
    first_frame_memory_injection_mode: str = "prefix_self_attention"

    def __post_init__(self):
        if self.text_encoder_backend not in {"qwen35_online", "qwen35_cache"}:
            raise ValueError("VAP requires frozen Qwen3.5 online or raw cache, not T5")
        # Reuse horizon/flow/memory validation without changing the legacy
        # validator's 4096-dimensional Qwen-to-T5 bridge contract.
        legacy = copy(self)
        legacy.architecture_version = "vap.legacy.v1"
        legacy.text_projector_output_dim = 4096
        RuntimeVAPModelConfig.__post_init__(legacy)
        for name, value in vars(legacy).items():
            if name not in {"text_projector_output_dim", "architecture_version"}:
                setattr(self, name, value)
        expected = {
            "architecture_version": "vap.qwen_joint_ivava.v2",
            "text_injection_mode": "joint_ivava_prefix",
            "condition_attention_mode": "bidirectional",
            "condition_timestep_mode": "fixed_clean",
            "text_position_mode": "negative_time_4d",
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"Unsupported VAP {name}: {getattr(self, name)!r}")
        if self.text_projector_output_dim != 3072:
            raise ValueError("VAP Wan2.2-5B text projector must output 3072, not T5's 4096")
        if self.action_expert_dim != 1024:
            raise ValueError(
                "VAP action_expert_dim is fixed at 1024; "
                "the historical 1536-wide Action Expert is not supported"
            )
        if self.first_frame_memory_enabled and self.first_frame_memory_injection_mode != "prefix_self_attention":
            raise ValueError("VAP supports prefix Memory only")
        if self.action_xm_best_of_k != 1 or self.action_soar_mode != "off":
            raise ValueError("VAP joint v2 has not validated XM/SOAR auxiliary sampling")
        if (self.validation or {}).get("action_openloop", False):
            raise ValueError("VAP trainer supports diffusion-loss validation; legacy openloop serving is incompatible")
