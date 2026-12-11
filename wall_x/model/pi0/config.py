"""Typed config for the internal PI0 model family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from wall_x.config.model_config import ModelConfig
from wall_x.config.registry import register_model_config


@register_model_config("pi0", "pi05")
@dataclass
class PI0ModelConfig(ModelConfig):
    """PI0/PI05 model config."""

    config_path: Optional[str] = None
    processor_path: str = ""
    pretrained_path: Optional[str] = None
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    pi05: bool = False
    max_token_len: int = 48
    max_state_dim: int = 32
    max_action_dim: int = 32
    proj_width: int = 1024
    num_steps: int = 10
    dtype: str = "bfloat16"
    # Training-time RTC: >0 enables per-token prefix masking during training.
    max_delay: int = 0
    # Mask right-padded action timesteps from flow-matching loss (requires
    # ``action_valid_mask`` in batch from dataset v2 ActionProcessor).
    mask_padded_action_loss: bool = False
    # Zero out noise on right-padded action dims in forward(). Off by
    # default — see PI0Config.zero_padded_noise.
    zero_padded_noise: bool = False
    # Include right-padded action dims in flow-matching loss reduction.
    # Off by default (slice to :action_dim). True 时对全 max_action_dim 维 mean，
    # 与 JAX openpi pi0.py:251 axis=-1 等价 — 详见 PI0Config 注释。
    include_padded_action_in_loss: bool = False
    # Fuse qkv / gate_up projection matmuls. True (default) = production perf;
    # False = split q/k/v + gate/up (required for bf16 byte-equal vs. an unfused
    # baseline). See PI0Config.use_fused_projections.
    use_fused_projections: bool = True
    # Vision encoder batching in embed_prefix: True (default) = single batched
    # SigLIP forward; False = per-camera loop (required for byte-equal vs. a
    # per-camera reference — bf16 cuBLAS kernel dispatch differs across batch size). See
    # PI0Config.use_batched_vision_encoder.
    use_batched_vision_encoder: bool = True
    # Op fusion toggles for joint paligemma+expert forward. All default False
    # (byte-equal-class drop-in). See PI0Config docstring for details.
    sdpa_force_flash_attn: bool = False
    sdpa_enable_gqa: bool = False
    # rope_backend: "native" | "flash_attn" | "xcompute". See PI0Config for the
    # accuracy/perf tradeoffs of each backend. Default native = inline path.
    rope_backend: str = "native"
    use_fused_rmsnorm: bool = False
    # xcompute kernel backend for adaptive RMSNorm (pi05 expert post_attn_ln).
    # Requires xcompute package importable; raise at init time if not.
    use_xcompute_adarms: bool = False
    # flash_attn triton layer_norm_fn for SigLIP vision_tower LayerNorms (27
    # encoder layers × 2 + post_layernorm). Replaces aten::layer_norm with a
    # single fused triton kernel (fp32 intermediate, byte-equal-ish to
    # F.layer_norm). Falls back to F.layer_norm when flash_attn is unavailable.
    use_fused_layernorm: bool = False
    # xcompute.activ_and_mul fused GeGLU for GemmaMLP (paligemma+expert MLPs).
    # Forward saves only packed gate_up [B,S,2I] instead of act(gate)+act(gate)*up
    # two [B,S,I] tensors — shaves ~[B,S,I] bf16 / layer of saved activations.
    # Requires use_fused_projections=True (provides the packed gate_up). See
    # PI0Config.use_fused_geglu for the L0/stage-3 align verdict.
    use_fused_geglu: bool = False


__all__ = ["PI0ModelConfig"]
