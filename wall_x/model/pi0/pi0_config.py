"""PI0 model configuration."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PI0Config:
    """Configuration for PI0 model."""

    # Model architecture
    dtype: str = "bfloat16"
    # Keep the complete PaliGemma prefix parameter tree in checkpoint fp32
    # while ``dtype`` continues to control bf16 serving compute/autocast.
    keep_prefix_params_float32: bool = False
    batch_size: int = 1
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    pi05: bool = False  # If True, use PI05 variant
    use_state_string_representation: bool = (
        False  # PI05: embed discretized state in text prompt
    )

    # Action and state dimensions
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48

    # Wallx specific configurations
    max_state_dim: int = 32
    max_action_dim: int = 32
    proj_width: int = 1024
    num_steps: int = 10  # Flow matching steps for inference

    # CUDA graph acceleration for denoise loop
    use_cuda_graph: bool = False

    # Attention implementation for the joint prefix+suffix forward in
    # Pi0JointGemmaLayer (training path).
    # None / "sdpa" -> F.scaled_dot_product_attention (default, faster, lower memory)
    # "eager"       -> manual softmax(QK^T)·V (pick this when doing bf16
    #                  byte-equal alignment against an eager reference).
    # "fa2_varlen"  -> n-block flash_attn_varlen_func。利用 pi05 mask 实为
    #                  blockwise（prefix 双向 + suffix attend 全序列）的结构，
    #                  按 att_masks cumsum 通用拆成 per-block 无 mask varlen
    #                  call；padding 由 cu_seqlens 物理剔除（变长 instruction
    #                  原生支持）、GQA 不展开（省 repeat_kv）、q/k/v 全程
    #                  BSHD（省 rope 后 transpose+contiguous 对）。动机：
    #                  head_dim=256 上 mem-efficient SDPA backward 是单步最大
    #                  kernel 项；其他后端不支持该尺寸。数值 vs
    #                  sdpa 为 bf16 舍入级（~2e-3），非 byte-equal。
    # Inference-time paligemma / gemma_expert HF forwards are still forced to
    # "sdpa" inside sample_actions — this flag only gates the training joint path.
    attn_implementation: Optional[str] = None

    # Whether to fuse projection matmuls:
    # True (default)  -> qkv_proj (cat of q/k/v) and gate_up_proj (cat of gate/up).
    #                    One large matmul replaces 3 / 2 small ones — faster on
    #                    GPU and reduces FSDP allgather count.
    # False           -> legacy split q_proj/k_proj/v_proj, gate_proj/up_proj.
    #                    Required for byte-equal alignment vs. an unfused
    #                    baseline (bf16 fused vs. split accumulation differs).
    # Changes parameter layout — when loading a checkpoint that disagrees with
    # the current setting, ``pi0_model_adapter.load_weights`` concatenates split
    # checkpoint weights into the fused tensors on the fly.
    use_fused_projections: bool = True

    # Vision encoder batching strategy in embed_prefix (training path).
    # True (default)  -> torch.cat(images) → 1 SigLIP forward (batch N*B), split.
    #                    Better GPU utilization, especially with N=3 wrist+base
    #                    cameras. Math-equivalent to per-camera loop in theory
    #                    (SigLIP uses LayerNorm, batch dim decoupled, dropout=0).
    # False           -> Per-camera loop: N separate SigLIP forwards (batch B each).
    #                    Required for byte-equal alignment vs. a reference that
    #                    runs SigLIP per camera. bf16 cuBLAS dispatches different
    #                    kernels (e.g. split-K) based on M=N*B vs M=B, so the
    #                    batched path is not bit-equal to the per-cam loop even
    #                    though it is mathematically equivalent.
    use_batched_vision_encoder: bool = True

    # Op fusion toggles for the joint paligemma+expert forward (training path).
    # All default False — opt-in perf, byte-equal-class drop-in when disabled.
    #
    # sdpa_force_flash_attn: wrap F.scaled_dot_product_attention with
    #   sdpa_kernel([SDPBackend.FLASH_ATTENTION]) so PyTorch's autoselect cannot
    #   pick the slower mem-efficient backend. Supported devices can use FA2.
    # sdpa_enable_gqa: skip materialized GQA expansion via repeat_kv and pass
    #   enable_gqa=True to SDPA. Requires PyTorch>=2.5. Only effective for
    #   attn_implementation="sdpa". Saves ~7/8 of k/v memory traffic when
    #   num_kv_heads=1 (gemma 2B paligemma).
    # rope_backend: which RoPE implementation runs in joint VLM+expert layers.
    #   "native"     -> inline modeling_gemma.apply_rotary_pos_emb (~8 elementwise
    #                   kernels). Byte-equal-class baseline.
    #   "flash_attn" -> flash_attn.layers.rotary.apply_rotary_emb (1 kernel,
    #                   bf16 FMA). Requires uniform cos/sin across batch — pi05
    #                   fixed-length training sequences satisfy this; runtime
    #                   assert raises otherwise. Accumulates ~1.75% scalar_loss
    #                   drift vs native baseline over 18 layers.
    #   "xcompute"   -> xcompute.rope cuda kernel (fp32-internal math, cast bf16
    #                   on epilogue). fp32-ULP level diff vs native baseline.
    # use_fused_rmsnorm: replace inline GemmaRMSNorm._norm + scale (5 kernels)
    #   with flash_attn.ops.triton.layer_norm.rms_norm_fn (1 kernel). Only the
    #   vanilla path (cond=None) is fused; adaptive RMSNorm (pi05 action
    #   expert) keeps the inline implementation.
    # use_xcompute_adarms: route the adaptive RMSNorm path (pi05 expert
    #   post_attn_ln, cond != None) through xcompute.adarmsnorm — fuses
    #   variance + rsqrt + (1+scale)*norm + shift + gate split into one kernel.
    #   When False, adaptive path stays inline (fp32 math). Vanilla RMSNorm
    #   path is unaffected (still gated by use_fused_rmsnorm).
    # use_fused_layernorm: replace SigLIP vision_tower LayerNorms
    #   (SiglipEncoderLayer.layer_norm1/2 ×27 + SiglipVisionTransformer.post_layernorm)
    #   with flash_attn.ops.triton.layer_norm.layer_norm_fn. fp32 intermediate
    #   variance + fused affine in one triton kernel. Byte-equal-ish to
    #   F.layer_norm (max_abs_diff < 0.05 vs PT, mean ~ULP). Replaces ~54
    #   aten::layer_norm zones in vision_tower flame chart.
    #   Earlier xcompute.layernorm experiment dropped: kernel produces wrong
    #   output scale (max_abs_diff vs PT = 12.7 at SigLIP shape) → NaN after
    #   27-layer accumulation.
    # use_fused_geglu: wrap GemmaMLP's `act(gate) * up` in an autograd
    #   Function backed by xcompute.activ_and_mul. The inline path saves two
    #   [B, S, I] bf16 activations (`act(gate)` + `act(gate)*up`); the fused
    #   path saves only the packed `gate_up` [B, S, 2I] already alive via
    #   gate/up views, shaving ~[B, S, I] bf16 per layer per tower. At pi05
    #   1-node (B=32, S≈850, I=16384) that's ~850 MiB / prefix tower / layer
    #   non-ckpt, ~10 GiB across 12 layers × 2 towers.
    #   Only kicks in when use_fused_projections=True (split path has no
    #   packed buffer to feed the kernel). Activation is `gelu_pytorch_tanh`
    #   (PaliGemma's hidden_act), matched by the kernel's fp32-internal GELU.
    sdpa_force_flash_attn: bool = False
    sdpa_enable_gqa: bool = False
    rope_backend: str = "native"
    use_fused_rmsnorm: bool = False
    use_xcompute_adarms: bool = False
    use_fused_layernorm: bool = False
    use_fused_geglu: bool = False

    # Training-time RTC: simulate inference-time prefix conditioning during training.
    # When > 0, delays are sampled uniformly from [0, max_delay) per sample; prefix
    # positions get t=0 (GT) and are excluded from the loss. 0 disables (standard FM).
    # Should be <= action_horizon. Mirrors openpi Pi0Config.max_delay.
    max_delay: int = 0

    # Mask right-padded action timesteps from flow-matching loss.
    # Dataset v2's ActionProcessor preserves NaN at right-padded positions and
    # emits ``action_valid_mask`` [B, H] (bool). When True, forward() consumes
    # the mask: NaN actions are nan_to_num'd to 0 to keep math clean, then per-
    # timestep loss is reduced via per-sample sum/valid_count.
    # When False (or mask absent), all positions count — old behavior preserved.
    mask_padded_action_loss: bool = False

    # Zero out noise on right-padded action dims (``noise[..., action_dim:] = 0``)
    # in forward(). `actions` are 0-padded in those dims, so any non-zero noise
    # there leaks into the action embedding and biases the flow target.
    # Off by default; sample_actions paths are not gated yet (TODO).
    zero_padded_noise: bool = False

    # Include right-padded action dims in flow-matching loss reduction.
    # Default False  -> 切片 ``[:, :, :action_dim]`` 只对前 action_dim 个真实维计算 MSE
    #                   （wall-x 历史行为：语义上 pad 维无监督，不该入 loss）。
    # True           -> 不切，对全 ``max_action_dim`` 维 mean，与 JAX openpi pi0.py:251
    #                   ``jnp.mean(jnp.square(v_t - u_t), axis=-1)`` 等价。pad 维提供 free
    #                   regularization 让 model 学 v_t_pad → 0，在 zero_padded_noise=True
    #                   下副作用很小。
    # 仅影响 loss 数值；real action dim 上的 gradient 不变。
    include_padded_action_in_loss: bool = False

    # Image configuration
    image_keys: tuple = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    image_resolution: tuple = (224, 224)

    # Wallx image feature names (will be mapped to openpi keys)
    wallx_image_keys: tuple = ("face_view", "left_wrist_view", "right_wrist_view")

    # DOF configuration (for wallx)
    dof_config: dict = field(default_factory=dict)
    agent_pos_config: dict = field(default_factory=dict)

    def __post_init__(self):
        """Post-initialization validation."""
        if self.max_token_len is None:
            self.max_token_len = 200 if self.pi05 else 48
