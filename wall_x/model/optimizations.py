"""Strict, model-local mapping from recipe optimization keys to legacy hooks.

The migrated model implementations still contain well-tested environment-based
switch points. One process trains exactly one model family, so the adapter may
bind its declared switches once at startup. Unknown keys fail rather than being
silently ignored; host/NCCL settings deliberately remain outside this mapping.
"""

import os


_VAP_SWITCHES = {
    "physical_attention": "VAP_PHYSICAL_ATTENTION",
    "text_capacity": "VAP_TEXT_CAPACITY",
    "flex_block_size": "VAP_FLEX_BLOCK_SIZE",
    "fused_qkv_pack": "VAP_FUSED_QKV_PACK",
    "grouped_qkv": "VAP_GROUPED_QKV",
    "fused_linear_qkv": "VAP_FUSED_LINEAR_QKV",
    "fused_rope": "VAP_FUSED_ROPE",
    "rope_forward_cache": "VAP_ROPE_FORWARD_CACHE",
    # Compatibility only; ForwardRoPECache always retains FP32 phases.
    "rope_fp32_cache": "VAP_ROPE_FP32_CACHE",
    "compile_blocks": "VAP_COMPILE_BLOCKS",
    "compile_mode": "VAP_COMPILE_MODE",
    "compile_aux": "VAP_COMPILE_AUX",
    "compile_rmsnorm": "VAP_COMPILE_RMSNORM",
    "compile_vae_encode": "VAP_COMPILE_VAE_ENCODE",
    "compile_vae_memory": "VAP_COMPILE_VAE_MEMORY",
    "vae_compile_mode": "VAP_VAE_COMPILE_MODE",
    "vae_channels_last": "VAP_VAE_CHANNELS_LAST",
    "vae_encode_chunk_size": "VAP_VAE_ENCODE_CHUNK_SIZE",
    "vae_pipeline": "VAP_VAE_PIPELINE",
    "vae_pixel_range": "VAP_VAE_PIXEL_RANGE",
    "flex_attention_low_resource": "VAP_FLEX_ATTENTION_LOW_RESOURCE",
    "fast_validated_inputs": "VAP_FAST_VALIDATED_INPUTS",
    "skip_component_grad_norms": "VAP_SKIP_COMPONENT_GRAD_NORMS",
    "output_metrics": "VAP_OUTPUT_METRICS",
    "packed_log_metrics": "VAP_PACKED_LOG_METRICS",
    "qwen35_cache_gpu_resident": "VAP_QWEN35_CACHE_GPU_RESIDENT",
    "precision_path": "VAP_PRECISION_PATH",
    "foreach_adamw": "DMUON_FOREACH_ADAMW",
}

_VGA_SWITCHES = {
    "rcm_cache_inference_history": "WALLX_RCM_CACHE_INFERENCE_HISTORY",
    "cross_kv_packed": "WALLX_CROSS_KV_PACKED",
    "mot_compile_blocks": "WALLX_MOT_COMPILE_BLOCKS",
    "mot_compile_block_start": "WALLX_MOT_COMPILE_BLOCK_START",
    "mot_compile_cudagraphs": "WALLX_MOT_COMPILE_CUDAGRAPHS",
    "mot_frame_sparse": "WALLX_MOT_FRAME_SPARSE",
    "mot_history_compact": "WALLX_MOT_HISTORY_COMPACT",
    "mot_history_fast_attention": "WALLX_MOT_HISTORY_FAST_ATTENTION",
    "mot_history_debug": "WALLX_MOT_HISTORY_DEBUG",
    "vae_full_sequence": "WALLX_VAE_FULL_SEQUENCE",
    "fused_pointwise": "WALLX_FUSED_POINTWISE",
    "pointwise_cudagraphs": "WALLX_POINTWISE_CUDAGRAPHS",
    "fused_residual_norm": "WALLX_FUSED_RESIDUAL_NORM",
    "manual_residual_norm": "WALLX_MANUAL_RESIDUAL_NORM",
    "fsdp_root_shard": "WALLX_FSDP_ROOT_SHARD",
    "fsdp_joint_block": "WALLX_FSDP_JOINT_BLOCK",
    "fsdp_reshard_after_forward": "WALLX_FSDP_RESHARD_AFTER_FORWARD",
    "fsdp_reshard_checkpointed_blocks": "WALLX_FSDP_RESHARD_CHECKPOINTED_BLOCKS",
    "hsdp_replicate_degree": "WALLX_HSDP_REPLICATE_DEGREE",
}


def apply_model_optimizations(model_type, optimizations):
    values = optimizations or {}
    if not isinstance(values, dict):
        raise TypeError(f"model.optimizations for {model_type} must be a mapping")
    switches = _VAP_SWITCHES if model_type == "vap" else _VGA_SWITCHES
    unknown = sorted(set(values) - set(switches))
    if unknown:
        raise ValueError(
            f"Unknown model.optimizations for {model_type}: {unknown}; "
            f"supported keys are {sorted(switches)}"
        )
    for name, value in values.items():
        env_name = switches[name]
        if isinstance(value, bool):
            value = "1" if value else "0"
        os.environ[env_name] = str(value)
