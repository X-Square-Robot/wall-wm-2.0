"""Request-local exact joint Text/IVAVA cache. No weights or global state.

Only clean, causally earlier tokens are cached, in post-RoPE [B,H,S,D]
storage. Rebuild on every rolling window (Text attends to the current I).
Memory/State-FiLM are explicitly unsupported in this first serving version.
"""
from dataclasses import dataclass
import torch
from wm_infer.models.vap.base.layout import ActionStageLayout


@dataclass(frozen=True)
class JointActionPrefixCache:
    layers: tuple
    positions: torch.Tensor
    key_valid: torch.Tensor
    owner: int


@torch.no_grad()
def prefill(core, video, action, *, active_action_chunk, video_timestep,
            action_timestep, video_position_ids, action_position_ids,
            condition_video_tokens, video_camera_ids, text_context,
            text_valid_mask, state_condition=None, first_frame_memory=None):
    if core.training or torch.is_grad_enabled():
        raise RuntimeError("prefix cache is inference-only")
    if core.state_film is not None or state_condition is not None or first_frame_memory is not None:
        raise NotImplementedError("VAP prefix cache does not support Memory/State-FiLM")
    future = video.shape[1] - condition_video_tokens
    if future <= 0 or future % core.num_chunks or action.shape[1] % core.num_chunks:
        raise ValueError("prefix cache needs a full equal-chunk IVAVA window")
    layout = ActionStageLayout(core.num_chunks, active_action_chunk, condition_video_tokens,
                               future // core.num_chunks, action.shape[1] // core.num_chunks)
    nv, na = layout.num_video_tokens, layout.num_action_tokens
    start = na - layout.action_tokens_per_chunk
    if video_timestep.shape != video.shape[:2] or action_timestep.shape != action.shape[:2]:
        raise ValueError("cache requires explicit per-token timesteps")
    if torch.count_nonzero(video_timestep[:, :nv]) or torch.count_nonzero(action_timestep[:, :start]):
        raise ValueError("cached prefix must be clean (timestep zero)")
    output, cache = core(
        video[:, :nv], action[:, :na], video_timestep=video_timestep[:, :nv],
        action_timestep=action_timestep[:, :na], video_position_ids=video_position_ids[:, :nv],
        action_position_ids=action_position_ids[:, :na], condition_video_tokens=condition_video_tokens,
        video_camera_ids=video_camera_ids[:, :nv], text_context=text_context,
        text_valid_mask=text_valid_mask, layout=layout, capture_action_prefix_rank=layout.active_rank)
    return output.action_velocity[:, start:na], cache


@torch.no_grad()
def decode(core, active_actions, *, action_timestep, prefix_cache, state_condition=None):
    if core.training:
        raise RuntimeError("prefix cache is inference-only")
    if not isinstance(prefix_cache, JointActionPrefixCache) or prefix_cache.owner != id(core):
        raise ValueError("cache belongs to a different model or cache format")
    if state_condition is not None or core.state_film is not None:
        raise NotImplementedError("VAP prefix cache does not support State-FiLM")
    if (active_actions.ndim != 3 or active_actions.shape[-1] != core.action_input_dim
            or active_actions.shape[:2] != prefix_cache.positions.shape[:2]
            or len(prefix_cache.layers) != len(core.blocks)):
        raise ValueError("active action shape/layers differ from cache")
    if action_timestep.shape not in (active_actions.shape[:1], active_actions.shape[:2]):
        raise ValueError("active action timestep must be [B] or [B,S]")
    action = core.action_identity(core.action_encoder(active_actions))
    time = core.action_time.embed(action_timestep, dtype=action.dtype)
    mod = core.action_time.project(time, dtype=action.dtype)
    for block, cache in zip(core.blocks, prefix_cache.layers):
        action = block.forward_cached_action(action, time_mod=mod,
            positions=prefix_cache.positions, cache=cache, key_valid=prefix_cache.key_valid)
    return core.action_head(action, time)
