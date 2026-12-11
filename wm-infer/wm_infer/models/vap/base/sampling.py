from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from wm_infer.wan.scheduler import WanContinuousFlowMatchScheduler

from .memory import FirstFrameMemoryTokens
from .rope import action_position_ids
from .stages import ARStage
from .wan_bridge import EncodedFirstFrameMemory, EncodedVideoSequence, PatchedVideoSequence, patchify_video_sequence, patchify_video_sequence_with_memory, unpatchify_video_sequence

if TYPE_CHECKING:
    from ..loading import JointPolicy


@dataclass(frozen=True)
class VAPActionRolloutChunkSample:
    """One generated action chunk inside the fixed two-slot VAP window."""

    actions: torch.Tensor
    generated_chunk: torch.Tensor
    active_slot: int


@dataclass(frozen=True)
class _SamplingState:
    video: torch.Tensor
    action: torch.Tensor
    view_ids: torch.Tensor
    text_context: torch.Tensor
    action_positions: torch.Tensor
    raw_frames: int
    latent_frames_per_chunk: int
    action_steps_per_chunk: int
    temporal_stride: int
    state_condition: torch.Tensor | None
    first_frame_memory: EncodedFirstFrameMemory | None


def _flow_schedule(flow, device):
    steps = int(flow["inference_steps"])
    if steps <= 0:
        raise ValueError("inference_steps must be positive")
    grid = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return WanContinuousFlowMatchScheduler.timesteps_and_deltas(
        grid, shift=float(flow["shift"]), time_scale=float(flow["train_timesteps"])
    )


def _step_chunk(sample, velocity, delta, *, dim, chunk: slice):
    updated = sample.clone()
    active = updated.narrow(dim, chunk.start, chunk.stop - chunk.start)
    active.copy_(WanContinuousFlowMatchScheduler.step(velocity, delta, active))
    return updated


def _prepare_sampling_state(
    model: "JointPolicy",
    *,
    condition_video_latents: torch.Tensor,
    view_ids: torch.Tensor,
    text_context: torch.Tensor,
    generator: torch.Generator | None,
    video_noise: torch.Tensor | None,
    action_noise: torch.Tensor | None,
    state_condition: torch.Tensor | None = None,
    first_frame_memory: EncodedFirstFrameMemory | None = None,
) -> _SamplingState:
    config = model.config
    core = model.core
    if condition_video_latents.ndim != 6 or condition_video_latents.shape[3] != 1:
        raise ValueError("condition_video_latents must be [B,V,C,1,H,W]")
    batch_size, num_views, channels, _, height, width = condition_video_latents.shape
    if tuple(view_ids.shape) != (batch_size, num_views):
        raise ValueError("view_ids must be [B,V]")
    if text_context.ndim != 3 or text_context.shape[0] != batch_size:
        raise ValueError("text_context must be [B,L,C]")

    parameter = next(core.parameters())
    device, dtype = parameter.device, model.torch_dtype
    condition = condition_video_latents.to(device=device, dtype=dtype)
    view_ids = view_ids.to(device=device, dtype=torch.long)
    text_context = text_context.to(device=device, dtype=dtype)
    memory_enabled = bool(getattr(config, "first_frame_memory_enabled", False))
    if memory_enabled != (first_frame_memory is not None):
        raise ValueError("first-frame memory config and encoded Anchor Bank must agree")
    if first_frame_memory is not None:
        available_view_keys = tuple(f"view{index + 1}" for index in range(num_views))
        if not first_frame_memory.view_keys or len(
            set(first_frame_memory.view_keys)
        ) != len(first_frame_memory.view_keys):
            raise ValueError("first-frame memory views must be non-empty and unique")
        missing_view_keys = tuple(
            key
            for key in first_frame_memory.view_keys
            if key not in available_view_keys
        )
        if missing_view_keys:
            raise ValueError(
                "first-frame memory views are absent from serving input: "
                f"{missing_view_keys}; available={available_view_keys}"
            )
        history_offsets = tuple(getattr(config, "history_offsets", ()))
        memory_slots = 1 + len(history_offsets) if history_offsets else 1
        expected_memory_shape = (
            batch_size,
            len(first_frame_memory.view_keys),
            channels,
            memory_slots,
            height,
            width,
        )
        if tuple(first_frame_memory.latents.shape) != expected_memory_shape:
            raise ValueError(
                "first-frame memory latent shape "
                f"{tuple(first_frame_memory.latents.shape)} != "
                f"{expected_memory_shape}"
            )
        expected_slot_shape = (batch_size, memory_slots)
        if history_offsets:
            if first_frame_memory.valid is None or first_frame_memory.age_steps is None:
                raise ValueError(
                    "history memory requires explicit per-slot valid and age_steps"
                )
            if tuple(first_frame_memory.valid.shape) != expected_slot_shape:
                raise ValueError(
                    "history memory valid shape "
                    f"{tuple(first_frame_memory.valid.shape)} != {expected_slot_shape}"
                )
            if tuple(first_frame_memory.age_steps.shape) != expected_slot_shape:
                raise ValueError(
                    "history memory age_steps shape "
                    f"{tuple(first_frame_memory.age_steps.shape)} != "
                    f"{expected_slot_shape}"
                )
        elif first_frame_memory.valid is not None:
            raise ValueError(
                "per-slot history validity was supplied with empty history_offsets"
            )
        first_frame_memory = replace(
            first_frame_memory,
            latents=first_frame_memory.latents.to(device=device, dtype=dtype),
            age_steps=(
                first_frame_memory.age_steps.to(device=device, dtype=torch.long)
                if first_frame_memory.age_steps is not None
                else None
            ),
            valid=(
                first_frame_memory.valid.to(device=device, dtype=torch.bool)
                if first_frame_memory.valid is not None
                else None
            ),
        )
    if getattr(core, "state_film", None) is None:
        if state_condition is not None:
            raise ValueError("state_condition was provided but State FiLM is disabled")
    else:
        if state_condition is None:
            raise ValueError("State FiLM is enabled; provide the current window S0")
        if state_condition.ndim not in (2, 3) or state_condition.shape[0] != batch_size:
            raise ValueError("state_condition must be [B,D], [B,1,D], or [B,E,D]")
        state_condition = state_condition.to(device=device, dtype=dtype)
    num_chunks = int(config.num_interleave_chunks)
    video_frames_per_chunk = int(config.video_frames_per_chunk)
    vae_stride = int(config.vae_temporal_stride)
    latent_frames_per_chunk = video_frames_per_chunk // vae_stride
    action_steps_per_chunk = int(config.action_steps_per_chunk)
    future_latent_shape = (
        batch_size,
        num_views,
        channels,
        num_chunks * latent_frames_per_chunk,
        height,
        width,
    )
    action_shape = (
        batch_size,
        num_chunks * action_steps_per_chunk,
        int(core.action_input_dim),
    )
    if video_noise is None:
        video_noise = torch.randn(
            future_latent_shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
    else:
        video_noise = video_noise.to(device=device, dtype=dtype)
    if action_noise is None:
        action_noise = torch.randn(
            action_shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
    else:
        action_noise = action_noise.to(device=device, dtype=dtype)
    if tuple(video_noise.shape) != future_latent_shape:
        raise ValueError(
            f"video_noise shape {tuple(video_noise.shape)} != {future_latent_shape}"
        )
    if tuple(action_noise.shape) != action_shape:
        raise ValueError(
            f"action_noise shape {tuple(action_noise.shape)} != {action_shape}"
        )

    return _SamplingState(
        video=torch.cat((condition, video_noise), dim=3),
        action=action_noise,
        view_ids=view_ids,
        text_context=text_context,
        action_positions=action_position_ids(
            batch_size,
            num_chunks,
            action_steps_per_chunk,
            chunk_stride=action_steps_per_chunk,
            device=device,
        ),
        raw_frames=1 + num_chunks * video_frames_per_chunk,
        latent_frames_per_chunk=latent_frames_per_chunk,
        action_steps_per_chunk=action_steps_per_chunk,
        temporal_stride=(vae_stride * action_steps_per_chunk // video_frames_per_chunk),
        state_condition=state_condition,
        first_frame_memory=first_frame_memory,
    )


def _patch_sampling_video(
    model: "JointPolicy",
    state: _SamplingState,
    video: torch.Tensor,
):
    """Patch one sampling window using the checkpoint's Memory injection mode.

    Returns the joint-attention sequence, the original main-video metadata used
    for unpatchification, and an optional external gated Anchor Bank.
    """

    config = model.config
    num_views = video.shape[1]
    encoded = EncodedVideoSequence(
        latents=video,
        view_keys=tuple(f"view{index + 1}" for index in range(num_views)),
        raw_frames=state.raw_frames,
        num_chunks=int(config.num_interleave_chunks),
        future_latent_frames_per_chunk=state.latent_frames_per_chunk,
    )
    if state.first_frame_memory is None:
        patched = patchify_video_sequence(
                model.core,
                encoded,
                view_ids=state.view_ids,
                chunk_stride=state.action_steps_per_chunk,
                temporal_stride=state.temporal_stride,
            )
        return patched, patched, None
    patched, memory = patchify_video_sequence_with_memory(
        model.core,
        encoded,
        state.first_frame_memory,
        view_ids=state.view_ids,
        memory_grid=tuple(config.first_frame_memory_grid),
        chunk_stride=state.action_steps_per_chunk,
        temporal_stride=state.temporal_stride,
        position_mode=getattr(
            config, "first_frame_memory_position_mode", "window_origin"
        ),
    )
    injection_mode = getattr(
        config,
        "first_frame_memory_injection_mode",
        "gated_cross_attention",
    )
    if injection_mode == "prefix_self_attention":
        return _prepend_first_frame_memory_prefix(patched, memory), patched, None
    if injection_mode != "gated_cross_attention":
        raise ValueError(f"unsupported first-frame memory mode: {injection_mode!r}")
    return patched, patched, memory


def _prepend_first_frame_memory_prefix(
    patched: PatchedVideoSequence,
    memory: FirstFrameMemoryTokens,
) -> PatchedVideoSequence:
    """Prepend Memory as read-only condition-video tokens for joint attention."""

    if memory.tokens.shape[0] != patched.tokens.shape[0]:
        raise ValueError("Memory and Video prefix batch sizes must match")
    if memory.tokens.shape[2] != patched.tokens.shape[2]:
        raise ValueError("Memory and Video prefix embedding dimensions must match")
    if memory.position_ids.device != patched.position_ids.device:
        raise ValueError("Memory and Video prefix position IDs must share a device")
    if memory.camera_ids.device != patched.camera_ids.device:
        raise ValueError("Memory and Video prefix camera IDs must share a device")
    memory_token_count = memory.tokens.shape[1]
    memory_condition_mask = torch.ones(
        patched.tokens.shape[0],
        memory_token_count,
        device=patched.condition_token_mask.device,
        dtype=torch.bool,
    )
    return replace(
        patched,
        tokens=torch.cat((memory.tokens, patched.tokens), dim=1),
        position_ids=torch.cat((memory.position_ids, patched.position_ids), dim=1),
        camera_ids=torch.cat((memory.camera_ids, patched.camera_ids), dim=1),
        condition_token_mask=torch.cat(
            (memory_condition_mask, patched.condition_token_mask), dim=1
        ),
        condition_token_count=patched.condition_token_count + memory_token_count,
        memory_valid=memory.valid,
    )


def _denoise_stage(
    model: "JointPolicy",
    state: _SamplingState,
    stage: ARStage,
) -> _SamplingState:
    config = model.config
    core = model.core
    batch_size = state.video.shape[0]
    flow_config = config.video_flow if stage.is_video else config.action_flow
    timesteps, deltas = _flow_schedule(flow_config, state.video.device)
    video, action = state.video, state.action
    for timestep, delta in zip(timesteps, deltas):
        video_times, action_times = stage.chunk_timesteps(timestep.expand(batch_size), config)
        patched, main_patched, first_frame_memory = _patch_sampling_video(
            model, state, video
        )
        video_timestep = patched.per_token_timestep(video_times)
        action_timestep = action_times.repeat_interleave(state.action_steps_per_chunk, dim=1)
        output = core(
            patched.tokens,
            action,
            video_timestep=video_timestep,
            action_timestep=action_timestep,
            video_position_ids=patched.position_ids,
            condition_video_tokens=patched.condition_token_count,
            action_position_ids=state.action_positions,
            video_camera_ids=patched.camera_ids,
            text_context=state.text_context,
            state_condition=state.state_condition,
            first_frame_memory=first_frame_memory,
            memory_prefix_valid=patched.memory_valid,
        )
        if stage.is_video:
            memory_prefix_token_count = (
                patched.condition_token_count - main_patched.condition_token_count
            )
            main_video_velocity = output.video_velocity[:, memory_prefix_token_count:]
            velocity = unpatchify_video_sequence(
                core, main_video_velocity, main_patched
            )
            chunk = stage.chunk_slice(state.latent_frames_per_chunk, offset=1)  # Skip the observation.
            video = _step_chunk(video, velocity[:, :, :, chunk], delta, dim=3, chunk=chunk)
        else:
            chunk = stage.chunk_slice(state.action_steps_per_chunk)
            action = _step_chunk(action, output.action_velocity[:, chunk], delta, dim=1, chunk=chunk)
    return replace(state, video=video, action=action)


def _denoise_action_stage_with_prefix_kv_cache(
    model: "JointPolicy",
    state: _SamplingState,
    stage: ARStage,
) -> _SamplingState:
    """Denoise A0/A1 while exactly reusing immutable clean-prefix BF16 K/V.

    The first sigma evaluation uses an exact prefix-only causal forward:
    ``I,A0`` for A0 or ``I,A0,V0,A1`` for A1. It captures every layer's
    earlier-stage K/V from that same pass. Later evaluations run only the
    active Action chunk. No approximation, cache quantization, causally
    invisible future token, or noisy-active K/V reuse is involved.
    """

    if stage.is_video:
        raise ValueError("Action prefix KV cache cannot denoise a Video stage")
    if getattr(model.config, "history_offsets", ()):
        # Explicit safe fallback until per-token validity is carried by the
        # active-only cache format. Never silently drop invalid-key masking.
        return _denoise_stage(model, state, stage)
    config = model.config
    core = model.core
    batch_size = state.video.shape[0]
    timesteps, deltas = _flow_schedule(config.action_flow, state.video.device)
    video, action = state.video, state.action
    chunk = stage.chunk_slice(state.action_steps_per_chunk)
    prefix_cache = None

    for step_index, (timestep, delta) in enumerate(zip(timesteps, deltas)):
        if step_index == 0:
            video_times, action_times = stage.chunk_timesteps(timestep.expand(batch_size), config)
            patched, _main_patched, first_frame_memory = _patch_sampling_video(
                model, state, video
            )
            video_timestep = patched.per_token_timestep(video_times)
            action_timestep = action_times.repeat_interleave(state.action_steps_per_chunk, dim=1)
            active_velocity, prefix_cache = core.forward_action_stage_with_prefix_cache(
                patched.tokens,
                action,
                active_action_chunk=stage.chunk_index,
                video_timestep=video_timestep,
                action_timestep=action_timestep,
                video_position_ids=patched.position_ids,
                condition_video_tokens=patched.condition_token_count,
                action_position_ids=state.action_positions,
                video_camera_ids=patched.camera_ids,
                text_context=state.text_context,
                state_condition=state.state_condition,
                first_frame_memory=first_frame_memory,
            )
        else:
            if prefix_cache is None:
                raise AssertionError("first Action denoise step produced no KV cache")
            active_timestep = timestep.expand(batch_size, state.action_steps_per_chunk)
            active_kwargs = {}
            key_factory = getattr(core, '_serving_schedule_key', None)
            if key_factory is not None:
                active_kwargs['schedule_key'] = key_factory(
                    steps=int(config.action_flow['inference_steps']), shift=float(config.action_flow['shift']),
                    train_timesteps=float(config.action_flow['train_timesteps']), step=step_index)
            if state.state_condition is not None:
                active_kwargs["state_condition"] = state.state_condition
            active_velocity = core.forward_active_action_with_prefix_cache(
                action[:, chunk],
                action_timestep=active_timestep,
                prefix_cache=prefix_cache,
                **active_kwargs,
            )
        action = _step_chunk(action, active_velocity, delta, dim=1, chunk=chunk)
        if step_index == 0:
            # The per-layer cache owns detached prefix K/V. Do not keep the
            # full patchification/timestep temporaries alive for the remaining
            # active-only denoise steps.
            del patched, video_timestep, action_timestep

    return replace(state, video=video, action=action)


@torch.no_grad()
def sample_first_action_chunk_given_video(
    model: "JointPolicy",
    *,
    condition_video_latents: torch.Tensor,
    view_ids: torch.Tensor,
    text_context: torch.Tensor,
    generator: torch.Generator | None = None,
    video_noise: torch.Tensor | None = None,
    action_noise: torch.Tensor | None = None,
    use_kv_cache: bool = False,
    state_condition: torch.Tensor | None = None,
    first_frame_memory: EncodedFirstFrameMemory | None = None,
) -> VAPActionRolloutChunkSample:
    """Generate trajectory A0 from I before any future video is revealed."""

    state = _prepare_sampling_state(
        model,
        condition_video_latents=condition_video_latents,
        view_ids=view_ids,
        text_context=text_context,
        generator=generator,
        video_noise=video_noise,
        action_noise=action_noise,
        state_condition=state_condition,
        first_frame_memory=first_frame_memory,
    )
    was_training = model.training
    model.eval()
    try:
        state = (
            _denoise_action_stage_with_prefix_kv_cache(model, state, ARStage.A0)
            if use_kv_cache
            else _denoise_stage(model, state, ARStage.A0)
        )
    finally:
        model.train(was_training)

    end = state.action_steps_per_chunk
    return VAPActionRolloutChunkSample(
        actions=state.action,
        generated_chunk=state.action[:, :end],
        active_slot=0,
    )


@torch.no_grad()
def sample_next_action_chunk_given_prefix(
    model: "JointPolicy",
    *,
    condition_video_latents: torch.Tensor,
    clean_prefix_video_latents: torch.Tensor,
    clean_prefix_action: torch.Tensor,
    view_ids: torch.Tensor,
    text_context: torch.Tensor,
    generator: torch.Generator | None = None,
    video_noise: torch.Tensor | None = None,
    action_noise: torch.Tensor | None = None,
    use_kv_cache: bool = False,
    state_condition: torch.Tensor | None = None,
    first_frame_memory: EncodedFirstFrameMemory | None = None,
) -> VAPActionRolloutChunkSample:
    """Prefill local A0/V0 and generate only the next local A1 chunk.

    For the first window this implements ``I + A0 + V0 -> A1``.  For every
    later window the caller shifts the preceding prediction/video into local
    A0/V0, so the same operation produces global A2, A3, ... without exposing
    the video chunk that follows the active action.
    """

    state = _prepare_sampling_state(
        model,
        condition_video_latents=condition_video_latents,
        view_ids=view_ids,
        text_context=text_context,
        generator=generator,
        video_noise=video_noise,
        action_noise=action_noise,
        state_condition=state_condition,
        first_frame_memory=first_frame_memory,
    )
    clean_prefix_video_latents = clean_prefix_video_latents.to(
        device=state.video.device, dtype=state.video.dtype
    )
    expected_video = (
        state.video.shape[0],
        state.video.shape[1],
        state.video.shape[2],
        state.latent_frames_per_chunk,
        state.video.shape[4],
        state.video.shape[5],
    )
    if tuple(clean_prefix_video_latents.shape) != expected_video:
        raise ValueError(
            "clean_prefix_video_latents shape "
            f"{tuple(clean_prefix_video_latents.shape)} != {expected_video}"
        )
    clean_prefix_action = clean_prefix_action.to(
        device=state.action.device, dtype=state.action.dtype
    )
    expected_action = (
        state.action.shape[0],
        state.action_steps_per_chunk,
        state.action.shape[2],
    )
    if tuple(clean_prefix_action.shape) != expected_action:
        raise ValueError(
            "clean_prefix_action shape "
            f"{tuple(clean_prefix_action.shape)} != {expected_action}"
        )

    was_training = model.training
    model.eval()
    try:
        video = state.video.clone()
        video_end = 1 + state.latent_frames_per_chunk
        video[:, :, :, 1:video_end] = clean_prefix_video_latents
        action = state.action.clone()
        action[:, : state.action_steps_per_chunk] = clean_prefix_action
        state = replace(state, video=video, action=action)
        state = (
            _denoise_action_stage_with_prefix_kv_cache(model, state, ARStage.A1)
            if use_kv_cache
            else _denoise_stage(model, state, ARStage.A1)
        )
    finally:
        model.train(was_training)

    start = state.action_steps_per_chunk
    end = 2 * state.action_steps_per_chunk
    return VAPActionRolloutChunkSample(
        actions=state.action,
        generated_chunk=state.action[:, start:end],
        active_slot=1,
    )

