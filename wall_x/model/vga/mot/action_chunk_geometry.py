"""Chunked-AR geometry for the MoT action tower: chunk-to-video-frame index
math, the per-chunk action training timestep draw, and the action self-attn
causal masks a standalone (non chunk-routed) forward needs. Plain functions
over explicit arguments, not a mixin's ``self.*`` config reads, so the math
is independently unit-testable.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from wall_x.model.vga.mot_mode import (
    WAN_VAE_TEMPORAL_FACTOR as WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR,
)

ACTION_TRAIN_TIMESTEP_MODES = ("per_chunk", "shared")


def compute_chunk_obs_video_indices(
    *, action_horizon: int, action_chunk_size: int, num_video_frames: int
) -> torch.Tensor:
    """Sampled-video-frame index each action chunk's own observation reads.

    Derived from uniform alignment between action chunks and sampled video
    steps -- never hardcoded. `[num_chunks]` long tensor.
    """
    if num_video_frames <= 1:
        raise ValueError(
            f"`num_video_frames` must be > 1 for chunk-aligned obs, got {num_video_frames}"
        )
    if action_horizon % action_chunk_size != 0:
        raise ValueError(
            f"`action_horizon` ({action_horizon}) must be divisible by action_chunk_size ({action_chunk_size})."
        )
    video_transitions = num_video_frames - 1
    if action_horizon % video_transitions != 0:
        raise ValueError(
            "Cannot derive action/video alignment for chunk obs context: "
            f"action_horizon={action_horizon}, num_video_frames={num_video_frames}."
        )
    actions_per_video_step = action_horizon // video_transitions
    if action_chunk_size % actions_per_video_step != 0:
        raise ValueError(
            "`action_chunk_size` must align with sampled video frames for chunk obs context: "
            f"action_chunk_size={action_chunk_size}, actions_per_video_step={actions_per_video_step}."
        )
    sampled_video_step = action_chunk_size // actions_per_video_step
    num_chunks = action_horizon // action_chunk_size
    chunk_indices = torch.arange(num_chunks, dtype=torch.long) * sampled_video_step
    if int(chunk_indices[-1].item()) >= num_video_frames:
        raise ValueError(
            "Chunk-aligned obs frame index exceeds available sampled video frames: "
            f"max_index={int(chunk_indices[-1].item())}, num_video_frames={num_video_frames}."
        )
    return chunk_indices


def compute_chunk_video_cache_indices(
    *, action_horizon: int, action_chunk_size: int, num_video_frames: int
) -> torch.Tensor:
    """Sampled-video-frame index each action chunk's video-KV cache read
    starts at (the ``first_frame``/``full_window`` route's anchor). `[num_chunks]`
    long tensor.
    """
    if num_video_frames <= 1:
        raise ValueError(
            f"`num_video_frames` must be > 1 for chunk video cache indices, got {num_video_frames}"
        )
    if action_horizon % action_chunk_size != 0:
        raise ValueError(
            f"`action_horizon` ({action_horizon}) must be divisible by action_chunk_size ({action_chunk_size})."
        )
    num_chunks = action_horizon // action_chunk_size
    video_transitions = num_video_frames - 1
    chunk_starts = torch.arange(num_chunks, dtype=torch.float32) * float(
        action_chunk_size
    )
    frame_indices = torch.floor(
        chunk_starts * float(video_transitions) / float(action_horizon)
    ).to(dtype=torch.long)
    return frame_indices.clamp(max=num_video_frames - 1)


def sample_action_training_u(
    *,
    batch_size: int,
    action_horizon: int,
    action_chunk_size: int,
    mode: str,
    device: torch.device,
) -> torch.Tensor:
    """The raw pre-shift uniform draw a scheduler's ``timestep_from_u`` maps
    to an action training timestep: `[B]` in `"shared"` mode (one draw per
    sample, broadcast to every chunk), `[B, num_chunks]` repeat-interleaved
    to `[B, action_horizon]` in `"per_chunk"` mode (one draw per chunk, every
    token in that chunk shares it).
    """
    if mode not in ACTION_TRAIN_TIMESTEP_MODES:
        raise ValueError(
            f"`mode` must be one of {ACTION_TRAIN_TIMESTEP_MODES}, got {mode!r}"
        )
    if mode == "shared":
        return torch.rand((batch_size,), device=device, dtype=torch.float32)
    if action_horizon % action_chunk_size != 0:
        raise ValueError(
            f"`action_horizon` ({action_horizon}) must be divisible by action_chunk_size ({action_chunk_size})."
        )
    num_chunks = action_horizon // action_chunk_size
    chunk_u = torch.rand(
        (batch_size * num_chunks,), device=device, dtype=torch.float32
    ).view(batch_size, num_chunks)
    return chunk_u.repeat_interleave(action_chunk_size, dim=1)


def build_action_self_attention_mask(
    *,
    noisy_seq_len: int,
    chunk_size: int,
    device: torch.device,
    clean_seq_len: int = 0,
    noisy_position_offset: int = 0,
) -> torch.Tensor:
    """Bidirectional-within-chunk, causal-across-chunk self-attention mask
    for a standalone (non chunk-routed) action forward: every noisy chunk
    attends its own tokens and every earlier clean chunk, never a later one.
    """
    if noisy_seq_len <= 0:
        raise ValueError(f"`noisy_seq_len` must be positive, got {noisy_seq_len}")
    if chunk_size <= 0:
        raise ValueError(f"`chunk_size` must be positive, got {chunk_size}")
    if noisy_seq_len % chunk_size != 0:
        raise ValueError(
            f"`noisy_seq_len` ({noisy_seq_len}) must be divisible by `chunk_size` ({chunk_size})."
        )
    if clean_seq_len % chunk_size != 0:
        raise ValueError(
            f"`clean_seq_len` ({clean_seq_len}) must be divisible by `chunk_size` ({chunk_size})."
        )
    if noisy_position_offset % chunk_size != 0:
        raise ValueError(
            "`noisy_position_offset` must align to chunk_size, "
            f"got {noisy_position_offset} and {chunk_size}."
        )

    if clean_seq_len == 0:
        return torch.ones(
            (noisy_seq_len, noisy_seq_len), dtype=torch.bool, device=device
        )

    num_clean_chunks = clean_seq_len // chunk_size
    num_noisy_chunks = noisy_seq_len // chunk_size
    total_seq_len = clean_seq_len + noisy_seq_len
    mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

    clean_chunk_ids = torch.arange(num_clean_chunks, device=device).repeat_interleave(
        chunk_size
    )
    noisy_chunk_start = noisy_position_offset // chunk_size
    noisy_chunk_ids = (
        torch.arange(num_noisy_chunks, device=device) + noisy_chunk_start
    ).repeat_interleave(chunk_size)

    clean_to_clean = clean_chunk_ids.unsqueeze(1) >= clean_chunk_ids.unsqueeze(0)
    mask[:clean_seq_len, :clean_seq_len] = clean_to_clean

    noisy_to_noisy = noisy_chunk_ids.unsqueeze(1) == noisy_chunk_ids.unsqueeze(0)
    mask[clean_seq_len:, clean_seq_len:] = noisy_to_noisy

    noisy_to_clean = noisy_chunk_ids.unsqueeze(1) > clean_chunk_ids.unsqueeze(0)
    mask[clean_seq_len:, :clean_seq_len] = noisy_to_clean
    return mask


def build_single_branch_chunk_causal_mask(
    *, seq_len: int, chunk_size: int, device: torch.device
) -> torch.Tensor:
    """Chunk-causal self-attention mask with no separate clean prefix: chunk
    n attends every chunk `<= n`, including itself, bidirectionally within
    the chunk."""
    if seq_len <= 0:
        raise ValueError(f"`seq_len` must be positive, got {seq_len}")
    if chunk_size <= 0:
        raise ValueError(f"`chunk_size` must be positive, got {chunk_size}")
    if seq_len % chunk_size != 0:
        raise ValueError(
            f"`seq_len` ({seq_len}) must be divisible by `chunk_size` ({chunk_size})."
        )
    num_chunks = seq_len // chunk_size
    chunk_ids = torch.arange(num_chunks, device=device).repeat_interleave(chunk_size)
    return chunk_ids.unsqueeze(1) >= chunk_ids.unsqueeze(0)


def validate_mot_epilogue_matches_model(
    *,
    dataset_cfg: Dict[str, Any],
    num_history_frames: int,
    event_zero_rope: bool = False,
    model_history_stride: Optional[int] = None,
    model_video_rope_stride: Optional[int] = None,
    history_clip: bool = False,
) -> None:
    """Fail-close: a ``vga_mot`` epilogue's ``num_history_frames`` param must
    equal ``model.mot_num_history_frames``, and its own ``history_stride``/
    ``video_rope_stride`` params (both data-yml-side, no model counterpart
    beyond the ``event_zero_rope`` pair below) must be internally consistent
    with each other.

    ``event_zero_rope=True`` additionally cross-checks the epilogue's own
    ``history_stride``/``video_rope_stride`` against ``model_history_stride``
    (``model.mot_history_stride``) / ``model_video_rope_stride``
    (``model.mot_video_rope_stride``): rope_anchor.py's constant anchor is
    derived from these exact numbers, so a drift here would silently bake a
    wrong anchor into the checkpoint the epilogue's own real history frames
    were sampled at a DIFFERENT stride than the model was told to assume."""
    dataset = dataset_cfg.get("dataset", dataset_cfg)
    epilogue_cfg = (dataset.get("processors", {}) or {}).get("epilogue", {}) or {}
    if epilogue_cfg.get("type") != "vga_mot":
        return
    epilogue_params = epilogue_cfg.get("params", {}) or {}
    epilogue_num_history_frames = int(epilogue_params.get("num_history_frames", 0))
    video_rope_stride = int(epilogue_params.get("video_rope_stride", 8))
    history_stride = int(epilogue_params.get("history_stride", 64))
    if history_clip:
        # model.mot_history_clip: the model's slots are history LATENTS
        # (1 + raw / WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR); the epilogue
        # delivers the raw frames of the previous window at history_stride.
        expected_raw = (num_history_frames - 1) * WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR
        if epilogue_num_history_frames != expected_raw:
            raise ValueError(
                "validate_mot_epilogue_matches_model: model.mot_history_clip=True "
                f"with model.mot_num_history_frames={num_history_frames} history "
                f"latents needs processors.epilogue.params.num_history_frames="
                f"{expected_raw} raw frames, got {epilogue_num_history_frames}."
            )
        if model_history_stride != history_stride:
            raise ValueError(
                "validate_mot_epilogue_matches_model: data yml's "
                f"processors.epilogue.params.history_stride={history_stride} does "
                f"not match model.mot_history_stride={model_history_stride} (the "
                "clip's raw frame spacing)."
            )
        if model_video_rope_stride != video_rope_stride:
            raise ValueError(
                "validate_mot_epilogue_matches_model: data yml's "
                f"processors.epilogue.params.video_rope_stride={video_rope_stride} "
                f"does not match model.mot_video_rope_stride={model_video_rope_stride}."
            )
        if bool(epilogue_params.get("prepend_episode_first_frame", True)):
            raise ValueError(
                "validate_mot_epilogue_matches_model: model.mot_history_clip=True "
                "needs processors.epilogue.params.prepend_episode_first_frame=false "
                "(and window.params.pin_episode_first_frame=false): a pinned "
                "episode-first still inside the clip would corrupt its latents."
            )
        latent_steps = WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR * history_stride
        if latent_steps % video_rope_stride != 0:
            raise ValueError(
                "validate_mot_epilogue_matches_model: model.mot_history_clip=True "
                f"places one history latent every {latent_steps} env steps, which "
                f"must be a whole number of video_rope_stride={video_rope_stride} "
                "RoPE units."
            )
        return
    if epilogue_num_history_frames != num_history_frames:
        raise ValueError(
            "validate_mot_epilogue_matches_model: data yml's "
            f"processors.epilogue.params.num_history_frames={epilogue_num_history_frames} "
            f"does not match model.mot_num_history_frames={num_history_frames} -- the "
            "epilogue would deliver a different number of history slots than "
            "mot_training_loss is configured to expect."
        )
    if num_history_frames > 0 and history_stride % video_rope_stride != 0:
        raise ValueError(
            "validate_mot_epilogue_matches_model: data yml's "
            f"processors.epilogue.params.history_stride={history_stride} is not a "
            f"whole multiple of video_rope_stride={video_rope_stride} -- the "
            "epilogue's own integer division would silently bias each history "
            "slot's video-unit spacing."
        )
    if event_zero_rope:
        if model_history_stride != history_stride:
            raise ValueError(
                "validate_mot_epilogue_matches_model: data yml's "
                f"processors.epilogue.params.history_stride={history_stride} does "
                f"not match model.mot_history_stride={model_history_stride} -- "
                "rope_anchor.py's anchor/rebase math is derived from this exact "
                "number, and the epilogue samples history frames at ITS OWN "
                "history_stride regardless of what the model config claims."
            )
        if model_video_rope_stride != video_rope_stride:
            raise ValueError(
                "validate_mot_epilogue_matches_model: data yml's "
                f"processors.epilogue.params.video_rope_stride={video_rope_stride} "
                f"does not match model.mot_video_rope_stride={model_video_rope_stride} "
                "-- rope_anchor.py's anchor/rebase math is derived from this exact "
                "number."
            )


_MOT_WINDOW_TYPES = ("fixed_window", "sparse_history_window", "event_chunk_window")


def validate_mot_window_action_horizon(
    *,
    dataset_cfg: Dict[str, Any],
    action_horizon: int,
    video_stride: Optional[int] = None,
) -> None:
    """Fail-close: a ``fixed_window``/``sparse_history_window`` data yml's
    ``window.action_horizon`` must equal ``model.mot_action_horizon``, and
    its video future must span exactly that horizon: ``future_length *
    future_interval == action_horizon``. With ``video_stride``
    (``data.mot_video_stride``) given, ``future_interval`` must be 1 (the
    bridge sub-samples at ``video_stride``) or ``video_stride`` itself (the
    dataset already delivers the sub-sampled frames) -- any other interval
    yields a clip the bridge cannot map onto its own frame grid."""
    dataset = dataset_cfg.get("dataset", dataset_cfg)
    window_cfg = dataset.get("window", {}) or {}
    if window_cfg.get("type") not in _MOT_WINDOW_TYPES:
        return
    window_action_horizon = window_cfg.get("action_horizon")
    if window_action_horizon is None or int(window_action_horizon) != action_horizon:
        raise ValueError(
            "validate_mot_window_action_horizon: data yml's window.action_horizon="
            f"{window_action_horizon!r} does not match model.mot_action_horizon="
            f"{action_horizon} -- the sampled window length and the bridge's own "
            "action_horizon would silently disagree."
        )
    future_length = window_cfg.get("future_length")
    future_interval = int(window_cfg.get("future_interval", 1))
    if future_length is None:
        raise ValueError(
            "validate_mot_window_action_horizon: data yml's window.future_length "
            "is required for MoT (the video window build_mot_training_inputs "
            "encodes); set future_length * future_interval == action_horizon."
        )
    if int(future_length) * future_interval != action_horizon:
        raise ValueError(
            "validate_mot_window_action_horizon: data yml's window.future_length="
            f"{future_length} x future_interval={future_interval} = "
            f"{int(future_length) * future_interval} does not span model."
            f"mot_action_horizon={action_horizon} -- the bridge would zero-pad or "
            "truncate the clip it encodes."
        )
    if video_stride is not None and future_interval not in (1, int(video_stride)):
        raise ValueError(
            "validate_mot_window_action_horizon: data yml's window.future_interval="
            f"{future_interval} must be 1 (bridge sub-samples at mot_video_stride) "
            f"or exactly mot_video_stride={video_stride} (dataset delivers the "
            "sub-sampled frames) -- anything else cannot be mapped onto the "
            "bridge's frame grid."
        )


def validate_mot_action_layout_dims(
    *,
    dataset_cfg: Dict[str, Any],
    action_dim: int,
    mot_proprio_dim: Optional[int],
    mot_action_chunk_size: int,
    dof_config: Dict[str, int],
    agent_pos_config: Dict[str, int],
    chunk_relative_action: bool,
    mot_action_target_space: str = "chunk_relative",
) -> None:
    """Fail-close: every declared width of this recipe's action layout must
    agree -- ``model.action_dim``, ``model.mot_proprio_dim`` (when set),
    ``sum(task.dof_config)``, ``sum(task.agent_pos_config)``, and the data
    yml's ``processors.action.params.predict_action_keys``/
    ``obs_action_keys`` sums. Pure comparison of values every one of these
    already declares -- nothing here is re-derived.

    When ``chunk_relative_action`` is True (this run's own ``ee20chunkrel``
    scheme), two more declared values join the same check:
    ``model.mot_action_chunk_size`` against the data yml's
    ``processors.action.params.chunk_relative_targets.chunk_size`` (the data
    side already checks that same ``chunk_size`` against the stats file's own
    ``_provenance.chunk_size`` -- x2robot_dataset_v2's own
    ``chunk_relative_action.load_chunk_relative_action_stats`` -- this is
    what joins the model side to it), and x2robot_dataset_v2's own
    ``chunk_relative_action._ACTION_DIM`` (that module's single hardcoded
    width for the whole EE20 chunk-relative scheme). ``mot_action_target_
    space`` (``model.mot_action_target_space``) must then also equal the
    data yml's ``chunk_relative_targets.target_space`` (default
    ``chunk_relative`` on both sides): the processor emits exactly one
    target key per space and ``build_mot_training_inputs`` reads exactly
    one, so a disagreement would otherwise surface only as a missing key
    at the first batch, after the whole startup cost.

    A divergence on any of these would chunk, window, or proprio-condition
    the model against a different width or chunk size than the data actually
    delivers -- silently wrong training, with no tensor-shape error until
    deep inside the first training step, or (for action_dim itself) not even
    then, since both sides would just silently agree on the wrong width.
    """
    action_params = (
        dataset_cfg.get("dataset", dataset_cfg)
        .get("processors", {})
        .get("action", {})
        .get("params", {})
    )
    predict_action_keys = action_params.get("predict_action_keys")
    if predict_action_keys is None:
        raise ValueError(
            "validate_mot_action_layout_dims: data yml is missing "
            "dataset.processors.action.params.predict_action_keys"
        )
    obs_action_keys = action_params.get("obs_action_keys")
    if obs_action_keys is None:
        raise ValueError(
            "validate_mot_action_layout_dims: data yml is missing "
            "dataset.processors.action.params.obs_action_keys"
        )

    declared: Dict[str, int] = {
        "model.action_dim": int(action_dim),
        "sum(task.dof_config)": sum(int(v) for v in dof_config.values()),
        "sum(task.agent_pos_config)": sum(int(v) for v in agent_pos_config.values()),
        "sum(data predict_action_keys)": sum(
            int(v) for v in predict_action_keys.values()
        ),
        "sum(data obs_action_keys)": sum(int(v) for v in obs_action_keys.values()),
    }
    if mot_proprio_dim is not None:
        declared["model.mot_proprio_dim"] = int(mot_proprio_dim)

    if chunk_relative_action:
        from x2robot_dataset_v2.processors.action.chunk_relative_action import (
            _ACTION_DIM as _chunk_relative_action_dim,
        )

        declared["x2robot_dataset_v2 chunk_relative_action._ACTION_DIM"] = int(
            _chunk_relative_action_dim
        )

    if len(set(declared.values())) > 1:
        raise ValueError(
            "validate_mot_action_layout_dims: this recipe's action-layout "
            f"width disagrees across its declarations: {declared} -- all of "
            "these must be the same number."
        )

    if chunk_relative_action:
        chunk_relative_targets = action_params.get("chunk_relative_targets")
        if chunk_relative_targets is None:
            raise ValueError(
                "validate_mot_action_layout_dims: data.mot_chunk_relative_action "
                "is True but data yml is missing dataset.processors.action."
                "params.chunk_relative_targets"
            )
        data_chunk_size = chunk_relative_targets.get("chunk_size")
        if data_chunk_size is None or int(data_chunk_size) != int(
            mot_action_chunk_size
        ):
            raise ValueError(
                "validate_mot_action_layout_dims: model.mot_action_chunk_size="
                f"{mot_action_chunk_size} does not match data yml's "
                "processors.action.params.chunk_relative_targets.chunk_size="
                f"{data_chunk_size!r} -- the model would chunk actions at one "
                "size while the data anchored the chunk-relative target at "
                "another, silently wrong training with no shape error."
            )
        data_target_space = chunk_relative_targets.get("target_space", "chunk_relative")
        if str(data_target_space) != str(mot_action_target_space):
            raise ValueError(
                "validate_mot_action_layout_dims: model.mot_action_target_space="
                f"{mot_action_target_space!r} does not match data yml's "
                "processors.action.params.chunk_relative_targets.target_space="
                f"{data_target_space!r} -- the data emits one target key per "
                "space and the model reads one; set both to the same value."
            )


__all__ = [
    "ACTION_TRAIN_TIMESTEP_MODES",
    "compute_chunk_obs_video_indices",
    "compute_chunk_video_cache_indices",
    "sample_action_training_u",
    "build_action_self_attention_mask",
    "build_single_branch_chunk_causal_mask",
    "validate_mot_epilogue_matches_model",
    "validate_mot_window_action_horizon",
    "validate_mot_action_layout_dims",
]
