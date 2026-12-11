"""Batch assembly for joint history, independent of denoising noise."""

import torch

from .joint_history import HistoryLayout


def build_joint_history_inputs(data, inputs, *, chunk_size, history_chunks):
    required = (
        "mot_history_action",
        "mot_history_action_valid",
        "mot_history_action_steps",
        "mot_history_chunk_bounds",
        "mot_action_steps",
        "mot_action_chunk_bounds",
    )
    clip = "history_observation_steps" in inputs
    if not clip:
        required = required + ("video_history_raw_steps",)
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"joint history dataset is missing {missing}")
    action = inputs["action"]
    batch, horizon, _ = action.shape
    history_size = history_chunks * chunk_size
    past = data["mot_history_action"].to(action)
    if past.shape != (batch, history_size, action.shape[-1]):
        raise ValueError("history action length disagrees with model history_chunks")
    history_latents = inputs["history_latents"]
    obs_latents = inputs["action_obs_kv_raw_latents"].transpose(1, 2)
    count = history_latents.shape[2]
    if clip:
        # history_clip: build_training_inputs already derived each latent's
        # observation step and validity (history_clip.py).
        valid_history = inputs["history_observation_valid"].to(action.device)
        history_steps = inputs["history_observation_steps"].to(action.device).long()
    else:
        valid_history = torch.arange(count, device=action.device)[None] >= (
            count - inputs["video_history_valid_len"][:, None]
        )
        history_steps = data["video_history_raw_steps"].long()
    observation_valid = data.get(
        "observation_valid_mask", data["action_valid_mask"]
    ).bool()
    current_valid = torch.cat(
        (
            torch.ones(batch, 1, device=action.device, dtype=torch.bool),
            observation_valid[:, chunk_size - 1 : -1 : chunk_size],
        ),
        1,
    )
    bounds = data["mot_action_chunk_bounds"].long()
    obs_steps = torch.cat((history_steps, bounds[..., 0]), 1)
    obs_valid = torch.cat((valid_history, current_valid), 1)
    # A pinned episode-first frame may also occupy a recent-history slot.
    for index in range(obs_steps.shape[1]):
        if index:
            duplicate = (
                (obs_steps[:, :index] == obs_steps[:, index : index + 1])
                & obs_valid[:, :index]
            ).any(1)
            obs_valid[:, index] &= ~duplicate
    action_valid = torch.cat(
        (data["mot_history_action_valid"].bool(), data["action_valid_mask"].bool()), 1
    )
    layout = HistoryLayout(
        obs_steps,
        obs_valid,
        torch.cat(
            (data["mot_history_action_steps"], data["mot_action_steps"]), 1
        ).long(),
        action_valid,
        chunk_size,
        torch.cat((data["mot_history_chunk_bounds"], bounds), 1).long(),
    )
    obs_ids = inputs["action_obs_kv_latent_frame_indices"]
    window_ids = inputs.get("main_video_temporal_position_ids")
    if window_ids is None:
        raise ValueError(
            "joint history needs main_video_temporal_position_ids (event-zero RoPE)"
        )
    action_rope_anchor = int(torch.as_tensor(window_ids).reshape(-1)[0].item())
    if obs_ids.ndim == 1:
        obs_ids = obs_ids[None].expand(batch, -1)
    history_ids = inputs["history_temporal_position_ids"]
    if history_ids.ndim == 1:
        history_ids = history_ids[None].expand(batch, -1)
    return dict(
        observation_latents=torch.cat((history_latents, obs_latents), 2),
        actions=torch.cat((past, action), 1),
        layout=dict(vars(layout)),
        observation_position_ids=torch.cat((history_ids, obs_ids), 1),
        action_position_ids=torch.arange(history_size + horizon, device=action.device)[
            None
        ].expand(batch, -1),
        action_position_origin=history_size,
        # window latent 0 = the current frame = action step 0 (used only when
        # the action tower rotates on the video lattice; harmless otherwise)
        action_rope_anchor=action_rope_anchor,
        query_steps=bounds[..., 0].repeat_interleave(chunk_size, 1),
    )
