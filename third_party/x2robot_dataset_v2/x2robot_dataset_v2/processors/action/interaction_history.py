"""Read-only, chunk-relative interaction history on the observation timeline."""

import numpy as np
import torch

from x2robot_dataset_v2.common.master_follower_lag import aligned_master_indices
from x2robot_dataset_v2.common.takeover_recovery import supervision_masks


def chunk_bounds(anchor, targets, chunk_size):
    starts = np.r_[anchor, targets[:-1]][::chunk_size]
    return np.stack((starts, targets[chunk_size - 1 :: chunk_size]), -1)


def build_action_history(
    processor,
    *,
    episode,
    predictions,
    observations,
    follower_predictions,
    observation_indices,
    future_indices,
    lag_metadata,
    takeover_target_bounds
):
    chunk = processor._chunk_size
    size = processor.history_chunks * chunk
    anchor = int(observation_indices[-1])
    targets = np.arange(anchor - size + 1, anchor + 1)
    context_start = getattr(episode, "context_st_frame", None)
    lower = int(episode.st_frame if context_start is None else context_start) + int(
        episode.av_sync_lag
    )
    valid = targets - 1 >= lower
    length = len(next(iter(observations.values())))
    clipped = np.clip(targets, 0, length - 1)
    start = max(0, anchor - size)
    command_indices = clipped
    if lag_metadata is not None and lag_metadata["source"] != "single_stream":
        command_indices, command_valid = aligned_master_indices(
            clipped,
            lag=lag_metadata["lag"],
            length=len(next(iter(predictions.values()))),
        )
        valid &= command_valid
    obs, obs_present = processor._extract_window(
        observations, processor.obs_action_keys, [start], 1, "left"
    )
    pred, pred_present = processor._extract_prediction_window(
        predictions, command_indices.tolist(), obs, size, obs_indices=[start]
    )
    if takeover_target_bounds is not None:
        bounds = tuple(
            int(t) + int(episode.av_sync_lag) for t in takeover_target_bounds
        )
        supervised, _ = supervision_masks(clipped, command_indices, bounds)
        feedback, feedback_present = processor._extract_prediction_window(
            follower_predictions, clipped.tolist(), obs, size, obs_indices=[start]
        )
        pred = [np.where(supervised[:, None], p, f) for p, f in zip(pred, feedback)]
        pred_present = [p and f for p, f in zip(pred_present, feedback_present)]
    observation_window, _ = processor._extract_window(
        observations,
        processor.obs_action_keys,
        [start] + clipped[:-1].tolist(),
        size,
        "right",
    )
    history = processor._assemble_action_output(
        predict_slices=pred,
        predict_present_mask=pred_present,
        obs_slices=obs,
        obs_present_mask=obs_present,
        episode=episode,
        action_valid_mask=torch.from_numpy(valid),
        is_train=False,
        rng=None,
        observation_window=torch.from_numpy(np.concatenate(observation_window, 1)),
    )
    valid &= np.repeat(valid.reshape(-1, chunk).all(1), chunk)
    values = history[processor.target_key]
    dof = history["mot_action_dof_mask"]
    values = values * torch.from_numpy(valid[:, None])
    future = np.asarray(future_indices, dtype=np.int64)
    if not len(future):
        future = np.array([anchor])
    future = np.pad(future, (0, processor.action_horizon - len(future)), mode="edge")
    past_bounds = chunk_bounds(anchor - size, targets, chunk) - anchor
    main_bounds = chunk_bounds(anchor, future, chunk) - anchor
    if lag_metadata is not None and lag_metadata["source"] != "single_stream":
        # Negative lag aligns a target to a command recorded after the observation.
        delay = max(0, -int(lag_metadata["lag"]))
        past_bounds[:, 1] += delay
        main_bounds[:, 1] += delay
    return {
        "mot_history_action": values,
        "mot_history_action_valid": torch.from_numpy(valid),
        "mot_history_action_dof_mask": dof,
        "mot_history_action_steps": torch.from_numpy(targets - 1 - anchor),
        "mot_history_chunk_bounds": torch.from_numpy(past_bounds),
        "mot_action_steps": torch.from_numpy(future - 1 - anchor),
        "mot_action_chunk_bounds": torch.from_numpy(main_bounds),
    }
