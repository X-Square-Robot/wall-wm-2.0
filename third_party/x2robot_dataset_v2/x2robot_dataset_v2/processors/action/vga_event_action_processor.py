"""VGAEventActionProcessor -- dense action window aligned to the video clip.

v1 reference: ``vg_processor.get_frame_event_level`` action branch.

Pairs with the ``event_window`` strategy: the vision processor samples a
variable-length clip (``skip_interval``-subsampled, 4n+1-padded) and stores
the result in ``data["frame_index_result"]``; this processor derives the
action targets from that same window:

- **predict action**: every valid frame strictly between the clip's first
  and last raw keyframes (dense, NOT subsampled, first frame excluded),
  right-padded by repeating the last row to
  ``(V_padded - 1) * skip_interval`` where ``V_padded`` is the 4n+1-padded
  clip length.  Relative keys are deltas against the first frame's obs
  values (handled by ``_extract_prediction_window``).
- **agent_pos**: the ``obs_horizon`` raw frames ending at the clip's first
  frame (left-padded at episode start).

Everything else (rotation conversion, key dims, NaN semantics,
normalization, proprioception) reuses :class:`ActionProcessor`.
"""

from __future__ import annotations

import bisect
from typing import Any, Dict, Optional

import numpy as np
import torch

from x2robot_dataset_v2.common.av_sync import video_to_action_indices
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
from x2robot_dataset_v2.processors.action.base import register_action_processor
from x2robot_dataset_v2.processors.action.numeric_policy import WALLX_V1


@register_action_processor("vga_event")
class VGAEventActionProcessor(ActionProcessor):
    """Event-level VGA action extraction (see module docstring).

    Accepts the same constructor params as :class:`ActionProcessor`; the
    ``obs_horizon`` window param plays v1's ``action_history_length`` role
    (agent_pos window length).  ``skip_interval`` is read from the
    ``event_window`` strategy params at runtime.
    """

    # This processor explicitly targets the Wall-X event-level action contract.
    # Users can opt out with params.numeric_compatibility=native_v2.
    NUMERIC_COMPATIBILITY_DEFAULT = WALLX_V1

    def __init__(self, action_num_views: int = 3, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # v1 parity: the WAN action transformer folds
        # video features per view and hard-requires this many views. Episodes
        # with a different camera count contribute video-only samples -- no
        # action keys, so the model's run_action_branch gate skips them.
        self.action_num_views: int = int(action_num_views)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        if episode is None:
            return data

        if (
            self.action_num_views > 0
            and len(episode.cam_mapping or {}) != self.action_num_views
        ):
            return data

        frame_index_result = data.get("frame_index_result")
        if frame_index_result is None:
            raise ValueError(
                "VGAEventActionProcessor requires data['frame_index_result'] "
                "(the vision processor must run first with an event_window "
                "strategy)."
            )

        window_strategy = data.get("_window_strategy")
        skip_interval = 2
        if window_strategy is not None:
            skip_interval = int(
                getattr(window_strategy, "params", {}).get("skip_interval", 2)
            )

        _rng_py = data.get("_rng")
        _np_rng = (
            np.random.RandomState(_rng_py.getrandbits(32))
            if _rng_py is not None
            else None
        )
        result = self.process_event(
            episode,
            frame_index_result,
            skip_interval,
            is_train=data.get("_is_train", True),
            rng=_np_rng,
        )
        if result:
            data.update(result)
        return data

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def process_event(
        self,
        episode: Episode,
        frame_index_result: Dict[str, Any],
        skip_interval: int,
        is_train: bool = True,
        rng: Optional[np.random.RandomState] = None,
    ) -> Dict[str, Any]:
        action_data_pred, action_data_obs = self._load_actions(episode)
        if action_data_pred is None:
            # raise exception instead of returning {} to avoid mixing with
            # video-only events in VGAEpiloguePackingProcessor._pack_events.
            raise ValueError(
                "VGAEventActionProcessor: no action data (missing or "
                f"unreadable action json): {episode.path}"
            )

        all_indices = [int(i) for i in frame_index_result["all_indices"]]
        if not all_indices:
            raise ValueError(
                "VGAEventActionProcessor: empty frame index window: "
                f"{episode.path}"
            )

        # V_raw: clip length before the 4n+1 pad.  Pre-pad indices are
        # strictly increasing (sorted unique valid frames sliced with a
        # positive step), so trailing duplicates can only be pad repeats.
        v_padded = len(all_indices)
        v_raw = v_padded
        while v_raw > 1 and all_indices[v_raw - 1] == all_indices[v_raw - 2]:
            v_raw -= 1

        first_frame_idx = all_indices[0]

        valid_frames = episode.no_static_frames
        if valid_frames is None:
            valid_frames = list(range(episode.st_frame, episode.ed_frame))

        start_pos = bisect.bisect_left(valid_frames, first_frame_idx)
        if (
            start_pos >= len(valid_frames)
            or valid_frames[start_pos] != first_frame_idx
        ):
            raise ValueError(
                f"VGAEventActionProcessor: clip start frame {first_frame_idx} "
                f"not found in the episode's valid frame list: {episode.path}"
            )

        # v1: action_indices = frame_indices[start+1 : start+(V_raw-1)*skip+1]
        action_raw_span = (v_raw - 1) * skip_interval + 1
        dense_indices = valid_frames[
            start_pos + 1 : start_pos + action_raw_span
        ]

        av_sync_lag = int(episode.av_sync_lag)

        # v1 OOB drop: trajectory arrays may be shorter than the video.
        # min over all keys: _load_actions returns one dict for every key and
        # per-key trajectory lengths can differ; any index past the shortest
        # key would fancy-index out of range in _extract_prediction_window.
        pred_data_len = min(
            (v.shape[0] for v in action_data_pred.values()), default=0
        )
        dense_indices = video_to_action_indices(dense_indices, av_sync_lag)
        dense_indices = [i for i in dense_indices if 0 <= i < pred_data_len]

        obs_data_len = min(
            (v.shape[0] for v in action_data_obs.values()), default=0
        )
        first_action_idx = first_frame_idx + av_sync_lag
        if first_action_idx < 0 or first_action_idx >= obs_data_len:
            raise ValueError(
                "VGAEventActionProcessor: first_frame_idx maps to an aligned "
                "action index outside the trajectory: "
                f"({first_action_idx}, video={first_frame_idx}, lag={av_sync_lag}) "
                f"obs_action_length={obs_data_len}: {episode.path}"
            )

        # Padded action target length spans the 4n+1-padded video window.
        target_len = (v_padded - 1) * skip_interval

        # agent_pos: obs_horizon raw frames ending at the clip's first frame
        # (v1 action_history_length window; left-pad handled by
        # _extract_window at episode start).
        obs_lo = max(
            first_action_idx - self.low_dim_obs_horizon + 1,
            max(av_sync_lag, 0),
        )
        obs_indices = list(range(obs_lo, first_action_idx + 1))

        obs_slices, obs_present_mask = self._extract_window(
            action_data_obs, self.obs_action_keys, obs_indices,
            self.low_dim_obs_horizon, "left",
        )
        # obs_slices last row = first-frame values -> the relative-key anchor
        # in _extract_prediction_window (v1 obs_action_slices_cur).
        predict_slices, predict_present_mask = self._extract_prediction_window(
            action_data_pred, dense_indices, obs_slices,
            target_len, obs_indices=obs_indices,
        )

        valid_action_len = min(len(dense_indices), target_len)
        action_valid_mask = torch.zeros(target_len, dtype=torch.bool)
        action_valid_mask[:valid_action_len] = True

        return self._assemble_action_output(
            predict_slices=predict_slices,
            predict_present_mask=predict_present_mask,
            obs_slices=obs_slices,
            obs_present_mask=obs_present_mask,
            episode=episode,
            action_valid_mask=action_valid_mask,
            is_train=is_train,
            rng=rng,
        )


__all__ = ["VGAEventActionProcessor"]
