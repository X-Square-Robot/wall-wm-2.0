"""RLActionProcessor -- RL-ingest specialization of :class:`ActionProcessor`.

The base :class:`ActionProcessor` stays pure SL. RL-only behavior lives here:

- ``derive_rl_episode_arrays``: whole-episode per-frame proprioception + action
  chunks for RL ingest (RLDataSource).
- ``_load_actions(frames_override=...)``: an in-memory frames fast-path used by
  RL ingest to derive actions from synthetic/streamed frames instead of reading
  the episode JSON from disk.

The SL contract is unchanged: the base ``process`` / window extraction /
normalizer / delta are reused as-is, so RL ingest produces the exact same
v2-normalized proprioception + chunk-level-delta action a trained pi05 + RLT
actor consume — a single source, not a parallel reimplementation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.action.action_processor import (
    ActionProcessor,
    _load_raw_key_array,
)

__all__ = ["RLActionProcessor"]


class RLActionProcessor(ActionProcessor):
    """ActionProcessor specialization for RL ingest (RLDataSource)."""

    def _load_actions(
        self, episode: Episode, frames_override=None
    ) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
        """Load per-key action arrays.

        Without ``frames_override`` this defers entirely to the SL base
        implementation (disk / sidecar / cache). With ``frames_override`` it
        builds ``raw_data`` from the in-memory frame dicts, seeds
        ``self._action_cache[episode.path]`` so subsequent per-frame
        ``process()`` calls (which re-invoke ``_load_actions`` with no override)
        hit the cache instead of the on-disk frozen-master JSON, and returns
        without touching disk.
        """
        if frames_override is None:
            return super()._load_actions(episode)

        cache_key = episode.path
        raw_data: Dict[str, Any] = {"data": frames_override}
        frames = raw_data["data"]
        if frames:
            flat: Dict[str, list] = {}
            for key in frames[0].keys():
                flat[key] = [frame[key] for frame in frames]
            raw_data = flat

        if self._velocity_enabled:
            from x2robot_dataset_v2.utils.velocity import (
                maybe_compute_velocity_decomposed,
            )
            raw_data = maybe_compute_velocity_decomposed(
                raw_data,
                source_keys=self._velocity_source_keys,
                compute_from=self._velocity_compute_from,
                compute_config=self._velocity_compute_config,
                target_key=self._velocity_target_key,
            )

        key_mapping = episode.action_key_mapping or self.action_key_mapping
        all_keys = set(self.predict_action_keys) | set(self.obs_action_keys)
        action_data: Dict[str, np.ndarray] = {}
        for model_key in all_keys:
            raw_key = key_mapping.get(model_key, model_key) if key_mapping else model_key
            arr = _load_raw_key_array(raw_data, raw_key)
            if arr is None:
                continue
            action_data[model_key] = arr

        self._cache_actions(cache_key, action_data)
        return action_data, action_data

    def derive_rl_episode_arrays(
        self,
        episode: Episode,
        frames_override=None,
        include_unnormalized_proprio: bool = False,
    ) -> Optional[
        Tuple[np.ndarray, np.ndarray]
        | Tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
        """RL raw-derive entry: whole-episode per-frame proprioception + action chunks.

        Reuses the SL :meth:`process` on every valid frame so RL ingest produces the
        exact same v2-normalized proprioception (obs_action_keys order) and normalized
        chunk-level-delta action that the trained pi05 + RLT actor consume — a single
        source, not a parallel reimplementation. The chunk-level relative delta (future
        window − chunk-start obs) and the normalizer are inherited from ``process`` /
        ``_extract_prediction_window``, so RL ingest cannot drift from SL.

        Runs in eval mode (``is_train=False``, ``rng=None``) — no augmentation.

        Returns
        -------
        (proprio, action), (proprio, unnormalized_proprio, action), or None
            ``proprio`` : ``(T, D_obs)`` float32 — per-frame normalized proprioception
            (the current/last obs frame of each window).
            ``unnormalized_proprio`` : ``(T, D_obs)`` float32 — physical-space
            proprioception in the same key order. Returned only when
            ``include_unnormalized_proprio=True``.
            ``action``  : ``(T, H, D_pred)`` float32 — per-frame normalized action chunk
            (future window with the chunk-level relative delta applied).
            ``None`` if the episode has no loadable action JSON.
            ``T`` = number of valid frames (``episode.no_static_frames`` or the
            ``[st_frame, ed_frame)`` range).
        """
        action_data_pred, _ = self._load_actions(episode, frames_override=frames_override)
        if action_data_pred is None:
            return None

        valid_frames = episode.no_static_frames
        if valid_frames is None:
            valid_frames = list(range(episode.st_frame, episode.ed_frame))
        T = len(valid_frames)

        proprio_rows: List[np.ndarray] = []
        unnormalized_proprio_rows: List[np.ndarray] = []
        action_rows: List[np.ndarray] = []
        for local_idx in range(T):
            r = self.process(
                episode,
                frame_idx=valid_frames[local_idx],
                local_idx=local_idx,
                is_train=False,
                rng=None,
            )
            # proprioception: (low_dim_obs_horizon, D_obs) normalized → current = last row
            proprio_rows.append(np.asarray(r["proprioception"], dtype=np.float32)[-1])
            if include_unnormalized_proprio:
                unnormalized_proprio_rows.append(
                    np.asarray(r["unnorm_proprioception"], dtype=np.float32)[-1]
                )
            # action: (action_horizon, D_pred) normalized chunk-level-delta
            action_rows.append(np.asarray(r["action"], dtype=np.float32))

        proprio = np.stack(proprio_rows).astype(np.float32)
        action = np.stack(action_rows).astype(np.float32)
        if include_unnormalized_proprio:
            unnormalized_proprio = np.stack(unnormalized_proprio_rows).astype(
                np.float32
            )
            return proprio, unnormalized_proprio, action
        return proprio, action
