"""EpisodeTransitionBuilder: algorithm-agnostic RawEpisode → SL-style transitions.

Lives **dataset-side** to keep RL ingest algorithm-decoupled. Trainer-side
adapters take this output and add
algorithm-specific features (encoder forward, base-policy reference action, etc.)
before pushing to ReplayBuffer.

The builder covers the chunking-from-RawEpisode core only and carries no
algorithm-specific coupling (no hard-coded camera names, no fixed proprio
width, no teleop reference-action override).

Typical usage in a trainer ingestion loop::

    builder = EpisodeTransitionBuilder(action_horizon=20, stride=2)
    for ep in eps:
        raw = rldata.read_episode_raw(ep)
        for transition in builder.build(raw):
            buf_ready = adapter.ingest_step(transition, models)   # algo-specific
            replay_buffer.push_batch(**buf_ready)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from x2robot_dataset_v2.rl_sources.types import RawEpisode


class EpisodeTransitionBuilder:
    """Chunk a RawEpisode into a list of (s, a, r, s', done) transition dicts.

    Algorithm-agnostic: no model dependency, no algorithm-specific fields.
    All output fields are raw numpy arrays (no torch, no device).

    Output transition dict schema (one element of ``build()`` return list):

    .. code-block:: python

        {
            "observations": {
                "frames": Dict[str, np.ndarray],  # per-camera (H, W, 3) uint8
                "state": np.ndarray,              # (proprio_dim,) float32
            },
            "next_observations": {
                "frames": Dict[str, np.ndarray],  # same cameras
                "state": np.ndarray,              # (proprio_dim,) float32
            },
            "action": np.ndarray,                 # (action_horizon, action_dim) float32
                                                  # = raw.action_executed[t] (a precomputed
                                                  # per-frame chunk), NOT a [t:t+H] slice
            "reward": float,                      # immediate sparse-event reward over
                                                  # (t, reward_end]
            "done": float,                        # any raw.done in the same window
            "episode_id": str,                    # from raw.metainfo.episode_id
            "frame_idx": int,                     # transition start index in raw episode
            "instruction": str,                   # from raw.instruction (per-episode constant,
                                                  # copied per-transition for VLA algos' use)
        }

    Parameters
    ----------
    action_horizon
        Number of consecutive action steps bundled into the chunk handed to
        the policy (``action.shape[0]``). Matches the trainer-side actor's
        action chunk dim. Also bounds the last valid start index
        (``range(0, T - action_horizon, stride)``), so the H-step chunk always
        fits inside the episode.
    chunk_size
        Next-state gap (the executed-chunk horizon ``C``): ``next_observations``
        is read ``chunk_size`` frames ahead of the transition start, clamped to
        the final frame (``min(t + C, T - 1)``). This is the per-transition
        execute horizon used for ``gamma^C`` discounting downstream. Defaults to
        ``action_horizon`` when omitted. Must satisfy ``1 <= chunk_size <=
        action_horizon`` (``H >= C``).
    stride
        Start-spacing ONLY (subsample / up-sampling): the distance in raw frames
        between consecutive transition START indices
        (``range(0, T - action_horizon, stride)``). It does NOT affect the
        next-state gap — that is governed solely by ``chunk_size``. ``stride=1``
        emits every start; larger ``stride`` subsamples starts. A single knob
        cannot give both a C-frame next-state gap and interval-S start spacing,
        which is why the two are decoupled.

    Notes
    -----
    Minimum episode length to emit any transition is ``action_horizon + 1``
    frames (need room for the H-step action chunk past ``t=0``). Shorter
    episodes return an empty list. Because ``chunk_size <= action_horizon``, the
    next-state index ``min(t + chunk_size, T - 1)`` is always valid.

    **Reward / done semantics**: ``raw.reward`` contains per-frame immediate
    reward (the upstream ``rl_reward`` transform converts cumulative human
    broadcasts to immediate dense events and snaps success to release). For a
    transition starting at ``t``, this builder turns the reward window
    ``(t, t + chunk_size]`` into one sparse event: any negative reward emits
    ``-1.0``; otherwise any positive reward emits
    ``1.0``. This keeps transition rewards bounded while
    ``done`` still fires if any ``raw.done`` occurs in the same window.

    The final **emitted** transition extends only its reward/done window through
    ``T - 1`` while retaining ``next_observations = s[t + C]``. That tail rule
    preserves a final success/failure event when stride leaves a gap before the
    episode end or when a later candidate was removed at a model/human behavior
    boundary. It does not manufacture an action or move the next-state frame.
    """

    def __init__(
        self,
        action_horizon: int,
        chunk_size: int | None = None,
        stride: int = 1,
    ):
        if action_horizon <= 0:
            raise ValueError(f"action_horizon must be >= 1, got {action_horizon}")
        if stride <= 0:
            raise ValueError(f"stride must be >= 1, got {stride}")
        C = action_horizon if chunk_size is None else chunk_size
        if C <= 0:
            raise ValueError(f"chunk_size must be >= 1, got {C}")
        if C > action_horizon:
            # the next-state gap cannot exceed the chunk horizon (H >= C)
            raise ValueError(f"chunk_size ({C}) must be <= action_horizon ({action_horizon})")
        self.action_horizon = action_horizon
        self.chunk_size = C            # next-state gap (execute horizon) — discount gamma^C
        self.stride = stride           # start-spacing only (subsample / up-sampling)

    def _aggregate_reward_window(self, values: np.ndarray) -> float:
        finite = np.asarray(values, dtype=np.float32)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return 0.0
        if np.any(finite < 0.0):
            return -1.0
        if np.any(finite > 0.0):
            return 1.0
        return 0.0

    def build(self, raw: RawEpisode) -> List[Dict[str, Any]]:
        """Convert one RawEpisode into a list of (s, a, r, s') transition dicts.

        next_state is ``chunk_size`` frames ahead (the executed-chunk horizon),
        clamped to the final frame; ``stride`` only controls how far apart consecutive
        transition START indices are (subsampling). The two are independent — a single
        knob cannot give both a C-frame gap and interval-S up-sampling.
        """
        T = len(raw.proprio)
        if raw.reward_supervision not in {"trusted", "none"}:
            raise ValueError(
                "RawEpisode.reward_supervision must be 'trusted' or 'none', got "
                f"{raw.reward_supervision!r}"
            )
        H = self.action_horizon
        C = self.chunk_size
        S = self.stride
        # start t must leave room for the H-step chunk; next-state
        # at min(t+C, T-1) is then always valid (since C <= H).
        if T - H <= 0:
            return []
        starts = list(range(0, T - H, S))
        if not starts:
            return []
        raw_teleop = getattr(raw, "teleop_mask", None)
        valid_starts: List[tuple[int, float, float]] = []
        for t in starts:
            t_next = min(t + C, T - 1)
            if raw_teleop is None:
                teleop_mask = 0.0
                next_teleop_mask = 0.0
            else:
                current_modes = np.asarray(raw_teleop[t : min(t + H, T)]) > 0.5
                next_modes = np.asarray(
                    raw_teleop[t_next : min(t_next + H, T)]
                ) > 0.5
                # A single H-step action chunk must have one behavior source.
                # Crossing a model/human boundary makes both the executed chunk
                # and Algorithm-1 reference ambiguous, so drop it explicitly.
                if current_modes.size == 0 or np.any(current_modes != current_modes[0]):
                    continue
                if next_modes.size == 0 or np.any(next_modes != next_modes[0]):
                    continue
                teleop_mask = float(current_modes[0])
                next_teleop_mask = float(next_modes[0])
            valid_starts.append((t, teleop_mask, next_teleop_mask))

        # Determine the terminal reward window only after phase-boundary candidates
        # have been removed. Otherwise the nominal final candidate can be dropped and
        # the actual last emitted transition silently loses the episode's final reward
        # and done flag.
        transitions: List[Dict[str, Any]] = []
        n_valid = len(valid_starts)
        raw_proprio = getattr(raw, "unnormalized_proprio", None)
        source_frame_indices = getattr(raw, "source_frame_indices", None)
        for i, (t, teleop_mask, next_teleop_mask) in enumerate(valid_starts):
            t_next = min(t + C, T - 1)
            # Reward for transition (s_t, a, s_{t+C}) = sparse event collected while
            # EXECUTING the chunk. Multiple nearby release events should not create
            # magnitudes outside the bounded {-1, 0, 1} contract.
            reward_end = (T - 1) if i == n_valid - 1 else t_next
            reward_values = np.asarray(raw.reward[t + 1 : reward_end + 1])
            window_reward = self._aggregate_reward_window(reward_values)
            window_done = bool(np.asarray(raw.done[t + 1 : reward_end + 1]).any())
            obs_frames = {cam: arr[t] for cam, arr in raw.frames.items()}
            next_obs_frames = {cam: arr[t_next] for cam, arr in raw.frames.items()}
            observations = {
                "frames": obs_frames,
                "state": raw.proprio[t].astype(np.float32),
            }
            next_observations = {
                "frames": next_obs_frames,
                "state": raw.proprio[t_next].astype(np.float32),
            }
            if raw_proprio is not None:
                observations["state_raw"] = raw_proprio[t].astype(np.float32)
                next_observations["state_raw"] = raw_proprio[t_next].astype(
                    np.float32
                )
            transitions.append(
                {
                    "observations": observations,
                    "next_observations": next_observations,
                    # action_executed is (T, H, action_dim) precomputed chunks: the
                    # chunk for transition t is the single entry [t] (already the
                    # H-step normalized chunk-level-delta from the ActionProcessor),
                    # not a [t:t+H] slice of per-frame actions.
                    "action": raw.action_executed[t].astype(np.float32),
                    "next_action": raw.action_executed[t_next].astype(np.float32),
                    "reward": window_reward,
                    "done": 1.0 if window_done else 0.0,
                    "episode_id": raw.metainfo.episode_id,
                    "episode_status": raw.metainfo.episode_status,
                    "episode_tags": tuple(raw.metainfo.tags),
                    "frame_idx": int(t),
                    "next_frame_idx": int(t_next),
                    # Source MP4 coordinates survive cross-rank redistribution.
                    # With eager/legacy data the local timeline is the source map.
                    "source_frame_idx": int(
                        source_frame_indices[t]
                        if source_frame_indices is not None
                        else t
                    ),
                    "next_source_frame_idx": int(
                        source_frame_indices[t_next]
                        if source_frame_indices is not None
                        else t_next
                    ),
                    "teleop_mask": teleop_mask,
                    "next_teleop_mask": next_teleop_mask,
                    "critic_mask": (
                        1.0 if raw.reward_supervision == "trusted" else 0.0
                    ),
                    "bc_mask": 1.0,
                    "instruction": raw.instruction,
                }
            )
        return transitions
