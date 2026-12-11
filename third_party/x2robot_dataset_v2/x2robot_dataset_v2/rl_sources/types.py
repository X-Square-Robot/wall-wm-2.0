"""Data types exchanged between RLDataSource and the trainer.

EpisodeMetainfo     Per-episode metadata returned by the data service.
RawEpisode          A decoded but not-yet-encoded episode (frames, proprio,
                    actions, reward, done) handed to the trainer.
ConsistencyVerdict  Result of RLDataSource.consistency_gate(episode).
MarkConsumedResult  Result of RLDataSource.mark_consumed(episode_ids).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass(frozen=True)
class EpisodeMetainfo:
    """Per-episode metadata returned by the data service (one record per episode)."""

    episode_id: str
    task_id: str
    episode_status: str          # "success" | "failure" | "aborted_*" | "timeout" | "error_unknown"
    lifecycle_state: str          # "indexed" | "consumed" | ...
    data_uri: str                 # "file:///<storage_root>/.../<episode_id>"
    data_format: str              # "episode_dir_v1" (phase 1)
    robot_id: str
    policy_version: str
    encoder_version: str | None
    task_variation: str | None
    reward_revision: int
    provenance: Dict[str, Any]    # 7 group dict (robot/policy/task/reward/system/timing/routing)
    tags: tuple[str, ...]
    created_at: str
    updated_at: str
    # Compressed episode archive size reported by Data Service. The online
    # trainer uses it as a cheap proxy for decode/build cost when forming DDP
    # ingest waves; older/offline sources may not provide it.
    tar_size: int | None = None


@dataclass(frozen=True)
class RawEpisode:
    """An episode handed to the trainer for transition construction/encoding.

    All temporal ndarray leading dims are T. ``frames`` may be empty when the
    caller requested deferred video decode; ``source_frame_indices`` then maps
    local timeline indices back to the materialized MP4 frame indices.
    """

    # vision: per camera (T, H, W, 3) uint8
    frames: Dict[str, np.ndarray]

    # proprioception & action streams
    proprio: np.ndarray                       # (T, proprio_dim) float32 (v2-normalized)
    # (T, action_horizon, action_dim) float32 — per-frame action CHUNK already in
    # the served policy space (normalized, chunk-level relative delta). action[t]
    # is the H-step chunk for a transition starting at frame t; the builder indexes
    # it as [t] (NOT a [t:t+H] slice of per-frame actions). See
    # ActionProcessor.derive_rl_episode_arrays + RLDataSource.read_episode_raw.
    action_executed: np.ndarray
    reward: np.ndarray                        # (T,) float32; phase 1 sparse -> 末帧非零
    done: np.ndarray                          # (T,) bool

    # episode-level
    instruction: str
    metainfo: EpisodeMetainfo
    # Optional per-kept-frame phase marker. 1.0 means the executed action came
    # from human takeover / teleoperation rather than model inference. Older
    # tests and callers may omit it; transition builders must treat None as 0.
    teleop_mask: np.ndarray | None = None
    # Explicit reward trust supplied by collection provenance / offline source
    # configuration. It is independent of whether numeric rewards happen to be 0.
    reward_supervision: str = "trusted"  # "trusted" | "none"
    # Physical-space proprioception in the same key order as ``proprio``.
    # Optional for compatibility with synthetic/legacy callers; production RL
    # ingest supplies it so heuristic gates never compare metric thresholds to
    # normalized model inputs.
    unnormalized_proprio: np.ndarray | None = None
    # Local timeline index -> source MP4 frame index. Populated by production RL
    # ingest so selected transition frames can be decoded after heuristic gates.
    source_frame_indices: np.ndarray | None = None


@dataclass(frozen=True)
class ConsistencyVerdict:
    """Result of RLDataSource.consistency_gate(episode)."""

    pass_: bool
    reason: str   # "ok" | "incompatible_pi0_hash" | "incompatible_pipeline"
                  # | "incompatible_encoder" | "not_success_or_failure"


@dataclass(frozen=True)
class MarkConsumedResult:
    """Result of RLDataSource.mark_consumed(episode_ids)."""

    marked: list[str]
    not_found: list[str]
    already_consumed: list[str] = field(default_factory=list)
