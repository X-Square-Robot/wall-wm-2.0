"""RLDataSource: discover and read RL training episodes.

Discovers new episodes from a remote data service via HTTP, reads them from a
local shared filesystem (decoded video + JSON), and exposes a consistency gate
the trainer should call to filter out episodes whose metadata is incompatible
with the currently loaded base policy / preprocessing pipeline / encoder.

Typical usage in a trainer ingestion loop::

    rldata = RLDataSource(...)
    episodes, next_cursor = rldata.discover_new(last_cursor=cursor)
    for ep in episodes:
        verdict = rldata.consistency_gate(ep)
        if not verdict.pass_:
            continue
        raw = rldata.read_episode_raw(ep)
        ...  # trainer encodes raw → z_rl, then pushes into ReplayBuffer
    rldata.mark_consumed([ep.episode_id for ep in ingested])
"""

from __future__ import annotations

import json
import os
import random
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests

from x2robot_utils.constants.registry import (
    REGISTRY_DEFAULT,
    rl_default_dataset_type,
    rl_offline_task_id,
)

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.rl_sources.rl_episode_phases import (
    build_synthetic_frames,
    control_profile_from_phases,
    parse_phases,
)
from x2robot_dataset_v2.rl_sources.rl_reward import build_reward_done
from x2robot_dataset_v2.rl_sources.types import (
    ConsistencyVerdict,
    EpisodeMetainfo,
    MarkConsumedResult,
    RawEpisode,
)


class RLDataSourceError(RuntimeError):
    """Raised on unrecoverable RLDataSource failures (e.g., DS/CPFS inconsistency)."""


class _CameraDecodeError(RuntimeError):
    """Preserve the failed camera and original decoder error across a future."""

    def __init__(self, camera: str, cause: RuntimeError):
        super().__init__(str(cause))
        self.camera = camera
        self.cause = cause


HUMAN_TELEOP_POLICY_VERSION = "human-teleop-v1"


def _control_profile(ep: EpisodeMetainfo) -> str | None:
    task = ep.provenance.get("task", {}) or {}
    value = task.get("control_profile")
    return str(value) if value is not None else None


def _reward_supervision(ep: EpisodeMetainfo) -> str:
    reward = ep.provenance.get("reward", {}) or {}
    value = reward.get("supervision")
    if value in {"trusted", "none"}:
        return str(value)
    if value is not None:
        raise RLDataSourceError(
            f"Episode {ep.episode_id} has invalid reward supervision {value!r}"
        )
    # Legacy success/failure episodes were collected as reward-labelled rollouts.
    return "trusted"


def _processor_is_ee(action_processor: Any) -> bool:
    """Whether the ActionProcessor predicts end-effector pose (vs joints).

    Mirrors ``JaxPi05Policy._is_ee`` on the serving side: an EE base policy has a
    predict key naming an ``ee_rotation_6d`` / ``ee_cartesian_pos`` target. Keeping
    RL ingest on the *same* mode decision as serving guarantees a joint base policy
    reads joint episodes and an EE base policy reads EE episodes (model_hash in the
    consistency gate already pins episodes to the served base policy).
    """
    keys = list(getattr(action_processor, "predict_action_keys", []) or [])
    return any(
        ("ee_rotation_6d" in k.lower()) or ("ee_cartesian_pos" in k.lower())
        for k in keys
    )


class RLDataSource:
    # HTTP discovery/consumption is backed by one globally shared service, so a
    # distributed trainer may safely let rank 0 fetch and broadcast each window.
    discovery_is_globally_shared = True

    """Discover and read episodes from a remote data service into RawEpisode objects.

    Scope (what this class does and does NOT do):
      - Discovers new episodes via HTTP (GET /data/episodes).
      - Reads episode files from a local shared filesystem (no tar extraction —
        episodes are expected to be already materialized into per-episode
        directories with one JSON file and one or more MP4 files).
      - Performs a consistency gate that filters episodes whose recorded
        policy / preprocessing / encoder versions don't match the trainer's
        currently loaded values.
      - Marks episodes as consumed (POST /data/episodes/mark-consumed).
      - Does NOT compute embeddings — the trainer process runs Pi 0.5 + encoder
        forward on raw episode data after reading.
      - Does NOT persist cursors or consumed-episode sets — the caller (trainer)
        owns and checkpoints these.
    """

    def __init__(
        self,
        data_service_url: str,
        tag: str,
        trainer_encoder_version: str,
        trainer_pi0_model_hash: str,
        trainer_data_pipeline_version: str,
        http_timeout_s: float = 30.0,
        max_retries: int = 3,
        action_processor: Any = None,
        cam_mapping: dict[str, str] | None = None,
        episode_type: Optional[str] = REGISTRY_DEFAULT,
        task_id: str | None = None,
        default_instruction: str = "",
        camera_decode_workers: int = 1,
    ):
        if not isinstance(camera_decode_workers, int) or camera_decode_workers < 1:
            raise ValueError(
                "camera_decode_workers must be an integer >= 1, "
                f"got {camera_decode_workers!r}"
            )
        self.data_service_url = data_service_url.rstrip("/")
        self.tag = tag
        self.trainer_encoder_version = trainer_encoder_version
        self.trainer_pi0_model_hash = trainer_pi0_model_hash
        self.trainer_data_pipeline_version = trainer_data_pipeline_version
        self.http_timeout_s = http_timeout_s
        self.max_retries = max_retries
        # RL raw-derive: an ActionProcessor configured from the SERVED base
        # ckpt's dataset_config, so read_episode_raw derives proprio/action in the
        # exact SL/serving space (built and passed in by the trainer).
        # cam_mapping maps the repack MP4 stems (faceImg/leftImg/rightImg) to the
        # model's camera keys (face_view/left_wrist_view/right_wrist_view).
        self.action_processor = action_processor
        self.cam_mapping = cam_mapping or {}
        if episode_type is REGISTRY_DEFAULT:
            episode_type = rl_default_dataset_type()
            if episode_type is None:
                raise ValueError(
                    "episode_type is required; set it explicitly or provide "
                    "X2ROBOT_DOMAIN_REGISTRY_PATH.rl_default_dataset_type"
                )
        self.episode_type = episode_type
        self.default_instruction = default_instruction
        self.camera_decode_workers = camera_decode_workers
        # Optional task filter: when set, discover_new sends it as a server
        # pre-filter and consistency_gate verifies it (defense line 0), so the
        # trainer only ingests episodes from this task_id. None = no filter.
        self.task_id = task_id or None
        self._frame_decoder = self._build_frame_decoder()

    # =========================================================================
    # consistency_gate
    # =========================================================================

    def consistency_gate(self, ep: EpisodeMetainfo) -> ConsistencyVerdict:
        """Check if an episode's recorded metadata is compatible with the trainer.

        Returns a verdict indicating one of:
          - "ok" if the episode is safe to consume.
          - "incompatible_pi0_hash" / "incompatible_pipeline" / "incompatible_encoder"
            if any of the trainer's loaded versions mismatch the episode's recorded
            versions.
          - "not_success_or_failure" if the episode status is neither (e.g., aborted).
        """
        policy = ep.provenance.get("policy", {}) or {}
        system = ep.provenance.get("system", {}) or {}
        policy_extras = (
            policy.get("extras", {}) if isinstance(policy.get("extras"), dict) else {}
        )

        # defense line 0: task gate (server pre-filters via task_id param; verify)
        if self.task_id is not None and ep.task_id != self.task_id:
            return ConsistencyVerdict(pass_=False, reason="task_mismatch")

        # Repack semantics apply to every episode, including model-free teleop.
        if system.get("data_pipeline_version") != self.trainer_data_pipeline_version:
            return ConsistencyVerdict(pass_=False, reason="incompatible_pipeline")

        # episode business result filter
        if ep.episode_status not in ("success", "failure"):
            return ConsistencyVerdict(pass_=False, reason="not_success_or_failure")

        profile = _control_profile(ep)
        if profile not in {None, "teleop_only", "inference_only", "mixed", "unknown"}:
            return ConsistencyVerdict(pass_=False, reason="invalid_control_profile")
        if profile == "unknown":
            return ConsistencyVerdict(pass_=False, reason="unknown_control_profile")
        if profile == "teleop_only":
            if ep.policy_version != HUMAN_TELEOP_POLICY_VERSION:
                return ConsistencyVerdict(
                    pass_=False, reason="invalid_teleop_policy_identity"
                )
            if policy.get("model_identity_applicable") is not False:
                return ConsistencyVerdict(
                    pass_=False, reason="invalid_teleop_model_identity_applicability"
                )
            if policy.get("raw_metainfo_echo_events") != []:
                return ConsistencyVerdict(
                    pass_=False, reason="teleop_only_contains_model_echo"
                )
            return ConsistencyVerdict(pass_=True, reason="ok_teleop_only")

        # Model-backed and legacy episodes retain the strict model/encoder gates.
        if policy.get("model_hash") != self.trainer_pi0_model_hash:
            return ConsistencyVerdict(pass_=False, reason="incompatible_pi0_hash")
        if policy_extras.get("encoder_version") != self.trainer_encoder_version:
            return ConsistencyVerdict(pass_=False, reason="incompatible_encoder")

        return ConsistencyVerdict(pass_=True, reason="ok")

    # =========================================================================
    # HTTP API (discover_new, mark_consumed) — implemented in Task 2.4 / 2.5
    # =========================================================================

    def discover_new(
        self,
        last_cursor: str | None,
        limit: int = 100,
        rank: int = 0,
        world_size: int = 1,
    ) -> tuple[list[EpisodeMetainfo], str | None]:
        """GET /data/episodes with filters; returns (episodes, next_cursor).

        Multi-rank: client-side round-robin sharding via
        ``episodes_raw[rank::world_size]``. Server stays topology-agnostic (no
        rank/world_size sent). All ranks fetch the same ordered server window, so
        the slices are disjoint and their sizes differ by at most one.
        ``world_size=1`` returns the full response unchanged.

        Trade-off: server is simpler + cursor stays global, at cost of ``W×``
        metainfo bandwidth replication. For typical RL rescan (~100 episodes,
        ~1KB each) this overhead is <1% of raw episode payload (image+JSON
        ~10-100MB each) — negligible.
        """
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

        params: dict[str, Any] = {
            "tag": self.tag,
            "limit": limit,
            "status": "success,failure",
            "lifecycle_state": "indexed",
        }
        if last_cursor is not None:
            params["cursor"] = last_cursor
        if self.task_id is not None:
            params["task_id"] = self.task_id

        url = f"{self.data_service_url}/data/episodes"
        payload = self._http_get_with_retry(url, params=params)

        episodes_raw = payload.get("episodes", []) or []
        if world_size > 1:
            episodes_raw = episodes_raw[rank::world_size]
        episodes = [self._metainfo_from_response_row(row) for row in episodes_raw]
        next_cursor = payload.get("next_cursor")
        return episodes, next_cursor

    @staticmethod
    def _metainfo_from_response_row(row: dict[str, Any]) -> EpisodeMetainfo:
        """Convert a server response row to EpisodeMetainfo dataclass."""
        return EpisodeMetainfo(
            episode_id=row["episode_id"],
            task_id=row["task_id"],
            episode_status=row["episode_status"],
            lifecycle_state=row["lifecycle_state"],
            data_uri=row["data_uri"],
            data_format=row.get("data_format", "episode_dir_v1"),
            robot_id=row["robot_id"],
            policy_version=row["policy_version"],
            encoder_version=row.get("encoder_version"),
            task_variation=row.get("task_variation"),
            reward_revision=int(row.get("reward_revision", 0)),
            provenance=row.get("provenance", {}),
            tags=tuple(row.get("tags", [])),
            created_at=row.get("created_at", ""),
            updated_at=row.get("updated_at", ""),
            tar_size=(
                int(row["tar_size"]) if row.get("tar_size") is not None else None
            ),
        )

    def _http_get_with_retry(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET with exponential backoff up to max_retries; raises on final failure."""
        import time

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.get(url, params=params, timeout=self.http_timeout_s)
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(0.5 * (2**attempt))  # 0.5, 1.0, 2.0, ...
        raise RLDataSourceError(
            f"HTTP GET {url} failed after {self.max_retries} retries: {last_exc}"
        )

    def mark_consumed(self, episode_ids: list[str]) -> MarkConsumedResult:
        """POST /data/episodes/mark-consumed (single endpoint, batch body)."""
        if not episode_ids:
            return MarkConsumedResult(marked=[], not_found=[])

        url = f"{self.data_service_url}/data/episodes/mark-consumed"
        payload = self._http_post_with_retry(url, body={"episode_ids": episode_ids})
        return MarkConsumedResult(
            marked=list(payload.get("marked_episode_ids", [])),
            not_found=list(payload.get("not_found", [])),
            already_consumed=list(payload.get("already_consumed_episode_ids", [])),
        )

    def sync_consumed(self, episode_ids: list[str]) -> None:
        """Mirror externally committed episode IDs into process-local state.

        HTTP-backed data sources have no local consumed cache; the Data Service is
        the shared source of truth. Offline sources override this so distributed
        trainers can broadcast rank-0 commit results to every rank-local source.
        """

    def _http_post_with_retry(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST with exponential backoff; raises on final failure."""
        import time

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, json=body, timeout=self.http_timeout_s)
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt < self.max_retries - 1:
                    time.sleep(0.5 * (2**attempt))
        raise RLDataSourceError(
            f"HTTP POST {url} failed after {self.max_retries} retries: {last_exc}"
        )

    def read_episode_raw(
        self, ep: EpisodeMetainfo, *, decode_frames: bool = True
    ) -> RawEpisode:
        """Read materialized episode_dir_v1 from CPFS; return RawEpisode.

        Phase-aware extraction: infer frames source the master action from
        model_cmd (the robot's actual executed policy output); takeover frames
        source the master action from the real master_right_* keys (human
        teleoperation). Frames in an infer phase that lack model_cmd (inference-
        delay gaps) are dropped. Only kept frames are decoded from the MP4 files.
        When ``decode_frames`` is false, video decode is deferred until
        :meth:`materialize_transition_frames`, allowing trainer-side transition
        gates to discard rows before paying the dominant video decode cost.
        """
        # 1. parse data_uri. The data service stamps data_uri via Path.as_uri(),
        # which percent-encodes reserved chars — notably
        # the ISO-8601 ':' in episode IDs becomes '%3A'. The materialized dir on disk
        # has literal colons, so the URI path must be unquoted before hitting the FS.
        parsed = urllib.parse.urlparse(ep.data_uri)
        if parsed.scheme != "file":
            raise RLDataSourceError(
                f"Unsupported data_uri scheme {parsed.scheme!r}; only file:// is supported"
            )
        episode_dir = Path(urllib.parse.unquote(parsed.path))
        if not episode_dir.is_dir():
            raise RLDataSourceError(f"Episode dir missing: {episode_dir}")

        # 2. JSON
        json_path = episode_dir / f"{ep.episode_id}.json"
        if not json_path.is_file():
            raise RLDataSourceError(f"Episode JSON missing: {json_path}")
        with open(json_path) as f:
            ep_json = json.load(f)

        # MP4 presence (fail fast — can't build a RawEpisode without video; checked
        # before the heavier derive so a missing-video episode errors clearly).
        mp4_paths = sorted(episode_dir.glob("*.mp4"))
        if not mp4_paths:
            raise RLDataSourceError(f"No MP4 found in episode dir: {episode_dir}")

        # 3. Phase-aware proprio + action extraction.
        #
        # The repack aligns every topic to the camera clock, so the global frame
        # indices from kept_global_indices index directly into both the JSON data
        # list and the decoded MP4 frames (they share the same clock).
        data = ep_json.get("data", [])
        if not data:
            raise RLDataSourceError(
                f"Episode JSON has no 'data' frames (got keys "
                f"{sorted(ep_json.keys())}): {json_path}"
            )

        if self.action_processor is None:
            raise RLDataSourceError(
                "RLDataSource.action_processor is required to derive RL proprio/action; "
                "construct RLDataSource with an ActionProcessor built from the served "
                "base ckpt's dataset_config (see train_ddp.py)."
            )

        # NOTE: do NOT trim to the *first* rewarded frame. The dense human-reward
        # scheme gives +1 per stacked block, so the first reward is block 1, not the
        # episode end — cutting there would drop the other 7 blocks. Truncation to the
        # *last* reward event (+ a short tail) is decided later by build_reward_done's
        # valid_end and applied after derive. (Replaces the old find_true_end cut.)

        # Parse phase segmentation from file_list and build synthetic frames. The
        # synthetic-frame layout (joint vs EE keys) follows the served base policy:
        # an EE ActionProcessor → EE episodes (arm2_pose + follow EE), a joint one →
        # joint episodes. Both still drop infer-phase gap frames lacking model_cmd.
        ee_mode = _processor_is_ee(self.action_processor)
        declared_profile = _control_profile(ep)
        if declared_profile == "unknown":
            raise RLDataSourceError(
                f"Episode {ep.episode_id} has unknown control_profile"
            )
        if declared_profile == "teleop_only" and not ep_json.get("file_list"):
            phases = [(0, len(data), "takeover")]
        else:
            try:
                phases = parse_phases({**ep_json, "data": data})
            except (TypeError, ValueError) as exc:
                raise RLDataSourceError(
                    f"Invalid phase timeline for {ep.episode_id}: {exc}"
                ) from exc
        derived_profile = control_profile_from_phases(phases, len(data))
        if derived_profile == "unknown":
            raise RLDataSourceError(
                f"Invalid or incomplete phase timeline for {ep.episode_id}"
            )
        if declared_profile is not None and derived_profile != declared_profile:
            raise RLDataSourceError(
                f"control_profile mismatch for {ep.episode_id}: "
                f"metainfo={declared_profile}, file_list={derived_profile}"
            )
        synthetic, kept = build_synthetic_frames(data, phases, ee_mode=ee_mode)
        if not synthetic:
            raise RLDataSourceError(
                f"No valid frames after phase-aware filtering (all infer frames "
                f"lack model_cmd, or episode has no data): {episode_dir}"
            )

        T = len(synthetic)
        takeover_ranges = [(s, e) for s, e, mode in phases if mode == "takeover"]
        teleop_mask = np.asarray(
            [
                1.0
                if any(start <= gi < end for start, end in takeover_ranges)
                else 0.0
                for gi in kept
            ],
            dtype=np.float32,
        )

        # Build an Episode with synthetic frame count. Episode is frozen=True so
        # no_static_frames must be passed as a constructor argument (not assigned).
        episode = Episode(
            path=str(episode_dir),
            num_frames=T,
            st_frame=0,
            ed_frame=T,
            length=T,
            episode_type=self.episode_type,
            cam_mapping=dict(self.cam_mapping),
            no_static_frames=list(range(T)),
        )

        # Derive proprio + action from the synthetic frames (frames_override seeds
        # the ActionProcessor cache so per-frame process() calls use in-memory data,
        # not the on-disk frozen-master JSON).
        derived = self.action_processor.derive_rl_episode_arrays(
            episode,
            frames_override=synthetic,
            include_unnormalized_proprio=True,
        )
        if derived is None:
            raise RLDataSourceError(
                f"ActionProcessor could not derive RL arrays from {episode_dir}."
            )
        # normalized proprio drives the actor; unnormalized proprio is retained
        # for metric-space ingest gates such as an EE-position critical section.
        proprio, unnormalized_proprio, action_executed = derived

        # 4. reward / done — dense human reward: one +1 per stacked block, -1 on the
        # failing block. build_reward_done converts the per-frame cumulative step to
        # immediate reward and snaps each event to the block-release instant (corrects
        # keypress latency via the gripper position rise edge). valid_end drops trailing
        # post-episode noise (last reward event + short tail, or the failure frame).
        reward, done, valid_end = build_reward_done(ep_json, synthetic, kept)
        keep = valid_end + 1
        if keep < T:
            T = keep
            proprio = proprio[:keep]
            unnormalized_proprio = unnormalized_proprio[:keep]
            action_executed = action_executed[:keep]
            reward = reward[:keep]
            done = done[:keep]
            teleop_mask = teleop_mask[:keep]

        source_frame_indices = np.asarray(kept[:T], dtype=np.int64)
        frames = (
            self._decode_episode_frames(ep, mp4_paths, source_frame_indices.tolist())
            if decode_frames
            else {}
        )

        return RawEpisode(
            frames=frames,
            proprio=proprio.astype(np.float32),
            action_executed=action_executed.astype(np.float32),
            reward=reward,
            done=done,
            instruction=ep_json.get("instruction") or self.default_instruction,
            metainfo=ep,
            teleop_mask=teleop_mask,
            reward_supervision=_reward_supervision(ep),
            unnormalized_proprio=unnormalized_proprio.astype(np.float32),
            source_frame_indices=source_frame_indices,
        )

    def materialize_transition_frames(
        self, raw: RawEpisode, transitions: list[dict[str, Any]]
    ) -> None:
        """Decode and attach only the frames referenced by retained transitions.

        ``EpisodeTransitionBuilder`` can build metadata-only transitions from a
        deferred ``RawEpisode`` because frame dictionaries are allowed to be empty.
        After trainer-side filtering, this method decodes the union of current and
        next frame indices once per camera and mutates those retained transitions in
        place. Transition order and all non-vision fields remain unchanged.
        """
        if not transitions:
            return
        if raw.frames:
            return
        if raw.source_frame_indices is None:
            raise RLDataSourceError(
                f"Deferred episode {raw.metainfo.episode_id} has no source frame map"
            )

        local_indices = sorted(
            {
                int(index)
                for transition in transitions
                for index in (
                    transition["frame_idx"],
                    transition["next_frame_idx"],
                )
            }
        )
        timeline_len = len(raw.source_frame_indices)
        invalid = [i for i in local_indices if i < 0 or i >= timeline_len]
        if invalid:
            raise RLDataSourceError(
                f"Deferred frame index outside episode timeline for "
                f"{raw.metainfo.episode_id}: invalid={invalid[:10]} T={timeline_len}"
            )

        source_indices = [
            int(raw.source_frame_indices[local_idx]) for local_idx in local_indices
        ]
        source_by_local = dict(zip(local_indices, source_indices))
        self._materialize_source_frames(
            raw.metainfo,
            transitions,
            obs_source_indices=[
                source_by_local[int(t["frame_idx"])] for t in transitions
            ],
            next_source_indices=[
                source_by_local[int(t["next_frame_idx"])] for t in transitions
            ],
            timeline_len=timeline_len,
        )

    def materialize_transition_frames_from_source(
        self,
        ep: EpisodeMetainfo,
        transitions: list[dict[str, Any]],
    ) -> None:
        """Decode frames after metadata-only transitions move to another rank."""
        if not transitions:
            return
        missing = [
            t.get("frame_idx")
            for t in transitions
            if "source_frame_idx" not in t or "next_source_frame_idx" not in t
        ]
        if missing:
            raise RLDataSourceError(
                f"Cross-rank transition descriptor for {ep.episode_id} lacks "
                f"source frame coordinates: local_indices={missing[:10]}"
            )
        self._materialize_source_frames(
            ep,
            transitions,
            obs_source_indices=[int(t["source_frame_idx"]) for t in transitions],
            next_source_indices=[
                int(t["next_source_frame_idx"]) for t in transitions
            ],
            timeline_len=None,
        )

    def _materialize_source_frames(
        self,
        ep: EpisodeMetainfo,
        transitions: list[dict[str, Any]],
        *,
        obs_source_indices: list[int],
        next_source_indices: list[int],
        timeline_len: int | None,
    ) -> None:
        """Decode a deduplicated source-frame union and attach it in place."""
        if len(obs_source_indices) != len(transitions) or len(
            next_source_indices
        ) != len(transitions):
            raise ValueError("source frame coordinates must align with transitions")
        source_indices = sorted(set(obs_source_indices) | set(next_source_indices))
        if any(index < 0 for index in source_indices):
            raise RLDataSourceError(
                f"Negative source frame coordinate for {ep.episode_id}: "
                f"{source_indices[:10]}"
            )

        parsed = urllib.parse.urlparse(ep.data_uri)
        episode_dir = Path(urllib.parse.unquote(parsed.path))
        mp4_paths = sorted(episode_dir.glob("*.mp4"))

        import time

        started = time.perf_counter()
        decoded = self._decode_episode_frames(ep, mp4_paths, source_indices)
        positions = {source_idx: pos for pos, source_idx in enumerate(source_indices)}
        for transition, obs_source, next_source in zip(
            transitions, obs_source_indices, next_source_indices
        ):
            transition["observations"]["frames"] = {
                cam: arr[positions[obs_source]] for cam, arr in decoded.items()
            }
            transition["next_observations"]["frames"] = {
                cam: arr[positions[next_source]] for cam, arr in decoded.items()
            }
        elapsed = time.perf_counter() - started
        timeline_text = str(timeline_len) if timeline_len is not None else "unknown"
        ratio_text = (
            f"{len(source_indices) / max(timeline_len, 1):.3f}"
            if timeline_len is not None
            else "unknown"
        )
        print(
            f"[frame-materialize] ep={ep.episode_id} "
            f"timeline_frames={timeline_text} "
            f"selected_frames={len(source_indices)} selected_ratio={ratio_text} "
            f"camera_decode_workers="
            f"{min(self.camera_decode_workers, len(mp4_paths))} "
            f"decode_s={elapsed:.1f}",
            flush=True,
        )

    def _decode_episode_frames(
        self,
        ep: EpisodeMetainfo,
        mp4_paths: list[Path],
        frame_indices: list[int],
    ) -> dict[str, np.ndarray]:
        """Decode the same source-frame index list from every episode camera."""
        try:
            frames = self._decode_camera_batch(
                self._frame_decoder, mp4_paths, frame_indices
            )
        except _CameraDecodeError as exc:
            # Some environments expose CUDA through torch while shipping a
            # CPU-only torchcodec build. Downgrade the shared decoder once and
            # retry the complete camera batch, rather than racing per-camera
            # mutations from worker threads.
            if not (
                getattr(self._frame_decoder, "backend", None) == "torchcodec"
                and str(getattr(self._frame_decoder, "device", "")).startswith("cuda")
            ):
                raise RLDataSourceError(
                    f"Failed to decode camera {exc.camera!r} for episode "
                    f"{ep.episode_id}: {exc.cause}"
                ) from exc.cause
            import warnings
            from x2robot_dataset_v2.readers import X2RobotFrameDecoder

            warnings.warn(
                "RLDataSource: CUDA torchcodec decode failed; retrying all cameras "
                f"with CPU torchcodec ({exc.cause}).",
                category=RuntimeWarning,
                stacklevel=2,
            )
            self._frame_decoder = X2RobotFrameDecoder(
                backend="torchcodec", device="cpu"
            )
            try:
                frames = self._decode_camera_batch(
                    self._frame_decoder, mp4_paths, frame_indices
                )
            except _CameraDecodeError as cpu_exc:
                raise RLDataSourceError(
                    f"Failed to decode camera {cpu_exc.camera!r} for episode "
                    f"{ep.episode_id} after CUDA-to-CPU fallback: {cpu_exc.cause}"
                ) from cpu_exc.cause

        expected = len(frame_indices)
        for cam_key, arr in frames.items():
            if arr.shape[0] != expected:
                raise RLDataSourceError(
                    f"Frame parity: camera {cam_key!r} has {arr.shape[0]} "
                    f"frames but requested {expected} for episode {ep.episode_id}."
                )
        return frames

    def _decode_camera_batch(
        self,
        decoder: Any,
        mp4_paths: list[Path],
        frame_indices: list[int],
    ) -> dict[str, np.ndarray]:
        """Decode cameras with a bounded thread pool and stable output ordering."""

        def decode_one(mp4_path: Path) -> tuple[str, np.ndarray]:
            cam_key = self.cam_mapping.get(mp4_path.stem, mp4_path.stem)
            try:
                frame_list = decoder.decode_frames(str(mp4_path), frame_indices)
            except RuntimeError as exc:
                raise _CameraDecodeError(cam_key, exc) from exc
            if not frame_list:
                raise RLDataSourceError(f"No video frames decoded from {mp4_path}")
            return cam_key, np.stack(frame_list, axis=0)

        workers = min(self.camera_decode_workers, len(mp4_paths))
        if workers <= 1:
            decoded = [decode_one(mp4_path) for mp4_path in mp4_paths]
        else:
            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="rl-camera-decode",
            ) as executor:
                futures = [executor.submit(decode_one, path) for path in mp4_paths]
                decoded = [future.result() for future in futures]
        return dict(decoded)

    @staticmethod
    def _build_frame_decoder():
        """Build the frame decoder. Torchcodec preferred (matches the supervised
        training pipeline default); pyav fallback emits a RuntimeWarning since it can
        produce subtle pixel-level differences vs. torchcodec for the same H264 stream.
        """
        from x2robot_dataset_v2.readers import X2RobotFrameDecoder

        try:
            # `import torchcodec` also loads its native libs (libtorchcodec →
            # FFmpeg on LD_LIBRARY_PATH); a bad FFmpeg/ABI raises OSError/RuntimeError
            # here, not ImportError — catch broadly and fall back to pyav.
            import torchcodec  # noqa: F401
            import torch

            # Decode on GPU/NVDEC when CUDA is available (~85x faster than CPU pyav,
            # measured in the original deployment; keeps the CPU free). Use an explicit
            # device index because CUDA's current device is thread-local and camera
            # decode may run outside the rank's main thread.
            device = (
                f"cuda:{torch.cuda.current_device()}"
                if torch.cuda.is_available()
                else "cpu"
            )
            return X2RobotFrameDecoder(backend="torchcodec", device=device)
        except Exception as exc:
            import warnings

            warnings.warn(
                "RLDataSource: torchcodec unavailable, falling back to pyav. "
                f"({exc}). Pixel-level decoding may differ from SL pipeline.",
                category=RuntimeWarning,
                stacklevel=3,
            )
            return X2RobotFrameDecoder(backend="av")

    def discover_reward_updates(self, since_revision: int):
        """Reward async re-labeling: not yet implemented."""
        raise NotImplementedError(
            "Reward async re-labeling is not implemented; it requires the data "
            "service to expose a reward_revision filter and an update-reward endpoint."
        )


class OfflineEpisodeDataSource(RLDataSource):
    """Finite local episode_dir_v1 source for offline warmup.

    It shares ``read_episode_raw`` and ``consistency_gate`` with RLDataSource, but
    replaces HTTP discovery / mark-consumed with deterministic local directory
    discovery. Metadata is synthesized to match the trainer gate; rewards still
    come only from each episode JSON.
    """

    # `_consumed` below is process-local. Centralizing discovery on rank 0 would
    # therefore keep rediscovering episodes consumed only by other ranks.
    discovery_is_globally_shared = False

    def __init__(
        self,
        *,
        episode_sources: list[dict[str, Any]],
        shuffle_seed: int = 10233,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._episodes = self._build_episode_list(episode_sources, shuffle_seed)
        self._consumed: set[str] = set()

    def is_exhausted(self, rank: int = 0, world_size: int = 1) -> bool:
        shard_ids = {
            ep.episode_id
            for idx, ep in enumerate(self._episodes)
            if idx % world_size == rank
        }
        return shard_ids.issubset(self._consumed)

    def discover_new(
        self,
        last_cursor: str | None,
        limit: int = 100,
        rank: int = 0,
        world_size: int = 1,
    ) -> tuple[list[EpisodeMetainfo], str | None]:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

        pending = [
            ep
            for idx, ep in enumerate(self._episodes)
            if idx % world_size == rank and ep.episode_id not in self._consumed
        ]
        window = pending[:limit]
        return window, None

    def mark_consumed(self, episode_ids: list[str]) -> MarkConsumedResult:
        marked: list[str] = []
        missing: list[str] = []
        known = {ep.episode_id for ep in self._episodes}
        for episode_id in episode_ids:
            if episode_id in known:
                self._consumed.add(episode_id)
                marked.append(episode_id)
            else:
                missing.append(episode_id)
        return MarkConsumedResult(marked=marked, not_found=missing)

    def sync_consumed(self, episode_ids: list[str]) -> None:
        """Update this process' local offline consumed cache after a global commit."""
        known = {ep.episode_id for ep in self._episodes}
        self._consumed.update(
            episode_id for episode_id in episode_ids if episode_id in known
        )

    def _build_episode_list(
        self, episode_sources: list[dict[str, Any]], shuffle_seed: int
    ) -> list[EpisodeMetainfo]:
        all_eps: list[EpisodeMetainfo] = []
        for source_idx, source in enumerate(episode_sources):
            path = source.get("path")
            if not path:
                continue
            source_type = str(source.get("source_type", "rewarded")).lower()
            tags = list(source.get("tags") or [])
            if source_type in {"bc", "bc_only", "bc-only", "demo"}:
                tags.extend(["bc_only", "demo"])
            elif source_type:
                tags.append(source_type)
            tags.append(source.get("name") or f"offline_source_{source_idx}")
            root = Path(os.path.expandvars(path))
            if not root.is_dir():
                raise RLDataSourceError(
                    f"Offline episode source root missing or not a directory: {root} "
                    f"(source={source.get('name') or source_idx})"
                )
            episode_dirs = self._discover_episode_dirs(root)
            if not episode_dirs:
                raise RLDataSourceError(
                    f"Offline episode source root has no episode_dir_v1 children: {root} "
                    f"(source={source.get('name') or source_idx})"
                )
            rng = random.Random(int(shuffle_seed) + source_idx)
            rng.shuffle(episode_dirs)
            max_eps = int(source.get("max_episodes") or 0)
            if max_eps > 0:
                episode_dirs = episode_dirs[:max_eps]
            for ep_dir in episode_dirs:
                all_eps.append(
                    self._make_metainfo(
                        ep_dir,
                        source_type=source_type,
                        tags=tuple(dict.fromkeys(str(t) for t in tags)),
                    )
                )
        rng = random.Random(int(shuffle_seed))
        rng.shuffle(all_eps)
        return all_eps

    @staticmethod
    def _discover_episode_dirs(root: Path) -> list[Path]:
        if not root.is_dir():
            return []
        if (root / f"{root.name}.json").is_file():
            return [root]
        out: list[Path] = []
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / f"{child.name}.json").is_file():
                out.append(child)
        return out

    def _make_metainfo(
        self,
        ep_dir: Path,
        *,
        source_type: str,
        tags: tuple[str, ...],
    ) -> EpisodeMetainfo:
        episode_id = ep_dir.name
        bc_only = source_type in {"bc", "bc_only", "bc-only", "demo"}
        if bc_only:
            control_profile = "teleop_only"
        else:
            with open(ep_dir / f"{episode_id}.json") as f:
                payload = json.load(f)
            declared = payload.get("control_profile")
            if declared is not None:
                control_profile = str(declared)
            else:
                control_profile = control_profile_from_phases(
                    parse_phases(payload),
                    int(payload.get("total") or len(payload.get("data", []))),
                )
        if control_profile == "teleop_only":
            policy_version = HUMAN_TELEOP_POLICY_VERSION
            policy = {
                "model_identity_applicable": False,
                "raw_metainfo_echo_events": [],
            }
            encoder_version = None
        else:
            policy_version = "offline-model-backed"
            policy = {
                "model_hash": self.trainer_pi0_model_hash,
                "model_identity_applicable": True,
                "extras": {"encoder_version": self.trainer_encoder_version},
            }
            encoder_version = self.trainer_encoder_version
        provenance = {
            "policy": policy,
            "task": {"control_profile": control_profile},
            "reward": {"supervision": "none" if bc_only else "trusted"},
            "system": {"data_pipeline_version": self.trainer_data_pipeline_version},
        }
        return EpisodeMetainfo(
            episode_id=episode_id,
            task_id=self.task_id or rl_offline_task_id(),
            episode_status="success",
            lifecycle_state="indexed",
            data_uri=f"file://{ep_dir.resolve()}",
            data_format="episode_dir_v1",
            robot_id="offline",
            policy_version=policy_version,
            encoder_version=encoder_version,
            task_variation=None,
            reward_revision=0,
            provenance=provenance,
            tags=tags,
            created_at="",
            updated_at="",
        )
