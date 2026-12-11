"""Episode dataclass -- immutable metadata for a single episode or episode chunk."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Union


@dataclass(frozen=True)
class Episode:
    """Immutable metadata for one episode (or chunk of an episode).

    Every field that the downstream processor or dataset needs to locate and
    decode a training sample is stored here.  The object is lightweight --
    no decoded frames, no large arrays.
    """

    # ── Identity & location ──────────────────────────────────────────
    path: str  # Directory (action) or data.json path (multimodal)
    num_frames: int  # Number of *valid trainable* frames
    st_frame: int  # Start frame index in the video (inclusive)
    ed_frame: int  # End frame index in the video (exclusive)
    length: int  # Total frames in the raw video file

    # ── Classification ───────────────────────────────────────────────
    episode_type: str  # canonical dataset type, e.g. "x2_multimodal"
    task_name: str = "others"  # Label for task-balanced sampling
    source_type: str = "action"  # "action" | "multimodal"

    # ── Camera configuration ─────────────────────────────────────────
    cam_mapping: Dict[str, str] = field(default_factory=dict)

    # ── Static-frame filtering ───────────────────────────────────────
    no_static_frames: Optional[List[int]] = (
        None  # Pre-computed non-static frame indices
    )
    iter_st: int = 0  # Iteration start within no_static_frames
    iter_ed: Optional[int] = None  # Iteration end (None = len(no_static_frames))

    # ── Multimodal-specific ──────────────────────────────────────────
    img_path: Optional[str] = None
    st_index: Optional[int] = None
    ed_index: Optional[int] = None

    # ── Takeover / segmentation ──────────────────────────────────────
    is_takeover_data: bool = False

    # ── Event-level metadata (set by EventClipFilter.slice) ─────────
    # Original annotated event range "[start, end)" this sub-episode was
    # sliced from, and the instruction field the caption comes from
    # ("distribute" | "subtask_generation" | "human_segment_caption" |
    # "action_caption" | "instruction").  Consumed by VGTextProcessor to
    # resolve the caption for the whole clip at __getitem__ time.
    event_bounds: Optional[List[int]] = None
    event_caption_source: Optional[str] = None
    # Sample-local marker: future is clipped to one event, history stays intact.
    single_event_window: bool = False

    # Scene-change frames (set by StaticFrameFilter.slice when
    # ``scene_change_dims`` is configured): frame indices where a selected
    # scene-change action dim jumped past the static threshold vs the last
    # kept frame (v1 ``remove_scene_changes``).  EventClipFilter.slice drops
    # any event whose ``[start, end)`` range contains one of these frames.
    scene_change_frames: Optional[List[int]] = None

    # ── Per-episode overrides from YAML ──────────────────────────────
    # Mapping value may be a single raw_key (str) or an ordered list of
    # raw_key candidates. With a list, the action loader picks the first
    # candidate present in the episode's raw JSON — useful when one model
    # config covers multiple datasets that name the same physical quantity
    # differently (e.g. ``follow_left_position`` vs
    # ``robot_left_pose_related_position_offset``).
    action_key_mapping: Optional[Dict[str, Union[str, List[str]]]] = None
    instruction: Optional[str] = None
    # Per-topic event-caption policy (v1 vg_processor topic_item flags). ``None``
    # means "unset" -> EventClipFilter uses its own constructor default. When a
    # source sets these, they override the filter default for that topic only
    # and enter the EpisodeCache key (they change which sub-episodes are sliced).
    #   hq_caption=True: read only the HQ caption template and emit only
    #     human_segment_caption / action_caption events.
    #   no_subtask_generation=True: in LQ mode, never fall back to
    #     subtask_generation events.
    hq_caption: Optional[bool] = None
    no_subtask_generation: Optional[bool] = None
    # Optional topic directory that holds camera mp4s when they are absent
    # from ``path``. Empty means "only look next to the episode".
    video_root: Optional[str] = None
    # Explicit mixed-pretraining policy; never inferred from caption availability.
    action_supervised: bool = True
    caption_path: Optional[Union[str, List[str]]] = None
    caption_only: bool = False
    # Motion landmarks used to select windows WITHOUT compressing the time axis.
    motion_frames: Optional[List[int]] = None
    # End-effector type tag used to select a deployment-provided hand remap table.
    # Serves two purposes: (1) selects the raw-joint → canonical-22 scatter table in
    # ``processors/action/hand_joint_maps.py`` for dexterous hands; (2) acts as the
    # second-level key for normalizer stats lookup (stats[dataset_type][end_effector_type]).
    # Required for any source whose action uses ``follow_*_hand_joint_pos``.
    end_effector_type: Optional[str] = None

    # ── Video/action timeline alignment ──────────────────────────────
    # Canonical convention: video[t] <-> action[t + av_sync_lag].
    # Discovery crops the JSON-declared range for the lag. Actual MP4 bounds
    # remain the video decoder's responsibility.
    av_sync_lag: int = 0
    # ── Context window start (takeover sub-episodes) ─────────────────
    # Earliest raw frame the OBSERVATION history may reach for this
    # (sub-)episode. None = st_frame. TakeoverFilter's segment slicing sets
    # it to the PARENT episode's st_frame so a takeover segment trains with
    # the preceding autonomous (policy) frames as context while only the
    # human-corrected frames inside [st_frame, ed_frame) are targets.
    # Consumed by sparse_history_window (history lattice + first-frame pin).
    context_st_frame: Optional[int] = None

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-safe if no_static_frames is list[int])."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Episode:
        """Reconstruct from a plain dict."""
        if "source_type" not in d:
            try:
                from x2robot_dataset_v2.common.constants import (
                    _MULTIMODAL_DATASET_NAMES,
                )

                d = dict(d)
                d["source_type"] = (
                    "multimodal"
                    if d.get("episode_type") in _MULTIMODAL_DATASET_NAMES
                    else "action"
                )
            except Exception:
                d = {**d, "source_type": "action"}
        return cls(**d)
