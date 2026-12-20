"""Typed config for the internal x2robot_dataset_v2 backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from wall_x.config.data_config import DataConfig
from wall_x.config.registry import register_data_config


@register_data_config("x2robot_v2")
@dataclass
class X2RobotV2DataConfig(DataConfig):
    """x2robot_dataset_v2 data config."""

    dataset_type: str = "x2robot_v2"
    action_chunks_already_local: bool = False
    dataset_config_path: Optional[str] = None
    val_dataset_config_path: Optional[str] = None
    val_num_workers: int = 0
    obs_horizon: int = 1
    history_length: int = 0
    history_interval: int = 1
    future_length: int = 0
    future_interval: int = 1
    text_processor: Optional[Dict[str, Any]] = None
    epilogue: Optional[Dict[str, Any]] = None
    sources: Optional[List[Dict[str, Any]]] = None
    filters: Optional[List[Dict[str, Any]]] = None
    globals: Optional[Dict[str, Any]] = None
    image_history_length: int = 1
    image_horizon: int = 1
    image_history_interval: int = 1
    obs_history_stride: int = 0
    action_history_length: int = 0
    event_level: bool = False
    # Legacy video-only data contract; consumed by the raw backend mapping.
    enable_action: Optional[bool] = None
    use_embodied_system_prompt_ratio: float = 0.0
    num_workers: int = 4
    prefetch_factor: int = 4
    pin_memory: bool = True
    # Run the model's frozen input build (MoT: mosaic + VAE encodes + T5 +
    # RoPE positions, ~30% of a step) one batch ahead on a side CUDA stream,
    # overlapped with the current step's forward/backward. Off by default;
    # see wall_x/trainer/fsdp_trainer/frozen_input_prefetch.py. Needs
    # pin_memory for the async device copies to actually be asynchronous.
    prefetch_frozen_inputs: bool = False
    # Submit deterministic frozen encoding from a background host thread.
    # Requires an adapter that prepares random masks on the training thread.
    prefetch_frozen_inputs_async: bool = False
    # Submit encoding after forward to reduce host/GPU contention with it.
    # Requires prefetch_frozen_inputs_async.
    prefetch_frozen_inputs_after_forward: bool = False
    persistent_workers: Optional[bool] = None
    in_order: bool = False
    # Streaming historically used DataLoader's ordered delivery. Opt out to
    # consume ready whole batches without waiting for a slower worker. Keep
    # ordered delivery for packs whose action/video class is synced by step.
    streaming_in_order: bool = True
    build_val_dataset: bool = True
    segments_per_pack: Optional[int] = None
    # Deprecated compatibility input. model.segment_mode is canonical; this
    # value, when present, is checked for equality at dataset build time.
    segment_mode: Optional[str] = None
    packing_drop_last: Optional[bool] = None
    segment_pack_budget_frames: Optional[int] = None
    max_segments_per_sample: Optional[int] = None
    consecutive_event_sampling: Optional[bool] = None
    consecutive_stride: Optional[int] = None
    consecutive_anchor_balanced: Optional[bool] = None
    # serving 视图契约:harrix VgaModelWrapper 从类型化 dump 的
    # data 段读 rgb_keys/lowdim_keys 做 camera_front->face_view 映射。v2 训练
    # 管线不消费这两个字段(训练期视图顺序由 VGAEpilogueProcessor 按原始相机
    # 名排序决定);没有它们,typed loader 会把 server yml 里写的值清洗掉,
    # serving 端 process_observation 直接 KeyError 'face_view'。顺序必须与
    # 训练一致:faceImg, leftImg, rightImg 排序 -> face/left_wrist/right_wrist。
    rgb_keys: Optional[List[str]] = None
    lowdim_keys: Optional[List[str]] = None
    # MoT chunk-AR data pipeline (wall_x.model.vga.mot.build_training_inputs):
    # data-shaping choices, not model architecture, so they live here rather
    # than as VGAModelConfig mot_* fields -- same reasoning as
    # image_history_length/obs_history_stride above. mot_video_stride is the
    # raw-frame subsampling stride the bridge slices the main window at
    # (arange(0, action_horizon+1, mot_video_stride)); unused when
    # model.mot_enabled=False. mot_chunk_relative_action selects whether
    # build_mot_training_inputs reads the chunk-relative target
    # (data["mot_chunk_relative_action"]) instead of x2robot_dataset_v2's own
    # t0-window-relative one -- both the action target and the chunk-start
    # proprio conditioning target are computed and z-score normalized
    # DATASET-SIDE (per-row, from that row's own episode.episode_type) by
    # x2robot_dataset_v2.processors.action.chunk_relative_ee20_action_processor.
    # ChunkRelativeEE20ActionProcessor's own chunk_relative_targets param, not
    # from any field on this class (per-row resolution is what mixed-
    # embodiment training needs, where different rows need different
    # statistics).
    mot_video_stride: int = 8
    mot_chunk_relative_action: bool = False
    # Name of the mot/recipe_spec.py spec this train yml was generated from
    # (written by the generator, never by hand). When set, every derived
    # relation in mot_mode.check_derived_mot_relations is a hard error.
    mot_recipe_spec: Optional[str] = None
    # Fully resolved dataset YAML embedded into checkpoints for serving and
    # downstream consumers. It is a snapshot, not another recipe include.
    dataset_config_effective: Optional[Dict[str, Any]] = None


__all__ = ["X2RobotV2DataConfig"]
