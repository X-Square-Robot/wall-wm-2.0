from __future__ import annotations


FOLLOW_DOF = [
    (f"follow_{side}_{field}", width)
    for side in ("left", "right")
    for field, width in (("ee_cartesian_pos_relative", 3),
                         ("ee_rotation_6D_relative", 6), ("gripper", 1))
]


MASTER_DOF = [(key.replace("follow_", "master_", 1), width) for key, width in FOLLOW_DOF]


FOLLOW_OBS = [(key.removesuffix("_relative"), width) for key, width in FOLLOW_DOF]


def _master_action_format(cfg):
    """Identify master targets anchored to the observation at each chunk start."""
    raw = vars(cfg.data)
    dataset = raw.get("dataset_config_effective", {}).get("dataset", {})
    action = dataset.get("processors", {}).get("action", {})
    params = action.get("params", {})
    if (list(cfg.task.agent_pos_config.items()) != FOLLOW_OBS
            or params.get("prediction_start_offset") != 0
            or params.get("relative_action_chunk_size") != 32
            or params.get("relative_action_chunk_anchor_mode") != "observation_aligned"
            or list(params.get("predict_action_keys", {}).items()) != MASTER_DOF
            or list(params.get("obs_action_keys", {}).items()) != FOLLOW_OBS):
        raise ValueError("Master targets require recorded same-index local32/follow-observation-aligned contract")

    processor = action.get("type")
    if processor == "vga_event_master_local":
        return "master_local"
    # Exported processor names can prefix the action format with a training recipe.
    if not isinstance(processor, str) or processor.split("_")[-3:] != ["mixed", "local", "v16a32"]:
        raise ValueError("Unsupported master action processor")
    window = dataset.get("window", {})
    clip = window.get("params", {})
    if (raw.get("action_chunks_already_local") is not True
            or (raw.get("future_interval"), raw.get("future_length")) != (2, 32)
            or (window.get("future_length"), window.get("action_horizon")) != (32, 64)
            or clip.get("skip_interval") != 2
            or (clip.get("min_clip_length"), clip.get("max_clip_length")) != (33, 33)):
        raise ValueError("Expected two local 32-step chunks with stride-2 video observations")
    return "mixed_local_v16a32"


def checkpoint_action_format(cfg):
    """Validate the checkpoint's action and observation schema and return its format."""
    m = cfg.model
    if cfg.model_type not in ("vap", "vapv2") or m.architecture_version != "vapv2.qwen_joint_ivava.v2":
        raise ValueError("Requires VAP joint-v2 architecture")
    if m.first_frame_memory_enabled or m.state_film_enabled:
        raise ValueError("This action recipe does not support memory/state FiLM checkpoints")
    dof = list(cfg.task.dof_config.items())
    if dof not in (MASTER_DOF, FOLLOW_DOF):
        raise ValueError("Requires ordered 20-D follow or verified master relative XYZ/rotation6D + absolute gripper")
    if (m.num_interleave_chunks, m.video_frames_per_chunk,
            m.action_steps_per_chunk, cfg.task.action_horizon) != (2, 16, 32, 64):
        raise ValueError("Requires two IVAVA chunks, V16/A32, horizon64")
    if m.text_encoder_backend != "qwen35_online":
        raise ValueError("This action recipe requires checkpoint-owned online Qwen text conditioning")
    return _master_action_format(cfg) if dof == MASTER_DOF else "follow_local"

