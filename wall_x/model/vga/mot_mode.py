"""Fail-close validation + resolution for the MoT chunk-AR flag surface on
``VGAModelConfig``, and for the multi-view axis.

Every ``mot_*`` field must sit at its dataclass default unless
``mot_enabled=True``; every ``mot_text_*`` field (beyond the enable flag
itself) must sit at its default unless ``mot_text_tower_enabled=True``.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple


VALID_ACTION_TRAIN_TIMESTEP_MODES = frozenset({"per_chunk", "shared"})
VALID_MULTI_VIEW_MODES = frozenset({"view_attn", "view_as_tokens", "mosaic"})
# Mirrors wall_x.model.vga.mot.attention.VIDEO_ATTENTION_MASK_MODES by value
# (not imported: that module pulls in torch/flash-attn, which this leaf
# config module deliberately stays free of -- see action_video_kv_window.py
# for the same leaf-module convention).
VALID_VIDEO_ATTENTION_MASK_MODES = frozenset(
    {"bidirectional", "per_frame_causal", "first_frame_causal"}
)


#: `model.mot_action_target_space` -- the space of the MoT action TARGET
#: (config.py's own field comment; mirrors x2robot_dataset_v2's
#: `chunk_relative_ee20_action_processor.TARGET_SPACE_CHOICES`).
VALID_MOT_ACTION_TARGET_SPACES = frozenset({"chunk_relative", "absolute"})
VALID_MOT_ACTION_ROPE_MODES = frozenset({"own", "video_lattice", "content_memory"})
VALID_MOT_ACTION_READS = frozenset({"memory", "own_obs"})


def normalize_mot_action_target_space(value: Any, *, field: str) -> str:
    if value not in VALID_MOT_ACTION_TARGET_SPACES:
        raise ValueError(
            f"{field} must be one of {sorted(VALID_MOT_ACTION_TARGET_SPACES)}, "
            f"got {value!r}."
        )
    return str(value)


def normalize_action_train_timestep_mode(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or value not in VALID_ACTION_TRAIN_TIMESTEP_MODES:
        expected = ", ".join(sorted(VALID_ACTION_TRAIN_TIMESTEP_MODES))
        raise ValueError(f"{field} must be one of {{{expected}}}, got {value!r}")
    return value


def normalize_video_attention_mask_mode(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or value not in VALID_VIDEO_ATTENTION_MASK_MODES:
        expected = ", ".join(sorted(VALID_VIDEO_ATTENTION_MASK_MODES))
        raise ValueError(f"{field} must be one of {{{expected}}}, got {value!r}")
    return value


def normalize_multi_view_mode(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or value not in VALID_MULTI_VIEW_MODES:
        expected = ", ".join(sorted(VALID_MULTI_VIEW_MODES))
        raise ValueError(f"{field} must be one of {{{expected}}}, got {value!r}")
    return value


def _fields_with_prefix(cfg: Any, prefix: str, *, exclude: str) -> Tuple[str, ...]:
    return tuple(
        f.name
        for f in dataclasses.fields(cfg)
        if f.name.startswith(prefix) and f.name != exclude
    )


def _require_defaults_when_disabled(
    cfg: Any, *, enabled: bool, field_names: Sequence[str], gate_field: str
) -> None:
    """Raise unless every one of ``field_names`` still sits at its dataclass
    default, when ``enabled`` is False."""
    if enabled:
        return
    field_defaults = {f.name: f.default for f in dataclasses.fields(cfg)}
    for name in field_names:
        current = getattr(cfg, name)
        default = field_defaults[name]
        # yaml parses a sequence as a list; a tuple-typed default needs an
        # element-wise (not type-strict) comparison.
        if isinstance(default, tuple) and isinstance(current, list):
            current = tuple(current)
        if current != default:
            raise ValueError(
                f"model.{name}={current!r} has no effect because "
                f"model.{gate_field}=False; set model.{gate_field}=True or "
                f"remove this override."
            )


def resolve_mot_config(cfg: Any) -> None:
    """Single resolution authority for the MoT chunk-AR flag surface. Called
    from ``VGAModelConfig.__post_init__``."""
    mot_fields = _fields_with_prefix(cfg, "mot_", exclude="mot_enabled")
    _require_defaults_when_disabled(
        cfg,
        enabled=bool(cfg.mot_enabled),
        field_names=mot_fields,
        gate_field="mot_enabled",
    )

    if not cfg.mot_enabled:
        return

    cfg.mot_action_train_timestep_mode = normalize_action_train_timestep_mode(
        cfg.mot_action_train_timestep_mode,
        field="model.mot_action_train_timestep_mode",
    )
    cfg.mot_video_attention_mask_mode = normalize_video_attention_mask_mode(
        cfg.mot_video_attention_mask_mode, field="model.mot_video_attention_mask_mode"
    )
    cfg.mot_action_target_space = normalize_mot_action_target_space(
        cfg.mot_action_target_space, field="model.mot_action_target_space"
    )

    if cfg.mot_action_chunk_size <= 0:
        raise ValueError(
            "model.mot_action_chunk_size must be > 0 when model.mot_enabled=True, "
            f"got {cfg.mot_action_chunk_size}."
        )
    if cfg.mot_action_horizon <= 0:
        raise ValueError(
            "model.mot_action_horizon must be > 0 when model.mot_enabled=True, "
            f"got {cfg.mot_action_horizon}."
        )
    if cfg.mot_action_horizon % cfg.mot_action_chunk_size != 0:
        raise ValueError(
            f"model.mot_action_horizon ({cfg.mot_action_horizon}) must be "
            "divisible by model.mot_action_chunk_size "
            f"({cfg.mot_action_chunk_size})."
        )
    if cfg.mot_action_hidden_dim <= 0:
        raise ValueError(
            "model.mot_action_hidden_dim must be > 0 when model.mot_enabled=True, "
            f"got {cfg.mot_action_hidden_dim}."
        )
    if cfg.mot_action_ffn_dim <= 0:
        raise ValueError(
            "model.mot_action_ffn_dim must be > 0 when model.mot_enabled=True, "
            f"got {cfg.mot_action_ffn_dim}."
        )
    if cfg.mot_num_history_frames < 0:
        raise ValueError(
            "model.mot_num_history_frames must be >= 0, got "
            f"{cfg.mot_num_history_frames}."
        )
    if cfg.mot_action_loss_noise_candidates < 0:
        raise ValueError(
            "model.mot_action_loss_noise_candidates must be >= 0, got "
            f"{cfg.mot_action_loss_noise_candidates}."
        )
    _select = getattr(cfg, "mot_action_loss_noise_select", "sample")
    if _select not in ("sample", "chunk"):
        raise ValueError(
            "model.mot_action_loss_noise_select must be 'sample' or 'chunk', got "
            f"{_select!r}."
        )
    if _select == "chunk" and not bool(getattr(cfg, "mot_action_chunk_causal", False)):
        raise ValueError(
            "model.mot_action_loss_noise_select='chunk' requires "
            "model.mot_action_chunk_causal=true (the winner noise is assembled "
            "chunk by chunk, so no chunk may read another chunk's noise)."
        )
    for _name in ("mot_video_inference_shift", "mot_action_inference_shift"):
        _value = getattr(cfg, _name, None)
        if _value is not None and not float(_value) > 0:
            raise ValueError(f"model.{_name} must be > 0, got {_value!r}.")
    if getattr(cfg, "mot_action_loss_time_weight", "bump") not in ("bump", "constant"):
        raise ValueError(
            "model.mot_action_loss_time_weight must be 'bump' or 'constant', got "
            f"{cfg.mot_action_loss_time_weight!r}."
        )
    dim_weights = getattr(cfg, "mot_action_loss_dim_weights", None)
    if dim_weights is not None:
        dim_weights = list(dim_weights)
        if len(dim_weights) != int(cfg.action_dim):
            raise ValueError(
                "model.mot_action_loss_dim_weights must have one entry per action "
                f"dim ({int(cfg.action_dim)}), got {len(dim_weights)}."
            )
        if any((not isinstance(w, (int, float))) or w < 0 for w in dim_weights):
            raise ValueError(
                "model.mot_action_loss_dim_weights entries must be numbers >= 0, "
                f"got {dim_weights}."
            )
        if not any(w > 0 for w in dim_weights):
            raise ValueError("model.mot_action_loss_dim_weights is all zero.")
    if cfg.mot_action_loss_noise_candidates > 1 and cfg.segment_mode != "none":
        # Under sequence packing, a per-sample reduction's own
        # `valid.sum(dim=1)` denominator pools multiple PACKED logical
        # samples that share one row, turning a per-sample min-over-K into
        # something else (effectively token-weighted, mixing candidates
        # across samples). `require_mot_single_view_no_segments` below
        # already refuses `segment_mode != 'none'` whenever
        # `mot_enabled=True`, but this raises its own, more specific error
        # naming both fields: lifting the segment_mode restriction for
        # `mot_enabled=True` must re-examine THIS interaction specifically.
        raise ValueError(
            "model.mot_action_loss_noise_candidates > 1 requires "
            "model.segment_mode='none' -- min-over-K's per-sample argmin "
            "assumes each batch row is exactly one logical sample, which "
            f"packing (model.segment_mode={cfg.segment_mode!r}) violates."
        )
    _require_defaults_when_disabled(
        cfg,
        enabled=bool(cfg.mot_event_zero_rope),
        field_names=("mot_history_stride", "mot_video_rope_stride"),
        gate_field="mot_event_zero_rope",
    )
    if cfg.mot_event_zero_rope:
        if cfg.mot_num_history_frames <= 0:
            raise ValueError(
                "model.mot_event_zero_rope=True requires model.mot_num_history_frames "
                f"> 0, got {cfg.mot_num_history_frames} -- rope_anchor.py's "
                "constant-anchor scheme has nothing to rebase without history."
            )
        if cfg.mot_history_stride <= 0:
            raise ValueError(
                "model.mot_event_zero_rope=True requires model.mot_history_stride "
                f"> 0, got {cfg.mot_history_stride}."
            )
        if cfg.mot_video_rope_stride <= 0:
            raise ValueError(
                "model.mot_event_zero_rope=True requires model.mot_video_rope_stride "
                f"> 0, got {cfg.mot_video_rope_stride}."
            )
    if cfg.mot_proprio_dim is not None and cfg.mot_proprio_dim <= 0:
        raise ValueError(
            f"model.mot_proprio_dim must be > 0 or None, got {cfg.mot_proprio_dim}."
        )
    proprio_route = getattr(cfg, "mot_proprio_route", "cross_attn")
    if proprio_route not in ("cross_attn", "token_add"):
        raise ValueError(
            f"model.mot_proprio_route must be cross_attn or token_add, got {proprio_route!r}."
        )
    proprio_dropout = float(getattr(cfg, "mot_proprio_dropout", 0.0))
    if not 0.0 <= proprio_dropout < 1.0:
        raise ValueError(
            f"model.mot_proprio_dropout must be in [0, 1), got {proprio_dropout!r}."
        )
    if proprio_route == "token_add":
        if cfg.mot_proprio_dim is None:
            raise ValueError("model.mot_proprio_route=token_add needs model.mot_proprio_dim.")
        if cfg.mot_proprio_arm_tokens:
            raise ValueError(
                "model.mot_proprio_arm_tokens belongs to the cross-attention route; "
                "unset it for model.mot_proprio_route=token_add."
            )
        trainable = getattr(cfg, "trainable_models", None)
        if trainable and "mot_proprio_encoder" not in list(trainable):
            raise ValueError(
                "model.mot_proprio_route=token_add zero-initializes mot_proprio_encoder, so "
                "it must be trained: add 'mot_proprio_encoder' to model.trainable_models "
                f"(got {list(trainable)}). Frozen, the proprio conditioning stays a no-op."
            )
    elif proprio_dropout > 0.0:
        raise ValueError(
            "model.mot_proprio_dropout needs model.mot_proprio_route=token_add (the "
            "cross-attention route requires an all-True proprio mask)."
        )
    # The three rules below describe the CROSS-ATTENTION route only.
    proprio_cross_attn = cfg.mot_proprio_dim is not None and proprio_route == "cross_attn"
    if not cfg.mot_action_cross_attn and proprio_cross_attn:
        raise ValueError(
            "model.mot_action_cross_attn=False builds the action tower without "
            "cross-attention, but model.mot_proprio_dim="
            f"{cfg.mot_proprio_dim} asks for proprio conditioning, which only "
            "reaches the action tower through that cross-attention. Set "
            "mot_proprio_dim to null (no proprio) or mot_action_cross_attn to true."
        )
    if cfg.mot_action_chunk_causal and proprio_cross_attn:
        raise ValueError(
            "model.mot_action_chunk_causal=True cannot be combined with "
            f"model.mot_proprio_dim={cfg.mot_proprio_dim}: the proprio cross-attention "
            "route folds the action sequence per chunk and cannot carry the clean "
            "prefix. Set mot_proprio_dim to null."
        )
    action_rope = getattr(cfg, "mot_action_rope", "own")
    if action_rope not in VALID_MOT_ACTION_ROPE_MODES:
        raise ValueError(
            f"model.mot_action_rope must be one of {sorted(VALID_MOT_ACTION_ROPE_MODES)}, "
            f"got {action_rope!r}."
        )
    if action_rope == "content_memory":
        if (not cfg.mot_rolling_context or cfg.mot_context_actions
                or cfg.mot_joint_history_chunks or cfg.mot_clean_obs_context):
            raise ValueError("content_memory requires vision-only rolling context")
    if action_rope in ("video_lattice", "content_memory"):
        if not cfg.mot_event_zero_rope:
            raise ValueError(
                "model.mot_action_rope='video_lattice' anchors the action tokens on "
                "the video tower's event-zero time axis and therefore requires "
                "model.mot_event_zero_rope=True."
            )
        if cfg.mot_action_chunk_size % cfg.mot_video_rope_stride != 0:
            raise ValueError(
                "model.mot_action_rope='video_lattice' rotates action steps at "
                "step / mot_video_rope_stride on the video axis, so an action chunk "
                f"must span whole RoPE units: mot_action_chunk_size "
                f"({cfg.mot_action_chunk_size}) must be a multiple of "
                f"mot_video_rope_stride ({cfg.mot_video_rope_stride})."
            )
    if getattr(cfg, "mot_history_clip", False):
        if not cfg.mot_event_zero_rope or cfg.mot_num_history_frames < 2:
            raise ValueError(
                "model.mot_history_clip=True needs model.mot_event_zero_rope=True and "
                "model.mot_num_history_frames >= 2 (the clip's history latents: "
                "1 + mot_action_horizon / (4 * mot_history_stride)), got "
                f"event_zero_rope={cfg.mot_event_zero_rope}, "
                f"num_history_frames={cfg.mot_num_history_frames}."
            )
        latent_steps = WAN_VAE_TEMPORAL_FACTOR * int(cfg.mot_history_stride)
        if (cfg.mot_num_history_frames - 1) * latent_steps != cfg.mot_action_horizon:
            raise ValueError(
                "model.mot_history_clip=True: the clip is exactly the previous window, "
                f"so (mot_num_history_frames - 1) x {WAN_VAE_TEMPORAL_FACTOR} x "
                f"mot_history_stride = ({cfg.mot_num_history_frames} - 1) x "
                f"{WAN_VAE_TEMPORAL_FACTOR} x {cfg.mot_history_stride} = "
                f"{(cfg.mot_num_history_frames - 1) * latent_steps} must equal "
                f"mot_action_horizon={cfg.mot_action_horizon}."
            )
        if cfg.mot_action_chunk_size % latent_steps != 0:
            raise ValueError(
                "model.mot_history_clip=True needs every chunk boundary on a history "
                f"latent: mot_action_chunk_size={cfg.mot_action_chunk_size} must be a "
                f"multiple of {WAN_VAE_TEMPORAL_FACTOR} x mot_history_stride = "
                f"{latent_steps}."
            )
    action_reads = getattr(cfg, "mot_action_reads", "memory")
    if action_reads not in VALID_MOT_ACTION_READS:
        raise ValueError(
            f"model.mot_action_reads must be one of {sorted(VALID_MOT_ACTION_READS)}, "
            f"got {action_reads!r}."
        )
    joint_chunks = getattr(cfg, "mot_joint_history_chunks", 0)
    if action_reads != "memory" and joint_chunks <= 0:
        raise ValueError(
            f"model.mot_action_reads={action_reads!r} selects what the action tokens "
            "read from the joint history memory and needs "
            "model.mot_joint_history_chunks > 0."
        )
    if joint_chunks < 0:
        raise ValueError("mot_joint_history_chunks must be nonnegative")
    if joint_chunks:
        if not cfg.mot_event_zero_rope or cfg.mot_text_tower_enabled:
            raise ValueError(
                "joint history requires event-zero RoPE without a text tower"
            )
        if not cfg.mot_action_chunk_causal or not cfg.mot_synchronous_denoising:
            raise ValueError("joint history requires synchronous chunk-causal MoT")
        if cfg.mot_detach_history_kv or cfg.mot_num_history_frames <= 0:
            raise ValueError(
                "joint history requires visual history and detach_history_kv=False"
            )
        if proprio_cross_attn:
            raise ValueError(
                "joint history cannot carry the proprio cross-attention route; use "
                "model.mot_proprio_route=token_add"
            )
    rolling = bool(getattr(cfg, "mot_rolling_context", False))
    context_actions = bool(getattr(cfg, "mot_context_actions", False))
    if getattr(cfg, "mot_video_loss_time_weight", "bump") not in ("bump", "constant"):
        raise ValueError("mot_video_loss_time_weight must be bump or constant")
    if not 0.0 <= float(getattr(cfg, "mot_video_pure_noise_prob", 0.0)) <= 1.0:
        raise ValueError("mot_video_pure_noise_prob must be in [0, 1]")
    if getattr(cfg, "mot_batch_video_history", False) and not (
        cfg.mot_rolling_context and cfg.mot_history_clip and cfg.mot_event_zero_rope
    ):
        raise ValueError("mot_batch_video_history requires rolling history clips")
    context_dropout = float(getattr(cfg, "mot_context_dropout", 0.0))
    if not 0.0 <= context_dropout < 1.0:
        raise ValueError(
            f"model.mot_context_dropout must be in [0, 1), got {context_dropout}."
        )
    if (
        context_actions
        or context_dropout > 0.0
        or getattr(cfg, "mot_action_context_chunks", None) is not None
    ) and not rolling:
        raise ValueError(
            "model.mot_context_actions / mot_context_dropout / mot_action_context_chunks "
            "shape the rolling context and need model.mot_rolling_context=True."
        )
    if rolling:
        if joint_chunks or getattr(cfg, "mot_clean_obs_context", False):
            raise ValueError(
                "model.mot_rolling_context replaces the joint history memory and the "
                "clean obs context: keep mot_joint_history_chunks=0 and "
                "mot_clean_obs_context=False."
            )
        sparse_images = not bool(getattr(cfg, "mot_history_clip", False))
        if sparse_images:
            if (cfg.mot_num_history_frames * cfg.mot_action_chunk_size != cfg.mot_action_horizon
                    or cfg.mot_history_stride != cfg.mot_action_chunk_size
                    or context_actions or context_dropout != 0.0
                    or cfg.mot_action_context_chunks != 1):
                raise ValueError(
                    "rolling context uses a previous-window clip or sparse chunk images: "
                    "images require one history still per chunk, history_stride=chunk_size, "
                    "action_context_chunks=1, context_actions=False and context_dropout=0"
                )
        elif cfg.mot_num_history_frames < 2:
            raise ValueError("previous-window clip requires mot_num_history_frames >= 2")
        # The event-caption text tower rides along the rolling context:
        # its columns join the planner's [history | window] self-attention, the
        # per-chunk context encodes stay video-only (forward._video_self_attention_with_text).
        if not cfg.mot_event_zero_rope:
            raise ValueError("model.mot_rolling_context requires event-zero RoPE")
        if not cfg.mot_action_chunk_causal or not cfg.mot_synchronous_denoising:
            raise ValueError(
                "model.mot_rolling_context requires synchronous chunk-causal MoT"
            )
        if cfg.mot_detach_history_kv:
            raise ValueError(
                "model.mot_rolling_context trains the planner's context encode: set "
                "mot_detach_history_kv=False."
            )
        window_chunks = cfg.mot_action_horizon // cfg.mot_action_chunk_size
        if not sparse_images:
            latent_steps = WAN_VAE_TEMPORAL_FACTOR * int(cfg.mot_history_stride)
            if (
                cfg.mot_action_chunk_size < latent_steps
                or cfg.mot_action_chunk_size % latent_steps
            ):
                raise ValueError(
                    "model.mot_rolling_context advances a whole number of clip latents "
                    f"per chunk: mot_action_chunk_size={cfg.mot_action_chunk_size} must "
                    f"be a multiple of {WAN_VAE_TEMPORAL_FACTOR} x mot_history_stride = "
                    f"{latent_steps} (one latent per chunk at chunk 16 / stride 4, four "
                    "at chunk 32 / stride 2)."
                )
            if int(cfg.mot_video_rope_stride) != latent_steps:
                raise ValueError(
                    "model.mot_rolling_context shifts a context's RoPE positions by one "
                    "unit per latent, which needs the uniform time axis: "
                    f"mot_video_rope_stride={cfg.mot_video_rope_stride} must equal "
                    f"{latent_steps}."
                )
            latents_per_chunk = cfg.mot_action_chunk_size // latent_steps
            clip_latents = cfg.mot_num_history_frames - 1
            window_chunks = cfg.mot_action_horizon // cfg.mot_action_chunk_size
            if clip_latents != window_chunks * latents_per_chunk:
                raise ValueError(
                    "model.mot_rolling_context: the context is one window long -- "
                    f"mot_num_history_frames - 1 = {clip_latents} latents, the window "
                    f"has {window_chunks} chunks x {latents_per_chunk} latents = "
                    f"{window_chunks * latents_per_chunk}."
                )
        if action_reads != "memory":
            raise ValueError(
                "model.mot_action_reads belongs to the joint history memory; leave it "
                "at 'memory' under model.mot_rolling_context."
            )
        act_ctx = getattr(cfg, "mot_action_context_chunks", None)
        if act_ctx is not None and not 1 <= int(act_ctx) <= window_chunks:
            raise ValueError(
                f"model.mot_action_context_chunks={act_ctx} must be between 1 and the "
                f"window's {window_chunks} chunks."
            )
        if proprio_cross_attn:
            raise ValueError(
                "model.mot_rolling_context cannot carry the proprio cross-attention "
                "route; use model.mot_proprio_route=token_add"
            )
    robust_knobs = (
        float(getattr(cfg, "mot_joint_history_noise_prob", 0.0)),
        float(getattr(cfg, "mot_joint_history_noise_std", 0.0)),
        float(getattr(cfg, "mot_joint_history_chunk_dropout", 0.0)),
    )
    robust_copy = bool(getattr(cfg, "mot_joint_history_robust_copy", False))
    if action_reads == "own_obs" and (robust_copy or any(v > 0 for v in robust_knobs)):
        raise ValueError(
            "model.mot_action_reads='own_obs': the action tokens never read the "
            "history actions, so the robust copy / corruption knobs "
            "(mot_joint_history_robust_copy, *_noise_*, *_chunk_dropout, "
            "*_onpolicy_*) would be dead -- leave them at their defaults."
        )
    if robust_copy or any(v > 0 for v in robust_knobs):
        if not joint_chunks:
            raise ValueError(
                "mot_joint_history_robust_copy / noise / dropout need "
                "mot_joint_history_chunks > 0"
            )
        if not robust_copy:
            raise ValueError(
                "joint-history noise/dropout corrupt the robust copy: set "
                "mot_joint_history_robust_copy=True"
            )
        prob, std, dropout = robust_knobs
        if not (0.0 <= prob <= 1.0 and 0.0 <= dropout <= 1.0) or std < 0.0:
            raise ValueError(
                "mot_joint_history_noise_prob/chunk_dropout must lie in [0,1] "
                "and mot_joint_history_noise_std must be >= 0"
            )
        if int(getattr(cfg, "mot_joint_history_noise_warmup_steps", 0)) < 0:
            raise ValueError("mot_joint_history_noise_warmup_steps must be >= 0")
    onpolicy = float(getattr(cfg, "mot_joint_history_onpolicy_prob", 0.0))
    if onpolicy > 0.0:
        if not bool(getattr(cfg, "mot_joint_history_robust_copy", False)):
            raise ValueError(
                "mot_joint_history_onpolicy_prob needs mot_joint_history_robust_copy=True"
            )
        if int(getattr(cfg, "mot_action_loss_noise_candidates", 0)) <= 1:
            raise ValueError(
                "mot_joint_history_onpolicy_prob takes its clean estimates from the "
                "min-over-K candidate pass: set mot_action_loss_noise_candidates > 1"
            )
        max_sigma = float(getattr(cfg, "mot_joint_history_onpolicy_max_sigma", 0.5))
        if not (0.0 <= onpolicy <= 1.0) or not (0.0 < max_sigma <= 1.0):
            raise ValueError(
                "mot_joint_history_onpolicy_prob must lie in [0,1] and "
                "mot_joint_history_onpolicy_max_sigma in (0,1]"
            )
    if cfg.mot_proprio_arm_tokens and cfg.mot_proprio_dim != 20:
        # 20 is not an arbitrary choice re-derived here: it is x2robot_
        # dataset_v2's own chunk_relative_action.py `_ACTION_DIM`/
        # `EE20_LAYOUT` dual-arm-EE layout (2 arms x (position 3 +
        # rotation_6d 6 + gripper 1) = 10 each) that ArmSplitProprioEncoder
        # hardcodes its own 10/10 split against -- model.mot_proprio_dim is
        # the declared value being checked against that fixed architectural
        # constant, not against another config field.
        raise ValueError(
            "model.mot_proprio_arm_tokens=True requires model.mot_proprio_dim"
            f"=20 (2 arms x 10 dims each), got model.mot_proprio_dim="
            f"{cfg.mot_proprio_dim!r}."
        )

    if cfg.mot_synchronous_denoising and cfg.mot_action_train_timestep_mode == "shared":
        raise ValueError(
            "model.mot_synchronous_denoising=True is incompatible with "
            "model.mot_action_train_timestep_mode='shared': synchronous "
            "denoising ties the two towers' denoising STEP, not the action "
            "tower's noise LEVEL, so 'shared' here would draw one action "
            "timestep per sample independent of the video tower rather than "
            "matching it. Use model.mot_action_train_timestep_mode='per_chunk'."
        )

    # No equal-shift requirement between the towers. Synchronous denoising shares
    # the denoising STEP
    # INDEX at inference; each tower maps that step to its own sigma through its
    # own inference shift, so with different shifts the two towers sit at
    # different noise levels at the same step. That is in-distribution: training
    # draws the video and the action noise levels INDEPENDENTLY (video per sample,
    # action per chunk), so every (sigma_video, sigma_action) pair along such a
    # path has been trained on. See `mot_inference_shifts` for the fallback.

    text_fields = _fields_with_prefix(
        cfg, "mot_text_", exclude="mot_text_tower_enabled"
    )
    _require_defaults_when_disabled(
        cfg,
        enabled=bool(cfg.mot_text_tower_enabled),
        field_names=text_fields,
        gate_field="mot_text_tower_enabled",
    )
    if cfg.mot_text_tower_enabled:
        if cfg.mot_text_task_state_tokens < 2 or cfg.mot_text_task_state_tokens % 2:
            raise ValueError("mot_text_task_state_tokens must be even and >=2")
        if cfg.mot_text_task_state_width < 4 or cfg.mot_text_task_state_width % 4:
            raise ValueError("mot_text_task_state_width must be positive and divisible by 4")
        if cfg.mot_text_task_state_loss_weight < 0:
            raise ValueError("mot_text_task_state_loss_weight must be nonnegative")
        if not cfg.mot_text_task_state_enabled and not cfg.mot_text_caption_feedback:
            raise ValueError("mot_text_caption_feedback=False requires task-state module")
        if not cfg.mot_text_tower_path:
            raise ValueError(
                "model.mot_text_tower_enabled=True requires model.mot_text_tower_path "
                "(a Hugging Face Qwen3 dense checkpoint directory, see "
                "wall_x/model/vga/mot/text_tower.py)."
            )
        if cfg.mot_text_canvas_len <= 0:
            raise ValueError(
                f"model.mot_text_canvas_len must be > 0, got {cfg.mot_text_canvas_len}."
            )
        if cfg.mot_text_loss_weight < 0:
            raise ValueError(
                f"model.mot_text_loss_weight must be >= 0, got {cfg.mot_text_loss_weight}."
            )
        if not 0.0 <= cfg.mot_text_full_mask_prob <= 1.0:
            raise ValueError(
                "model.mot_text_full_mask_prob must be in [0, 1], got "
                f"{cfg.mot_text_full_mask_prob}."
            )
        if not cfg.mot_text_caption_key:
            raise ValueError(
                "model.mot_text_caption_key must be a non-empty batch key."
            )
        if cfg.mot_text_edge_open_step < 0 or cfg.mot_text_edge_ramp_steps < 0:
            raise ValueError(
                "model.mot_text_edge_open_step/mot_text_edge_ramp_steps must be >= 0, got "
                f"{cfg.mot_text_edge_open_step}/{cfg.mot_text_edge_ramp_steps}."
            )
        if cfg.mot_text_edge_bias_floor > 0:
            raise ValueError(
                "model.mot_text_edge_bias_floor must be <= 0 (an additive attention "
                f"bias the ramp starts from), got {cfg.mot_text_edge_bias_floor}."
            )
        if cfg.mot_text_prompt_max_len <= 0:
            raise ValueError(
                f"model.mot_text_prompt_max_len must be > 0, got {cfg.mot_text_prompt_max_len}."
            )
        # v2 fields: the same checks MotTextTowerSpec.__post_init__ runs, here so a
        # bad recipe fails at config time rather than at tower construction.
        from .mot.text_tower import (
            TEXT_ATTENTION_MODES,
            TEXT_LOSS_SCOPES,
            TEXT_MASK_SCHEDULES,
        )

        if cfg.mot_text_attention not in TEXT_ATTENTION_MODES:
            raise ValueError(
                f"model.mot_text_attention must be one of {TEXT_ATTENTION_MODES}, "
                f"got {cfg.mot_text_attention!r}."
            )
        if cfg.mot_text_block_size <= 0:
            raise ValueError(
                f"model.mot_text_block_size must be > 0, got {cfg.mot_text_block_size}."
            )
        if cfg.mot_text_attention == "block_causal" and (
            cfg.mot_text_canvas_len % cfg.mot_text_block_size != 0
        ):
            raise ValueError(
                "model.mot_text_canvas_len must be a multiple of mot_text_block_size under "
                f"block_causal, got {cfg.mot_text_canvas_len} / {cfg.mot_text_block_size}."
            )
        if cfg.mot_text_loss_scope not in TEXT_LOSS_SCOPES:
            raise ValueError(
                f"model.mot_text_loss_scope must be one of {TEXT_LOSS_SCOPES}, "
                f"got {cfg.mot_text_loss_scope!r}."
            )
        if cfg.mot_text_mask_schedule not in TEXT_MASK_SCHEDULES:
            raise ValueError(
                f"model.mot_text_mask_schedule must be one of {TEXT_MASK_SCHEDULES}, "
                f"got {cfg.mot_text_mask_schedule!r}."
            )
        if not 0.0 <= cfg.mot_text_mask_min <= cfg.mot_text_mask_max <= 1.0:
            raise ValueError(
                "model.mot_text_mask_min/max must satisfy 0 <= min <= max <= 1, got "
                f"{cfg.mot_text_mask_min}/{cfg.mot_text_mask_max}."
            )
        if not 0.0 <= cfg.mot_text_self_condition_prob <= 1.0:
            raise ValueError(
                "model.mot_text_self_condition_prob must be in [0, 1], got "
                f"{cfg.mot_text_self_condition_prob}."
            )
        if not 1 <= cfg.mot_text_nominal_len <= cfg.mot_text_canvas_len:
            raise ValueError(
                "model.mot_text_nominal_len must be in [1, mot_text_canvas_len], got "
                f"{cfg.mot_text_nominal_len} / {cfg.mot_text_canvas_len}."
            )
        # v3 fields (text_tower.py module docstring)
        if not 0.0 <= cfg.mot_text_perturb_max <= 1.0:
            raise ValueError(
                f"model.mot_text_perturb_max must be in [0, 1], got {cfg.mot_text_perturb_max}."
            )
        if not 0.0 <= cfg.mot_text_perturb_random_frac <= 1.0:
            raise ValueError(
                "model.mot_text_perturb_random_frac must be in [0, 1], got "
                f"{cfg.mot_text_perturb_random_frac}."
            )
        if cfg.mot_text_clean_loss_weight < 0.0:
            raise ValueError(
                "model.mot_text_clean_loss_weight must be >= 0, got "
                f"{cfg.mot_text_clean_loss_weight}."
            )
        if cfg.mot_text_history_read and not getattr(cfg, "mot_rolling_context", False):
            raise ValueError(
                "model.mot_text_history_read reads the rolling context's planner clip "
                "and needs model.mot_rolling_context=True."
            )


def resolve_multi_view_mode(cfg: Any) -> None:
    """Cross-validate ``multi_view_mode`` against the legacy
    ``multi_views``/``view_as_tokens`` pair it supersedes, and (only when the
    user set it explicitly) ``mosaic`` against ``num_views``.

    ``multi_view_mode=None`` (the default) derives silently from
    ``multi_views``/``view_as_tokens`` with no further validation, so an
    existing config that never sets this keeps its exact prior behavior. Set
    explicitly, it must agree with the legacy pair, else this raises naming
    both sides.
    """
    if cfg.multi_views and not cfg.view_as_tokens:
        implied = "view_attn"
    elif cfg.multi_views and cfg.view_as_tokens:
        implied = "view_as_tokens"
    else:
        implied = "mosaic"

    explicit = cfg.multi_view_mode is not None
    if not explicit:
        cfg.multi_view_mode = implied
    else:
        cfg.multi_view_mode = normalize_multi_view_mode(
            cfg.multi_view_mode, field="model.multi_view_mode"
        )
        if cfg.multi_view_mode != implied:
            raise ValueError(
                f"model.multi_view_mode={cfg.multi_view_mode!r} does not match "
                f"what model.multi_views={cfg.multi_views!r}/model.view_as_tokens="
                f"{cfg.view_as_tokens!r} imply ({implied!r}). Set multi_view_mode "
                f"to {implied!r}, or change multi_views/view_as_tokens to match "
                f"{cfg.multi_view_mode!r}."
            )

    # Only a user-requested mosaic enforces num_views=1: a silently-derived
    # mosaic just means "neither of the two multi-view combinations" and
    # must not reject configs that never set this axis.
    if explicit and cfg.multi_view_mode == "mosaic" and cfg.num_views != 1:
        raise ValueError(
            "model.multi_view_mode='mosaic' expects a single stream "
            f"(model.num_views=1), got model.num_views={cfg.num_views!r}. Mosaic "
            "tiling happens data-side; the model allocates no view machinery."
        )


def require_mot_single_view_no_segments(cfg: Any) -> None:
    """``mot_wan_forward`` implements single-view only (it never runs
    ``view_attn``) and is a mutually exclusive dispatch branch from the
    seg-isolated forward -- ``model_fn_wan_video`` raises if both a MoT
    action tower and segment latent boundaries are given at once. Neither
    joint semantics exists yet, so a ``mot_enabled=True`` config must use
    the mosaic multi-view mode and no segment packing.

    Must run after ``resolve_mot_config``/``resolve_multi_view_mode`` have
    resolved ``cfg.multi_view_mode``/``cfg.segment_mode``.
    """
    if not cfg.mot_enabled:
        return
    if cfg.multi_view_mode != "mosaic":
        raise ValueError(
            "model.mot_enabled=True requires model.multi_view_mode='mosaic' "
            "(model.multi_views=False, model.num_views=1); got "
            f"model.multi_view_mode={cfg.multi_view_mode!r} "
            f"(model.multi_views={cfg.multi_views!r}, "
            f"model.num_views={cfg.num_views!r})."
        )
    if cfg.segment_mode != "none":
        raise ValueError(
            "model.mot_enabled=True requires model.segment_mode='none'; got "
            f"model.segment_mode={cfg.segment_mode!r}. MoT and segment-"
            "isolated packing are mutually exclusive dispatch branches of "
            "model_fn_wan_video."
        )


__all__ = [
    "VALID_ACTION_TRAIN_TIMESTEP_MODES",
    "VALID_MULTI_VIEW_MODES",
    "VALID_VIDEO_ATTENTION_MASK_MODES",
    "normalize_action_train_timestep_mode",
    "normalize_video_attention_mask_mode",
    "normalize_multi_view_mode",
    "resolve_mot_config",
    "resolve_multi_view_mode",
    "require_mot_single_view_no_segments",
]


# ---------------------------------------------------------------------------
# Field registry: which mot_* fields the checkpoint carries (architecture,
# geometry, forward-pass modes -- everything serving must read back) versus
# which only shape training (init, schedules, corruption). `VGAModelConfig`
# stays the single flat contract; this is the explicit split the spec layer
# (mot/recipe_spec.py) and serving rely on.
# ---------------------------------------------------------------------------

#: Wan2.2 VAE temporal compression: one video latent spans this many video
#: frames, i.e. ``WAN_VAE_TEMPORAL_FACTOR * data.mot_video_stride`` raw steps.
WAN_VAE_TEMPORAL_FACTOR = 4

MOT_FIELD_KINDS = (
    "gate",
    "geometry",
    "architecture",
    "mode",
    "training",
    "corruption",
    "text_architecture",
    "text_training",
)


# Fields whose code default (config.py) is the non-rolling towers' setting
# (shift-5 action noise, the Gaussian time bump, action cross-attention, the
# 'own' RoPE table, full action attention, cross-attn proprio), which a rolling
# recipe must not inherit silently. ``missing_explicit_rolling_fields`` lists the
# ones a rolling recipe does not state; the MoT launcher refuses it.
ROLLING_EXPLICIT_FIELDS: Tuple[str, ...] = (
    "mot_action_train_shift",
    "mot_action_loss_time_weight",
    "mot_action_cross_attn",
    "mot_action_rope",
    "mot_action_chunk_causal",
)


def missing_explicit_rolling_fields(raw_model: Dict[str, Any]) -> List[str]:
    """The ``ROLLING_EXPLICIT_FIELDS`` (plus ``mot_proprio_route`` when a
    proprio is configured) that the raw ``model:`` section of a
    ``mot_rolling_context: true`` recipe does not set. Empty for any other
    recipe. Reads the raw yml dict: the typed config cannot tell a default
    from an explicit value."""
    raw_model = dict(raw_model or {})
    if not raw_model.get("mot_enabled") or not raw_model.get("mot_rolling_context"):
        return []
    required = list(ROLLING_EXPLICIT_FIELDS)
    if raw_model.get("mot_proprio_dim"):
        required.append("mot_proprio_route")
    return [name for name in required if name not in raw_model]


def mot_inference_shifts(cfg) -> Tuple[float, float]:
    """``(video, action)`` shifts the INFERENCE schedules are built with: the
    dedicated ``mot_*_inference_shift`` when set, else that tower's train shift
    (every checkpoint saved before the inference shifts existed)."""
    video = getattr(cfg, "mot_video_inference_shift", None)
    action = getattr(cfg, "mot_action_inference_shift", None)
    return (
        float(cfg.mot_video_train_shift if video is None else video),
        float(cfg.mot_action_train_shift if action is None else action),
    )


@dataclasses.dataclass(frozen=True)
class MotField:
    name: str
    kind: str
    checkpoint_carried: bool
    #: non-empty when the spec layer derives the value (from what).
    derived: str = ""


_F = MotField
MOT_FIELD_REGISTRY: Tuple[MotField, ...] = (
    _F("mot_enabled", "gate", True),
    # -- chunk-AR geometry (checkpoint-carried; serving rebuilds the same grid)
    _F("mot_action_chunk_size", "geometry", True),
    _F(
        "mot_action_horizon", "geometry", True, derived="chunk_size * chunks_per_window"
    ),
    _F("mot_num_history_frames", "geometry", True),
    _F(
        "mot_history_stride",
        "geometry",
        True,
        derived="chunk_size (one observation per chunk boundary)",
    ),
    _F(
        "mot_video_rope_stride",
        "geometry",
        True,
        derived="WAN_VAE_TEMPORAL_FACTOR * data.mot_video_stride (uniform time axis)",
    ),
    _F("mot_joint_history_chunks", "geometry", True),
    # -- parameter set
    _F("mot_action_hidden_dim", "architecture", True),
    _F("mot_action_ffn_dim", "architecture", True),
    _F("mot_action_cross_attn", "architecture", True),
    _F("mot_proprio_dim", "architecture", True),
    _F("mot_proprio_arm_tokens", "architecture", True),
    _F("mot_proprio_route", "architecture", True),
    _F("mot_proprio_dropout", "training", False),
    # -- forward-pass semantics serving must reproduce
    _F("mot_video_attention_mask_mode", "mode", True),
    _F("mot_event_zero_rope", "mode", True),
    _F("mot_synchronous_denoising", "mode", True),
    _F("mot_action_chunk_causal", "mode", True),
    _F("mot_clean_obs_context", "mode", True),
    _F("mot_action_target_space", "mode", True),
    _F("mot_action_rope", "mode", True),
    _F("mot_history_clip", "mode", True),
    _F("mot_action_reads", "mode", True),
    _F("mot_rolling_context", "mode", True),
    _F("mot_context_actions", "mode", True),
    _F("mot_context_dropout", "training", False),
    _F("mot_action_context_chunks", "geometry", True),
    # -- training only: init, gradient routing, schedules, loss shape
    _F("mot_dit_init_action_tower", "training", False),
    _F("mot_zero_init_action_head", "training", False),
    _F("mot_detach_history_kv", "training", False),
    _F("mot_action_train_timestep_mode", "training", False),
    _F("mot_action_loss_noise_candidates", "training", False),
    _F("mot_action_loss_noise_select", "training", False),
    _F("mot_action_loss_dim_weights", "training", False),
    _F("mot_action_loss_time_weight", "training", False),
    _F("mot_video_loss_time_weight", "training", False),
    _F("mot_video_pure_noise_prob", "training", False),
    _F("mot_batch_video_history", "training", False),
    _F("mot_action_continuity", "training", False),
    # -- inference schedule (checkpoint-carried: serving builds its grid from these)
    _F("mot_video_inference_shift", "schedule", True),
    _F("mot_action_inference_shift", "schedule", True),
    _F("mot_video_train_shift", "training", False),
    _F("mot_action_train_shift", "training", False),
    # -- training only: joint-history corruption (robust copy)
    _F("mot_joint_history_robust_copy", "corruption", False),
    _F("mot_joint_history_noise_prob", "corruption", False),
    _F("mot_joint_history_noise_std", "corruption", False),
    _F("mot_joint_history_chunk_dropout", "corruption", False),
    _F("mot_joint_history_noise_warmup_steps", "corruption", False),
    _F("mot_joint_history_noise_exclude_dims", "corruption", False),
    _F("mot_joint_history_onpolicy_prob", "corruption", False),
    _F("mot_joint_history_onpolicy_max_sigma", "corruption", False),
    # -- optional text tower
    _F("mot_text_tower_enabled", "text_architecture", True),
    _F("mot_text_tower_path", "text_architecture", True),
    _F("mot_text_canvas_len", "text_architecture", True),
    _F("mot_text_system_prompt", "text_architecture", True),
    _F("mot_text_prompt_max_len", "text_architecture", True),
    _F("mot_text_loss_weight", "text_training", False),
    _F("mot_text_full_mask_prob", "text_training", False),
    _F("mot_text_caption_key", "text_training", False),
    _F("mot_text_edge_open_step", "text_training", False),
    _F("mot_text_edge_ramp_steps", "text_training", False),
    _F("mot_text_edge_bias_floor", "text_training", False),
    _F("mot_text_attention", "text_architecture", True),
    _F("mot_text_block_size", "text_architecture", True),
    _F("mot_text_shift", "text_architecture", True),
    _F("mot_text_loss_scope", "text_architecture", True),
    _F("mot_text_mask_schedule", "text_architecture", True),
    _F("mot_text_mask_min", "text_training", False),
    _F("mot_text_mask_max", "text_training", False),
    _F("mot_text_self_condition_prob", "text_training", False),
    _F("mot_text_nominal_len", "text_architecture", True),
    _F("mot_text_task_state_enabled", "text_architecture", True),
    _F("mot_text_task_state_tokens", "text_architecture", True),
    _F("mot_text_task_state_width", "text_architecture", True),
    _F("mot_text_task_state_feedback", "text_architecture", True),
    _F("mot_text_task_state_loss_weight", "text_training", False),
    _F("mot_text_caption_feedback", "text_architecture", True),
)
del _F

MOT_FIELDS_BY_NAME: Dict[str, MotField] = {f.name: f for f in MOT_FIELD_REGISTRY}
CHECKPOINT_CARRIED_MOT_FIELDS = frozenset(
    f.name for f in MOT_FIELD_REGISTRY if f.checkpoint_carried
)
TRAINING_ONLY_MOT_FIELDS = frozenset(
    f.name for f in MOT_FIELD_REGISTRY if not f.checkpoint_carried
)
#: Fields the pipe does not receive through ``WanTrainingModule._PIPE_PARAMS``
#: (read straight off ``model_config`` instead).
MOT_FIELDS_READ_OFF_MODEL_CONFIG = frozenset(
    {
        "mot_action_horizon",
        "mot_event_zero_rope",
        "mot_history_stride",
        # read by the frozen-input builder (build_training_inputs) and by serving
        "mot_context_actions",
        "mot_context_dropout",
        "mot_batch_video_history",
        "mot_action_context_chunks",
    }
)


def mot_field_split(cfg: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(checkpoint_carried, training_only)`` views of ``cfg``'s mot_* fields."""
    carried = {n: getattr(cfg, n) for n in sorted(CHECKPOINT_CARRIED_MOT_FIELDS)}
    training = {n: getattr(cfg, n) for n in sorted(TRAINING_ONLY_MOT_FIELDS)}
    return carried, training


# ---------------------------------------------------------------------------
# Derived relations: values the spec layer derives from the geometry and that
# a hand-written recipe can therefore get wrong. ``legacy_ok`` relations are
# conventions (warn for hand-written recipes, error for spec-generated ones);
# the others describe geometry serving cannot reproduce and always error.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MotRelation:
    name: str
    message: str
    legacy_ok: bool


def derived_mot_relations(
    cfg: Any, *, video_stride: Optional[int] = None
) -> Tuple[MotRelation, ...]:
    """The violated derived relations of ``cfg`` (any object exposing the
    mot_* fields), optionally against the train yml's ``data.mot_video_stride``.
    Pure; never raises on a violation."""
    chunk = int(cfg.mot_action_chunk_size)
    frames = int(getattr(cfg, "mot_num_history_frames", 0))
    history_stride = int(getattr(cfg, "mot_history_stride", 0))
    rope_stride = int(getattr(cfg, "mot_video_rope_stride", 0))
    joint = int(getattr(cfg, "mot_joint_history_chunks", 0))
    clean_obs = bool(getattr(cfg, "mot_clean_obs_context", False))
    event_zero = bool(getattr(cfg, "mot_event_zero_rope", False))
    action_rope = getattr(cfg, "mot_action_rope", "own")
    clip = bool(getattr(cfg, "mot_history_clip", False))
    horizon = int(getattr(cfg, "mot_action_horizon", 0))
    out = []
    if clip and video_stride is not None and history_stride != int(video_stride):
        out.append(
            MotRelation(
                "clip_history_stride_is_video_stride",
                f"mot_history_clip=True samples the previous window at mot_history_stride="
                f"{history_stride}, which must equal data.mot_video_stride={video_stride} "
                "(the clip is encoded on the window's own frame grid).",
                legacy_ok=False,
            )
        )
    if frames and event_zero and not clip:
        if history_stride <= 0 or history_stride % chunk != 0:
            out.append(
                MotRelation(
                    "history_stride_observable",
                    f"mot_history_stride={history_stride} is not a multiple of "
                    f"mot_action_chunk_size={chunk}: serving observes once per chunk "
                    "boundary, so this history cannot be reproduced at inference.",
                    legacy_ok=False,
                )
            )
        elif history_stride != chunk:
            out.append(
                MotRelation(
                    "history_stride_is_chunk",
                    f"mot_history_stride={history_stride} != mot_action_chunk_size="
                    f"{chunk}: the spec layer derives history_stride = chunk_size "
                    "(one observation per chunk boundary).",
                    legacy_ok=True,
                )
            )
    visual_history_steps = horizon if clip else frames * history_stride
    if joint and visual_history_steps < joint * chunk:
        out.append(
            MotRelation(
                "joint_history_within_visual_history",
                f"mot_joint_history_chunks={joint} x {chunk} = {joint * chunk} steps of "
                f"action history exceed the {visual_history_steps} steps of visual "
                "history: every joint action chunk needs the observation at its "
                "boundary.",
                legacy_ok=False,
            )
        )
    if video_stride is not None:
        steps_per_latent = WAN_VAE_TEMPORAL_FACTOR * int(video_stride)
        if event_zero and rope_stride != steps_per_latent:
            out.append(
                MotRelation(
                    "uniform_time_axis",
                    f"mot_video_rope_stride={rope_stride} != {WAN_VAE_TEMPORAL_FACTOR} x "
                    f"data.mot_video_stride = {steps_per_latent}: history frames and "
                    "window latents advance the RoPE time axis in different units; "
                    "the spec layer derives video_rope_stride = 4 x video_stride.",
                    legacy_ok=True,
                )
            )
        if (clean_obs or joint) and chunk % steps_per_latent != 0:
            out.append(
                MotRelation(
                    "chunk_on_latent_grid",
                    f"mot_action_chunk_size={chunk} is not a multiple of the latent "
                    f"period {steps_per_latent} (= {WAN_VAE_TEMPORAL_FACTOR} x "
                    "data.mot_video_stride): clean-obs / joint history need a video "
                    "latent at every chunk boundary.",
                    legacy_ok=False,
                )
            )
        if action_rope == "video_lattice" and rope_stride != steps_per_latent:
            out.append(
                MotRelation(
                    "video_lattice_uniform_axis",
                    "mot_action_rope='video_lattice' rotates action steps on the video "
                    "axis at step / mot_video_rope_stride, which only lines up with the "
                    f"window latents on the uniform time axis: mot_video_rope_stride="
                    f"{rope_stride} must equal the latent period {steps_per_latent} "
                    f"(= {WAN_VAE_TEMPORAL_FACTOR} x data.mot_video_stride).",
                    legacy_ok=False,
                )
            )
    return tuple(out)


def check_derived_mot_relations(
    cfg: Any, *, video_stride: Optional[int] = None, strict: bool = False
) -> Tuple[MotRelation, ...]:
    """Raise on every relation serving cannot reproduce (and, when ``strict``
    -- spec-generated recipes -- on every violated relation); warn on the
    conventions a hand-written recipe may still deviate from."""
    relations = derived_mot_relations(cfg, video_stride=video_stride)
    errors = [r for r in relations if strict or not r.legacy_ok]
    if errors:
        raise ValueError(
            "MoT derived relations violated"
            + (" (spec-generated recipe: all relations are strict)" if strict else "")
            + ":\n"
            + "\n".join(f"  - {r.name}: {r.message}" for r in errors)
        )
    for r in relations:
        warnings.warn(f"MoT legacy recipe, {r.name}: {r.message}", stacklevel=2)
    return relations
