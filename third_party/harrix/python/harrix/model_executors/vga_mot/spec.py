"""Resolved vga_mot checkpoint and preprocessing contract.

Mirrors ``vga.spec.VGAModelSpec``'s role (everything the four roles need,
resolved once and frozen) but is far smaller: MoT predicts exactly one dual-
arm 20D EE layout (wall_x's ``chunk_relative_action.py``), so that layout is
a constant here rather than something read out of a training config the
way VGA's ``dof_config`` is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from harrix.model_executors import validation
from harrix.model_executors.vga_mot.deployment import (
    MotDeploymentManifest,
    load_mot_deployment_manifest,
)
from harrix.model_executors.vga_mot.normalizer import (
    TARGET_FRAME_CHOICES,
    COMPANDING_NONE,
    load_mot_target_conventions,
    PROPRIO_STATS_FILE_KEYS,
    ROTATION_NORMALIZATION_CHOICES,
    ROTATION_NORMALIZATION_ZSCORE,
    STATS_FILE_KEYS,
    TARGET_SPACE_ABSOLUTE,
    TARGET_SPACE_CHUNK_RELATIVE,
    AbsProprioZScoreNormalizer,
    ChunkRelativeActionNormalizer,
    load_checkpoint_mot_stats,
)

#: Fixed camera order MoT's mosaic tiles in -- face on top, wrists on the
#: bottom (left, right). Matches wall_x's
#: ``model/vga/mot/build_training_inputs.py::_CAMERA_ORDER``; MoT's video
#: tower is single-view, so a 3-camera x2robot_v2 observation becomes that
#: single view by mosaicing exactly these three, in this order.
CAMERA_ORDER = ("face_view", "left_wrist_view", "right_wrist_view")

#: One 20D dual-arm EE layout: position(3) + rotation_6d(6) + gripper(1) per
#: arm. ``PREDICT_ACTION_KEYS`` names what the model predicts -- chunk-
#: relative deltas for pose, already-absolute for gripper (wall_x's
#: convention, see ``chunk_relative_action.py``) -- and
#: ``harrix.common.robot_state_action``'s compute-rule graph resolves each
#: ``_relative`` key back to an absolute one from the matching
#: ``OBS_ACTION_KEYS`` entry, the same mechanism pi05's ``delta_action``
#: already relies on. ``OBS_ACTION_KEYS`` names the absolute observation
#: MoT's anchor is drawn from.
PREDICT_ACTION_KEYS = (
    "left_ee_cartesian_pos_relative",
    "left_ee_rotation_6D_relative",
    "left_gripper",
    "right_ee_cartesian_pos_relative",
    "right_ee_rotation_6D_relative",
    "right_gripper",
)
OBS_ACTION_KEYS = (
    "left_ee_cartesian_pos",
    "left_ee_rotation_6D",
    "left_gripper",
    "right_ee_cartesian_pos",
    "right_ee_rotation_6D",
    "right_gripper",
)
#: A checkpoint trained with ``target_space: absolute`` (its manifest's
#: label, ``normalizer.TARGET_SPACE_ABSOLUTE``) predicts the pose itself in
#: the same 20D layout, so its predict keys ARE the absolute names: written
#: straight to ``action_<key>`` by ``save_action_data``, no compute rule
#: composes anything onto the anchor.
ABSOLUTE_PREDICT_ACTION_KEYS = OBS_ACTION_KEYS
_KEY_DIMS = (3, 6, 1, 3, 6, 1)
ACTION_DIM = sum(_KEY_DIMS)

#: Family defaults for the fields the deployment manifest does not carry
#: (they are runtime choices, not checkpoint facts -- MotChunkARPolicy's own
#: constructor defaults, mirrored here since harrix builds the policy).
_DEFAULT_NUM_INFERENCE_STEPS = 50
_DEFAULT_PROMPT_TEMPLATE = "{instruction}"
_DEFAULT_SEED = 42


def _resolved(config, deployment, name, default):
    """The infer config wins; else the deployment manifest answers; else a
    hardcoded default -- same rule as ``vga.spec._resolved``, applied to
    fewer fields since MoT's manifest carries only window geometry."""

    value = getattr(config, name, None)
    if value is not None:
        return value
    if deployment is not None:
        value = getattr(deployment.constraints, name, None)
        if value is not None:
            return value
    return default


def _required(config, deployment, name):
    """Like ``_resolved``, but with no family default: window geometry is a
    checkpoint fact, not a runtime choice, so an unset one that the manifest
    also does not carry is an error, not a guess."""

    _missing = object()
    value = _resolved(config, deployment, name, _missing)
    if value is _missing:
        raise ValueError(
            f"vga_mot {name} is required (set it directly or via "
            "deployment_manifest)"
        )
    return value


@dataclass(frozen=True)
class VgaMotModelSpec:
    """Everything this executor was built with, resolved once and frozen."""

    # what the checkpoint is
    action_dim: int
    dof_config: dict
    agent_pos_config: dict
    predict_action_keys: tuple
    obs_action_keys: tuple
    action_normalizer: ChunkRelativeActionNormalizer
    # Resolved from the SAME (path, dataset_type) action_normalizer above
    # was built from -- a different quantity (absolute chunk-start proprio,
    # not the action-target delta), best-effort: None when normalization_path
    # is unset (checkpoint-embedded action stats, no external file to read
    # proprio keys from either) or when that file's dataset_type entry
    # simply does not carry the extra (non-"_relative") proprio keys -- an
    # ordinary case, not an error, since spec.py cannot yet know whether
    # this checkpoint even HAS a mot_proprio_encoder to condition (a wall_x-
    # only fact; spec.py may not import wall_x -- this package's import-
    # boundary test). engines/wallx.py is the one place that knows whether
    # a None here is actually a problem (a trained encoder with nothing to
    # feed it) and raises/warns accordingly -- see its own proprio wiring.
    proprio_normalizer: Optional[AbsProprioZScoreNormalizer]
    dataset_type: str
    #: The rotation-block convention the action target was trained under
    #: -- read from the checkpoint's embedded stats when present (a
    #: deployment may confirm it, never choose it); for a checkpoint without
    #: embedded stats, the convention the external file was required to be
    #: labeled for.
    rotation_normalization: str
    #: The space the checkpoint's action target was trained in -- its
    #: embedded stats manifest's ``target_space`` (``normalizer.TARGET_SPACE_
    #: CHOICES``; a checkpoint without embedded stats is chunk_relative).
    #: Decides whether the postprocessor composes the decoded action onto
    #: the observed anchor or uses it as the pose, and which key names
    #: ``predict_action_keys``/``dof_config`` carry.
    action_target_space: str
    #: Frame of the checkpoint's chunk-relative deltas ("world" = the
    #: source's own axes / "body" = chunk-start EE frame) -- read from the
    #: stats provenance, never chosen by a deployment. postprocessing.py
    #: undoes "body".
    frame: str
    #: ``(closed_raw, open_raw)`` of the SERVED robot's gripper when the
    #: checkpoint trained on the [0, 1] opening ratio (stats provenance
    #: ``gripper_ratio_by_domain``, resolved for ``gripper_domain`` /
    #: ``dataset_type``); None = the checkpoint trained on raw units.
    #: preprocessing maps raw -> ratio, postprocessing ratio -> raw.
    gripper_ratio: Optional[tuple]
    #: The translation companding the DATA side applied to the chunk-relative
    #: position deltas before z-scoring them (stats provenance
    #: ``translation_companding``; ``{"type": "none"}`` for checkpoints that
    #: predate the contract). postprocessing.py expands it back before
    #: the delta is composed onto the observed pose. Never a deployment
    #: choice -- it is part of what the checkpoint predicts.
    translation_companding: dict
    #: ``_provenance.translation_step_scale``: the per-step divisor the data side applied to
    #: the translation deltas (``mean_velocity``) before companding; ``{"type": "none"}`` for
    #: checkpoints that predate the contract. Serving multiplies it back after expanding.
    translation_step_scale: dict
    #: The recipe's raw-metre bound on one chunk's translation delta, carried in
    #: the checkpoint. postprocessing clamps the expanded delta to it, because the
    #: companding inverse amplifies exponentially above the knee. ``None`` = no
    #: bound was declared (earlier checkpoints).
    max_delta_m: Optional[float]

    # MoT chunk-AR window geometry (MotChunkARPolicy constructor args)
    action_chunk_size: int
    chunks_per_prefill: int
    video_stride: int
    num_history_frames: int
    num_inference_steps: int
    #: ``None`` = the checkpoint's own ``model.mot_video_attention_mask_mode``
    #: (engines/wallx.py reads it there); a value here is only a confirmation
    #: the engine checks against the checkpoint, never a choice.
    video_attention_mask_mode: Optional[str]
    #: Optional per-camera ``(height, width)`` every camera frame is resized
    #: to BEFORE the mosaic tiles are cut -- the training recipe's own
    #: ``processors.vision.params.fixed_height/fixed_width`` (240x320 for
    #: every recipe so far). Training resamples twice (raw -> this size ->
    #: tile); ``None`` resamples once, straight to the tile size. Set it to
    #: match the recipe so serving sees the same pixels training did.
    camera_resize_hw: Optional[tuple]
    #: Serve the checkpoint's event-caption text tower (wall_x mot/
    #: text_tower.py) in lockstep with the video denoising, when the
    #: checkpoint has one -- the trained state. ``False`` serves the same
    #: checkpoint without text columns (its CFG-dropout mode) for A/B.
    #: Ignored for a checkpoint without a text tower.
    use_text_tower: bool
    #: "allmask" (default: canvas stays fully masked, the caption-less
    #: training mode; caption read off the last step for logging only) or
    #: "lockstep" (decode the caption while it conditions the video).
    text_decode_mode: str

    # what this deployment chose
    prompt_template: str
    sync_action_denoising: bool
    seed: int
    model_device: str
    checkpoint_path: str | None
    deployment: MotDeploymentManifest | None
    mosaic_layout: str = "top_320x384"

    @property
    def action_horizon(self) -> int:
        """One ``infer_batch`` call denoises exactly one chunk."""

        return self.action_chunk_size

    @classmethod
    def load(cls, config: Any, *, logger) -> "VgaMotModelSpec":
        manifest_path = getattr(config, "deployment_manifest", None)
        deployment = (
            load_mot_deployment_manifest(manifest_path)
            if manifest_path is not None
            else None
        )
        chunk_size = validation.positive_integer(
            _required(config, deployment, "action_chunk_size"), "action_chunk_size"
        )
        chunks_per_prefill = validation.positive_integer(
            _required(config, deployment, "chunks_per_prefill"), "chunks_per_prefill"
        )
        video_stride = validation.positive_integer(
            _required(config, deployment, "video_stride"), "video_stride"
        )
        num_history_frames = validation.non_negative_integer(
            _required(config, deployment, "num_history_frames"), "num_history_frames"
        )
        num_inference_steps = validation.positive_integer(
            _resolved(config, None, "num_inference_steps", _DEFAULT_NUM_INFERENCE_STEPS),
            "num_inference_steps",
        )
        # No default: this is exactly the choice the deployment vocabulary
        # exists to gate (see this package's deployment.py module docstring),
        # so an operator who said nothing gets an error, not a guess.
        sync_action_denoising = validation.boolean(
            config.sync_action_denoising, "sync_action_denoising"
        )
        if deployment is not None:
            deployment.validate_runtime(sync_action_denoising=sync_action_denoising)
            if (
                chunk_size != deployment.constraints.action_chunk_size
                or chunks_per_prefill != deployment.constraints.chunks_per_prefill
                or video_stride != deployment.constraints.video_stride
                or num_history_frames != deployment.constraints.num_history_frames
            ):
                raise ValueError(
                    "vga_mot runtime window geometry does not match the "
                    f"deployment manifest {deployment.profile_id}: got "
                    f"action_chunk_size={chunk_size} "
                    f"chunks_per_prefill={chunks_per_prefill} "
                    f"video_stride={video_stride} "
                    f"num_history_frames={num_history_frames}, expected "
                    f"{deployment.constraints}"
                )
        if not isinstance(config.checkpoint_path, str) or not config.checkpoint_path:
            raise TypeError("vga_mot checkpoint_path must be a non-empty string")
        if not isinstance(config.model_device, str) or not config.model_device:
            raise TypeError("vga_mot model_device must be a non-empty string")

        # normalization_path is optional: checkpoint-embedded MoT stats
        # (wall_x's checkpoint_io._save_mot_chunk_relative_stats) are
        # authoritative when present, and an explicit/manifest path is only
        # the fallback for a checkpoint without them -- see
        # ChunkRelativeActionNormalizer.resolve. dataset_type is required
        # either way: it is the embodiment identity a caller supplies at
        # serve time, never derived from a stats file, and one checkpoint
        # can serve more than one.
        normalization_path = getattr(config, "normalization_path", None)
        if normalization_path is None and deployment is not None:
            normalization_path = deployment.normalization_path
        dataset_type = getattr(config, "dataset_type", None)
        if dataset_type is None:
            if deployment is None:
                raise ValueError(
                    "vga_mot requires dataset_type or deployment_manifest"
                )
            dataset_type = deployment.dataset_type

        # The rotation-block convention is a fact recorded in the checkpoint
        # (its embedded numbers already have it applied). A deployment may
        # name it only to CONFIRM; for a checkpoint without embedded stats
        # it is the label the external file must carry (None -> "zscore").
        rotation_normalization = getattr(config, "rotation_normalization", None)
        if (
            rotation_normalization is not None
            and rotation_normalization not in ROTATION_NORMALIZATION_CHOICES
        ):
            raise ValueError(
                f"vga_mot rotation_normalization must be one of "
                f"{ROTATION_NORMALIZATION_CHOICES}, got {rotation_normalization!r}"
            )
        checkpoint_stats = load_checkpoint_mot_stats(
            config.checkpoint_path, dataset_type=dataset_type
        )
        action_target_space = (
            checkpoint_stats.target_space
            if checkpoint_stats is not None
            else TARGET_SPACE_CHUNK_RELATIVE
        )
        if checkpoint_stats is not None:
            # harrix's vga_mot decodes exactly the 20D dual-arm EE layout
            # (PREDICT_ACTION_KEYS/OBS_ACTION_KEYS above, and
            # robot_state_action's compute rules). The checkpoint records the
            # layout it was trained on -- the *_relative delta keys for a
            # chunk_relative target, the absolute keys for an absolute one;
            # anything else is refused here rather than decoded as if it
            # were this one.
            expected_action_keys = (
                PROPRIO_STATS_FILE_KEYS
                if action_target_space == TARGET_SPACE_ABSOLUTE
                else STATS_FILE_KEYS
            )
            if (
                checkpoint_stats.action_keys
                and tuple(checkpoint_stats.action_keys) != expected_action_keys
            ) or (
                checkpoint_stats.proprio_keys
                and tuple(checkpoint_stats.proprio_keys) != PROPRIO_STATS_FILE_KEYS
            ):
                raise ValueError(
                    f"checkpoint {config.checkpoint_path!r} was trained on action "
                    f"layout {list(checkpoint_stats.action_keys)} / proprio layout "
                    f"{list(checkpoint_stats.proprio_keys)} (target_space="
                    f"{action_target_space!r}); harrix vga_mot serves only the "
                    f"dual-arm EE20 layout {list(expected_action_keys)} / "
                    f"{list(PROPRIO_STATS_FILE_KEYS)} for that space."
                )
        predict_action_keys = (
            ABSOLUTE_PREDICT_ACTION_KEYS
            if action_target_space == TARGET_SPACE_ABSOLUTE
            else PREDICT_ACTION_KEYS
        )
        action_normalizer = ChunkRelativeActionNormalizer.resolve(
            checkpoint_path=config.checkpoint_path,
            chunk_size=chunk_size,
            dataset_type=dataset_type,
            external_stats_path=normalization_path,
            rotation_normalization=rotation_normalization,
        )
        resolved_rotation_normalization = (
            checkpoint_stats.rotation_normalization
            if checkpoint_stats is not None
            else (rotation_normalization or ROTATION_NORMALIZATION_ZSCORE)
        )
        # Chunk-start proprio CONDITIONING statistics -- a different
        # quantity than action_normalizer above (absolute pose, not a
        # delta): the checkpoint's embedded proprio half when present, else
        # the external file's absolute keys if it has them, else None.
        # engines/wallx.py decides whether a None is a problem (it is, for a
        # checkpoint with a trained mot_proprio_encoder).
        proprio_normalizer = AbsProprioZScoreNormalizer.resolve(
            checkpoint_path=config.checkpoint_path,
            dataset_type=dataset_type,
            external_stats_path=normalization_path,
        )
        conventions = load_mot_target_conventions(
            config.checkpoint_path, external_stats_path=normalization_path
        )
        if conventions.frame not in TARGET_FRAME_CHOICES:
            raise ValueError(f"vga_mot: unknown chunk-relative frame {conventions.frame!r}")
        if (
            action_target_space != TARGET_SPACE_CHUNK_RELATIVE
            and (conventions.translation_companding or {}).get("type", COMPANDING_NONE)
            != COMPANDING_NONE
        ):
            raise ValueError(
                "vga_mot: translation_companding is a chunk-relative contract but the "
                f"checkpoint's target space is {action_target_space!r}"
            )
        gripper_domain = getattr(config, "gripper_domain", None)
        gripper_ratio = conventions.gripper_range(gripper_domain, dataset_type)
        camera_resize_hw = _resolved(config, deployment, "camera_resize_hw", None)
        if camera_resize_hw is not None:
            if (
                isinstance(camera_resize_hw, str)
                or not isinstance(camera_resize_hw, (list, tuple))
                or len(camera_resize_hw) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in camera_resize_hw)
            ):
                raise ValueError(
                    "vga_mot camera_resize_hw must be [height, width] positive "
                    f"integers, got {camera_resize_hw!r}"
                )
            camera_resize_hw = (int(camera_resize_hw[0]), int(camera_resize_hw[1]))

        from pathlib import Path
        import yaml
        ck = Path(config.checkpoint_path)
        train_path = (ck if ck.is_dir() else ck.parent) / "config.yml"
        train = yaml.safe_load(train_path.read_text())
        mosaic_layout = train["model"].get("mot_mosaic_layout", "top_320x384")
        if mosaic_layout == "top_384x480" and camera_resize_hw is not None:
            raise ValueError("top_384x480 uses single bicubic resize; set camera_resize_hw to null")
        if mosaic_layout not in ("top_320x384", "top_384x480"):
            raise ValueError(f"Unsupported serving mosaic layout: {mosaic_layout}")

        return cls(
            mosaic_layout=mosaic_layout,
            action_dim=ACTION_DIM,
            dof_config=dict(zip(predict_action_keys, _KEY_DIMS)),
            agent_pos_config=dict(zip(OBS_ACTION_KEYS, _KEY_DIMS)),
            predict_action_keys=predict_action_keys,
            obs_action_keys=OBS_ACTION_KEYS,
            action_normalizer=action_normalizer,
            proprio_normalizer=proprio_normalizer,
            dataset_type=dataset_type,
            rotation_normalization=resolved_rotation_normalization,
            action_target_space=action_target_space,
            frame=conventions.frame,
            gripper_ratio=gripper_ratio,
            translation_companding=conventions.translation_companding
            or {"type": COMPANDING_NONE},
            translation_step_scale=conventions.translation_step_scale or {"type": "none"},
            max_delta_m=conventions.max_delta_m,
            action_chunk_size=chunk_size,
            chunks_per_prefill=chunks_per_prefill,
            video_stride=video_stride,
            num_history_frames=num_history_frames,
            num_inference_steps=num_inference_steps,
            video_attention_mask_mode=_resolved(
                config, None, "video_attention_mask_mode", None
            ),
            camera_resize_hw=camera_resize_hw,
            use_text_tower=validation.boolean(
                _resolved(config, None, "use_text_tower", True), "use_text_tower"
            ),
            # Default "allmask": the caption-less training state; "lockstep"
            # commits decoded tokens into the video tower's columns.
            text_decode_mode=str(_resolved(config, None, "text_decode_mode", "allmask")),
            prompt_template=_resolved(
                config, None, "prompt_template", _DEFAULT_PROMPT_TEMPLATE
            ),
            sync_action_denoising=sync_action_denoising,
            seed=validation.non_negative_integer(
                _resolved(config, None, "seed", _DEFAULT_SEED), "seed"
            ),
            model_device=config.model_device,
            checkpoint_path=config.checkpoint_path,
            deployment=deployment,
        )


__all__ = [
    "ABSOLUTE_PREDICT_ACTION_KEYS",
    "ACTION_DIM",
    "CAMERA_ORDER",
    "OBS_ACTION_KEYS",
    "PREDICT_ACTION_KEYS",
    "VgaMotModelSpec",
]
