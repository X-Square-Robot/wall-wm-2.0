"""MoT chunk-AR deployment manifest.

This family's own schema (``harrix.vga_mot.deployment``), not a reuse of
``vga.deployment``'s ``harrix.vga.deployment`` one: that schema's
``profile_type``/``coupling``/sampling-method vocabulary encodes VGA's own
flow-ODE / RCM-trigflow / consistency denoising machinery, which vga_mot's
chunk-AR policy does not use, and every family adds its own directory rather
than reaching into another's (see this repo's ``AGENTS.md``). In particular,
this module never imports ``vga.deployment`` and never touches its RCM check
(``video_rcm_trigflow_action_*`` forbidding ``sync_action_denoising=True``) --
that check is untouched, for a track it was never about.

``profile_type`` is a closed set here too, currently one entry
(``mot_chunk_ar``: wall_x's ``MotChunkARPolicy``, "Synchronous arm only" per
its own docstring). ``sync_action_denoising`` is an allowed-*values* tuple,
not a single bool, so a future asynchronous profile (RCM's real purpose:
denoise video while actions execute, for inference speedup) can declare
``(False,)`` or ``(True, False)`` without a structural change here -- the
same shape ``vga.deployment.DeploymentConstraints.sync_action_denoising``
already uses, for the same reason.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from harrix.model_executors import validation

_check = validation.Checks("vga_mot deployment manifest")

#: Closed set of supported profiles.
_PROFILE_TYPES = ("mot_chunk_ar",)


@dataclass(frozen=True)
class MotDeploymentConstraints:
    action_chunk_size: int
    chunks_per_prefill: int
    video_stride: int
    num_history_frames: int
    max_batch_size: int
    #: Allowed values a deployment of this profile may run with -- see this
    #: module's docstring for why this is a tuple, not a bool.
    sync_action_denoising: tuple[bool, ...]
    #: Optional ``(height, width)`` every camera frame is resized to before
    #: the mosaic tiles are cut -- the training recipe's own
    #: ``processors.vision.params.fixed_height/fixed_width`` (see
    #: ``spec.VgaMotModelSpec.camera_resize_hw``). ``None`` = one resample
    #: straight to the tile size.
    camera_resize_hw: tuple[int, int] | None = None


@dataclass(frozen=True)
class MotDeploymentManifest:
    path: Path
    profile_id: str
    profile_type: str
    checkpoint_path: Path
    #: Optional: the fallback for a checkpoint without embedded MoT
    #: chunk-relative stats. A checkpoint carrying its own needs no external
    #: file here -- see ``normalizer.ChunkRelativeActionNormalizer.resolve``.
    #: ``dataset_type`` below is required either way; it is the embodiment
    #: identity, not the stats file.
    normalization_path: Path | None
    dataset_type: str
    constraints: MotDeploymentConstraints

    def validate_runtime(self, *, batch_size: int = 1, sync_action_denoising: bool) -> None:
        if sync_action_denoising not in self.constraints.sync_action_denoising:
            raise ValueError(
                f"sync_action_denoising={sync_action_denoising!r} is not "
                f"supported by deployment {self.profile_id}; expected one of "
                f"{list(self.constraints.sync_action_denoising)}"
            )
        if batch_size > self.constraints.max_batch_size:
            raise ValueError(
                f"batch_size={batch_size} exceeds deployment limit "
                f"{self.constraints.max_batch_size}"
            )


def load_mot_deployment_manifest(path) -> MotDeploymentManifest:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, Mapping):
        raise ValueError(f"invalid vga_mot deployment manifest: {path}")
    raw = dict(raw)
    _check.keys(
        raw,
        {
            "schema",
            "schema_version",
            "profile",
            "checkpoint",
            "normalization",
            "constraints",
            "provenance",
        },
        "root",
    )
    if raw.get("schema") != "harrix.vga_mot.deployment" or raw.get("schema_version") != 1:
        raise ValueError("unsupported vga_mot deployment schema")

    profile = _check.mapping(raw, "profile", "root")
    _check.keys(profile, {"id", "type"}, "profile")
    profile_type = _check.text(profile, "type", "profile")
    if profile_type not in _PROFILE_TYPES:
        raise ValueError(f"unsupported vga_mot deployment profile: {profile_type!r}")

    checkpoint = _check.mapping(raw, "checkpoint", "root")
    _check.keys(checkpoint, {"path"}, "checkpoint")
    checkpoint_path = validation.resolve_path(
        path.parent, _check.text(checkpoint, "path", "checkpoint")
    )

    normalization = _check.mapping(raw, "normalization", "root")
    _check.keys(normalization, {"path", "dataset_type"}, "normalization")
    # "path" is optional -- see MotDeploymentManifest.normalization_path.
    normalization_path = (
        validation.resolve_path(
            path.parent, _check.text(normalization, "path", "normalization")
        )
        if normalization.get("path")
        else None
    )
    dataset_type = _check.text(normalization, "dataset_type", "normalization")

    constraints = _check.mapping(raw, "constraints", "root")
    _check.keys(
        constraints,
        {
            "action_chunk_size",
            "chunks_per_prefill",
            "video_stride",
            "num_history_frames",
            "max_batch_size",
            "sync_action_denoising",
            "camera_resize_hw",
        },
        "constraints",
    )
    camera_resize_hw = constraints.get("camera_resize_hw")
    if camera_resize_hw is not None:
        if (
            not isinstance(camera_resize_hw, list)
            or len(camera_resize_hw) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in camera_resize_hw)
        ):
            raise ValueError(
                "constraints.camera_resize_hw must be [height, width] positive integers"
            )
        camera_resize_hw = (camera_resize_hw[0], camera_resize_hw[1])
    sync_values = _check.required(constraints, "sync_action_denoising", "constraints")
    if (
        not isinstance(sync_values, list)
        or not sync_values
        or any(not isinstance(value, bool) for value in sync_values)
    ):
        raise ValueError("constraints.sync_action_denoising must be a boolean list")
    parsed_constraints = MotDeploymentConstraints(
        action_chunk_size=_check.integer(constraints, "action_chunk_size", "constraints"),
        chunks_per_prefill=_check.integer(constraints, "chunks_per_prefill", "constraints"),
        video_stride=_check.integer(constraints, "video_stride", "constraints"),
        num_history_frames=_check.integer(
            constraints, "num_history_frames", "constraints", minimum=0
        ),
        max_batch_size=_check.integer(constraints, "max_batch_size", "constraints"),
        sync_action_denoising=tuple(sync_values),
        camera_resize_hw=camera_resize_hw,
    )

    provenance = raw.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("vga_mot deployment manifest requires 'provenance'")

    return MotDeploymentManifest(
        path=path,
        profile_id=_check.text(profile, "id", "profile"),
        profile_type=profile_type,
        checkpoint_path=checkpoint_path,
        normalization_path=normalization_path,
        dataset_type=dataset_type,
        constraints=parsed_constraints,
    )


__all__ = [
    "MotDeploymentConstraints",
    "MotDeploymentManifest",
    "load_mot_deployment_manifest",
]
