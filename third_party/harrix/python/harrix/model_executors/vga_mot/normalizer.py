"""Z-score normalization for MoT's chunk-relative action deltas.

Distinct from ``vga.normalizer.Normalizer``'s min-delta scheme: VGA predicts
an absolute pose, so its statistics are a (min, range) pair. MoT predicts a
delta anchored on each chunk's own start state (wall_x's
``chunk_relative_action.py``), a different quantity whose statistics are a
(mean, std) pair -- this is the numeric-conversion difference that makes
vga_mot its own family rather than a second vga track (see this package's
``__init__.py``).

``from_stats_file`` reads the same JSON file format
``chunk_relative_action.load_chunk_relative_action_stats`` reads, without
importing wall_x: the format is a data contract, not code, and this module
must stay reachable from preprocessing/postprocessing, which may not import
wall_x (see this package's import-boundary test). ``load_checkpoint_mot_stats``
reads what wall_x's ``checkpoint_io._save_mot_chunk_relative_stats`` embeds
in a checkpoint directory: a small manifest
(``mot_chunk_relative_stats_manifest.json``: ``chunk_size``,
``dataset_types``, ``resolved_stats_file``, ``rotation_normalization``,
``target_space``, ``frame``, ``gripper_ratio_by_domain``) and the RESOLVED
statistics file it names -- per ``dataset_type`` the flat
``action_mean``/``action_std``/``proprio_mean``/``proprio_std`` vectors the
training processor itself normalized with, rotation convention already
applied, plus a ``_provenance`` block naming the key layout
(``action_keys``/``proprio_keys``). Those numbers are final: nothing here
re-applies a convention to them, and the manifest's
``rotation_normalization`` is a fact about the checkpoint a caller may
only confirm, never choose. ``resolve`` is the statistics-source contract:
checkpoint-embedded statistics are authoritative when present, an external
stats file is the fallback for a checkpoint without them, and the two must
agree when both are given -- disagreement raises rather than silently
preferring one. A caller only ever supplies ``dataset_type`` (the
embodiment identity) at serve time; ``external_stats_path`` exists solely
for the fallback case, never as a second identity.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from collections.abc import Mapping
from typing import Optional

import torch
import torch.nn as nn

#: Order matches this family's own ``spec.PREDICT_ACTION_KEYS``. wall_x's
#: stats file keeps the ``follow_`` prefix its own
#: ``chunk_relative_action.CHUNK_RELATIVE_PREDICT_KEYS`` uses; harrix's dof
#: keys drop it (``save_action_data`` strips ``follow_``/``master_`` itself),
#: so this is the one place the two naming conventions are reconciled.
STATS_FILE_KEYS = (
    "follow_left_ee_cartesian_pos_relative",
    "follow_left_ee_rotation_6D_relative",
    "follow_left_gripper",
    "follow_right_ee_cartesian_pos_relative",
    "follow_right_ee_rotation_6D_relative",
    "follow_right_gripper",
)
_KEY_DIMS = (3, 6, 1, 3, 6, 1)

#: Rotation-block normalization conventions for the chunk-relative
#: ACTION-TARGET stats -- mirrors ``x2robot_dataset_v2.processors.action.
#: chunk_relative_action``'s own constants/semantics of the same name
#: exactly (that module is this file's source of truth for the label; see
#: its docstring for the full rationale). ``"zscore"`` (default): each
#: loaded component is used as-is. ``"identity_centered_scalar"``: the two
#: rotation_6d blocks are re-centered on :data:`IDENTITY_ROTATION_6D` with
#: one scalar std each
#: (``sqrt(mean(std_i ** 2))``), applied by
#: :func:`_apply_identity_centered_rotation_convention` below. The stats
#: FILE's numbers never differ between conventions -- only how
#: ``from_stats_file`` below turns them into ``(mean, std)`` does. A stats
#: file is registered for exactly one convention via its own
#: ``_provenance.rotation_normalization`` label; requesting the other one
#: for the same file is a silent-wrong-scale hazard (both conventions
#: produce equally "legal-looking" (mean, std) shapes) that
#: ``from_stats_file`` fails closed on instead of guessing.
ROTATION_NORMALIZATION_ZSCORE = "zscore"
ROTATION_NORMALIZATION_IDENTITY_CENTERED = "identity_centered_scalar"
ROTATION_NORMALIZATION_CHOICES = (
    ROTATION_NORMALIZATION_ZSCORE,
    ROTATION_NORMALIZATION_IDENTITY_CENTERED,
)

#: Identity 6D rotation -- the physical zero of a chunk-relative rotation
#: delta. Same constant/value as ``x2robot_dataset_v2.processors.action.
#: chunk_relative_action.IDENTITY_ROTATION_6D``.
IDENTITY_ROTATION_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

#: ``(rotation_6d slice, ) per arm within the flat 20D ``STATS_FILE_KEYS``
#: concatenation order (``left_pos(3), left_rot6d(6), left_grip(1),
#: right_pos(3), right_rot6d(6), right_grip(1)``) -- same layout/indices as
#: ``x2robot_dataset_v2.processors.action.chunk_relative_action._ARM_SLOTS``.
_ROTATION_SLOTS = (slice(3, 9), slice(13, 19))


def _apply_identity_centered_rotation_convention(means: list, stds: list) -> tuple:
    """Transform a loaded, plain-zscore ``(means, stds)`` pair (each a flat
    20-element list, ``STATS_FILE_KEYS`` order) so the two rotation_6d
    blocks use :data:`ROTATION_NORMALIZATION_IDENTITY_CENTERED` instead of
    plain per-component zscore -- position and gripper entries pass through
    unchanged. Pure usage-time transform, mirrors ``x2robot_dataset_v2.
    processors.action.chunk_relative_action.
    apply_identity_centered_rotation_convention`` exactly (same constant,
    same per-block scalar formula), just over plain lists instead of numpy
    arrays since that is this file's existing idiom."""

    means = list(means)
    stds = list(stds)
    for rot_sl in _ROTATION_SLOTS:
        rot_stds = stds[rot_sl]
        scalar = (sum(v * v for v in rot_stds) / len(rot_stds)) ** 0.5
        means[rot_sl] = list(IDENTITY_ROTATION_6D)
        stds[rot_sl] = [scalar] * len(rot_stds)
    return means, stds


#: Translation companding (the stats file's ``_provenance.translation_companding``, written by
#: ``wall-x``'s ``make_shared_scale_stats.py`` and applied by x2robot_dataset_v2's
#: ``chunk_relative_action.compand_translation``). ``"radial_asinh"`` means the DATA side
#: replaced every translation delta ``dp`` by ``a * asinh(r/a) * dp/r`` before the (mean, std)
#: step, so the checkpoint predicts a COMPANDED delta and serving has to expand it back with
#: ``a * sinh(w/a) * z/w`` before composing it onto the observed anchor. The length is
#: compressed, the direction is not, so the inverse is exact and direction-preserving too.
#: ``_provenance.shared_scale`` means every domain in the asset was put on ONE physical
#: scale, so the action-TARGET statistics are a domain-independent constant. That is what
#: lets a checkpoint be served on a robot whose ``dataset_type`` it never embedded --
#: see :func:`_shared_scale_substitute`, which re-derives the claim from the numbers
#: rather than trusting the flag. The ABSOLUTE (chunk-start proprio) statistics keep each
#: domain's own centre and never transfer.
COMPANDING_NONE = "none"
COMPANDING_RADIAL_ASINH = "radial_asinh"
COMPANDING_CHOICES = (COMPANDING_NONE, COMPANDING_RADIAL_ASINH)

#: ``(position slice,)`` per arm in the flat 20D layout -- the only block companding touches.
_POSITION_SLOTS = (slice(0, 3), slice(10, 13))


def resolve_companding(value):
    """Normalize a companding contract read off a manifest / stats provenance."""
    if not value:
        return {"type": COMPANDING_NONE}
    if isinstance(value, str):
        value = {"type": value}
    kind = str(value.get("type", COMPANDING_NONE))
    if kind not in COMPANDING_CHOICES:
        raise ValueError(
            f"unknown translation_companding {kind!r}; expected one of {COMPANDING_CHOICES}"
        )
    if kind == COMPANDING_NONE:
        return {"type": COMPANDING_NONE}
    knee = float(value.get("knee_m", 0.0))
    if not knee > 0:
        raise ValueError(f"translation_companding.knee_m must be > 0, got {knee!r}")
    return {"type": kind, "knee_m": knee}


#: Per-step translation scale (the stats file's ``_provenance.translation_step_scale``, written
#: by the data side's ``chunk_relative_action.scale_translation_steps``): ``"mean_velocity"``
#: means step ``k`` of every chunk (0-based) was divided by ``max(k + 1, min_steps)`` BEFORE
#: companding and z-scoring, so the checkpoint predicts a mean velocity in metres per step and
#: serving multiplies the expanded delta back by that divisor.
STEP_SCALE_NONE = "none"
STEP_SCALE_MEAN_VELOCITY = "mean_velocity"
STEP_SCALE_CHOICES = (STEP_SCALE_NONE, STEP_SCALE_MEAN_VELOCITY)


def resolve_step_scale(value):
    """Normalize a per-step scale contract read off a manifest / stats provenance."""
    if not value:
        return {"type": STEP_SCALE_NONE}
    if isinstance(value, str):
        value = {"type": value}
    kind = str(value.get("type", STEP_SCALE_NONE))
    if kind not in STEP_SCALE_CHOICES:
        raise ValueError(
            f"unknown translation_step_scale {kind!r}; expected one of {STEP_SCALE_CHOICES}"
        )
    if kind == STEP_SCALE_NONE:
        return {"type": STEP_SCALE_NONE}
    min_steps = value.get("min_steps", 1)
    if isinstance(min_steps, bool) or int(min_steps) != min_steps or int(min_steps) < 1:
        raise ValueError(f"translation_step_scale.min_steps must be an integer >= 1, got {min_steps!r}")
    return {"type": kind, "min_steps": int(min_steps)}


def unscale_translation_steps(values, step_scale, chunk_size):
    """Undo the data side's per-step divisor on the two position blocks of ``[..., T, 20]``
    (``T`` a whole multiple of ``chunk_size``): step ``k`` of every chunk is multiplied by
    ``max(k + 1, min_steps)``. Applied AFTER :func:`expand_translation` (the data side scaled
    before it companded). A no-op for ``{"type": "none"}``."""
    step_scale = resolve_step_scale(step_scale)
    if step_scale["type"] == STEP_SCALE_NONE:
        return values
    out = values.clone() if hasattr(values, "clone") else torch.as_tensor(values).clone()
    horizon = out.shape[-2]
    chunk_size = int(chunk_size)
    if chunk_size <= 0 or horizon % chunk_size:
        raise ValueError(
            f"translation_step_scale: horizon {horizon} is not a whole multiple of chunk_size {chunk_size}"
        )
    k = torch.arange(1, chunk_size + 1, dtype=out.dtype, device=out.device)
    div = torch.clamp(k, min=float(step_scale["min_steps"])).repeat(horizon // chunk_size)[:, None]
    for block in _POSITION_SLOTS:
        if block.stop > out.shape[-1]:
            continue
        out[..., block] = out[..., block] * div
    return out


def expand_translation(values, companding, max_delta_m=None):
    """Undo the data side's radial companding on the two position blocks of a 20D action.

    ``values``: ``[..., 20]`` already unnormalized (times std, plus mean) but still companded.
    A no-op for ``{"type": "none"}``, which is every checkpoint predating the contract.

    ``max_delta_m`` (the recipe's own ``chunk_relative_targets.max_delta_m``, carried in the
    checkpoint) clamps each step's expanded LENGTH, direction kept. It is not decoration: the
    inverse is a sinh, so the amplification is exponential above the knee. Real targets sit
    near ``|z| = 1`` and reach 0.3 m; a model that emits ``|z| = 5`` -- which an
    under-trained one will -- decodes to 2.4e6 m without this, and a NaN-and-Inf check does
    not catch it because the number is finite. Returns ``(expanded, clamped_step_count)``.
    """
    companding = resolve_companding(companding)
    if companding["type"] == COMPANDING_NONE:
        return values, 0
    knee = float(companding["knee_m"])
    out = values.clone() if hasattr(values, "clone") else torch.as_tensor(values).clone()
    for block in _POSITION_SLOTS:
        if block.stop > out.shape[-1]:
            continue
        companded = out[..., block]
        length = torch.linalg.norm(companded, dim=-1, keepdim=True)
        safe = torch.where(length < 1e-12, torch.ones_like(length), length)
        factor = torch.where(
            length < 1e-12,
            torch.ones_like(length),
            knee * torch.sinh(safe / knee) / safe,
        )
        out[..., block] = companded * factor
    if max_delta_m is None:
        return out, 0
    return clamp_translation_reach(out, max_delta_m)


def clamp_translation_reach(values, max_delta_m):
    """Clamp each step's translation LENGTH on the two position blocks to ``max_delta_m``
    (metres, direction kept); returns ``(clamped_values, clamped_step_count)``. Must see the
    DISPLACEMENT -- under a per-step scale, only after :func:`unscale_translation_steps`."""
    limit = float(max_delta_m)
    if not limit > 0:
        raise ValueError(f"max_delta_m must be > 0, got {max_delta_m!r}")
    out = values.clone() if hasattr(values, "clone") else torch.as_tensor(values).clone()
    clamped = 0
    for block in _POSITION_SLOTS:
        if block.stop > out.shape[-1]:
            continue
        expanded = out[..., block]
        reach = torch.linalg.norm(expanded, dim=-1, keepdim=True)
        over = reach > limit
        clamped += int(over.sum())
        out[..., block] = torch.where(
            over, expanded * (limit / torch.clamp(reach, min=1e-12)), expanded
        )
    return out, clamped


#: The space the checkpoint's action TARGET was trained in -- the manifest's
#: ``target_space`` (wall_x ``model.mot_action_target_space`` /
#: x2robot_dataset_v2 ``chunk_relative_targets.target_space``; a manifest
#: without the label is ``chunk_relative``).
#: ``"chunk_relative"``: the decoded action is a delta the postprocessor
#: composes onto the observed anchor. ``"absolute"``: the decoded action IS
#: the pose (``action_mean``/``action_std`` are then the absolute-state
#: numbers, ``PROPRIO_STATS_FILE_KEYS`` layout) and nothing is composed.
TARGET_SPACE_CHUNK_RELATIVE = "chunk_relative"
TARGET_SPACE_ABSOLUTE = "absolute"
TARGET_SPACE_CHOICES = (TARGET_SPACE_CHUNK_RELATIVE, TARGET_SPACE_ABSOLUTE)

#: Filename ``checkpoint_io._save_mot_chunk_relative_stats`` writes inside a
#: checkpoint directory. Duplicated here rather than imported (same reason
#: as ``STATS_FILE_KEYS`` above): the filename is as much a data contract as
#: the JSON schema it names.
_CHECKPOINT_STATS_MANIFEST_FILENAME = "mot_chunk_relative_stats_manifest.json"
_RESOLVED_VECTOR_KEYS = ("action_mean", "action_std", "proprio_mean", "proprio_std")


@dataclasses.dataclass(frozen=True)
class CheckpointMotStats:
    """One ``dataset_type``'s slice of a checkpoint's embedded, RESOLVED MoT
    normalization statistics (see this module's docstring), plus the
    checkpoint-level facts the manifest carries."""

    chunk_size: int
    dataset_types: tuple
    rotation_normalization: str
    action_keys: tuple
    proprio_keys: tuple
    action_mean: tuple
    action_std: tuple
    proprio_mean: tuple
    proprio_std: tuple
    #: See :data:`TARGET_SPACE_CHOICES`.
    target_space: str = TARGET_SPACE_CHUNK_RELATIVE
    target_stream: str = "follower"
    master_follower: Optional[dict] = None
    #: Action-target conventions the checkpoint was trained under (x2robot_
    #: dataset_v2's chunk_relative_action ``_provenance``): ``frame`` is the
    #: frame of the chunk-relative deltas ("world" = the source's own axes;
    #: "body" = the chunk-start end-effector frame), ``gripper_ratio_by_
    #: domain`` maps raw gripper units onto the [0, 1] opening ratio the
    #: model was trained on (None = raw units). Serving must invert both.
    frame: str = "world"
    gripper_ratio_by_domain: Optional[dict] = None
    #: The translation companding the DATA side applied before z-scoring
    #: (see :data:`COMPANDING_CHOICES`); serving must expand it back.
    translation_companding: Optional[dict] = None
    #: The per-step divisor the data side applied before companding (see
    #: :class:`MotTargetConventions`); serving multiplies it back after expanding.
    translation_step_scale: Optional[dict] = None
    #: Set when the served ``dataset_type`` is NOT one the checkpoint embeds and
    #: the numbers below were read from this other entry instead -- legal only
    #: for a SHARED-SCALE checkpoint, where every domain's action-TARGET
    #: statistics are the same constant (see ``load_checkpoint_mot_stats``).
    #: The action half transfers; the PROPRIO half does not (an absolute pose
    #: keeps each robot's own centre), so its consumer must refuse it.
    substituted_from: Optional[str] = None


TARGET_FRAME_CHOICES = ("world", "body")


@dataclasses.dataclass(frozen=True)
class MotTargetConventions:
    """``frame`` + gripper mapping read from a stats file's ``_provenance``."""

    frame: str = "world"
    gripper_ratio_by_domain: Optional[dict] = None
    translation_companding: Optional[dict] = None
    #: The per-step divisor the DATA side applied before companding (``mean_velocity``:
    #: ``max(k + 1, min_steps)`` on step ``k``); serving multiplies it back
    #: (:func:`unscale_translation_steps`). ``{"type": "none"}`` for every checkpoint
    #: predating the contract.
    translation_step_scale: Optional[dict] = None
    #: The recipe's raw-metre bound on one chunk's translation delta; serving
    #: clamps the expanded delta to it (see :func:`expand_translation`).
    max_delta_m: Optional[float] = None
    source: str = "default"

    def gripper_range(self, *keys) -> Optional[tuple]:
        """``(closed_raw, open_raw)`` for the first of ``keys`` (then
        ``"default"``) present in ``gripper_ratio_by_domain``; None when the
        checkpoint trained on raw gripper units. Raises when a mapping
        exists but names none of ``keys``: decoding a [0, 1] ratio as raw
        units would silently command the wrong gripper opening."""
        if not self.gripper_ratio_by_domain:
            return None
        for key in tuple(k for k in keys if k) + ("default",):
            pair = self.gripper_ratio_by_domain.get(key)
            if pair is not None:
                closed, opened = float(pair[0]), float(pair[1])
                if closed == opened:
                    raise ValueError(
                        f"gripper_ratio_by_domain[{key!r}] has closed_raw == open_raw"
                    )
                return (closed, opened)
        raise KeyError(
            "the checkpoint was trained on a [0,1] gripper opening ratio "
            f"(gripper_ratio_by_domain keys {sorted(self.gripper_ratio_by_domain)}), "
            f"but none of {list(keys)} / 'default' is declared -- set gripper_domain "
            "to the served robot's domain key"
        )


def _conventions_from_provenance(provenance, *, source: str) -> MotTargetConventions:
    provenance = provenance or {}
    frame = provenance.get("frame", "world")
    if frame not in TARGET_FRAME_CHOICES:
        raise ValueError(
            f"{source} names an unknown chunk-relative frame {frame!r}; expected one of "
            f"{TARGET_FRAME_CHOICES}"
        )
    ratio = provenance.get("gripper_ratio_by_domain")
    if ratio is not None:
        if not isinstance(ratio, Mapping) or not ratio:
            raise ValueError(
                f"{source}: gripper_ratio_by_domain must be a non-empty mapping"
            )
        for key, pair in ratio.items():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    f"{source}: gripper_ratio_by_domain[{key!r}] must be [closed_raw, open_raw]"
                )
        ratio = {str(k): (float(v[0]), float(v[1])) for k, v in ratio.items()}
    try:
        companding = resolve_companding(provenance.get("translation_companding"))
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if (
        companding["type"] != COMPANDING_NONE
        and provenance.get("target_space", TARGET_SPACE_CHUNK_RELATIVE)
        != TARGET_SPACE_CHUNK_RELATIVE
    ):
        raise ValueError(
            f"{source}: translation_companding only applies to chunk-relative "
            f"targets, not target_space={provenance.get('target_space')!r}"
        )
    try:
        step_scale = resolve_step_scale(provenance.get("translation_step_scale"))
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if (
        step_scale["type"] != STEP_SCALE_NONE
        and provenance.get("target_space", TARGET_SPACE_CHUNK_RELATIVE)
        != TARGET_SPACE_CHUNK_RELATIVE
    ):
        raise ValueError(
            f"{source}: translation_step_scale only applies to chunk-relative "
            f"targets, not target_space={provenance.get('target_space')!r}"
        )
    max_delta_m = provenance.get("max_delta_m")
    if max_delta_m is not None:
        max_delta_m = float(max_delta_m)
        if not max_delta_m > 0:
            raise ValueError(f"{source}: max_delta_m must be > 0, got {max_delta_m!r}")
    return MotTargetConventions(
        frame=str(frame),
        gripper_ratio_by_domain=ratio,
        translation_companding=companding,
        translation_step_scale=step_scale,
        max_delta_m=max_delta_m,
        source=source,
    )


def load_mot_target_conventions(
    checkpoint_path, *, external_stats_path=None
) -> MotTargetConventions:
    """The action-target conventions (``frame``, gripper ratio mapping) a
    checkpoint was trained under: from its embedded resolved stats when it
    has them, else from the external stats file's ``_provenance``, else the
    defaults (world frame, raw gripper units)."""
    external = None
    if external_stats_path and os.path.exists(external_stats_path):
        with open(external_stats_path) as handle:
            stats = json.load(handle)
        external = _conventions_from_provenance(
            stats.get("_provenance") if isinstance(stats, Mapping) else None,
            source=str(external_stats_path),
        )
    manifest_path = os.path.join(
        checkpoint_path or "", _CHECKPOINT_STATS_MANIFEST_FILENAME
    )
    if checkpoint_path and os.path.exists(manifest_path):
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        resolved_file = (
            manifest.get("resolved_stats_file")
            if isinstance(manifest, Mapping)
            else None
        )
        if resolved_file:
            resolved_path = os.path.join(checkpoint_path, resolved_file)
            with open(resolved_path) as handle:
                resolved = json.load(handle)
            embedded = _conventions_from_provenance(
                resolved.get("_provenance") if isinstance(resolved, Mapping) else None,
                source=resolved_path,
            )
            return _with_served_gripper_domains(embedded, external)
    return external if external is not None else MotTargetConventions()


def _with_served_gripper_domains(
    embedded: MotTargetConventions, external: Optional[MotTargetConventions]
) -> MotTargetConventions:
    """A checkpoint records the gripper mapping of the domains it TRAINED on and
    nothing else. The mapping itself is not a learned fact, though -- it is how
    one robot's raw gripper units turn into the [0, 1] opening the model speaks
    -- so a robot the checkpoint never saw brings its own, from the deployment's
    stats file (``normalization.path``). The checkpoint stays authoritative for
    every domain it does know: a disagreement there is refused, not merged."""
    if external is None or not external.gripper_ratio_by_domain:
        return embedded
    if not embedded.gripper_ratio_by_domain:
        # the checkpoint trained on raw gripper units: a served robot cannot
        # introduce a ratio mapping the model never learned
        return embedded
    merged = dict(embedded.gripper_ratio_by_domain)
    for key, pair in external.gripper_ratio_by_domain.items():
        known = merged.get(key)
        if known is None:
            merged[key] = pair
        elif tuple(known) != tuple(pair):
            raise ValueError(
                f"gripper_ratio_by_domain[{key!r}]: {embedded.source} says {known}, "
                f"{external.source} says {pair} -- the checkpoint's own table wins for "
                "a domain it trained on; fix the deployment's stats file"
            )
    return dataclasses.replace(embedded, gripper_ratio_by_domain=merged)


def _finite_vector(value, *, where: str) -> tuple:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{where} must be a non-empty list of numbers")
    out = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{where} contains NaN or Inf")
    return out


def _shared_scale_substitute(checkpoint_path, resolved_file, dataset_types):
    """The entry to read when the served ``dataset_type`` is not one the
    checkpoint embeds, or ``None`` when there is no honest substitute.

    Serving a checkpoint on a robot it never trained on is normally a bug, and
    the caller refuses it. It is NOT a bug for a SHARED-SCALE checkpoint: there
    "the statistics of domain X" is a domain-independent constant (one
    normalized unit is the same physical displacement everywhere -- that is the
    whole point of the shared scale), so there is nothing domain-specific left
    to get wrong in the action TARGET. This is verified, not trusted: the
    provenance must SAY shared_scale, and every embedded entry must in fact
    carry identical action statistics. The proprio half does not transfer and
    its consumer refuses the substituted result.
    """
    if not dataset_types:
        return None
    resolved_path = os.path.join(checkpoint_path, resolved_file)
    if not os.path.exists(resolved_path):
        return None
    with open(resolved_path) as handle:
        resolved = json.load(handle)
    if not isinstance(resolved, Mapping):
        return None
    if not (resolved.get("_provenance") or {}).get("shared_scale"):
        return None
    reference = None
    for name in dataset_types:
        entry = resolved.get(name)
        if not isinstance(entry, Mapping):
            return None
        pair = (entry.get("action_mean"), entry.get("action_std"))
        if reference is None:
            reference = pair
        elif pair != reference:
            # labelled shared-scale but the entries disagree: trust the numbers
            return None
    return dataset_types[0]


def load_checkpoint_mot_stats(
    checkpoint_path, *, dataset_type
) -> Optional[CheckpointMotStats]:
    """The checkpoint's embedded MoT statistics for ``dataset_type``, or
    ``None`` when the checkpoint carries none at all (no manifest file). A
    manifest that exists but cannot answer the question asked (the raw-copy
    manifest format, chunk-size disagreement between manifest and file,
    unlisted ``dataset_type``, malformed vectors) raises rather than
    falling back past it."""

    manifest_path = os.path.join(checkpoint_path, _CHECKPOINT_STATS_MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        return None
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, Mapping):
        raise TypeError(
            f"MoT chunk-relative stats manifest must be a mapping: {manifest_path}"
        )
    resolved_file = manifest.get("resolved_stats_file")
    if not resolved_file:
        if manifest.get("action_stats_file"):
            raise ValueError(
                f"{manifest_path!r} is a raw stats-file copy manifest "
                "('action_stats_file'); harrix reads the RESOLVED statistics wall_x "
                "embeds ('resolved_stats_file'). Re-save the checkpoint with current "
                "wall_x, or serve it with an explicit normalization.path."
            )
        raise ValueError(f"{manifest_path!r} carries no 'resolved_stats_file'")
    chunk_size = manifest.get("chunk_size")
    if chunk_size is None:
        raise ValueError(f"{manifest_path!r} carries no 'chunk_size'")
    dataset_types = tuple(manifest.get("dataset_types") or ())
    substituted_from = None
    if dataset_type not in dataset_types:
        substituted_from = _shared_scale_substitute(
            checkpoint_path, resolved_file, dataset_types
        )
        if substituted_from is None:
            raise KeyError(
                f"checkpoint {checkpoint_path!r} embeds chunk-relative stats for "
                f"dataset_types={sorted(dataset_types)}, not {dataset_type!r}"
            )
        dataset_type = substituted_from
    resolved_path = os.path.join(checkpoint_path, resolved_file)
    with open(resolved_path) as handle:
        resolved = json.load(handle)
    if not isinstance(resolved, Mapping):
        raise TypeError(f"resolved MoT stats file must be a mapping: {resolved_path}")
    provenance = resolved.get("_provenance") or {}
    file_chunk_size = provenance.get("chunk_size", chunk_size)
    if int(file_chunk_size) != int(chunk_size):
        raise ValueError(
            f"{resolved_path!r} was resolved at chunk_size={file_chunk_size} but "
            f"its manifest says chunk_size={chunk_size} -- corrupt embedding"
        )
    rotation_normalization = manifest.get(
        "rotation_normalization",
        provenance.get("rotation_normalization", ROTATION_NORMALIZATION_ZSCORE),
    )
    if rotation_normalization not in ROTATION_NORMALIZATION_CHOICES:
        raise ValueError(
            f"{manifest_path!r} names an unknown rotation_normalization "
            f"{rotation_normalization!r}; expected one of {ROTATION_NORMALIZATION_CHOICES}"
        )
    target_space = manifest.get(
        "target_space", provenance.get("target_space", TARGET_SPACE_CHUNK_RELATIVE)
    )
    if target_space not in TARGET_SPACE_CHOICES:
        raise ValueError(
            f"{manifest_path!r} names an unknown target_space {target_space!r}; "
            f"expected one of {TARGET_SPACE_CHOICES}"
        )
    file_target_space = provenance.get("target_space", target_space)
    if file_target_space != target_space:
        raise ValueError(
            f"{resolved_path!r} was resolved for target_space={file_target_space!r} "
            f"but its manifest says {target_space!r} -- corrupt embedding"
        )
    entry = resolved.get(dataset_type)
    if not isinstance(entry, Mapping):
        raise KeyError(
            f"{resolved_path!r} has no {dataset_type!r} entry although the "
            f"manifest lists it (has {sorted(k for k in resolved if not k.startswith('_'))})"
        )
    vectors = {
        key: _finite_vector(
            entry.get(key), where=f"{resolved_path!r}[{dataset_type!r}].{key}"
        )
        for key in _RESOLVED_VECTOR_KEYS
    }
    widths = {len(v) for v in vectors.values()}
    if len(widths) != 1:
        raise ValueError(
            f"{resolved_path!r}[{dataset_type!r}] vectors disagree on width: "
            f"{ {k: len(v) for k, v in vectors.items()} }"
        )
    conventions = _conventions_from_provenance(provenance, source=resolved_path)
    target_stream = manifest.get("target_stream", "follower")
    stream_contract = manifest.get("master_follower")
    if (
        target_stream not in ("master", "follower")
        or target_stream != provenance.get("target_stream", "follower")
        or stream_contract != provenance.get("master_follower")
    ):
        raise ValueError(f"{manifest_path}: target stream / lag provenance mismatch")
    if target_stream == "master" and (
        not isinstance(stream_contract, dict)
        or stream_contract.get("convention") != "aligned_master[t]=master[t-lag]"
        or not stream_contract.get("episode_types")
    ):
        raise ValueError(
            f"{manifest_path}: master targets require an explicit lag contract"
        )
    return CheckpointMotStats(
        chunk_size=int(chunk_size),
        dataset_types=dataset_types,
        substituted_from=substituted_from,
        rotation_normalization=str(rotation_normalization),
        action_keys=tuple(provenance.get("action_keys") or ()),
        proprio_keys=tuple(provenance.get("proprio_keys") or ()),
        target_space=str(target_space),
        target_stream=target_stream,
        master_follower=stream_contract,
        frame=conventions.frame,
        gripper_ratio_by_domain=conventions.gripper_ratio_by_domain,
        translation_companding=conventions.translation_companding,
        translation_step_scale=conventions.translation_step_scale,
        **vectors,
    )


class ChunkRelativeActionNormalizer(nn.Module):
    """``unnormalize_data(x) = x * std + mean`` over the flat 20D action."""

    def __init__(self, mean, std):
        super().__init__()
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        if mean_t.shape != std_t.shape or mean_t.ndim != 1:
            raise ValueError(
                f"normalizer mean/std must be 1D and same shape; got "
                f"{tuple(mean_t.shape)} / {tuple(std_t.shape)}"
            )
        if not torch.isfinite(mean_t).all() or not torch.isfinite(std_t).all():
            raise ValueError("normalizer contains NaN or Inf")
        if torch.any(std_t <= 0):
            raise ValueError("normalizer std must be positive")
        self.mean = nn.Parameter(mean_t, requires_grad=False)
        self.std = nn.Parameter(std_t, requires_grad=False)

    @classmethod
    def from_stats_file(
        cls,
        path,
        *,
        chunk_size,
        dataset_type="default",
        rotation_normalization=ROTATION_NORMALIZATION_ZSCORE,
    ):
        """Load ``(mean, std)`` from a chunk-relative action stats JSON file.

        Fails closed on a chunk-size mismatch, mirroring
        ``chunk_relative_action.load_chunk_relative_action_stats``: the
        anchor distance IS the chunk size, so statistics computed at another
        one describe a different quantity, not merely a rescaled one.

        ``rotation_normalization`` (default :data:`ROTATION_NORMALIZATION_
        ZSCORE`) is cross-checked against the stats file's own
        ``_provenance.rotation_normalization`` LABEL (missing == ``zscore``)
        and raises on a mismatch, mirroring ``chunk_relative_action.
        load_chunk_relative_action_stats``'s identical check: both
        conventions need the identical ``(mean, std)`` shape, so the file's
        numbers alone cannot tell you which convention it is meant to be
        consumed under -- only this label can, which is why a mismatch must
        fail loudly rather than silently pick one. When the requested
        convention is :data:`ROTATION_NORMALIZATION_IDENTITY_CENTERED`, the
        loaded ``(mean, std)`` is additionally transformed via
        :func:`_apply_identity_centered_rotation_convention` before the
        normalizer is built.
        """

        if rotation_normalization not in ROTATION_NORMALIZATION_CHOICES:
            raise ValueError(
                f"rotation_normalization must be one of "
                f"{ROTATION_NORMALIZATION_CHOICES}, got {rotation_normalization!r}"
            )
        with open(path) as handle:
            stats = json.load(handle)
        if not isinstance(stats, Mapping):
            raise TypeError(
                f"chunk-relative action stats file must be a mapping: {path}"
            )
        provenance = stats.get("_provenance") or {}
        stats_chunk_size = provenance.get("chunk_size")
        if stats_chunk_size is None:
            raise ValueError(
                f"chunk-relative action stats file {path!r} carries no "
                "'_provenance.chunk_size'"
            )
        if int(stats_chunk_size) != int(chunk_size):
            raise ValueError(
                f"chunk-relative action stats file {path!r} was computed at "
                f"chunk_size={stats_chunk_size} but chunk_size={chunk_size} was "
                "requested -- the anchor distance is the chunk size, so the "
                "statistics do not transfer"
            )
        stats_rotation_normalization = provenance.get(
            "rotation_normalization", ROTATION_NORMALIZATION_ZSCORE
        )
        if stats_rotation_normalization != rotation_normalization:
            raise ValueError(
                f"chunk-relative action stats file {path!r} is labeled "
                f"rotation_normalization={stats_rotation_normalization!r} but "
                f"rotation_normalization={rotation_normalization!r} was requested "
                "-- a file registered for one convention must not be consumed "
                "under the other: the two produce numerically identical "
                "(mean, std) shapes and are otherwise indistinguishable, so "
                "this would silently apply the wrong rotation-block transform "
                "with no other error. Relabel the file's "
                "'_provenance.rotation_normalization' or fix the caller to "
                "match."
            )
        if dataset_type not in stats:
            raise KeyError(
                f"chunk-relative action stats file {path!r} has no "
                f"{dataset_type!r} entry (has "
                f"{sorted(k for k in stats if not k.startswith('_'))})"
            )
        entry = stats[dataset_type]
        means, stds = [], []
        for key, dim in zip(STATS_FILE_KEYS, _KEY_DIMS):
            if key not in entry:
                raise KeyError(
                    f"chunk-relative action stats file {path!r} "
                    f"(dataset_type={dataset_type!r}) is missing key {key!r}"
                )
            mean, std = entry[key]["mean"], entry[key]["std"]
            if len(mean) != dim or len(std) != dim:
                raise ValueError(
                    f"chunk-relative action stats key {key!r} has wrong width: "
                    f"expected {dim}, got mean={len(mean)} std={len(std)}"
                )
            means.extend(float(v) for v in mean)
            stds.extend(float(v) for v in std)
        if rotation_normalization == ROTATION_NORMALIZATION_IDENTITY_CENTERED:
            means, stds = _apply_identity_centered_rotation_convention(means, stds)
        return cls(means, stds)

    @classmethod
    def from_checkpoint_stats(
        cls,
        checkpoint_path,
        *,
        chunk_size,
        dataset_type,
        rotation_normalization=None,
    ):
        """``(mean, std)`` from a checkpoint's own embedded, RESOLVED MoT
        stats (``load_checkpoint_mot_stats``), if present.

        Returns ``None`` -- not an error -- when the checkpoint carries no
        manifest at all; the caller (``resolve``) decides whether an
        external stats file is required then. A manifest that IS present is
        trusted: a chunk-size mismatch raises the same as ``from_stats_file``
        does for an external file. ``rotation_normalization`` is optional
        and only a CONFIRMATION: the convention is a fact recorded in the
        checkpoint (its numbers already have it applied); a caller naming a
        different one is refused rather than second-guessed.
        """
        stats = load_checkpoint_mot_stats(checkpoint_path, dataset_type=dataset_type)
        if stats is None:
            return None
        if int(stats.chunk_size) != int(chunk_size):
            raise ValueError(
                f"checkpoint {checkpoint_path!r} embeds chunk-relative stats computed "
                f"at chunk_size={stats.chunk_size} but chunk_size={chunk_size} was "
                "requested -- the anchor distance is the chunk size, so the statistics "
                "do not transfer"
            )
        if (
            rotation_normalization is not None
            and rotation_normalization != stats.rotation_normalization
        ):
            raise ValueError(
                f"checkpoint {checkpoint_path!r} was trained under "
                f"rotation_normalization={stats.rotation_normalization!r}; the "
                f"deployment names {rotation_normalization!r}. The convention is a "
                "checkpoint fact -- drop the deployment's rotation_normalization or "
                "set it to the checkpoint's value."
            )
        return cls(stats.action_mean, stats.action_std)

    def agrees_with(self, other, *, atol: float = 1e-6) -> bool:
        """Whether two normalizers describe numerically the same
        ``(mean, std)`` -- used by ``resolve`` to fail closed when
        checkpoint-embedded stats and an explicitly supplied external stats
        file disagree, instead of silently trusting one over the other."""

        return (
            isinstance(other, ChunkRelativeActionNormalizer)
            and self.mean.shape == other.mean.shape
            and torch.allclose(self.mean, other.mean, atol=atol)
            and torch.allclose(self.std, other.std, atol=atol)
        )

    @classmethod
    def resolve(
        cls,
        *,
        checkpoint_path,
        chunk_size,
        dataset_type,
        external_stats_path=None,
        rotation_normalization=None,
    ) -> "ChunkRelativeActionNormalizer":
        """The full statistics-source contract (see this module's own
        docstring): checkpoint-embedded stats are authoritative when
        present, ``external_stats_path`` is the fallback for a checkpoint
        without them, and the two must agree when both are given.
        ``rotation_normalization``:
        with embedded stats, an optional confirmation of the checkpoint's
        own convention (mismatch raises); without them, the convention the
        external file must be labeled for (``None`` -> ``"zscore"``)."""

        embedded_stats = load_checkpoint_mot_stats(
            checkpoint_path, dataset_type=dataset_type
        )
        embedded = cls.from_checkpoint_stats(
            checkpoint_path,
            chunk_size=chunk_size,
            dataset_type=dataset_type,
            rotation_normalization=rotation_normalization,
        )
        convention = (
            embedded_stats.rotation_normalization
            if embedded_stats is not None
            else (rotation_normalization or ROTATION_NORMALIZATION_ZSCORE)
        )
        if external_stats_path is None:
            if embedded is None:
                raise ValueError(
                    f"checkpoint {checkpoint_path!r} carries no embedded MoT "
                    "chunk-relative stats (predates wall_x's checkpoint_io embedding) "
                    "and no external stats file was given (normalization_path / "
                    "deployment.normalization.path)"
                )
            return embedded
        external = cls.from_stats_file(
            external_stats_path,
            chunk_size=chunk_size,
            dataset_type=dataset_type,
            rotation_normalization=convention,
        )
        if embedded is None:
            return external
        if not embedded.agrees_with(external):
            raise ValueError(
                f"checkpoint {checkpoint_path!r}'s embedded MoT chunk-relative stats "
                f"disagree with the external stats file {external_stats_path!r} for "
                f"dataset_type={dataset_type!r} -- refusing to silently pick one"
            )
        return embedded

    def unnormalize_data(self, values, dataset_names=None):
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(values, dtype=torch.float32)
        if values.shape[-1] != self.mean.shape[-1]:
            raise ValueError(
                f"normalizer expected last dim {self.mean.shape[-1]}, got "
                f"{values.shape[-1]}"
            )
        return values.to(dtype=self.mean.dtype) * self.std + self.mean


#: ``ABS_PROPRIO_OBS_KEYS`` order (wall_x's ``chunk_relative_action.
#: ABS_PROPRIO_OBS_KEYS`` / ``x2robot_dataset_v2.processors.action.
#: chunk_relative_ee20_action_processor.ABS_PROPRIO_OBS_KEYS``): the
#: chunk-start proprio CONDITIONING quantity -- an absolute pose, not a
#: delta, and a model INPUT rather than a loss target, so a different
#: quantity than ``STATS_FILE_KEYS`` above even when both live in the SAME
#: stats file (a recipe's ``action_stats_path`` and ``proprio_stats_path``
#: may name the identical file).
#: Same ``follow_``-prefix reconciliation as ``STATS_FILE_KEYS`` (wall_x's
#: file keeps it, harrix's obs_action_keys drop it -- see ``spec.py``'s
#: ``OBS_ACTION_KEYS``, which matches this tuple order/width element for
#: element once the prefix is stripped).
PROPRIO_STATS_FILE_KEYS = (
    "follow_left_ee_cartesian_pos",
    "follow_left_ee_rotation_6D",
    "follow_left_gripper",
    "follow_right_ee_cartesian_pos",
    "follow_right_ee_rotation_6D",
    "follow_right_gripper",
)


class AbsProprioZScoreNormalizer(nn.Module):
    """``normalize_data(x) = (x - mean) / std`` (and its inverse) over the
    flat 20D absolute chunk-start proprio wall_x's ``mot_proprio_encoder``
    conditions on -- the same quantity ``x2robot_dataset_v2.processors.
    action.chunk_relative_action.load_abs_proprio_zscore_stats`` reads (see
    that loader's own docstring for why this is a different quantity than
    ``ChunkRelativeActionNormalizer``'s action-TARGET delta).

    Unlike ``ChunkRelativeActionNormalizer``, ``from_stats_file`` takes no
    ``chunk_size`` -- the absolute proprio anchor's statistics do not
    depend on the chunk size (mirrors ``load_abs_proprio_zscore_stats``'s
    own signature, which has no ``chunk_size`` argument either; only the
    action-TARGET delta is chunk-size-scoped, per that module's own
    docstring). ``from_checkpoint_stats``/``resolve`` read the
    ``proprio_mean``/``proprio_std`` half of the checkpoint's embedded
    RESOLVED statistics (``load_checkpoint_mot_stats``) with the same
    embedded-first, external-must-agree contract as
    ``ChunkRelativeActionNormalizer.resolve``. Whether a ``None`` result is
    a problem is ``engines/wallx.py``'s call: a checkpoint with a trained
    ``mot_proprio_encoder`` and no statistics to feed it is an error there.
    """

    def __init__(self, mean, std):
        super().__init__()
        mean_t = torch.as_tensor(mean, dtype=torch.float32)
        std_t = torch.as_tensor(std, dtype=torch.float32)
        if mean_t.shape != std_t.shape or mean_t.ndim != 1:
            raise ValueError(
                f"normalizer mean/std must be 1D and same shape; got "
                f"{tuple(mean_t.shape)} / {tuple(std_t.shape)}"
            )
        if not torch.isfinite(mean_t).all() or not torch.isfinite(std_t).all():
            raise ValueError("normalizer contains NaN or Inf")
        if torch.any(std_t <= 0):
            raise ValueError("normalizer std must be positive")
        self.mean = nn.Parameter(mean_t, requires_grad=False)
        self.std = nn.Parameter(std_t, requires_grad=False)

    @classmethod
    def from_stats_file(cls, path, *, dataset_type="default"):
        """Load ``(mean, std)`` (``PROPRIO_STATS_FILE_KEYS`` order) for one
        ``dataset_type`` from a chunk-relative stats JSON file -- the SAME
        file format ``ChunkRelativeActionNormalizer.from_stats_file`` reads
        (see that method's own docstring for the format contract); this
        reads the absolute (no ``_relative`` suffix) keys instead of the
        delta ones.
        """

        with open(path) as handle:
            stats = json.load(handle)
        if not isinstance(stats, Mapping):
            raise TypeError(f"abs-proprio z-score stats file must be a mapping: {path}")
        if dataset_type not in stats:
            raise KeyError(
                f"abs-proprio z-score stats file {path!r} has no "
                f"{dataset_type!r} entry (has "
                f"{sorted(k for k in stats if not k.startswith('_'))})"
            )
        entry = stats[dataset_type]
        means, stds = [], []
        entry = entry.get("_proprio", entry)
        for key, dim in zip(PROPRIO_STATS_FILE_KEYS, _KEY_DIMS):
            if key not in entry:
                raise KeyError(
                    f"abs-proprio z-score stats file {path!r} "
                    f"(dataset_type={dataset_type!r}) is missing key {key!r}"
                )
            mean, std = entry[key]["mean"], entry[key]["std"]
            if len(mean) != dim or len(std) != dim:
                raise ValueError(
                    f"abs-proprio z-score stats key {key!r} has wrong width: "
                    f"expected {dim}, got mean={len(mean)} std={len(std)}"
                )
            means.extend(float(v) for v in mean)
            stds.extend(float(v) for v in std)
        return cls(means, stds)

    @classmethod
    def from_stats_file_if_present(cls, path, *, dataset_type="default"):
        """Best-effort counterpart to ``from_stats_file``: returns ``None``
        (not an error) when this dataset_type's entry does not carry the
        absolute proprio keys (a stats file without proprio statistics is
        an ordinary case) -- unlike ``from_stats_file``, which is an
        explicit ask for THIS exact statistics source and fail-closes on
        absence, this is `spec.py`'s own resolution call, which cannot
        know whether the checkpoint even has a ``mot_proprio_encoder`` to
        condition (a wall_x-only fact spec.py does not load -- see this
        class's own docstring). A malformed file (missing/non-mapping
        dataset_type entry) surfaces as ``None`` here too: spec.py's caller
        (``engines/wallx.py``) is the one place that knows whether this
        was actually required, and raises its own clear error there if so.
        """

        with open(path) as handle:
            stats = json.load(handle)
        if not isinstance(stats, Mapping) or dataset_type not in stats:
            return None
        entry = stats[dataset_type]
        if isinstance(entry, Mapping):
            entry = entry.get("_proprio", entry)
        if not isinstance(entry, Mapping) or not all(
            key in entry for key in PROPRIO_STATS_FILE_KEYS
        ):
            return None
        return cls.from_stats_file(path, dataset_type=dataset_type)

    @classmethod
    def from_checkpoint_stats(cls, checkpoint_path, *, dataset_type):
        """``(mean, std)`` from the checkpoint's embedded RESOLVED stats
        (``proprio_mean``/``proprio_std``), or ``None`` when the checkpoint
        carries no manifest at all."""

        stats = load_checkpoint_mot_stats(checkpoint_path, dataset_type=dataset_type)
        if stats is None:
            return None
        if stats.substituted_from is not None:
            # The action target transfers across a shared scale; an ABSOLUTE
            # pose does not -- every robot's base frame has its own centre.
            # Fall through to the external stats file, which knows this robot.
            return None
        return cls(stats.proprio_mean, stats.proprio_std)

    def agrees_with(self, other, *, atol: float = 1e-6) -> bool:
        return (
            isinstance(other, AbsProprioZScoreNormalizer)
            and self.mean.shape == other.mean.shape
            and torch.allclose(self.mean, other.mean, atol=atol)
            and torch.allclose(self.std, other.std, atol=atol)
        )

    @classmethod
    def resolve(cls, *, checkpoint_path, dataset_type, external_stats_path=None):
        """Embedded stats when the checkpoint carries them (an external file,
        if also given, must agree); else the external file's proprio keys if
        it has them; else ``None``."""

        embedded = cls.from_checkpoint_stats(checkpoint_path, dataset_type=dataset_type)
        external = (
            cls.from_stats_file_if_present(
                external_stats_path, dataset_type=dataset_type
            )
            if external_stats_path is not None
            else None
        )
        if embedded is None:
            return external
        if external is not None and not embedded.agrees_with(external):
            raise ValueError(
                f"checkpoint {checkpoint_path!r}'s embedded chunk-start proprio stats "
                f"disagree with the external stats file {external_stats_path!r} for "
                f"dataset_type={dataset_type!r} -- refusing to silently pick one"
            )
        return embedded

    def normalize_data(self, values):
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(values, dtype=torch.float32)
        if values.shape[-1] != self.mean.shape[-1]:
            raise ValueError(
                f"normalizer expected last dim {self.mean.shape[-1]}, got "
                f"{values.shape[-1]}"
            )
        return (values.to(dtype=self.mean.dtype) - self.mean) / self.std

    def unnormalize_data(self, values):
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(values, dtype=torch.float32)
        if values.shape[-1] != self.mean.shape[-1]:
            raise ValueError(
                f"normalizer expected last dim {self.mean.shape[-1]}, got "
                f"{values.shape[-1]}"
            )
        return values.to(dtype=self.mean.dtype) * self.std + self.mean


__all__ = [
    "AbsProprioZScoreNormalizer",
    "CheckpointMotStats",
    "ChunkRelativeActionNormalizer",
    "load_checkpoint_mot_stats",
    "IDENTITY_ROTATION_6D",
    "PROPRIO_STATS_FILE_KEYS",
    "ROTATION_NORMALIZATION_CHOICES",
    "ROTATION_NORMALIZATION_IDENTITY_CENTERED",
    "ROTATION_NORMALIZATION_ZSCORE",
    "STATS_FILE_KEYS",
    "TARGET_SPACE_ABSOLUTE",
    "TARGET_SPACE_CHOICES",
    "TARGET_SPACE_CHUNK_RELATIVE",
]
