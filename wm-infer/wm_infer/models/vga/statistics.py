from __future__ import annotations
import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Optional
import torch
import torch.nn as nn


ROTATION_NORMALIZATION_ZSCORE = "zscore"


ROTATION_NORMALIZATION_IDENTITY_CENTERED = "identity_centered_scalar"


ROTATION_NORMALIZATION_CHOICES = (
    ROTATION_NORMALIZATION_ZSCORE,
    ROTATION_NORMALIZATION_IDENTITY_CENTERED,
)


COMPANDING_NONE = "none"


COMPANDING_RADIAL_ASINH = "radial_asinh"


COMPANDING_CHOICES = (COMPANDING_NONE, COMPANDING_RADIAL_ASINH)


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
    A no-op for ``{"type": "none"}``, which is every checkpoint predating this contract.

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


TARGET_SPACE_CHUNK_RELATIVE = "chunk_relative"


TARGET_SPACE_ABSOLUTE = "absolute"


TARGET_SPACE_CHOICES = (TARGET_SPACE_CHUNK_RELATIVE, TARGET_SPACE_ABSOLUTE)


_CHECKPOINT_STATS_MANIFEST_FILENAME = "mot_chunk_relative_stats_manifest.json"


_RESOLVED_VECTOR_KEYS = ("action_mean", "action_std", "proprio_mean", "proprio_std")
# Only this original 270k manifest has a verified, unmarked default at index zero.
_TEACHER_270K_MANIFEST_SHA256 = "2ef046ebdd73bbe2b2bec5a5e02e41e281ebbb21f851c447bbec3a376d0a649e"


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
    max_delta_m: Optional[float] = None
    #: Chunk-relative deltas use the source axes ("world") or chunk-start end-effector axes ("body").
    frame: str = "world"
    #: Maps raw gripper units to the training opening ratio [0, 1]. None keeps raw units.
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
    dataset_type: Optional[str] = None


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
    #: predating this contract.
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


def _default_dataset_type(manifest, dataset_types):
    default = manifest.get("default_dataset_type")
    if default is not None:
        if default not in dataset_types:
            raise ValueError(f"default_dataset_type {default!r} is missing from dataset_types={dataset_types}")
        return default
    if len(dataset_types) == 1:
        return dataset_types[0]
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() == _TEACHER_270K_MANIFEST_SHA256:
        return dataset_types[0]
    raise ValueError(f"checkpoint has no default_dataset_type. Select --dataset-type from {dataset_types}")


def load_checkpoint_mot_stats(
    checkpoint_path, *, dataset_type=None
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
                f"{manifest_path!r} lists raw statistics in 'action_stats_file'. "
                "Supply a VGA checkpoint with 'resolved_stats_file' in its manifest "
                "and the referenced statistics file in the checkpoint directory."
            )
        raise ValueError(f"{manifest_path!r} carries no 'resolved_stats_file'")
    chunk_size = manifest.get("chunk_size")
    if chunk_size is None:
        raise ValueError(f"{manifest_path!r} carries no 'chunk_size'")
    dataset_types = tuple(manifest.get("dataset_types") or ())
    if dataset_type is None:
        dataset_type = _default_dataset_type(manifest, dataset_types)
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
        dataset_type=dataset_type,
        substituted_from=substituted_from,
        rotation_normalization=str(rotation_normalization),
        action_keys=tuple(provenance.get("action_keys") or ()),
        proprio_keys=tuple(provenance.get("proprio_keys") or ()),
        target_space=str(target_space),
        target_stream=target_stream,
        master_follower=stream_contract,
        max_delta_m=conventions.max_delta_m,
        frame=conventions.frame,
        gripper_ratio_by_domain=conventions.gripper_ratio_by_domain,
        translation_companding=conventions.translation_companding,
        translation_step_scale=conventions.translation_step_scale,
        **vectors,
    )


class ZScoreNormalizer(nn.Module):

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

    def unnormalize_data(self, values):
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(values, dtype=torch.float32)
        if values.shape[-1] != self.mean.shape[-1]:
            raise ValueError(
                f"normalizer expected last dim {self.mean.shape[-1]}, got "
                f"{values.shape[-1]}"
            )
        return values.to(dtype=self.mean.dtype) * self.std + self.mean


    def normalize_data(self, values):
        if not isinstance(values, torch.Tensor):
            values = torch.as_tensor(values, dtype=torch.float32)
        if values.shape[-1] != self.mean.shape[-1]:
            raise ValueError(
                f"normalizer expected last dim {self.mean.shape[-1]}, got "
                f"{values.shape[-1]}"
            )
        return (values.to(dtype=self.mean.dtype) - self.mean) / self.std

