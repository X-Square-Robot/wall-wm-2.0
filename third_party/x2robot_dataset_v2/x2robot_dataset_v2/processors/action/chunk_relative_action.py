"""Chunk-relative action targets for MoT chunk-AR training.

``x2robot_dataset_v2``'s own ``*_relative`` predict keys are anchored on the
window's t0 start, but each MoT action chunk is conditioned on (and, at
serving, executed from) its OWN start state -- so the training target must be
re-anchored per chunk. This module owns that math, its statistics file
format, and the loaders.

**Layout.** Which dims are position deltas (re-anchored by subtraction),
which are ``rotation_6d`` deltas (re-anchored on SO(3)) and which pass
through untouched (grippers, ...) is a :class:`ChunkRelativeLayout` derived
from what a recipe already declares -- ``predict_action_keys`` (order and
dims), ``obs_action_keys`` and ``rotation_keys`` -- via
:func:`layout_from_action_keys`. Every function below takes an optional
``layout``; ``None`` means :data:`EE20_LAYOUT`, the 20D dual-arm EE layout
(``[left_pos(3), left_rot6d(6), left_grip(1), right_pos(3), right_rot6d(6),
right_grip(1)]``). The EE20 constants (``CHUNK_RELATIVE_PREDICT_KEYS``,
``ABS_PROPRIO_OBS_KEYS``, ``_ACTION_DIM``, ...) are aliases of that layout.

**Statistics.** Per-chunk-size by construction (the anchor distance IS the
chunk size), so the file records ``_provenance.chunk_size`` and
:func:`load_chunk_relative_action_stats` refuses a mismatched one. Lookup
routes through :class:`x2robot_dataset_v2.common.normalizer.ZScoreNormalizer`
(``strict_stats=True``) keyed by the real ``dataset_type``
(``episode.episode_type``) with no default key and no silent fallback --
``wall_x/model/core/action/normalizer.py::resolve_normalizer_dataset_names``'s
convention: a silent fallback can apply the wrong action scale without
failing loudly. One file carries both halves under the same ``dataset_type``:
the chunk-relative action-TARGET statistics under the (relative) predict
keys and the absolute chunk-start proprio CONDITIONING statistics under the
obs keys; :func:`compute_chunk_relative_action_stats` writes both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from x2robot_dataset_v2.common.normalizer import ZScoreNormalizer
from x2robot_dataset_v2.processors.action.rotation import (
    RotationConverter,
    compute_relative_rotation_6d,
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

SLOT_POS_DELTA = "pos_delta"
SLOT_ROT6D_DELTA = "rot6d_delta"
SLOT_PASSTHROUGH = "passthrough"
_RELATIVE_SUFFIX = "_relative"
_ROT6D_DIM = 6

#: Frame in which chunk-relative deltas are expressed (the action-target
#: convention; stamped into the stats file's ``_provenance.frame`` and
#: cross-checked at load time, like ``rotation_normalization``).
#:
#: ``"world"`` (default): ``dp = p_t - p_a`` in the source's own axes
#: and ``dR = R_t @ R_a^T`` (a world-frame rotation delta). Its meaning
#: depends on how each source defines its axes (base frame for x2 real
#: robots / open data, the first-frame gripper frame for UMI).
#:
#: ``"body"``: ``dp = R_a^T (p_t - p_a)`` and ``dR = R_a^T @ R_t`` -- the
#: delta seen from the chunk-start end-effector frame. Invariant to any
#: rigid transform of the source's axes, so it means the same thing on
#: every embodiment ("move 1 cm along the gripper's own x"). Requires each
#: position slot to have a rotation slot of the same arm
#: (``ChunkRelativeLayout.arm_pairs``).
FRAME_WORLD = "world"
FRAME_BODY = "body"
FRAME_CHOICES: Tuple[str, str] = (FRAME_WORLD, FRAME_BODY)

#: ``chunk_relative_targets.normalization`` -- how the stats file's per-channel
#: (mean, std) were derived. ``"zscore"``: sample mean / standard deviation.
#: ``"q01_q99"``: the VLA normalizer's quantile min-max, expressed through the
#: SAME (mean, std) interface: ``mean = (q01 + q99) / 2``, ``std = (q99 - q01)
#: / 2`` so that ``(x - mean) / std == (x - q01) / (q99 - q01) * 2 - 1`` --
#: the bulk of the data lands in [-1, 1] and outliers no longer inflate the
#: scale. Consumers (processor, checkpoint embedding, serving) are unchanged;
#: the file's ``_provenance.normalization`` label is checked fail-closed.
NORMALIZATION_ZSCORE = "zscore"
NORMALIZATION_Q01_Q99 = "q01_q99"
NORMALIZATION_CHOICES: Tuple[str, str] = (NORMALIZATION_ZSCORE, NORMALIZATION_Q01_Q99)
#: Per-channel reservoir size the stats accumulator keeps for the quantiles.
STATS_RESERVOIR_ROWS = 400_000


@dataclass(frozen=True)
class LayoutSlot:
    """One declared predict key's span ``[start, stop)`` in the flat action
    vector and how chunk-relative re-anchoring treats it."""

    key: str
    kind: str
    start: int
    stop: int

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class ChunkRelativeLayout:
    """Flat action-vector layout for chunk-relative re-anchoring.

    ``predict_keys`` (relative targets, in vector order) and ``obs_keys`` (the
    absolute state keys, same order and dims -- the anchor of each delta) are
    what a stats file must cover; ``slots`` is the per-key math. Build one
    with :func:`layout_from_action_keys`.
    """

    predict_keys: Tuple[str, ...]
    predict_key_dims: Tuple[int, ...]
    obs_keys: Tuple[str, ...]
    slots: Tuple[LayoutSlot, ...]
    #: ``(pos_slot_index, rot_slot_index)`` per arm -- which rotation delta
    #: anchors which position delta under :data:`FRAME_BODY`.
    arm_pairs: Tuple[Tuple[int, int], ...] = ()

    @property
    def action_dim(self) -> int:
        return int(sum(self.predict_key_dims))

    @property
    def key_dims(self) -> Dict[str, int]:
        return dict(zip(self.predict_keys, self.predict_key_dims))

    @property
    def obs_key_dims(self) -> Dict[str, int]:
        return dict(zip(self.obs_keys, self.predict_key_dims))

    @property
    def rotation_slots(self) -> Tuple[LayoutSlot, ...]:
        return tuple(s for s in self.slots if s.kind == SLOT_ROT6D_DELTA)


def layout_from_action_keys(
    predict_action_keys: Mapping[str, int],
    obs_action_keys: Mapping[str, int],
    rotation_keys: Iterable[str],
) -> ChunkRelativeLayout:
    """Derive the layout from a recipe's declared action keys.

    - a predict key listed in ``rotation_keys`` is a ``rotation_6d`` delta
      (must be 6 wide and named ``*_relative``);
    - any other ``*_relative`` predict key is a position-style delta
      (re-anchored by plain subtraction);
    - everything else passes through (grippers, ...).

    ``obs_action_keys`` must mirror ``predict_action_keys`` with the
    ``_relative`` suffix stripped -- same order, same dims -- because the
    absolute state vector and the delta vector share one layout.
    """
    rotation = set(rotation_keys or ())
    slots: List[LayoutSlot] = []
    expected_obs: List[Tuple[str, int]] = []
    offset = 0
    for key, dim in predict_action_keys.items():
        dim = int(dim)
        if dim <= 0:
            raise ValueError(
                f"predict_action_keys[{key!r}] must be positive, got {dim}"
            )
        is_relative = key.endswith(_RELATIVE_SUFFIX)
        if key in rotation:
            if not is_relative:
                raise ValueError(
                    f"predict key {key!r} is in rotation_keys but is not a "
                    f"'*{_RELATIVE_SUFFIX}' delta -- chunk-relative training "
                    "re-anchors rotation deltas, so an absolute rotation "
                    "target has no meaning here."
                )
            if dim != _ROT6D_DIM:
                raise ValueError(
                    f"rotation predict key {key!r} must be rotation_6d "
                    f"({_ROT6D_DIM} wide) for chunk-relative re-anchoring, got {dim}."
                )
            kind = SLOT_ROT6D_DELTA
        elif is_relative:
            kind = SLOT_POS_DELTA
        else:
            kind = SLOT_PASSTHROUGH
        slots.append(LayoutSlot(key=key, kind=kind, start=offset, stop=offset + dim))
        expected_obs.append(
            (key[: -len(_RELATIVE_SUFFIX)] if is_relative else key, dim)
        )
        offset += dim
    if not slots:
        raise ValueError("predict_action_keys must not be empty")
    configured_obs = [(key, int(dim)) for key, dim in obs_action_keys.items()]
    if configured_obs != expected_obs:
        raise ValueError(
            "chunk-relative re-anchoring requires obs_action_keys to mirror "
            f"predict_action_keys (same order/dims, '{_RELATIVE_SUFFIX}' "
            f"suffix stripped): expected {expected_obs}, got {configured_obs}."
        )
    return ChunkRelativeLayout(
        predict_keys=tuple(s.key for s in slots),
        predict_key_dims=tuple(s.stop - s.start for s in slots),
        obs_keys=tuple(key for key, _ in expected_obs),
        slots=tuple(slots),
        arm_pairs=_derive_arm_pairs(slots),
    )


def _arm_prefix(key: str) -> Optional[str]:
    """``follow_left_ee_cartesian_pos_relative`` / ``follow_left_ee_rotation_6D_relative``
    -> ``follow_left``; None for keys outside that naming."""
    for suffix in (
        "_ee_cartesian_pos_relative",
        "_ee_rotation_6D_relative",
        "_position_relative",
        "_rotation_relative",
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


def _derive_arm_pairs(slots: Sequence[LayoutSlot]) -> Tuple[Tuple[int, int], ...]:
    """Pair every position-delta slot with the rotation-delta slot of the same
    arm (same key prefix). A layout with exactly one of each is paired
    regardless of naming. Unpaired position slots are allowed here and
    rejected only when a body-frame delta is requested."""
    pos = [(i, s) for i, s in enumerate(slots) if s.kind == SLOT_POS_DELTA]
    rot = [(i, s) for i, s in enumerate(slots) if s.kind == SLOT_ROT6D_DELTA]
    if len(pos) == 1 and len(rot) == 1:
        return ((pos[0][0], rot[0][0]),)
    by_prefix = {}
    for i, slot in rot:
        prefix = _arm_prefix(slot.key)
        if prefix is not None:
            by_prefix[prefix] = i
    pairs = []
    for i, slot in pos:
        prefix = _arm_prefix(slot.key)
        if prefix is not None and prefix in by_prefix:
            pairs.append((i, by_prefix[prefix]))
    return tuple(pairs)


#: The 20D dual-arm EE layout (the default layout).
EE20_LAYOUT: ChunkRelativeLayout = layout_from_action_keys(
    {
        "follow_left_ee_cartesian_pos_relative": 3,
        "follow_left_ee_rotation_6D_relative": 6,
        "follow_left_gripper": 1,
        "follow_right_ee_cartesian_pos_relative": 3,
        "follow_right_ee_rotation_6D_relative": 6,
        "follow_right_gripper": 1,
    },
    {
        "follow_left_ee_cartesian_pos": 3,
        "follow_left_ee_rotation_6D": 6,
        "follow_left_gripper": 1,
        "follow_right_ee_cartesian_pos": 3,
        "follow_right_ee_rotation_6D": 6,
        "follow_right_gripper": 1,
    },
    (
        "follow_left_ee_rotation_6D_relative",
        "follow_right_ee_rotation_6D_relative",
    ),
)

# EE20 names -- all views of EE20_LAYOUT.
CHUNK_RELATIVE_PREDICT_KEYS: Tuple[str, ...] = EE20_LAYOUT.predict_keys
CHUNK_RELATIVE_PREDICT_KEY_DIMS: Tuple[Tuple[str, int], ...] = tuple(
    zip(EE20_LAYOUT.predict_keys, EE20_LAYOUT.predict_key_dims)
)
ABS_PROPRIO_OBS_KEYS: Tuple[str, ...] = EE20_LAYOUT.obs_keys
_ACTION_DIM = EE20_LAYOUT.action_dim


def _resolve_layout(layout: Optional[ChunkRelativeLayout]) -> ChunkRelativeLayout:
    return EE20_LAYOUT if layout is None else layout


# ---------------------------------------------------------------------------
# Rotation-normalization convention (action-TARGET stats only)
# ---------------------------------------------------------------------------

#: Identity 6D rotation -- first two rows of ``I_3`` in this module's
#: row-convention (see ``rotation.py``). The physical zero of a
#: chunk-relative rotation delta: ``compute_relative_rotation_6d(R, R)``
#: returns exactly this.
IDENTITY_ROTATION_6D: Tuple[float, float, float, float, float, float] = (
    1.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
)

#: Rotation-block normalization conventions for the chunk-relative
#: ACTION-TARGET stats (applied by :func:`apply_identity_centered_rotation_
#: convention`) -- deliberately NOT applied to the chunk-start proprio
#: conditioning stats (an absolute pose, not a delta near identity, and a
#: model input rather than a loss target).
#:
#: This is a pure USAGE-TIME transform of the same per-component z-score
#: ``(mean, std)`` every recipe already computes and stores: there is one
#: statistics FILE FORMAT. Because the file is identical either way, the
#: two conventions are numerically indistinguishable by inspection, which
#: is why ``_provenance.rotation_normalization`` (a LABEL written by
#: :func:`compute_chunk_relative_action_stats`, cross-checked by
#: :func:`load_chunk_relative_action_stats`) exists and fails closed.
#:
#: ``"zscore"`` (default): each rotation_6d component standardized
#: independently, ``(x_i - mean_i) / std_i``.
#:
#: ``"identity_centered_scalar"``: ``x = (R_6d - I_6d) / s`` with ``s =
#: sqrt(mean(std_i ** 2))`` one scalar per rotation key. For the small
#: deltas of chunk-relative data ``||R_6d - I_6d||`` tracks the SO(3)
#: angle closely, so an L2 loss on this target approximates geodesic
#: distance -- which per-component zscore destroys. Preserves the rotation
#: block's total normalized variance (``sum_i var_i / s**2 == 6``).
ROTATION_NORMALIZATION_ZSCORE = "zscore"
ROTATION_NORMALIZATION_IDENTITY_CENTERED = "identity_centered_scalar"
ROTATION_NORMALIZATION_CHOICES: Tuple[str, str] = (
    ROTATION_NORMALIZATION_ZSCORE,
    ROTATION_NORMALIZATION_IDENTITY_CENTERED,
)


def apply_identity_centered_rotation_convention(
    mean: np.ndarray, std: np.ndarray, *, layout: Optional[ChunkRelativeLayout] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform a loaded, plain-zscore ``(mean, std)`` pair (each
    ``[action_dim]``, ``layout.predict_keys`` order) so every rotation_6d
    delta block uses :data:`ROTATION_NORMALIZATION_IDENTITY_CENTERED`
    instead of plain per-component zscore -- every other dim passes through
    unchanged. ``s`` is computed per rotation key."""
    layout = _resolve_layout(layout)
    mean = np.array(mean, dtype=np.float64, copy=True)
    std = np.array(std, dtype=np.float64, copy=True)
    for slot in layout.rotation_slots:
        scalar = float(np.sqrt(np.mean(std[slot.slice] ** 2)))
        mean[slot.slice] = IDENTITY_ROTATION_6D
        std[slot.slice] = scalar
    return mean, std


# ---------------------------------------------------------------------------
# Re-anchoring math
# ---------------------------------------------------------------------------


def _require_layout_dim(
    layout: ChunkRelativeLayout,
    unnorm_proprioception: torch.Tensor,
    unnorm_action: torch.Tensor,
) -> None:
    dim = layout.action_dim
    if unnorm_proprioception.shape[-1] != dim or unnorm_action.shape[-1] != dim:
        raise ValueError(
            f"chunk_relative_action expects {dim}D obs/action for layout "
            f"{layout.predict_keys}, got {tuple(unnorm_proprioception.shape)} / "
            f"{tuple(unnorm_action.shape)}"
        )


def _compose_abs_rotation_6d(rel_6d: np.ndarray, ref_6d: np.ndarray) -> np.ndarray:
    """``R_abs = R_rel @ R_ref`` -- inverse of ``compute_relative_rotation_6d``
    (``R_rel = R_abs @ R_state^T``). ``rel_6d``/``ref_6d``: ``(N, 6)``."""
    rel_mat = RotationConverter.rotation_6d_to_matrix(rel_6d)
    ref_mat = RotationConverter.rotation_6d_to_matrix(ref_6d)
    abs_mat = np.einsum("nij,njk->nik", rel_mat, ref_mat)
    return abs_mat[:, :2, :].reshape(-1, 6)


def _compose_absolute(
    ref: np.ndarray, rel: np.ndarray, layout: ChunkRelativeLayout
) -> np.ndarray:
    """Absolute state each t0-relative delta step lands on. ``ref``:
    ``[B, D]`` absolute anchor; ``rel``: ``[B, T, D]`` deltas. ``[B, T, D]``."""
    batch, horizon, _ = rel.shape
    out = np.empty_like(rel)
    for slot in layout.slots:
        sl = slot.slice
        if slot.kind == SLOT_POS_DELTA:
            out[:, :, sl] = ref[:, np.newaxis, sl] + rel[:, :, sl]
        elif slot.kind == SLOT_ROT6D_DELTA:
            for b in range(batch):
                ref_rot = np.repeat(ref[b, sl][np.newaxis, :], horizon, axis=0)
                out[b, :, sl] = _compose_abs_rotation_6d(rel[b, :, sl], ref_rot)
        else:
            out[:, :, sl] = rel[:, :, sl]
    return out


def _to_numpy64(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(np.float64)


def _like(array: np.ndarray, reference: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(array).to(dtype=reference.dtype, device=reference.device)


def compose_absolute_action_targets(
    unnorm_proprioception: torch.Tensor,
    unnorm_action: torch.Tensor,
    *,
    layout: Optional[ChunkRelativeLayout] = None,
) -> torch.Tensor:
    """Absolute ground-truth state each action step MOVES TO: ``out[:, k]``
    is the absolute state at ``t0+k+1``. Same input shapes/semantics as
    :func:`compute_chunk_relative_targets`."""
    layout = _resolve_layout(layout)
    _require_layout_dim(layout, unnorm_proprioception, unnorm_action)
    ref = _to_numpy64(unnorm_proprioception[:, -1, :])
    rel = _to_numpy64(unnorm_action)
    return _like(_compose_absolute(ref, rel, layout), unnorm_action)


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    return RotationConverter.rotation_6d_to_matrix(np.asarray(rot6d, dtype=np.float64))


def _matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    return matrix[:, :2, :].reshape(-1, 6)


def _require_body_pairs(layout: ChunkRelativeLayout) -> None:
    paired = {i for i, _ in layout.arm_pairs}
    unpaired = [
        s.key
        for i, s in enumerate(layout.slots)
        if s.kind == SLOT_POS_DELTA and i not in paired
    ]
    if unpaired:
        raise ValueError(
            "chunk_relative_action frame='body' needs a rotation_6d delta slot "
            f"for every position delta slot; unpaired position slots: {unpaired}"
        )


def _to_body_frame(
    delta_world: np.ndarray,
    rel_rot_world_6d: np.ndarray,
    start: np.ndarray,
    layout: ChunkRelativeLayout,
) -> np.ndarray:
    """Re-express one chunk's world-frame deltas ``[B, C, D]`` (positions
    ``p_t - p_a``, rotations ``R_t R_a^T`` in 6d) in the chunk-start EE
    frame given the absolute chunk start ``start`` ``[B, D]``."""
    out = delta_world.copy()
    for pos_i, rot_i in layout.arm_pairs:
        ps, rs = layout.slots[pos_i].slice, layout.slots[rot_i].slice
        Ra = _rot6d_to_matrix(start[:, rs])  # [B, 3, 3]
        out[:, :, ps] = np.einsum("bji,btj->bti", Ra, delta_world[:, :, ps])
        rel_world = _rot6d_to_matrix(rel_rot_world_6d[:, :, rs].reshape(-1, 6))
        rel_world = rel_world.reshape(start.shape[0], -1, 3, 3)  # R_t R_a^T
        # R_a^T R_t = R_a^T (R_t R_a^T) R_a
        body = np.einsum("bji,btjk,bkl->btil", Ra, rel_world, Ra)
        out[:, :, rs] = _matrix_to_rot6d(body.reshape(-1, 3, 3)).reshape(
            start.shape[0], -1, 6
        )
    return out


def compose_chunk_relative_to_absolute(
    chunk_start: torch.Tensor,
    chunk_relative_action: torch.Tensor,
    *,
    chunk_size: int,
    frame: str = FRAME_WORLD,
    layout: Optional[ChunkRelativeLayout] = None,
) -> torch.Tensor:
    """Reference inverse of :func:`compute_chunk_relative_targets` for one or more
    chunks: ``chunk_start`` ``[B, C, D]`` (absolute state before each chunk),
    ``chunk_relative_action`` ``[B, C * chunk_size, D]`` (un-normalized
    deltas in ``frame``) -> absolute state each step moves to ``[B, T, D]``.
    This is what serving must apply to the model's (de-normalized) output.
    """
    layout = _resolve_layout(layout)
    if frame not in FRAME_CHOICES:
        raise ValueError(f"frame must be one of {FRAME_CHOICES}, got {frame!r}")
    start = _to_numpy64(chunk_start)
    rel = _to_numpy64(chunk_relative_action)
    batch, horizon, dim = rel.shape
    if horizon % chunk_size or start.shape[1] != horizon // chunk_size:
        raise ValueError(
            f"compose_chunk_relative_to_absolute: horizon={horizon}, chunk_size={chunk_size}, "
            f"chunk_start chunks={start.shape[1]} are inconsistent"
        )
    out = np.empty_like(rel)
    for c in range(horizon // chunk_size):
        lo, hi = c * chunk_size, (c + 1) * chunk_size
        ref = start[:, c, :]
        block = rel[:, lo:hi, :]
        if frame == FRAME_BODY:
            _require_body_pairs(layout)
            block = block.copy()
            for pos_i, rot_i in layout.arm_pairs:
                ps, rs = layout.slots[pos_i].slice, layout.slots[rot_i].slice
                Ra = _rot6d_to_matrix(ref[:, rs])
                block[:, :, ps] = np.einsum(
                    "bij,btj->bti", Ra, block[:, :, ps]
                )  # R_a dp
                body = _rot6d_to_matrix(block[:, :, rs].reshape(-1, 6)).reshape(
                    batch, -1, 3, 3
                )
                world = np.einsum(
                    "bij,btjk,blk->btil", Ra, body, Ra
                )  # R_a dR R_a^T = R_t R_a^T
                block[:, :, rs] = _matrix_to_rot6d(world.reshape(-1, 3, 3)).reshape(
                    batch, -1, 6
                )
        out[:, lo:hi, :] = _compose_absolute(ref, block, layout)
    return _like(out, chunk_relative_action)


def compute_chunk_relative_targets(
    unnorm_proprioception: torch.Tensor,
    unnorm_action: torch.Tensor,
    chunk_size: int,
    *,
    layout: Optional[ChunkRelativeLayout] = None,
    frame: str = FRAME_WORLD,
    observation_window: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-anchor t0-window-relative targets per ``chunk_size``-long chunk and
    return, in ONE pass, ``(chunk_relative_action [B, T, D], chunk_start_state
    [B, T // chunk_size, D])``: the target anchored on each chunk's own start
    state, and that start state itself (absolute, the state BEFORE the
    chunk's first step -- the proprio conditioning input the model sees for
    that chunk). Both are un-normalized; the two are consistent by
    construction because the anchor is the same value.

    ``unnorm_proprioception``: ``[B, obs_horizon, D]``. ``unnorm_action``:
    ``[B, T, D]`` with ``T`` a whole multiple of ``chunk_size``. ``frame``:
    see :data:`FRAME_CHOICES`.
    """
    layout = _resolve_layout(layout)
    _require_layout_dim(layout, unnorm_proprioception, unnorm_action)
    if frame not in FRAME_CHOICES:
        raise ValueError(f"frame must be one of {FRAME_CHOICES}, got {frame!r}")
    if frame == FRAME_BODY:
        _require_body_pairs(layout)
    horizon = int(unnorm_action.shape[1])
    if chunk_size <= 0 or horizon % chunk_size != 0:
        raise ValueError(
            "compute_chunk_relative_targets: action_horizon="
            f"{horizon} is not a whole multiple of chunk_size={chunk_size}"
        )
    ref = _to_numpy64(unnorm_proprioception[:, -1, :])
    rel = _to_numpy64(unnorm_action)
    abs_targets = _compose_absolute(ref, rel, layout)
    # State before each step: t0 itself, then the state each earlier step
    # moved to.
    state_before = np.concatenate(
        (ref[:, np.newaxis, :], abs_targets[:, :-1, :]), axis=1
    )
    num_chunks = horizon // chunk_size
    starts = np.arange(num_chunks) * chunk_size
    if observation_window is not None:
        if tuple(observation_window.shape) != tuple(unnorm_action.shape):
            raise ValueError("observation_window must be [B, T, D], matching actions")
        # Real follower state BEFORE each action, independent of the target
        # stream. This is essential when targets are lag-aligned master commands.
        state_before = _to_numpy64(observation_window)
    chunk_start = state_before[:, starts, :]

    batch = rel.shape[0]
    out = np.empty_like(abs_targets)
    for c in range(num_chunks):
        lo, hi = c * chunk_size, (c + 1) * chunk_size
        for slot in layout.slots:
            sl = slot.slice
            if slot.kind == SLOT_POS_DELTA:
                out[:, lo:hi, sl] = (
                    abs_targets[:, lo:hi, sl] - chunk_start[:, c, np.newaxis, sl]
                )
            elif slot.kind == SLOT_ROT6D_DELTA:
                for b in range(batch):
                    out[b, lo:hi, sl] = compute_relative_rotation_6d(
                        abs_targets[b, lo:hi, sl], chunk_start[b, c, sl]
                    )
            else:
                out[:, lo:hi, sl] = abs_targets[:, lo:hi, sl]
        if frame == FRAME_BODY:
            out[:, lo:hi, :] = _to_body_frame(
                out[:, lo:hi, :], out[:, lo:hi, :], chunk_start[:, c, :], layout
            )
    return _like(out, unnorm_action), _like(chunk_start, unnorm_action)


# ---------------------------------------------------------------------------
# Gripper opening ratio (canonical [0, 1], 0 = closed, 1 = open)
# ---------------------------------------------------------------------------


def gripper_slot_indices(
    layout: Optional[ChunkRelativeLayout] = None,
) -> Tuple[int, ...]:
    """Flat indices of every 1-wide passthrough slot whose key names a gripper."""
    layout = _resolve_layout(layout)
    out = []
    for slot in layout.slots:
        if (
            slot.kind == SLOT_PASSTHROUGH
            and "gripper" in slot.key
            and slot.stop - slot.start == 1
        ):
            out.append(slot.start)
    return tuple(out)


def resolve_gripper_ratio(
    ratio_by_domain: Mapping[str, Any],
    episode_type: Optional[str],
    end_effector_type: Optional[str] = None,
) -> Optional[Tuple[float, float]]:
    """``(closed_raw, open_raw)`` for a row: ``"<episode_type>/<end_effector_type>"``
    first (a gripper hardware variant inside a domain), then ``episode_type``,
    then ``"default"``; None when nothing matches."""
    for key in (
        (
            f"{episode_type}/{end_effector_type}"
            if episode_type and end_effector_type
            else None
        ),
        episode_type,
        "default",
    ):
        if key is not None and key in ratio_by_domain:
            pair = ratio_by_domain[key]
            return (float(pair[0]), float(pair[1]))
    return None


def apply_gripper_opening_ratio(
    values,
    closed_raw: float,
    open_raw: float,
    *,
    layout: Optional[ChunkRelativeLayout] = None,
):
    """Map the gripper slots of ``values`` ``[..., D]`` (numpy or torch, any
    leading shape) from the source's raw units onto the canonical opening
    ratio ``(x - closed) / (open - closed)`` clipped to ``[0, 1]``. Every
    other dim is untouched. ``closed_raw`` may exceed ``open_raw`` for
    sources whose raw value shrinks as the gripper opens."""
    if closed_raw == open_raw:
        raise ValueError("apply_gripper_opening_ratio: closed_raw == open_raw")
    idx = list(gripper_slot_indices(layout))
    if not idx:
        return values
    scale = 1.0 / (float(open_raw) - float(closed_raw))
    if isinstance(values, torch.Tensor):
        out = values.clone()
        out[..., idx] = ((out[..., idx] - float(closed_raw)) * scale).clamp_(0.0, 1.0)
        return out
    out = np.array(values, dtype=np.float64, copy=True)
    out[..., idx] = np.clip((out[..., idx] - float(closed_raw)) * scale, 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# EE20 config gate (kept for the ``ee20chunkrel`` processor)
# ---------------------------------------------------------------------------


def assert_predict_action_keys_are_chunk_relative(
    predict_action_keys: Dict[str, int],
) -> None:
    """Fail-close: a data config's ``predict_action_keys`` (parsed to
    ``{key: dim}``) must equal :data:`CHUNK_RELATIVE_PREDICT_KEY_DIMS`
    exactly (name, order, AND dim) -- the EE20 declaration.

    ``ActionProcessor``'s anchor subtraction (``_extract_prediction_window``'s
    ``if "relative" in key`` branch) only fires for keys named
    ``*_relative``; declaring the absolute names instead silently trains
    ``unnorm_action`` as an absolute pose, not a delta -- corrupting both the
    action target and the chunk-start proprio anchor with no error until the
    flow-matching loss (or a live run) shows it.
    """
    configured = tuple((key, int(dim)) for key, dim in predict_action_keys.items())
    if configured != CHUNK_RELATIVE_PREDICT_KEY_DIMS:
        raise ValueError(
            f"predict_action_keys {configured} does not match the "
            f"chunk-relative key set {CHUNK_RELATIVE_PREDICT_KEY_DIMS} "
            "required for chunk-relative MoT training (name/order/dim must "
            "match exactly -- see assert_predict_action_keys_are_chunk_"
            "relative's docstring)."
        )


# ---------------------------------------------------------------------------
# Statistics file: load / validate
# ---------------------------------------------------------------------------


def _load_stats_json(stats_path: str) -> dict:
    with open(stats_path) as handle:
        return json.load(handle)


def _resolve_stats_entry(
    stats: dict,
    *,
    dataset_type: str,
    end_effector_type: Optional[str],
    stats_path: str,
    what: str,
) -> Dict[str, object]:
    """The per-key dict for ``(dataset_type, end_effector_type)`` -- the
    two-level ``stats[dataset_type][end_effector_type][key]`` form when an
    ``end_effector_type`` is given and present, else the flat
    ``stats[dataset_type][key]`` form (``ZScoreNormalizer``'s own rule)."""
    if dataset_type not in stats:
        raise KeyError(
            f"{what} stats file {stats_path!r} has no {dataset_type!r} entry "
            f"(has {sorted(k for k in stats if not k.startswith('_'))})"
        )
    entry = stats[dataset_type]
    if end_effector_type is not None and isinstance(entry.get(end_effector_type), dict):
        return entry[end_effector_type]
    return entry


def _require_keys_present(
    entry: Dict[str, object],
    keys: Tuple[str, ...],
    *,
    stats_path: str,
    dataset_type: str,
) -> None:
    """Per-key existence check within an already-present ``dataset_type``
    entry. ``ZScoreNormalizer._get_two_vecs`` (unlike its public
    ``normalize``/``unnormalize``) does not itself validate per-key coverage
    -- a key missing from an otherwise-present dataset_type would silently
    fall back to ``mean=0, std=1`` even under ``strict_stats=True``."""
    missing = [key for key in keys if key not in entry]
    if missing:
        raise KeyError(
            f"stats file {stats_path!r} entry {dataset_type!r} is missing "
            f"keys {missing} (has {sorted(entry.keys())})"
        )


def load_chunk_relative_action_stats(
    stats_path: str,
    *,
    chunk_size: int,
    dataset_type: str,
    rotation_normalization: str = ROTATION_NORMALIZATION_ZSCORE,
    layout: Optional[ChunkRelativeLayout] = None,
    end_effector_type: Optional[str] = None,
    frame: str = FRAME_WORLD,
    normalization: str = NORMALIZATION_ZSCORE,
    master_follower: Optional[dict] = None,
    translation_companding: Optional[dict] = None,
    translation_step_scale: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load ``(mean, std)`` (each ``[action_dim]``, ``layout.predict_keys``
    order) from a stats file written by :func:`compute_chunk_relative_action_
    stats`, keyed by the real ``dataset_type`` (no default). The file is
    ALWAYS plain per-component zscore; a caller wanting
    :data:`ROTATION_NORMALIZATION_IDENTITY_CENTERED` applies
    :func:`apply_identity_centered_rotation_convention` to the result.

    Fail-closes on a chunk-size mismatch (statistics computed at a different
    anchor distance describe a different quantity), on a missing
    ``dataset_type``/key (never ``mean=0, std=1``), and on a
    ``rotation_normalization`` LABEL mismatch against the file's own
    ``_provenance.rotation_normalization`` (missing == ``zscore``): the two
    conventions' files are numerically indistinguishable, so the label is
    the only thing that stops a file registered for one from being consumed
    under the other.
    """
    layout = _resolve_layout(layout)
    if rotation_normalization not in ROTATION_NORMALIZATION_CHOICES:
        raise ValueError(
            f"rotation_normalization must be one of "
            f"{ROTATION_NORMALIZATION_CHOICES}, got {rotation_normalization!r}"
        )
    stats = _load_stats_json(stats_path)
    provenance = stats.get("_provenance") or {}
    from .master_follower import validate_master_follower_stats

    validate_master_follower_stats(provenance, master_follower, source=stats_path)
    check_translation_companding(provenance, translation_companding, source=stats_path)
    check_translation_step_scale(provenance, translation_step_scale, source=stats_path)
    stats_chunk_size = provenance.get("chunk_size")
    if stats_chunk_size is None:
        raise ValueError(
            f"chunk-relative action stats file {stats_path!r} carries no "
            "`_provenance.chunk_size` -- regenerate with "
            "compute_chunk_relative_action_stats (chunk-relative statistics "
            "are only valid for the chunk size they were computed at)."
        )
    if int(stats_chunk_size) != int(chunk_size):
        raise ValueError(
            f"chunk-relative action stats file {stats_path!r} was computed "
            f"at chunk_size={stats_chunk_size} but chunk_size={chunk_size} "
            "was requested -- the anchor distance is the chunk size, so the "
            "statistics do not transfer."
        )
    if frame not in FRAME_CHOICES:
        raise ValueError(f"frame must be one of {FRAME_CHOICES}, got {frame!r}")
    stats_frame = provenance.get("frame", FRAME_WORLD)
    if stats_frame != frame:
        raise ValueError(
            f"chunk-relative action stats file {stats_path!r} was computed in "
            f"frame={stats_frame!r} but frame={frame!r} was requested "
            "(processors.action.params.chunk_relative_targets.frame) -- deltas "
            "expressed in the chunk-start EE frame and in the source's world "
            "axes are different quantities; recompute the stats for this frame."
        )
    _check_normalization_label(stats_path, provenance, normalization)
    stats_rotation_normalization = provenance.get(
        "rotation_normalization", ROTATION_NORMALIZATION_ZSCORE
    )
    if stats_rotation_normalization != rotation_normalization:
        raise ValueError(
            f"chunk-relative action stats file {stats_path!r} is labeled "
            f"rotation_normalization={stats_rotation_normalization!r} but "
            f"rotation_normalization={rotation_normalization!r} was "
            "requested (processors.action.params.chunk_relative_targets."
            "rotation_normalization) -- a file registered for one "
            "convention must not be consumed under the other: the two "
            "produce numerically identical (mean, std) shapes and are "
            "otherwise indistinguishable, so this would silently apply the "
            "wrong rotation-block transform with no other error. Relabel "
            "the file's `_provenance.rotation_normalization` (no "
            "recomputation needed -- both conventions use the same "
            "statistics) or fix the config flag to match."
        )
    entry = _resolve_stats_entry(
        stats,
        dataset_type=dataset_type,
        end_effector_type=end_effector_type,
        stats_path=stats_path,
        what="chunk-relative action",
    )
    _require_keys_present(
        entry,
        layout.predict_keys,
        stats_path=stats_path,
        dataset_type=dataset_type,
    )
    normalizer = ZScoreNormalizer(
        stats_file=stats_path, key_dims=layout.key_dims, strict_stats=True
    )
    mean, std = normalizer.get_mean_std(
        list(layout.predict_keys), dataset_type, end_effector_type=end_effector_type
    )
    dim = layout.action_dim
    if mean.shape != (dim,) or std.shape != (dim,):
        raise ValueError(
            f"chunk-relative action stats file {stats_path!r} entry "
            f"{dataset_type!r} resolved to the wrong width: expected "
            f"({dim},), got mean={mean.shape} std={std.shape}"
        )
    return mean, std


def _check_normalization_label(
    stats_path: str, provenance: dict, normalization: str
) -> None:
    if normalization not in NORMALIZATION_CHOICES:
        raise ValueError(
            f"normalization must be one of {NORMALIZATION_CHOICES}, got {normalization!r}"
        )
    stats_normalization = provenance.get("normalization", NORMALIZATION_ZSCORE)
    if stats_normalization != normalization:
        raise ValueError(
            f"stats file {stats_path!r} carries normalization="
            f"{stats_normalization!r} but normalization={normalization!r} was "
            "requested (processors.action.params.chunk_relative_targets."
            "normalization) -- the (mean, std) of a z-score file and of a "
            "q01/q99 file scale the data differently; recompute the stats "
            "with the requested normalization."
        )


def load_abs_proprio_zscore_stats(
    stats_path: str,
    *,
    dataset_type: str,
    layout: Optional[ChunkRelativeLayout] = None,
    end_effector_type: Optional[str] = None,
    normalization: str = NORMALIZATION_ZSCORE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load ``(mean, std)`` (each ``[action_dim]``, ``layout.obs_keys``
    order) for chunk-start proprio CONDITIONING normalization -- a different
    quantity than :func:`load_chunk_relative_action_stats`'s action-TARGET
    statistics (absolute state vs. chunk-relative delta), even though both
    live in the same file under different keys. Keyed by the real
    ``dataset_type`` (no default); fail-closes on any missing entry."""
    layout = _resolve_layout(layout)
    stats = _load_stats_json(stats_path)
    _check_normalization_label(
        stats_path, stats.get("_provenance") or {}, normalization
    )
    entry = _resolve_stats_entry(
        stats,
        dataset_type=dataset_type,
        end_effector_type=end_effector_type,
        stats_path=stats_path,
        what="abs-proprio z-score",
    )
    if "_proprio" in entry:
        # Master and follower gripper fields share model key names, but their
        # distributions differ. New stats keep the observation half separate.
        entry = entry["_proprio"]
        _require_keys_present(
            entry, layout.obs_keys, stats_path=stats_path, dataset_type=dataset_type
        )
        for key, width in layout.obs_key_dims.items():
            if any(
                np.asarray(entry[key][field]).shape != (width,)
                for field in ("mean", "std")
            ):
                raise ValueError(
                    f"invalid separate proprio width for {key!r}: {stats_path}"
                )
        mean = np.concatenate(
            [np.asarray(entry[k]["mean"], dtype=np.float64) for k in layout.obs_keys]
        )
        std = np.concatenate(
            [np.asarray(entry[k]["std"], dtype=np.float64) for k in layout.obs_keys]
        )
        if (
            mean.shape != (layout.action_dim,)
            or std.shape != mean.shape
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or not (std > 0).all()
        ):
            raise ValueError(f"invalid separate proprio statistics: {stats_path}")
        return mean, std
    _require_keys_present(
        entry,
        layout.obs_keys,
        stats_path=stats_path,
        dataset_type=dataset_type,
    )
    normalizer = ZScoreNormalizer(
        stats_file=stats_path, key_dims=layout.obs_key_dims, strict_stats=True
    )
    mean, std = normalizer.get_mean_std(
        list(layout.obs_keys), dataset_type, end_effector_type=end_effector_type
    )
    dim = layout.action_dim
    if mean.shape != (dim,) or std.shape != (dim,):
        raise ValueError(
            f"abs-proprio z-score stats file {stats_path!r} entry "
            f"{dataset_type!r} resolved to the wrong width: expected "
            f"({dim},), got mean={mean.shape} std={std.shape}"
        )
    return mean, std


#: Translation companding (``chunk_relative_targets.translation_companding``).
#: ``"none"`` (default) is the historical behaviour. ``"radial_asinh"`` replaces each
#: translation delta by ``a * asinh(r/a) * dp/r`` before the linear (mean, std) step --
#: the LENGTH is compressed, the DIRECTION is untouched.
#:
#: Why radial and not per axis: a per-component transform bends the direction of the 3-D
#: displacement (a (100, 10, 0) mm delta comes out 17.5 deg off axis instead of 5.7 deg),
#: and direction is most of what a manipulation target carries. ``asinh(t)/t -> 1`` as
#: ``t -> 0``, so the radial form is smooth at the origin -- no singularity where most of
#: the data lives.
#:
#: Why at all: chunk-relative deltas span orders of magnitude (millimetres for slow steps,
#: tens of centimetres for fast ones), so one linear scale puts most of Σ|target|² in the
#: fastest steps and leaves near-stationary steps with almost no gradient. Below ``knee_m`` the transform
#: is linear (nothing is distorted at the small end), above it logarithmic.
COMPANDING_NONE = "none"
COMPANDING_RADIAL_ASINH = "radial_asinh"
COMPANDING_CHOICES = (COMPANDING_NONE, COMPANDING_RADIAL_ASINH)
DEFAULT_COMPANDING_KNEE_M = 0.010


def _radial_scale_factor(radius, knee, inverse):
    """``f(r)/r`` for the radial map, evaluated safely at r = 0 (where it is 1)."""
    small = radius < 1e-12
    safe = np.where(small, 1.0, radius)
    if inverse:
        factor = knee * np.sinh(safe / knee) / safe
    else:
        factor = knee * np.arcsinh(safe / knee) / safe
    return np.where(small, 1.0, factor)


def _apply_translation_companding(action, layout, knee_m, inverse):
    if knee_m is None or not float(knee_m) > 0:
        raise ValueError(f"translation companding needs knee_m > 0, got {knee_m!r}")
    values = _to_numpy64(action) if isinstance(action, torch.Tensor) else np.asarray(action, dtype=np.float64)
    out = values.copy()
    for slot in layout.slots:
        if slot.kind != SLOT_POS_DELTA:
            continue
        block = values[..., slot.slice]
        radius = np.linalg.norm(block, axis=-1, keepdims=True)
        out[..., slot.slice] = block * _radial_scale_factor(radius, float(knee_m), inverse)
    return _like(out, action) if isinstance(action, torch.Tensor) else out


def compand_translation(action, layout, knee_m=DEFAULT_COMPANDING_KNEE_M):
    """Compress every translation delta's LENGTH (direction untouched), before normalization."""
    return _apply_translation_companding(action, _resolve_layout(layout), knee_m, inverse=False)


def expand_translation(action, layout, knee_m=DEFAULT_COMPANDING_KNEE_M):
    """Exact inverse of :func:`compand_translation`, applied after denormalization."""
    return _apply_translation_companding(action, _resolve_layout(layout), knee_m, inverse=True)


def resolve_translation_companding(config):
    """``{'type': ..., 'knee_m': ...}`` -> the normalized contract a stats file records."""
    if not config:
        return {"type": COMPANDING_NONE}
    if isinstance(config, str):
        config = {"type": config}
    kind = str(config.get("type", COMPANDING_NONE))
    if kind not in COMPANDING_CHOICES:
        raise ValueError(f"translation_companding.type must be one of {COMPANDING_CHOICES}, got {kind!r}")
    if kind == COMPANDING_NONE:
        return {"type": COMPANDING_NONE}
    knee = float(config.get("knee_m", DEFAULT_COMPANDING_KNEE_M))
    if not knee > 0:
        raise ValueError(f"translation_companding.knee_m must be > 0, got {knee!r}")
    return {"type": kind, "knee_m": knee}


def check_translation_companding(provenance, contract, *, source):
    """Fail closed when a stats file was written for a different companding than the recipe
    asks for: the two files' (mean, std) look equally legal but scale a different quantity."""
    recorded = provenance.get("translation_companding") or {"type": COMPANDING_NONE}
    if isinstance(recorded, str):
        recorded = {"type": recorded}
    if resolve_translation_companding(recorded) != resolve_translation_companding(contract):
        raise ValueError(
            f"{source}: stats file carries translation_companding={recorded!r} but the data "
            f"recipe asks for {contract!r}; recompute the statistics for this companding."
        )


# ---------------------------------------------------------------------------
# Per-step translation scale (``chunk_relative_targets.translation_step_scale``)
# ---------------------------------------------------------------------------
#: ``"none"`` (default) is the historical behaviour. ``"mean_velocity"`` divides the
#: translation delta of step ``k`` of every chunk (0-based; the displacement from the
#: chunk's start pose to the pose after ``k + 1`` steps) by ``max(k + 1, min_steps)``, so
#: the target becomes the MEAN VELOCITY from the chunk start, in metres per step. The
#: direction of every step's target is untouched: it is still the chunk-relative
#: displacement's direction, only the length is rescaled per step.
#:
#: Why (chunk-relative scaling): the chunk-relative displacement grows about linearly with the
#: step index (|dp| / k stays roughly constant along a chunk), so under one scale the
#: flow-matching signal at the last step dwarfs that at step 1 and the target sequence is a
#: sawtooth that resets at every chunk boundary. Divided by the step count the per-step distributions coincide, the loss is spread
#: evenly over the chunk, and a constant-velocity motion has the same target at every step
#: -- continuous across the chunk boundary.
#:
#: ``min_steps`` floors the divisor for the first steps: at step 1 many chunks move less than
#: the tracker's noise floor, and dividing that by 1 would make the early targets mostly
#: noise. Applied AFTER ``max_delta_m`` (which bounds the raw displacement) and
#: BEFORE ``translation_companding`` (whose knee is then in metres per step) and the (mean,
#: std) step (whose position scale is then in metres per step as well).
STEP_SCALE_NONE = "none"
STEP_SCALE_MEAN_VELOCITY = "mean_velocity"
STEP_SCALE_CHOICES = (STEP_SCALE_NONE, STEP_SCALE_MEAN_VELOCITY)
DEFAULT_STEP_SCALE_MIN_STEPS = 4


def resolve_translation_step_scale(config):
    """``{'type': ..., 'min_steps': ...}`` -> the normalized contract a stats file records."""
    if not config:
        return {"type": STEP_SCALE_NONE}
    if isinstance(config, str):
        config = {"type": config}
    kind = str(config.get("type", STEP_SCALE_NONE))
    if kind not in STEP_SCALE_CHOICES:
        raise ValueError(f"translation_step_scale.type must be one of {STEP_SCALE_CHOICES}, got {kind!r}")
    if kind == STEP_SCALE_NONE:
        return {"type": STEP_SCALE_NONE}
    min_steps = config.get("min_steps", DEFAULT_STEP_SCALE_MIN_STEPS)
    if isinstance(min_steps, bool) or not isinstance(min_steps, (int, np.integer)) or int(min_steps) < 1:
        raise ValueError(f"translation_step_scale.min_steps must be an integer >= 1, got {min_steps!r}")
    return {"type": kind, "min_steps": int(min_steps)}


def step_scale_divisors(chunk_size: int, contract) -> np.ndarray:
    """``[chunk_size]`` float64: the divisor of each step of a chunk (all ones under ``none``)."""
    contract = resolve_translation_step_scale(contract)
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if contract["type"] == STEP_SCALE_NONE:
        return np.ones(int(chunk_size), dtype=np.float64)
    k = np.arange(1, int(chunk_size) + 1, dtype=np.float64)
    return np.maximum(k, float(contract["min_steps"]))


def _apply_translation_step_scale(action, layout, chunk_size, contract, inverse):
    contract = resolve_translation_step_scale(contract)
    if contract["type"] == STEP_SCALE_NONE:
        return action
    values = _to_numpy64(action) if isinstance(action, torch.Tensor) else np.asarray(action, dtype=np.float64)
    horizon = values.shape[-2]
    if horizon % int(chunk_size):
        raise ValueError(
            f"translation_step_scale: horizon {horizon} is not a whole multiple of chunk_size {chunk_size}"
        )
    div = np.tile(step_scale_divisors(chunk_size, contract), horizon // int(chunk_size))  # [T]
    factor = (div if inverse else 1.0 / div)[..., None]  # [T, 1]
    out = values.copy()
    for slot in layout.slots:
        if slot.kind == SLOT_POS_DELTA:
            out[..., slot.slice] = values[..., slot.slice] * factor
    return _like(out, action) if isinstance(action, torch.Tensor) else out


def scale_translation_steps(action, layout, chunk_size, contract):
    """Displacement -> mean velocity (metres per step) on the position blocks; ``[..., T, D]``
    with ``T`` a whole multiple of ``chunk_size``. Identity under ``{'type': 'none'}``."""
    return _apply_translation_step_scale(action, _resolve_layout(layout), chunk_size, contract, inverse=False)


def unscale_translation_steps(action, layout, chunk_size, contract):
    """Exact inverse of :func:`scale_translation_steps` (serving: after de-companding)."""
    return _apply_translation_step_scale(action, _resolve_layout(layout), chunk_size, contract, inverse=True)


def check_translation_step_scale(provenance, contract, *, source):
    """Fail closed when a stats file was written for a different per-step scale than the
    recipe asks for: a metres-per-step scale and a metres scale look equally legal."""
    recorded = provenance.get("translation_step_scale") or {"type": STEP_SCALE_NONE}
    if isinstance(recorded, str):
        recorded = {"type": recorded}
    if resolve_translation_step_scale(recorded) != resolve_translation_step_scale(contract):
        raise ValueError(
            f"{source}: stats file carries translation_step_scale={recorded!r} but the data "
            f"recipe asks for {contract!r}; derive the statistics for this step scale."
        )


def normalize_relative_action_zscore(
    action: torch.Tensor, mean: np.ndarray, std: np.ndarray
) -> torch.Tensor:
    """``(x - mean) / std`` over the last dimension. ``action``: ``[..., D]``."""
    mean_t = torch.as_tensor(mean, dtype=action.dtype, device=action.device)
    std_t = torch.as_tensor(std, dtype=action.dtype, device=action.device)
    return (action - mean_t) / std_t


def denormalize_relative_action_zscore(
    action: torch.Tensor, mean: np.ndarray, std: np.ndarray
) -> torch.Tensor:
    """Inverse of :func:`normalize_relative_action_zscore`: ``x * std + mean``."""
    mean_t = torch.as_tensor(mean, dtype=action.dtype, device=action.device)
    std_t = torch.as_tensor(std, dtype=action.dtype, device=action.device)
    return action * std_t + mean_t


# ---------------------------------------------------------------------------
# Statistics file: compute
# ---------------------------------------------------------------------------


@dataclass
class _ChunkRelativeStatsAccumulator:
    """Running sum / sum-of-squares / count per key -- chunk-relative deltas
    under the layout's predict keys, absolute chunk-start states under its
    obs keys -- without holding every sample in memory."""

    chunk_size: int
    layout: ChunkRelativeLayout
    frame: str
    _sum: Dict[str, np.ndarray]
    _sumsq: Dict[str, np.ndarray]
    _abs_sum: Dict[str, np.ndarray]
    _abs_sumsq: Dict[str, np.ndarray]
    _count: int = 0
    _abs_count: int = 0
    #: uniform reservoir samples (rows x action_dim) of the targets / chunk
    #: starts, for the quantile normalization; filled by :meth:`update`.
    _res: Optional[np.ndarray] = None
    _abs_res: Optional[np.ndarray] = None
    _res_seen: int = 0
    _abs_res_seen: int = 0
    _res_rows: int = STATS_RESERVOIR_ROWS
    _rng: Optional[np.random.Generator] = None

    @classmethod
    def new(
        cls,
        chunk_size: int,
        layout: Optional[ChunkRelativeLayout] = None,
        frame: str = FRAME_WORLD,
        reservoir_rows: int = STATS_RESERVOIR_ROWS,
        seed: int = 0,
    ) -> "_ChunkRelativeStatsAccumulator":
        layout = _resolve_layout(layout)
        if frame not in FRAME_CHOICES:
            raise ValueError(f"frame must be one of {FRAME_CHOICES}, got {frame!r}")
        dims = layout.predict_key_dims
        return cls(
            chunk_size=chunk_size,
            layout=layout,
            frame=frame,
            _res_rows=int(reservoir_rows),
            _rng=np.random.default_rng(seed),
            _sum={
                k: np.zeros(d, dtype=np.float64)
                for k, d in zip(layout.predict_keys, dims)
            },
            _sumsq={
                k: np.zeros(d, dtype=np.float64)
                for k, d in zip(layout.predict_keys, dims)
            },
            _abs_sum={
                k: np.zeros(d, dtype=np.float64) for k, d in zip(layout.obs_keys, dims)
            },
            _abs_sumsq={
                k: np.zeros(d, dtype=np.float64) for k, d in zip(layout.obs_keys, dims)
            },
        )

    def update(
        self,
        unnorm_proprioception: torch.Tensor,
        unnorm_action: torch.Tensor,
        *,
        observation_window: Optional[torch.Tensor] = None,
        action_valid_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Consume one batch's un-normalized ``(proprioception, action)`` pair
        (the same tensors the training bridge reads), re-anchor per chunk,
        and fold every chunk step (targets) and every chunk start (absolute
        states) into the running moments."""
        chunk_rel, chunk_start = compute_chunk_relative_targets(
            unnorm_proprioception,
            unnorm_action,
            self.chunk_size,
            layout=self.layout,
            frame=self.frame,
            observation_window=observation_window,
        )
        dim = self.layout.action_dim
        flat = _to_numpy64(chunk_rel).reshape(-1, dim)
        flat_abs = _to_numpy64(chunk_start).reshape(-1, dim)
        if action_valid_mask is not None:
            valid = action_valid_mask.bool().cpu().numpy()
            if valid.shape != tuple(unnorm_action.shape[:2]):
                raise ValueError("action_valid_mask must match [B, T]")
            flat = flat[valid.reshape(-1)]
            flat_abs = flat_abs[
                valid.reshape(valid.shape[0], -1, self.chunk_size).any(-1).reshape(-1)
            ]
        for slot, obs_key in zip(self.layout.slots, self.layout.obs_keys):
            values = flat[:, slot.slice]
            self._sum[slot.key] += values.sum(axis=0)
            self._sumsq[slot.key] += (values**2).sum(axis=0)
            abs_values = flat_abs[:, slot.slice]
            self._abs_sum[obs_key] += abs_values.sum(axis=0)
            self._abs_sumsq[obs_key] += (abs_values**2).sum(axis=0)
        self._count += flat.shape[0]
        self._abs_count += flat_abs.shape[0]
        self._res, self._res_seen = self._reservoir(self._res, self._res_seen, flat)
        self._abs_res, self._abs_res_seen = self._reservoir(
            self._abs_res, self._abs_res_seen, flat_abs
        )

    def _reservoir(
        self, buf: Optional[np.ndarray], seen: int, rows: np.ndarray
    ) -> Tuple[Optional[np.ndarray], int]:
        """Algorithm R, vectorised per batch: every row ever seen has the same
        probability ``cap / seen`` of being in ``buf``."""
        if rows.shape[0] == 0:
            return buf, seen
        cap = self._res_rows
        rng = self._rng if self._rng is not None else np.random.default_rng(0)
        if buf is None:
            buf = np.empty((0, rows.shape[1]), dtype=np.float64)
        n_fill = min(cap - buf.shape[0], rows.shape[0])
        if n_fill > 0:
            buf = np.concatenate([buf, rows[:n_fill]], axis=0)
            seen += n_fill
            rows = rows[n_fill:]
        if rows.shape[0] > 0:
            idx = rng.integers(0, seen + np.arange(1, rows.shape[0] + 1))
            keep = idx < cap
            if keep.any():
                buf[idx[keep]] = rows[keep]
            seen += rows.shape[0]
        return buf, seen

    @staticmethod
    def _quantile_affine(res: np.ndarray, sl: slice, min_std: float) -> Dict[str, list]:
        """q01 / q99 of the reservoir rows -> the (mean, std) that makes
        ``(x - mean) / std`` equal ``(x - q01) / (q99 - q01) * 2 - 1``."""
        values = res[:, sl]
        q01 = np.quantile(values, 0.01, axis=0)
        q99 = np.quantile(values, 0.99, axis=0)
        mean = (q01 + q99) / 2.0
        std = np.maximum((q99 - q01) / 2.0, min_std)
        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "q01": q01.tolist(),
            "q99": q99.tolist(),
        }

    @staticmethod
    def _moments(
        total: np.ndarray, total_sq: np.ndarray, count: int, min_std: float
    ) -> Dict[str, list]:
        mean = total / count
        var = total_sq / count - mean**2
        std = np.sqrt(np.clip(var, a_min=0.0, a_max=None))
        std = np.maximum(std, min_std)
        return {"mean": mean.tolist(), "std": std.tolist()}

    def finalize(
        self,
        *,
        dataset_type: str,
        rotation_normalization: str = ROTATION_NORMALIZATION_ZSCORE,
        min_std: float = 1e-6,
        normalization: str = NORMALIZATION_ZSCORE,
        separate_proprio: bool = False,
    ) -> Dict[str, object]:
        """The computed numbers are ALWAYS plain per-component zscore --
        ``rotation_normalization`` changes nothing about what is computed;
        it is written into ``_provenance.rotation_normalization`` as a LABEL
        declaring which convention this file is registered for (see
        :data:`ROTATION_NORMALIZATION_IDENTITY_CENTERED`)."""
        if self._count == 0:
            raise ValueError(
                "_ChunkRelativeStatsAccumulator: no samples were accumulated"
            )
        if rotation_normalization not in ROTATION_NORMALIZATION_CHOICES:
            raise ValueError(
                f"rotation_normalization must be one of "
                f"{ROTATION_NORMALIZATION_CHOICES}, got {rotation_normalization!r}"
            )
        if normalization not in NORMALIZATION_CHOICES:
            raise ValueError(
                f"normalization must be one of {NORMALIZATION_CHOICES}, got {normalization!r}"
            )
        entry: Dict[str, object] = {}
        quantile = normalization == NORMALIZATION_Q01_Q99
        for slot in self.layout.slots:
            key = slot.key
            moments = self._moments(
                self._sum[key], self._sumsq[key], self._count, min_std
            )
            if quantile:
                entry[key] = self._quantile_affine(self._res, slot.slice, min_std)
                entry[key]["raw_mean"], entry[key]["raw_std"] = (
                    moments["mean"],
                    moments["std"],
                )
            else:
                entry[key] = moments
        if self._abs_count > 0:
            proprio_entry = {} if separate_proprio else entry
            for slot, key in zip(self.layout.slots, self.layout.obs_keys):
                moments = self._moments(
                    self._abs_sum[key], self._abs_sumsq[key], self._abs_count, min_std
                )
                if quantile:
                    proprio_entry[key] = self._quantile_affine(
                        self._abs_res, slot.slice, min_std
                    )
                    proprio_entry[key]["raw_mean"], proprio_entry[key]["raw_std"] = (
                        moments["mean"],
                        moments["std"],
                    )
                else:
                    proprio_entry[key] = moments
            if separate_proprio:
                entry["_proprio"] = proprio_entry
        return {
            dataset_type: entry,
            "_provenance": {
                "chunk_size": self.chunk_size,
                "frame": self.frame,
                "normalization": normalization,
                "reservoir_rows": (
                    int(self._res.shape[0])
                    if (quantile and self._res is not None)
                    else None
                ),
                "num_samples": self._count,
                "abs_proprio_samples": self._abs_count,
                "rotation_normalization": rotation_normalization,
                "action_keys": list(self.layout.predict_keys),
                "proprio_keys": list(self.layout.obs_keys),
                "action_dim": self.layout.action_dim,
            },
        }


def compute_chunk_relative_action_stats(
    batches,
    *,
    chunk_size: int,
    dataset_type: str,
    rotation_normalization: str = ROTATION_NORMALIZATION_ZSCORE,
    out_path: Optional[str] = None,
    layout: Optional[ChunkRelativeLayout] = None,
    frame: str = FRAME_WORLD,
) -> Dict[str, object]:
    """Compute the per-chunk z-score statistics file from an iterable of
    ``(unnorm_proprioception, unnorm_action)`` pairs -- e.g. drawn straight
    from the real dataloader (``keep_unnorm: true`` on the epilogue), so
    this never needs its own copy of the raw episode schema. Writes BOTH
    halves the loaders read (chunk-relative targets under
    ``layout.predict_keys``, absolute chunk-start states under
    ``layout.obs_keys``) under the real ``dataset_type`` (no default).
    ``rotation_normalization`` is a pure LABEL (see
    :meth:`_ChunkRelativeStatsAccumulator.finalize`). Writes the JSON to
    ``out_path`` when given and always returns it.
    """
    acc = _ChunkRelativeStatsAccumulator.new(chunk_size, layout, frame=frame)
    for unnorm_proprioception, unnorm_action in batches:
        acc.update(unnorm_proprioception, unnorm_action)
    stats = acc.finalize(
        dataset_type=dataset_type, rotation_normalization=rotation_normalization
    )
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as handle:
            json.dump(stats, handle, indent=2, sort_keys=False)
    return stats


__all__ = [
    "ChunkRelativeLayout",
    "LayoutSlot",
    "EE20_LAYOUT",
    "SLOT_POS_DELTA",
    "SLOT_ROT6D_DELTA",
    "SLOT_PASSTHROUGH",
    "layout_from_action_keys",
    "CHUNK_RELATIVE_PREDICT_KEYS",
    "CHUNK_RELATIVE_PREDICT_KEY_DIMS",
    "ABS_PROPRIO_OBS_KEYS",
    "IDENTITY_ROTATION_6D",
    "ROTATION_NORMALIZATION_ZSCORE",
    "ROTATION_NORMALIZATION_IDENTITY_CENTERED",
    "ROTATION_NORMALIZATION_CHOICES",
    "apply_identity_centered_rotation_convention",
    "assert_predict_action_keys_are_chunk_relative",
    "compose_absolute_action_targets",
    "compute_chunk_relative_targets",
    "compose_chunk_relative_to_absolute",
    "FRAME_WORLD",
    "FRAME_BODY",
    "FRAME_CHOICES",
    "NORMALIZATION_ZSCORE",
    "NORMALIZATION_Q01_Q99",
    "NORMALIZATION_CHOICES",
    "gripper_slot_indices",
    "resolve_gripper_ratio",
    "apply_gripper_opening_ratio",
    "load_chunk_relative_action_stats",
    "load_abs_proprio_zscore_stats",
    "normalize_relative_action_zscore",
    "denormalize_relative_action_zscore",
    "compute_chunk_relative_action_stats",
]
