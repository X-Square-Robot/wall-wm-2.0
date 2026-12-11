"""Chunk-relative action processors for MoT chunk-AR training.

``ChunkRelativeActionProcessor`` (registered ``"chunkrel"``) is
:class:`ActionProcessor` plus two dataset-side, already-normalized outputs
per row, computed over the layout the recipe itself declares
(``predict_action_keys`` / ``obs_action_keys`` / ``rotation_keys`` ->
:func:`~x2robot_dataset_v2.processors.action.chunk_relative_action.
layout_from_action_keys`):

- ``mot_chunk_relative_action`` ``[action_horizon, D]``: the t0-relative
  target re-anchored on each chunk's own start state, z-scored;
- ``mot_proprio_chunk_start`` ``[action_horizon // chunk_size, D]``: the
  absolute state each chunk starts from (its proprio conditioning),
  z-scored;

plus, always, the matching validity masks ``mot_action_dof_mask``
``[action_horizon, D]`` and ``mot_proprio_chunk_start_mask``
``[num_chunks, D]`` (1 = real value, 0 = missing DOF, see
``chunk_relative_targets.missing_dof``).

``chunk_relative_targets.target_space`` picks the space of the action
TARGET (the chunk-start proprio conditioning is the same either way):
``"chunk_relative"`` (default) emits ``mot_chunk_relative_action`` above;
``"absolute"`` emits ``mot_absolute_action`` ``[action_horizon, D]``
instead -- the absolute state each step moves to (t0 composed with the
t0-relative delta, :func:`compose_absolute_action_targets`), z-scored with
the SAME absolute-state statistics the chunk-start proprio uses
(``proprio_stats_path``'s absolute keys). Exactly one of the two target
keys is emitted; the consumer picks the key by its own declared space
(wall_x's ``model.mot_action_target_space``), so a data/model disagreement
is a missing key, never a silently re-interpreted tensor.

``ChunkRelativeEE20ActionProcessor`` (registered ``"ee20chunkrel"``) is the
same processor with the 20D dual-arm EE declaration pinned: a config that
declares anything else fails at dataset construction. That gate exists
because ``ActionProcessor``'s own t0-anchor subtraction
(``_extract_prediction_window``, gated on the literal ``"relative"``
substring) only fires for keys named that way -- declaring the absolute key
names would silently train ``unnorm_action`` as an absolute pose.

Statistics resolve per row from ``episode.episode_type`` (and
``episode.end_effector_type`` when the stats file is two-level), cached per
key, so a batch mixing embodiments normalizes each row with its own numbers.

Every key ``ActionProcessor`` emits (``action``, ``unnorm_action``,
``proprioception``, ...) passes through unchanged; other processor types
(``default`` / ``vga_event``) are unaffected.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.log import logger
from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
from x2robot_dataset_v2.processors.action.base import register_action_processor
from x2robot_dataset_v2.processors.action.chunk_relative_action import (
    EE20_LAYOUT,
    IDENTITY_ROTATION_6D,
    ROTATION_NORMALIZATION_CHOICES,
    ROTATION_NORMALIZATION_IDENTITY_CENTERED,
    ROTATION_NORMALIZATION_ZSCORE,
    compand_translation,
    resolve_translation_companding,
    resolve_translation_step_scale,
    scale_translation_steps,
    STEP_SCALE_NONE,
    SLOT_POS_DELTA,
    SLOT_ROT6D_DELTA,
    ChunkRelativeLayout,
    apply_identity_centered_rotation_convention,
    assert_predict_action_keys_are_chunk_relative,
    compose_absolute_action_targets,
    compute_chunk_relative_targets,
    FRAME_CHOICES,
    COMPANDING_NONE,
    NORMALIZATION_CHOICES,
    NORMALIZATION_ZSCORE,
    FRAME_WORLD,
    apply_gripper_opening_ratio,
    resolve_gripper_ratio,
    _load_stats_json,
    layout_from_action_keys,
    load_abs_proprio_zscore_stats,
    load_chunk_relative_action_stats,
    normalize_relative_action_zscore,
)

MOT_CHUNK_RELATIVE_ACTION_KEY = "mot_chunk_relative_action"
MOT_ABSOLUTE_ACTION_KEY = "mot_absolute_action"
MOT_PROPRIO_CHUNK_START_KEY = "mot_proprio_chunk_start"
MOT_ACTION_DOF_MASK_KEY = "mot_action_dof_mask"
MOT_PROPRIO_CHUNK_START_MASK_KEY = "mot_proprio_chunk_start_mask"

#: ``chunk_relative_targets.target_space`` -- which space the action TARGET
#: is emitted in (see the module docstring). ``"chunk_relative"`` (default)
#: -> :data:`MOT_CHUNK_RELATIVE_ACTION_KEY`; ``"absolute"`` ->
#: :data:`MOT_ABSOLUTE_ACTION_KEY`. The proprio conditioning keys are the
#: same under both.
TARGET_SPACE_CHUNK_RELATIVE = "chunk_relative"
TARGET_SPACE_ABSOLUTE = "absolute"
TARGET_SPACE_CHOICES: Tuple[str, str] = (
    TARGET_SPACE_CHUNK_RELATIVE,
    TARGET_SPACE_ABSOLUTE,
)

#: ``chunk_relative_targets.missing_dof`` -- what to do with a row whose
#: action/obs carries a missing DOF (a predict/obs key absent from the
#: episode, or NaN values): ``"raise"`` (default) fails the row (the
#: dataset's bad-sample tolerance can drop it), ``"mask"`` zero-fills the
#: normalized outputs at the missing positions and reports them in the two
#: mask keys. A consumer must honour the masks under ``"mask"``; the
#: default is ``"raise"`` so a loss that does not read them never sees
#: a zero-filled target as real data.
MISSING_DOF_RAISE = "raise"
MISSING_DOF_MASK = "mask"
MISSING_DOF_CHOICES: Tuple[str, str] = (MISSING_DOF_RAISE, MISSING_DOF_MASK)

_StatsKey = Tuple[str, Optional[str]]


@register_action_processor("chunkrel")
class ChunkRelativeActionProcessor(ActionProcessor):
    """Accepts the same constructor params as :class:`ActionProcessor`
    (``predict_action_keys`` / ``obs_action_keys`` must be in ``{key: dim}``
    dict form) plus optional ``chunk_relative_targets`` (dict, default
    ``None`` -- disabled). Required sub-keys, no
    defaults (a silent fallback would apply the wrong action scale):

    - ``chunk_size``: the model's action-chunk size (declared, cross-checked
      against the stats file's ``_provenance.chunk_size`` and required to
      evenly divide this recipe's ``action_horizon``).
    - ``action_stats_path``: stats file for the action-TARGET z-score
      (``load_chunk_relative_action_stats``).
    - ``proprio_stats_path``: stats file for the chunk-start proprio
      CONDITIONING z-score (``load_abs_proprio_zscore_stats``) -- a
      different quantity even when both point at the same file.

    Optional sub-keys:

    - ``rotation_normalization`` (default ``"zscore"``): opts the action-
      TARGET rotation_6d blocks into ``identity_centered_scalar`` (see
      ``chunk_relative_action.ROTATION_NORMALIZATION_IDENTITY_CENTERED``);
      the file's numbers never differ, only its ``_provenance`` label,
      which is fail-close cross-checked at load time.
    - ``missing_dof`` (default ``"raise"``): see :data:`MISSING_DOF_CHOICES`.
    - ``target_space`` (default ``"chunk_relative"``): see
      :data:`TARGET_SPACE_CHOICES` / the module docstring. ``"absolute"``
      refuses ``rotation_normalization: identity_centered_scalar`` (that
      convention re-centers a rotation DELTA on the identity; an absolute
      rotation has no such zero) and z-scores the target with
      ``proprio_stats_path``'s absolute keys.
    - ``normalization`` (default ``"zscore"``): ``"q01_q99"`` declares the
      stats file as the quantile (VLA-style) min-max; label only, fail-close.
    - ``frame`` (default ``"world"``): ``"body"`` expresses every chunk's
      deltas in the chunk-start end-effector frame (``chunk_relative_action.
      FRAME_BODY``); the stats file must carry the same ``_provenance.frame``.
    - ``gripper_ratio_by_domain`` (optional): ``{episode_type: [closed_raw,
      open_raw]}``; maps each row's gripper slots (targets AND chunk-start
      proprio) onto the canonical opening ratio [0, 1] BEFORE stats, so all
      domains share one gripper meaning. Keys may also be
      ``"<episode_type>/<end_effector_type>"`` for a gripper hardware
      variant inside a domain (looked up first), then ``episode_type``,
      then ``"default"``. The stats file must carry the same mapping in
      ``_provenance.gripper_ratio_by_domain``, and a stats file computed
      with a mapping requires this option to be set (fail-close both ways).
    - ``translation_companding`` (optional, default off): ``{type: radial_asinh, knee_m: 0.010}``
      compresses each translation delta's LENGTH (direction untouched) before the (mean, std)
      step -- see ``chunk_relative_action.COMPANDING_RADIAL_ASINH``. The stats file must record
      the same contract in ``_provenance.translation_companding`` (fail-close), and the scale it
      carries is then in COMPANDED metres. Only for ``target_space: chunk_relative``: an absolute
      pose is not a delta, and the chunk-start proprio is never companded.
    - ``translation_step_scale`` (optional, default off): ``{type: mean_velocity, min_steps: 4}``
      divides step ``k``'s translation delta by ``max(k + 1, min_steps)`` -- the target becomes
      the mean velocity from the chunk start (metres per step; the direction is unchanged), so
      every step carries the same weight and a steady motion has the same target at every step
      -- see ``chunk_relative_action.STEP_SCALE_MEAN_VELOCITY``. Applied after ``max_delta_m``
      and before ``translation_companding`` (whose knee is then in metres per step). The stats
      file must record the same contract in ``_provenance.translation_step_scale`` (fail-close)
      and its position scale is then in metres per step. Chunk-relative targets only.
    - ``max_delta_m`` (optional): reject a window whose raw translation delta exceeds this many
      metres, BEFORE normalization. ``max_abs_normalized`` only sees the normalized value, and
      under companding a corrupt 50 m delta normalizes to a perfectly ordinary number -- this is
      the guard that keeps working.
    - ``proprio_drop_domains`` (optional list of ``episode_type``): rows of
      these domains emit an all-zero ``mot_proprio_chunk_start`` and
      ``mot_proprio_chunk_start_mask``, i.e. "this row has no proprioception".
      For data without a robot -- the handheld UMI rig's "state" is the hand
      pose the targets are made of -- so a proprio-conditioned model only
      learns the conditioning from real-robot rows. The action targets and
      their DOF mask are untouched.
    """

    def __init__(
        self,
        chunk_relative_targets: Optional[Dict[str, Any]] = None,
        history_chunks: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self._master_follower is not None:
            self._output_keys |= {"unnorm_observation_window"}
        for name, keys in (
            ("predict_action_keys", self.predict_action_keys),
            ("obs_action_keys", self.obs_action_keys),
        ):
            if any(self._key_dims.get(key) is None for key in keys):
                raise ValueError(
                    f"processors.action.type={self._registered_name()!r} requires "
                    f"{name} declared in {{key: dim}} dict form (not a bare "
                    f"list) -- got {list(keys)}."
                )
        self.chunk_relative_layout: ChunkRelativeLayout = self._derive_layout()

        self._chunk_size: Optional[int] = None
        self._num_chunks: Optional[int] = None
        self._chunk_relative_action_stats_path: Optional[str] = None
        self._chunk_relative_proprio_stats_path: Optional[str] = None
        self._chunk_relative_action_stats_cache: Dict[
            _StatsKey, Tuple[np.ndarray, np.ndarray]
        ] = {}
        self._chunk_relative_proprio_stats_cache: Dict[
            _StatsKey, Tuple[np.ndarray, np.ndarray]
        ] = {}
        self._rotation_normalization: str = ROTATION_NORMALIZATION_ZSCORE
        self._missing_dof: str = MISSING_DOF_RAISE
        self._target_space: str = TARGET_SPACE_CHUNK_RELATIVE
        self._frame: str = FRAME_WORLD
        self._normalization: str = NORMALIZATION_ZSCORE
        self._gripper_ratio_by_domain: Optional[Dict[str, Tuple[float, float]]] = None
        if chunk_relative_targets:
            self._configure_targets(chunk_relative_targets)
            # The strategy's right_padding controls admissible windows, not
            # the tensor ABI. Short event windows still emit horizon-sized
            # action/observation tensors; action_valid_mask excludes the tail.
            self.right_padding = True
        self.history_chunks = int(history_chunks)
        if self.history_chunks < 0 or (
            self.history_chunks and self._chunk_size is None
        ):
            raise ValueError(
                "history_chunks requires chunk-relative targets and must be nonnegative"
            )
        if self.history_chunks:
            self._output_keys |= {
                "mot_history_action",
                "mot_history_action_valid",
                "mot_history_action_steps",
                "mot_history_chunk_bounds",
                "mot_action_steps",
                "mot_action_chunk_bounds",
                "mot_history_action_dof_mask",
            }

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    @classmethod
    def _registered_name(cls) -> str:
        return "chunkrel"

    def _derive_layout(self) -> ChunkRelativeLayout:
        """The layout this recipe declares. ``rotation_keys`` decides which
        ``*_relative`` keys are SO(3) deltas -- declare them."""
        return layout_from_action_keys(
            {key: self._key_dims[key] for key in self.predict_action_keys},
            {key: self._key_dims[key] for key in self.obs_action_keys},
            self.rotation_keys,
        )

    def _configure_targets(self, targets: Dict[str, Any]) -> None:
        missing = [
            field
            for field in ("chunk_size", "action_stats_path", "proprio_stats_path")
            if not targets.get(field)
        ]
        if missing:
            raise ValueError(
                "processors.action.params.chunk_relative_targets requires "
                f"{missing} -- no default (see class docstring)."
            )
        chunk_size = int(targets["chunk_size"])
        if chunk_size <= 0:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.chunk_size "
                f"must be positive, got {chunk_size}"
            )
        if self.action_horizon % chunk_size != 0:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.chunk_size="
                f"{chunk_size} does not evenly divide this recipe's own "
                f"action_horizon={self.action_horizon} -- chunk-relative "
                "re-anchoring requires a whole number of chunks."
            )
        self._chunk_size = chunk_size
        self._num_chunks = self.action_horizon // chunk_size
        # The re-anchoring math inverts SO(3) deltas, which ActionProcessor
        # only produces for keys listed in rotation_keys under
        # rotation_repr=rotation_6d (otherwise a '*_relative' rotation block
        # is an element-wise difference nothing here can invert) -- so a
        # layout with rotation slots must declare exactly that.
        rotation_slot_keys = [
            slot.key for slot in self.chunk_relative_layout.rotation_slots
        ]
        undeclared = [
            key for key in rotation_slot_keys if key not in self.rotation_keys
        ]
        if rotation_slot_keys and (undeclared or self.rotation_repr != "rotation_6d"):
            raise ValueError(
                "processors.action.params.chunk_relative_targets requires "
                "processors.action.params.rotation_repr: rotation_6d and "
                f"rotation_keys covering {rotation_slot_keys} (got "
                f"rotation_repr={self.rotation_repr!r}, undeclared={undeclared}) "
                "-- ActionProcessor computes SO(3) relative rotations only for "
                "declared rotation keys; anything else is an element-wise "
                "difference that chunk-relative re-anchoring cannot invert."
            )
        self._chunk_relative_action_stats_path = str(targets["action_stats_path"])
        self._chunk_relative_proprio_stats_path = str(targets["proprio_stats_path"])
        # metres; an action .npy sidecar whose end-effector positions exceed it is
        # ignored in favour of the json (None = trust the sidecar). See
        # _load_actions_from_sidecar.
        position_limit = targets.get("sidecar_position_limit", 3.0)
        self._sidecar_position_limit: Optional[float] = (
            None if position_limit is None else float(position_limit)
        )
        # Reject a window whose normalized target is absurd (None = off). q01/q99
        # puts ordinary motion inside +-1 and fast real motion within ~10; a
        # corrupt action sidecar can produce extreme single-window targets.
        # Raising the limit makes the dataset's bad-sample tolerance resample
        # the slot and report the episode instead of training on garbage.
        self._translation_companding = resolve_translation_companding(
            targets.get("translation_companding")
        )
        if (
            self._translation_companding["type"] != COMPANDING_NONE
            and self._target_space == TARGET_SPACE_ABSOLUTE
        ):
            raise ValueError(
                "chunk_relative_targets.translation_companding applies to chunk-relative "
                "DELTAS; it cannot be combined with target_space: absolute."
            )
        self._translation_step_scale = resolve_translation_step_scale(
            targets.get("translation_step_scale")
        )
        if (
            self._translation_step_scale["type"] != STEP_SCALE_NONE
            and self._target_space == TARGET_SPACE_ABSOLUTE
        ):
            raise ValueError(
                "chunk_relative_targets.translation_step_scale applies to chunk-relative "
                "DELTAS; it cannot be combined with target_space: absolute."
            )
        max_delta = targets.get("max_delta_m")
        from .action_jump import resolve_action_jump
        self._action_jump = resolve_action_jump(targets.get("action_jump"))
        self._max_delta_m: Optional[float] = None if max_delta is None else float(max_delta)
        if self._max_delta_m is not None and self._max_delta_m <= 0:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.max_delta_m must be positive, "
                f"got {max_delta!r}."
            )
        drop_domains = targets.get("proprio_drop_domains") or []
        if isinstance(drop_domains, str) or not all(
            isinstance(d, str) and d for d in drop_domains
        ):
            raise ValueError(
                "processors.action.params.chunk_relative_targets.proprio_drop_domains "
                f"must be a list of episode_type strings, got {drop_domains!r}."
            )
        self._proprio_drop_domains = frozenset(drop_domains)
        limit = targets.get("max_abs_normalized")
        self._max_abs_normalized: Optional[float] = (
            None if limit is None else float(limit)
        )
        if self._max_abs_normalized is not None and self._max_abs_normalized <= 0:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.max_abs_normalized "
                f"must be positive, got {limit!r}."
            )

        rotation_normalization = targets.get(
            "rotation_normalization", ROTATION_NORMALIZATION_ZSCORE
        )
        if rotation_normalization not in ROTATION_NORMALIZATION_CHOICES:
            raise ValueError(
                "processors.action.params.chunk_relative_targets."
                f"rotation_normalization must be one of "
                f"{ROTATION_NORMALIZATION_CHOICES}, got {rotation_normalization!r}."
            )
        if (
            rotation_normalization == ROTATION_NORMALIZATION_IDENTITY_CENTERED
            and not self.chunk_relative_layout.rotation_slots
        ):
            raise ValueError(
                "processors.action.params.chunk_relative_targets."
                "rotation_normalization=identity_centered_scalar requires "
                "processors.action.params.rotation_keys to declare this "
                "layout's rotation_6d predict keys -- none are declared."
            )
        self._rotation_normalization = rotation_normalization

        missing_dof = targets.get("missing_dof", MISSING_DOF_RAISE)
        if missing_dof not in MISSING_DOF_CHOICES:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.missing_dof "
                f"must be one of {MISSING_DOF_CHOICES}, got {missing_dof!r}."
            )
        self._missing_dof = missing_dof

        target_space = targets.get("target_space", TARGET_SPACE_CHUNK_RELATIVE)
        if target_space not in TARGET_SPACE_CHOICES:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.target_space "
                f"must be one of {TARGET_SPACE_CHOICES}, got {target_space!r}."
            )
        if (
            target_space == TARGET_SPACE_ABSOLUTE
            and rotation_normalization == ROTATION_NORMALIZATION_IDENTITY_CENTERED
        ):
            raise ValueError(
                "processors.action.params.chunk_relative_targets.target_space="
                "'absolute' cannot be combined with rotation_normalization="
                "'identity_centered_scalar': that convention re-centers a "
                "rotation DELTA on the identity, and an absolute rotation "
                "has no such zero -- use rotation_normalization: zscore."
            )
        self._target_space = target_space
        if self._master_follower is not None and target_space == TARGET_SPACE_ABSOLUTE:
            raise ValueError(
                "master_follower currently requires chunk_relative targets"
            )
        frame = targets.get("frame", FRAME_WORLD)
        if frame not in FRAME_CHOICES:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.frame must be "
                f"one of {FRAME_CHOICES}, got {frame!r}."
            )
        self._frame = frame
        # normalization: how the stats file's (mean, std) were derived --
        # "zscore" (default) or "q01_q99" (the VLA normalizer's quantile
        # min-max onto [-1, 1], see chunk_relative_action.NORMALIZATION_CHOICES).
        # The math applied here is the same affine either way; the label is
        # checked against the file's _provenance.normalization (fail-close).
        normalization = targets.get("normalization", NORMALIZATION_ZSCORE)
        if normalization not in NORMALIZATION_CHOICES:
            raise ValueError(
                "processors.action.params.chunk_relative_targets.normalization "
                f"must be one of {NORMALIZATION_CHOICES}, got {normalization!r}."
            )
        self._normalization = normalization

        ratio = targets.get("gripper_ratio_by_domain")
        self._gripper_provenance_checked = False
        if ratio is not None:
            if not isinstance(ratio, dict) or not ratio:
                raise ValueError(
                    "processors.action.params.chunk_relative_targets."
                    "gripper_ratio_by_domain must be a non-empty {episode_type: "
                    "[closed_raw, open_raw]} mapping."
                )
            parsed: Dict[str, Tuple[float, float]] = {}
            for dom, pair in ratio.items():
                if (
                    not isinstance(pair, (list, tuple))
                    or len(pair) != 2
                    or float(pair[0]) == float(pair[1])
                ):
                    raise ValueError(
                        f"gripper_ratio_by_domain[{dom!r}] must be [closed_raw, open_raw] "
                        f"with distinct values, got {pair!r}."
                    )
                parsed[str(dom)] = (float(pair[0]), float(pair[1]))
            self._gripper_ratio_by_domain = parsed
        self._output_keys = self._output_keys | frozenset(
            {
                self.target_key,
                MOT_PROPRIO_CHUNK_START_KEY,
                MOT_ACTION_DOF_MASK_KEY,
                MOT_PROPRIO_CHUNK_START_MASK_KEY,
            }
        )

    # ---------------------------------------------------------------- sidecars
    _bad_sidecar_warned = 0

    def _load_actions_from_sidecar(self, episode, json_path, *, key_mapping=None):
        """Distrust an action ``.npy`` sidecar whose end-effector poses are not
        physically plausible, and read the json instead.

        The base loader trusts ``<episode>.npy`` whenever its shape matches its own
        meta. A corrupt sidecar can have columns in another order than its meta
        claims, returning implausible end-effector positions in metres and a
        normalized target far outside the observed range. The meta's
        ``source_json_size`` is NOT a usable staleness test: a nontrivial fraction
        of sampled x2 / ex sidecars differ from their json in size while their
        positions agree. A range test is cheap (mmapped, a few thousand rows):
        positions beyond ``sidecar_position_limit`` metres (default 3) or rotations
        beyond 7 rad mean "read the json". Whatever still slips through is stopped
        by ``max_abs_normalized``.
        """
        data = super()._load_actions_from_sidecar(
            episode, json_path, key_mapping=key_mapping
        )
        limit = getattr(self, "_sidecar_position_limit", 3.0)
        if not data or limit is None:
            return data
        for key, values in data.items():
            is_position = "cartesian_pos" in key or key.endswith("_position")
            # euler angles in radians; 6D rotation components are bounded by 1
            is_rotation = "rotation" in key
            if not (is_position or is_rotation):
                continue
            arr = np.asarray(values)
            if not arr.size:
                continue
            peak = float(np.nanmax(np.abs(arr)))
            bound = limit if is_position else 7.0
            if peak > bound:
                cls = ChunkRelativeActionProcessor
                cls._bad_sidecar_warned += 1
                if cls._bad_sidecar_warned <= 20 or cls._bad_sidecar_warned % 1000 == 0:
                    logger.warning(
                        "action sidecar ignored, %s reaches %.2f (bound %.1f): %s -> "
                        "reading the json [%d so far in this process]",
                        key,
                        peak,
                        bound,
                        self._sidecar_paths(json_path)[0],
                        cls._bad_sidecar_warned,
                    )
                return None
        return data

    @property
    def target_space(self) -> str:
        """``chunk_relative_targets.target_space`` (see :data:`TARGET_SPACE_CHOICES`)."""
        return self._target_space

    @property
    def target_key(self) -> str:
        """The one action-target key this processor emits for its
        ``target_space``."""
        return (
            MOT_ABSOLUTE_ACTION_KEY
            if self._target_space == TARGET_SPACE_ABSOLUTE
            else MOT_CHUNK_RELATIVE_ACTION_KEY
        )

    # ------------------------------------------------------------------
    # Per-row statistics (lazy, cached per (dataset_type, end_effector_type))
    # ------------------------------------------------------------------

    def _get_chunk_relative_action_stats(
        self, dataset_type: str, end_effector_type: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load once per ``(dataset_type, end_effector_type)``; the
        identity-centered transform, when opted in, is applied here at
        cache-population time (the file itself is always plain zscore)."""
        cache_key = (dataset_type, end_effector_type)
        cached = self._chunk_relative_action_stats_cache.get(cache_key)
        if cached is None:
            self._check_gripper_provenance()
            mean, std = load_chunk_relative_action_stats(
                self._chunk_relative_action_stats_path,
                master_follower=(
                    self._master_follower.contract if self._master_follower else None
                ),
                chunk_size=self._chunk_size,
                dataset_type=dataset_type,
                rotation_normalization=self._rotation_normalization,
                layout=self.chunk_relative_layout,
                end_effector_type=end_effector_type,
                frame=self._frame,
                normalization=self._normalization,
                translation_companding=self._translation_companding,
                translation_step_scale=getattr(self, "_translation_step_scale", None),
            )
            if self._rotation_normalization == ROTATION_NORMALIZATION_IDENTITY_CENTERED:
                mean, std = apply_identity_centered_rotation_convention(
                    mean, std, layout=self.chunk_relative_layout
                )
            cached = (mean, std)
            self._chunk_relative_action_stats_cache[cache_key] = cached
        return cached

    def _check_gripper_provenance(self) -> None:
        """Fail-close, once, at first stats load (not at construction, so a
        recipe can be built for cache warmup before its stats file exists):
        the stats file must have been computed with the SAME gripper mapping,
        otherwise its gripper z-score describes different units than the rows."""
        if getattr(self, "_gripper_provenance_checked", True):
            return
        prov = (
            _load_stats_json(self._chunk_relative_action_stats_path).get("_provenance")
            or {}
        )
        file_ratio = prov.get("gripper_ratio_by_domain")
        if self._gripper_ratio_by_domain is None:
            if file_ratio:
                raise ValueError(
                    f"the stats file {self._chunk_relative_action_stats_path!r} was "
                    "computed with _provenance.gripper_ratio_by_domain but "
                    "chunk_relative_targets.gripper_ratio_by_domain is not set -- "
                    "provide the same gripper mapping in the data config."
                )
            self._gripper_provenance_checked = True
            return
        if file_ratio is None:
            raise ValueError(
                "chunk_relative_targets.gripper_ratio_by_domain is set but the "
                f"stats file {self._chunk_relative_action_stats_path!r} carries no "
                "_provenance.gripper_ratio_by_domain -- recompute the stats with "
                "the same gripper mapping."
            )
        mismatch = {}
        for d, pr in self._gripper_ratio_by_domain.items():
            got = file_ratio.get(d)
            got = tuple(map(float, got)) if got is not None else None
            if got != pr:
                mismatch[d] = (got, pr)
        if mismatch:
            raise ValueError(
                "chunk_relative_targets.gripper_ratio_by_domain differs from the "
                f"stats file's _provenance.gripper_ratio_by_domain for {sorted(mismatch)}: "
                f"{mismatch} -- recompute the stats or fix the config."
            )
        self._gripper_provenance_checked = True

    def _get_chunk_relative_proprio_stats(
        self, dataset_type: str, end_effector_type: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        cache_key = (dataset_type, end_effector_type)
        cached = self._chunk_relative_proprio_stats_cache.get(cache_key)
        if cached is None:
            cached = load_abs_proprio_zscore_stats(
                self._chunk_relative_proprio_stats_path,
                dataset_type=dataset_type,
                layout=self.chunk_relative_layout,
                end_effector_type=end_effector_type,
                normalization=self._normalization,
            )
            self._chunk_relative_proprio_stats_cache[cache_key] = cached
        return cached

    # ------------------------------------------------------------------
    # Missing-DOF helpers
    # ------------------------------------------------------------------

    def _key_level_mask(self, present: torch.Tensor) -> torch.Tensor:
        """``[..., D]`` element presence -> ``[..., D]`` KEY presence: a key
        counts as present at a step only when every one of its dims is
        (a half-present rotation_6d is not a rotation)."""
        mask = torch.zeros_like(present, dtype=torch.bool)
        for slot in self.chunk_relative_layout.slots:
            sl = slot.slice
            mask[..., sl] = present[..., sl].all(dim=-1, keepdim=True)
        return mask

    def _fill_neutral(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Replace masked (missing) positions with the layout's neutral
        element -- 0 for deltas/passthrough, the identity for rotation_6d --
        so the re-anchoring math stays finite; the outputs are zeroed and
        masked afterwards, so these values never reach a consumer."""
        filled = values.clone()
        for slot in self.chunk_relative_layout.slots:
            sl = slot.slice
            neutral = (
                torch.tensor(IDENTITY_ROTATION_6D, dtype=values.dtype)
                if slot.kind == SLOT_ROT6D_DELTA
                else torch.zeros(slot.stop - slot.start, dtype=values.dtype)
            )
            block = filled[..., sl]
            block[~mask[..., sl]] = neutral.expand_as(block)[~mask[..., sl]]
            filled[..., sl] = block
        return filled

    # ------------------------------------------------------------------
    # Row assembly
    # ------------------------------------------------------------------

    def _window_extra_inputs(self, action_data_obs, obs_indices, future_indices):
        if self._master_follower is None:
            return {}
        slices, _ = self._extract_window(
            action_data_obs,
            self.obs_action_keys,
            [obs_indices[-1]] + list(future_indices[:-1]),
            self.action_horizon,
            "right",
        )
        return {"observation_window": torch.from_numpy(np.concatenate(slices, axis=1))}

    def _history_extra_inputs(
        self,
        *,
        episode,
        predictions,
        observations,
        follower_predictions,
        observation_indices,
        future_indices,
        lag_metadata,
        takeover_target_bounds,
    ):
        if not self.history_chunks:
            return {}
        from .interaction_history import build_action_history

        return build_action_history(
            self,
            episode=episode,
            predictions=predictions,
            observations=observations,
            follower_predictions=follower_predictions,
            observation_indices=observation_indices,
            future_indices=future_indices,
            lag_metadata=lag_metadata,
            takeover_target_bounds=takeover_target_bounds,
        )

    def _assemble_action_output(
        self,
        *,
        predict_slices: List[np.ndarray],
        predict_present_mask: List[bool],
        obs_slices: List[np.ndarray],
        obs_present_mask: List[bool],
        episode: Episode,
        action_valid_mask: torch.Tensor,
        is_train: bool,
        rng: Optional[np.random.RandomState],
        observation_window: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """``ActionProcessor``'s own assembly, plus (when ``chunk_relative_
        targets`` is configured) the chunk-relative keys and their masks.
        Runs per row: statistics resolve from THIS row's own
        ``episode.episode_type`` / ``episode.end_effector_type``."""
        result = super()._assemble_action_output(
            predict_slices=predict_slices,
            predict_present_mask=predict_present_mask,
            obs_slices=obs_slices,
            obs_present_mask=obs_present_mask,
            episode=episode,
            action_valid_mask=action_valid_mask,
            is_train=is_train,
            rng=rng,
        )
        if observation_window is not None:
            # Raw follower sequence also feeds the action-only statistics pass.
            result["unnorm_observation_window"] = observation_window
        if self._chunk_size is None:
            return result
        if self._master_follower is not None and observation_window is None:
            raise ValueError(
                "master_follower targets require independent follower observation_window"
            )

        unnorm_action = result.get("unnorm_action")
        if unnorm_action is None or unnorm_action.numel() == 0 or not obs_slices:
            raise ValueError(
                "chunk_relative_targets is configured but this row produced "
                "no unnorm_action / obs window -- predict_action_keys and "
                "obs_action_keys must both be non-empty."
            )
        layout = self.chunk_relative_layout
        # Raw t0 obs (NaN preserved -- unlike ``unnorm_proprioception``,
        # which the base zero-fills), so missing obs DOFs are detectable.
        obs_last = torch.from_numpy(
            np.concatenate(obs_slices, axis=1)[-1:, :].astype(np.float64)
        )
        action64 = unnorm_action.to(torch.float64)
        if (
            action64.shape[-1] != layout.action_dim
            or obs_last.shape[-1] != layout.action_dim
        ):
            raise ValueError(
                f"chunk-relative layout is {layout.action_dim}D but this row has "
                f"action {tuple(action64.shape)} / obs {tuple(obs_last.shape)}"
            )

        action_mask = self._key_level_mask(~torch.isnan(action64))  # [T, D]
        obs_mask = self._key_level_mask(~torch.isnan(obs_last))[0]  # [D]
        window_mask = None
        jump_config = getattr(self, "_action_jump", None)
        if jump_config is not None:
            from .action_jump import check_action_jumps
            # unnorm_action is relative to the ONE observation anchor, before
            # chunk re-anchoring. Prepend its identity pose to include step 0->1.
            neutral = torch.zeros_like(obs_last)
            for slot in layout.rotation_slots:
                neutral[:, slot.slice] = torch.tensor([1., 0., 0., 0., 1., 0.])
            valid = action_mask & action_valid_mask[:, None]
            check_action_jumps(torch.cat([neutral, action64]).numpy(),
                              torch.cat([obs_mask[None], valid]).numpy(), layout, jump_config,
                              label=f'target {episode.path}')
            if observation_window is not None:
                check_action_jumps(observation_window.numpy(),
                                  torch.isfinite(observation_window).numpy(), layout, jump_config,
                                  label=f'follower {episode.path}')
        if observation_window is not None:
            observation_window = observation_window.to(torch.float64)
            window_mask = self._key_level_mask(torch.isfinite(observation_window))
            if not bool(window_mask.all()) and self._missing_dof == MISSING_DOF_RAISE:
                raise ValueError(
                    f"episode {episode.path!r} has missing follower anchor DOFs"
                )
            observation_window = self._fill_neutral(observation_window, window_mask)
        if not (bool(action_mask.all()) and bool(obs_mask.all())):
            if self._missing_dof == MISSING_DOF_RAISE:
                missing_keys = sorted(
                    {
                        slot.key
                        for slot in layout.slots
                        if not bool(action_mask[:, slot.slice].all())
                        or not bool(obs_mask[slot.slice].all())
                    }
                )
                raise ValueError(
                    f"episode {episode.path!r} ({episode.episode_type}) has "
                    f"missing DOFs {missing_keys} (absent key or NaN) and "
                    "chunk_relative_targets.missing_dof='raise' -- set "
                    "missing_dof='mask' to zero-fill and emit "
                    f"{MOT_ACTION_DOF_MASK_KEY}/{MOT_PROPRIO_CHUNK_START_MASK_KEY}."
                )
            action64 = self._fill_neutral(action64, action_mask)
            obs_last = self._fill_neutral(obs_last, obs_mask.unsqueeze(0))

        if self._gripper_ratio_by_domain is not None:
            pair = resolve_gripper_ratio(
                self._gripper_ratio_by_domain,
                episode.episode_type,
                getattr(episode, "end_effector_type", None),
            )
            if pair is None:
                raise ValueError(
                    f"episode {episode.path!r} has episode_type {episode.episode_type!r} "
                    "but chunk_relative_targets.gripper_ratio_by_domain has no entry "
                    "for it (and no 'default') -- every domain must declare its raw "
                    "gripper range (see the action contract)."
                )
            action64 = apply_gripper_opening_ratio(
                action64, pair[0], pair[1], layout=layout
            )
            obs_last = apply_gripper_opening_ratio(
                obs_last, pair[0], pair[1], layout=layout
            )
            if observation_window is not None:
                observation_window = apply_gripper_opening_ratio(
                    observation_window, pair[0], pair[1], layout=layout
                )
        chunk_rel, chunk_start = compute_chunk_relative_targets(
            obs_last.unsqueeze(0),
            action64.unsqueeze(0),
            self._chunk_size,
            layout=layout,
            frame=self._frame,
            observation_window=(
                observation_window.unsqueeze(0)
                if observation_window is not None
                else None
            ),
        )
        chunk_rel = chunk_rel.squeeze(0).to(unnorm_action.dtype)
        chunk_start = chunk_start.squeeze(0).to(unnorm_action.dtype)

        # Chunk 0 starts from the t0 obs; chunk c>0 from the state step
        # (c*chunk_size - 1) moved to, i.e. that step's own (t0-relative)
        # delta -- so its validity is that step's, not a cumulative chain.
        start_mask = torch.stack(
            [obs_mask]
            + [
                action_mask[c * self._chunk_size - 1]
                for c in range(1, action64.shape[0] // self._chunk_size)
            ]
        )  # [C, D]
        if window_mask is not None:
            start_mask = window_mask[:: self._chunk_size]
        target_mask = action_mask & start_mask.repeat_interleave(
            self._chunk_size, dim=0
        )

        dataset_type = episode.episode_type
        end_effector_type = getattr(episode, "end_effector_type", None)
        proprio_mean, proprio_std = self._get_chunk_relative_proprio_stats(
            dataset_type, end_effector_type
        )

        if self._target_space == TARGET_SPACE_ABSOLUTE:
            # The absolute state each step moves to: t0 composed with that
            # step's own t0-relative delta -- so its validity is the step's
            # AND t0's, not a chunk-start chain. Same absolute-state
            # statistics as the chunk-start proprio (same quantity).
            abs_targets = (
                compose_absolute_action_targets(
                    obs_last.unsqueeze(0), action64.unsqueeze(0), layout=layout
                )
                .squeeze(0)
                .to(unnorm_action.dtype)
            )
            target_mask = action_mask & obs_mask.unsqueeze(0)
            result[MOT_ABSOLUTE_ACTION_KEY] = (
                normalize_relative_action_zscore(abs_targets, proprio_mean, proprio_std)
                * target_mask
            )
        else:
            action_mean, action_std = self._get_chunk_relative_action_stats(
                dataset_type, end_effector_type
            )
            limit_m = getattr(self, "_max_delta_m", None)
            if limit_m is not None:
                reach = float(
                    max(
                        (
                            torch.linalg.norm(chunk_rel[..., s.slice], dim=-1).max()
                            for s in layout.slots
                            if s.kind == SLOT_POS_DELTA
                        ),
                        default=torch.zeros(()),
                    )
                )
                if reach > limit_m:
                    raise ValueError(
                        f"chunk-relative translation outlier: |delta|={reach:.3f} m > "
                        f"max_delta_m={limit_m:g} ({dataset_type}) in episode {episode.path!r}"
                    )
            # displacement -> mean velocity per step (a per-step rescale, direction kept),
            # then the length companding, then (mean, std): the order the stats were derived in
            step_scale = getattr(self, "_translation_step_scale", {"type": STEP_SCALE_NONE})
            if step_scale["type"] != STEP_SCALE_NONE:
                chunk_rel = scale_translation_steps(chunk_rel, layout, self._chunk_size, step_scale)
            companding = getattr(self, "_translation_companding", {"type": COMPANDING_NONE})
            if companding["type"] != COMPANDING_NONE:
                chunk_rel = compand_translation(chunk_rel, layout, companding["knee_m"])
            normalized = (
                normalize_relative_action_zscore(chunk_rel, action_mean, action_std)
                * target_mask
            )
            limit = getattr(self, "_max_abs_normalized", None)
            if limit is not None:
                magnitude = torch.nan_to_num(normalized).abs()
                peak = float(magnitude.max())
                if peak > limit:
                    step, dim = divmod(int(magnitude.argmax()), normalized.shape[-1])
                    variant = f"/{end_effector_type}" if end_effector_type else ""
                    raise ValueError(
                        f"chunk-relative target outlier: |z|={peak:.1f} > "
                        f"max_abs_normalized={limit:g} at step {step} dim {dim} "
                        f"({dataset_type}{variant}) in episode {episode.path!r}"
                    )
            result[MOT_CHUNK_RELATIVE_ACTION_KEY] = normalized
        result[MOT_ACTION_DOF_MASK_KEY] = target_mask.to(torch.float32)
        proprio_mask = start_mask
        if dataset_type in getattr(self, "_proprio_drop_domains", ()):
            # No proprioception for this domain (see ``proprio_drop_domains``).
            # Only the EMITTED proprio is blanked: `start_mask` above already
            # did its other job, gating the targets.
            proprio_mask = torch.zeros_like(start_mask)
        result[MOT_PROPRIO_CHUNK_START_KEY] = (
            normalize_relative_action_zscore(chunk_start, proprio_mean, proprio_std)
            * proprio_mask
        )
        result[MOT_PROPRIO_CHUNK_START_MASK_KEY] = proprio_mask.to(torch.float32)
        return result


@register_action_processor("ee20chunkrel")
class ChunkRelativeEE20ActionProcessor(ChunkRelativeActionProcessor):
    """:class:`ChunkRelativeActionProcessor` pinned to the 20D dual-arm EE
    space (position(3) + rotation_6d(6) + gripper(1) per arm, ``follow_*``
    keys): ``predict_action_keys``/``obs_action_keys`` must be exactly that
    declaration (name, order, dim), otherwise construction fails. The
    layout is ``EE20_LAYOUT`` itself, so this space's rotation blocks are
    SO(3) deltas whether or not the recipe lists ``rotation_keys``."""

    @classmethod
    def _registered_name(cls) -> str:
        return "ee20chunkrel"

    def _derive_layout(self) -> ChunkRelativeLayout:
        assert_predict_action_keys_are_chunk_relative(
            {key: self._key_dims[key] for key in self.predict_action_keys}
        )
        configured_obs = tuple(
            (key, self._key_dims[key]) for key in self.obs_action_keys
        )
        expected_obs = tuple(zip(EE20_LAYOUT.obs_keys, EE20_LAYOUT.predict_key_dims))
        if configured_obs != expected_obs:
            raise ValueError(
                f"processors.action.type='ee20chunkrel' requires obs_action_keys "
                f"{expected_obs} (name/order/dim exact match), got "
                f"{configured_obs} -- chunk-start proprio conditioning assumes "
                "this exact absolute 20D dual-arm EE layout."
            )
        return EE20_LAYOUT


__all__ = [
    "ChunkRelativeActionProcessor",
    "ChunkRelativeEE20ActionProcessor",
    "MOT_CHUNK_RELATIVE_ACTION_KEY",
    "MOT_ABSOLUTE_ACTION_KEY",
    "MOT_PROPRIO_CHUNK_START_KEY",
    "MOT_ACTION_DOF_MASK_KEY",
    "MOT_PROPRIO_CHUNK_START_MASK_KEY",
    "MISSING_DOF_CHOICES",
    "TARGET_SPACE_CHOICES",
    "TARGET_SPACE_CHUNK_RELATIVE",
    "TARGET_SPACE_ABSOLUTE",
]
