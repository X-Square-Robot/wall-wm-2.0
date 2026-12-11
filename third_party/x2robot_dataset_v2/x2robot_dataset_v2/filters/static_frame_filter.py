"""StaticFrameFilter -- remove frames where the robot is barely moving.

v1 reference: ``wallx_processor._remove_static_frames_strict()``.

Two normalizer modes
--------------------
1. **Global normalizer** (recommended): When ``normalizer_config`` is
   provided, actions are normalized with pre-computed global statistics
   (same as ActionProcessor).  This matches v1 behaviour and ensures
   consistent scale across episodes.

2. **Per-episode min-max** (legacy fallback): When ``normalizer_config``
   is *not* provided, each episode's action range is independently mapped
   to ``[0, 1]``.  Less accurate but requires no external stats file.

Relative / velocity keys
------------------------
Keys whose name contains one of ``relative_key_substrings`` (default
``("velocity",)``) are treated as per-step values: their raw
(un-normalized) values are used for comparison, and the diff is
``|value|`` rather than ``|value - last|``, because zero already means
"no motion".  Pose keys -- absolute or ``*_relative`` -- must not match:
a pose's ``|value|`` exceeds the threshold on every frame, so nothing
would ever be dropped; they are compared by their change like any other
key.

Rotation keys
-------------
If ``rotation_keys`` and ``rotation_repr`` are configured, the filter
converts raw rotation data (e.g. euler) to the target representation
(e.g. rotation_6d) before normalization, matching ActionProcessor.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np

from x2robot_utils.constants.registry import default_dataset_type

from ..common.episode import Episode
from ..common.normalizer import ActionNormalizerBase, build_action_normalizer
from .base_filter import BaseFilter, FilterResult

logger = logging.getLogger(__name__)

# Static-motion normalization methods, selected explicitly via ``normalize_mode``:
#   global_stats    -> _compute_with_normalizer (requires normalizer_config + action_keys)
#   keyed_minmax    -> _compute_keyed_minmax    (requires action_keys; per-episode min-max)
#   all_keys_minmax -> _compute_legacy          (per-episode min-max over ALL numeric keys)
_NORMALIZE_MODES = ("global_stats", "keyed_minmax", "all_keys_minmax")


def _fingerprint_file_for_cache(path: str) -> dict:
    """Return a content fingerprint for a file referenced by filter config."""
    real_path = os.path.realpath(os.path.expanduser(str(path)))
    try:
        h = hashlib.sha256()
        size = 0
        with open(real_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                size += len(chunk)
                h.update(chunk)
        return {
            "sha256": h.hexdigest(),
            "size": size,
        }
    except FileNotFoundError:
        return {
            "missing": True,
            "path": real_path,
        }
    except OSError as exc:
        return {
            "unreadable": True,
            "path": real_path,
            "error": type(exc).__name__,
        }


def _fingerprint_config_files(
    value: Any,
    *,
    file_keys: Iterable[str] = ("stats_file",),
) -> Any:
    """Replace selected file-path config values with content fingerprints."""
    file_key_set = set(file_keys)

    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in file_key_set and isinstance(v, (str, os.PathLike)):
                out[k] = _fingerprint_file_for_cache(str(v))
            else:
                out[k] = _fingerprint_config_files(v, file_keys=file_key_set)
        return out

    if isinstance(value, list):
        return [_fingerprint_config_files(v, file_keys=file_key_set) for v in value]
    if isinstance(value, tuple):
        return [
            _fingerprint_config_files(v, file_keys=file_key_set) for v in value
        ]

    return copy.deepcopy(value)


class StaticFrameFilter(BaseFilter):
    """Remove frames with negligible action change.

    Two modes are available:

    ``strict`` (default)
        Compare each frame's normalised action vector against the **last
        selected** frame.  If the absolute difference exceeds *threshold* in
        **any** dimension, the frame is kept.  This is the approach used by
        the old ``wallx_processor._remove_static_frames_strict()``.

    ``ratio``
        Compare each frame's normalised action against an absolute threshold.
        The frame is kept if the mean absolute value exceeds *threshold*.

    In both modes, frames in the trailing ``keep_tail_ratio`` portion of the
    episode are **unconditionally kept** (the robot is usually winding down
    and the tail frames are valuable for learning stop behaviour).

    If the :class:`Episode` already carries pre-computed
    ``no_static_frames``, those are used directly (no re-computation).

    Parameters
    ----------
    mode:
        ``"strict"`` or ``"ratio"``.
    threshold:
        Action-difference threshold.  Default ``0.004``.
    keep_tail_ratio:
        Fraction of trailing frames to keep unconditionally.  Default ``0.1``.
    normalizer_config:
        If provided, build a global normalizer (same config format as
        ``processors.action.normalizer_config``).  When absent, falls back
        to per-episode min-max normalization.
        Can be referenced from ``globals.normalizer_config`` via
        ``params.use_globals`` in YAML.
    action_keys:
        Ordered list of action keys to concatenate for the comparison
        vector.  Required when ``normalizer_config`` is set.  For v1 parity,
        configure obs/proprio absolute keys explicitly.  When absent and no
        normalizer is configured, the legacy path falls back to all numeric
        keys from the episode JSON.
    rotation_keys:
        Subset of ``action_keys`` that contain rotation data needing
        conversion before normalization.
        Can be referenced from ``globals.rotation_keys`` via
        ``params.use_globals`` in YAML.
    rotation_repr:
        Target rotation representation (e.g. ``"rotation_6d"``).
        Can be referenced from ``globals.rotation_repr`` via
        ``params.use_globals`` in YAML.
    rotation_source_repr:
        Source rotation representation in raw data (default ``"euler"``).
        Can be referenced from ``globals.rotation_source_repr`` via
        ``params.use_globals`` in YAML.
    compute_velocity_decomposed:
        If not None / not falsy, derive ``velocity_decomposed`` from raw
        chassis fields before key lookup, matching ``ActionProcessor``.
    """

    filter_type = "static_frame"
    DEFAULT_INCLUDE_SOURCE_TYPES = ("action",)
    guarantees_sorted_unique_output = True
    CACHE_KEY_FIELDS = (
        "mode",
        "threshold",
        "scene_change_dims",
        "relative_key_substrings",
        "normalizer_config",
    )

    @classmethod
    def cache_key_params(cls, params):
        """Cache identity: frame-selection params + normalizer CONTENT.

        ``mode``/``threshold`` drive greedy frame selection;
        ``scene_change_dims``/``relative_key_substrings`` alter
        ``no_static_frames`` and stamp ``scene_change_frames`` into the cached
        payload.  The latter two enter the key only when set / non-default so
        keys for configs without them match the historical static-only scheme
        (existing caches keep hitting).

        ``normalizer_config`` enters the key as a CONTENT fingerprint
        (``stats_file`` -> sha256+size via ``_fingerprint_config_files``):
        stats values feed the static/scene threshold math, so changing the
        stats FILE CONTENT must re-key -- while pure path moves stay
        cache-neutral (the original design intent).  Caches written before
        this field joined the key can be accepted transitionally via
        ``X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS=1``
        (:meth:`EpisodeCache.compute_pre_stats_key`).  Rotation params remain
        excluded.
        """
        key_params = {}
        for name in ("mode", "threshold"):
            if name in params:
                key_params[name] = params[name]
        if params.get("scene_change_dims"):
            key_params["scene_change_dims"] = params["scene_change_dims"]
        rel = params.get("relative_key_substrings")
        if rel is not None and list(rel) != ["velocity"]:
            key_params["relative_key_substrings"] = list(rel)
        nc = params.get("normalizer_config")
        if nc:
            # Idempotent: to_config() output is already fingerprinted (the
            # stats_file value is a dict, which the helper deep-copies).
            key_params["normalizer_config"] = _fingerprint_config_files(nc)
        return key_params

    def __init__(
        self,
        mode: str = "strict",
        threshold: float = 0.004,
        keep_tail_ratio: float = 0.1,
        # --- Normalization method (optional, explicit) ---
        normalize_mode: Optional[str] = None,
        # --- Global normalizer (optional) ---
        normalizer_config: Optional[Dict[str, Any]] = None,
        action_keys: Optional[Union[List[str], Dict[str, int]]] = None,
        # --- Rotation conversion (optional) ---
        rotation_keys: Optional[List[str]] = None,
        rotation_repr: Optional[str] = None,
        rotation_source_repr: str = "euler",
        action_key_mapping: Optional[Dict[str, Union[str, List[str]]]] = None,
        compute_velocity_decomposed: Optional[Union[bool, Dict[str, Any]]] = None,
        # --- Scene-change removal (optional, v1 remove_scene_changes) ---
        scene_change_dims: Optional[Dict[str, List[int]]] = None,
        slice_precompute: Optional[bool] = None,
        # Substrings marking a per-step key (velocities) compared by
        # ``|value|`` instead of ``|value - last|``.  Pose keys -- absolute or
        # ``*_relative`` -- must not match: a pose's ``|value|`` exceeds the
        # threshold on every frame, so nothing would ever be dropped.
        relative_key_substrings: tuple = ("velocity",),
    ) -> None:
        if mode not in ("strict", "ratio"):
            raise ValueError(f"mode must be 'strict' or 'ratio', got {mode!r}")
        self.mode = mode
        self.threshold = threshold
        self.keep_tail_ratio = keep_tail_ratio
        self.normalizer_config = (
            copy.deepcopy(normalizer_config) if normalizer_config else None
        )

        # Parse action_keys: accept both list and {key: dim} dict.
        if isinstance(action_keys, dict):
            self.action_keys: Optional[List[str]] = list(action_keys.keys())
            self._key_dims: Dict[str, int] = dict(action_keys)
        else:
            self.action_keys = action_keys
            self._key_dims = {}

        if normalizer_config and not self.action_keys:
            raise ValueError(
                "StaticFrameFilter with normalizer_config requires explicit "
                "action_keys (use obs/proprio absolute keys for v1 parity)."
            )

        # Global normalizer -- inject key_dims for authoritative fallback dims
        self._normalizer: Optional[ActionNormalizerBase] = None
        if normalizer_config:
            self._normalizer = build_action_normalizer(
                normalizer_config, key_dims=self._key_dims or None
            )

        # Resolve the static-motion normalization method into a single explicit
        # field. ``normalize_mode`` lets a config DECLARE the method instead of
        # leaving ``compute()`` to infer it from ``_normalizer is not None``.
        # When unset, the default inference reproduces the historical dispatch
        # exactly (no behavior change): global stats if a normalizer is given,
        # else per-episode keyed min-max when action_keys are set, else the
        # legacy all-keys path.
        if normalize_mode is not None and normalize_mode not in _NORMALIZE_MODES:
            raise ValueError(
                f"normalize_mode must be one of {_NORMALIZE_MODES} or None, "
                f"got {normalize_mode!r}"
            )
        if normalize_mode is not None:
            mode = normalize_mode
        elif self._normalizer is not None:
            mode = "global_stats"
        elif self.action_keys:
            mode = "keyed_minmax"
        else:
            mode = "all_keys_minmax"
        if mode == "global_stats" and self._normalizer is None:
            raise ValueError(
                "normalize_mode='global_stats' requires normalizer_config."
            )
        if mode in ("global_stats", "keyed_minmax") and not self.action_keys:
            raise ValueError(
                f"normalize_mode={mode!r} requires explicit action_keys."
            )
        self.normalize_mode = mode

        # Rotation conversion
        self.rotation_keys: Set[str] = set(rotation_keys or [])
        self.rotation_repr = rotation_repr
        self.rotation_source_repr = rotation_source_repr
        self.action_key_mapping = copy.deepcopy(action_key_mapping or {})
        self.relative_key_substrings = tuple(relative_key_substrings or ("velocity",))

        # velocity_decomposed derivation config (same defaults as ActionProcessor)
        from x2robot_dataset_v2.common.action_derivations import (
            resolve_velocity_decomposed_config,
        )

        self._velocity_enabled = False
        self._velocity_source_keys: List[str] = []
        self._velocity_compute_from: Optional[str] = None
        self._velocity_target_key: str = "velocity_decomposed"
        self._velocity_compute_config: Optional[Dict[str, Any]] = None
        velocity_spec = resolve_velocity_decomposed_config(
            compute_velocity_decomposed
        )
        self.compute_velocity_decomposed = (
            velocity_spec.canonical()
            if velocity_spec is not None and velocity_spec.enabled
            else None
        )
        if velocity_spec is not None and velocity_spec.enabled:
            self._velocity_enabled = True
            self._velocity_source_keys = list(velocity_spec.source_keys)
            self._velocity_compute_from = velocity_spec.compute_from
            self._velocity_target_key = velocity_spec.target_key
            self._velocity_compute_config = velocity_spec.compute_config

        # Build is_relative mask (cached on first use per action_keys)
        self._is_relative_mask: Optional[np.ndarray] = None

        # Scene-change: {model_key: [sub_dims]} selecting flat columns of the
        # concatenated normalized-action vector. Built lazily (needs per-key
        # dims from action_data) alongside the relative mask.
        self.scene_change_dims: Optional[Dict[str, List[int]]] = (
            {str(k): [int(d) for d in v] for k, v in scene_change_dims.items()}
            if scene_change_dims
            else None
        )
        self._scene_change_cols: Optional[np.ndarray] = None
        # Whole-episode static/scene pre-computation in slice() (v1
        # check_episode order). Default: only when scene_change_dims needs it.
        # Explicit true opts in for event chains without scene detection
        # (whole-episode greedy = v1 parity); default false preserves the
        # historical per-(sub-)episode apply() behavior for existing configs
        # (e.g. takeover mode="only" segments were never statically filtered).
        self.slice_precompute: bool = (
            bool(slice_precompute)
            if slice_precompute is not None
            else self.scene_change_dims is not None
        )

        # Fail fast on configs where scene detection can never produce
        # results. Both would otherwise degrade SILENTLY: EventClipFilter
        # treats an absent/empty scene list as "no scene changes" and keeps
        # every event, so the misconfiguration only shows up as bad samples.
        # NOTE: read self.mode, not the local ``mode`` -- the local is reused
        # further up as the resolved normalize_mode.
        if self.scene_change_dims is not None:
            if self.mode == "ratio":
                raise ValueError(
                    "StaticFrameFilter: scene_change_dims requires "
                    "mode='strict' -- ratio mode reduces the per-frame diff "
                    "to a scalar, so per-dimension scene-change detection "
                    "cannot run"
                )
            if not self.slice_precompute:
                raise ValueError(
                    "StaticFrameFilter: scene_change_dims requires the "
                    "slice() pre-pass, but slice_precompute=False was set "
                    "explicitly -- scene_change_frames would never be "
                    "computed and EventClipFilter would silently keep "
                    "events containing scene changes"
                )
            if self.action_keys:
                absent = sorted(set(self.scene_change_dims) - set(self.action_keys))
                if absent:
                    logger.warning(
                        "StaticFrameFilter: scene_change_dims keys %s are not in "
                        "action_keys -- scene-change detection ignores them; "
                        "list them in action_keys to take effect", absent)

    def to_config(self) -> dict:
        """Serialise behavior-affecting params for diagnostics/cache lookup.

        EpisodeCache only uses ``mode`` and ``threshold`` from this payload for
        the primary cache key, but the full config is kept for observability
        and legacy full-filter cache fallback.
        """
        result = super().to_config()
        params = result.setdefault("params", {})

        if self.normalizer_config:
            params["normalizer_config"] = _fingerprint_config_files(
                self.normalizer_config,
                file_keys=("stats_file",),
            )
        else:
            params.pop("normalizer_config", None)

        if not self.action_key_mapping:
            params.pop("action_key_mapping", None)

        if self.compute_velocity_decomposed is None:
            params.pop("compute_velocity_decomposed", None)

        if self.scene_change_dims is None:
            params.pop("scene_change_dims", None)
        else:
            params["scene_change_dims"] = {
                k: list(v) for k, v in self.scene_change_dims.items()
            }

        if not params:
            result.pop("params", None)
        return result

    # --------------------------------------------------------------------- #
    # Slice pre-pass (populate no_static_frames + scene_change_frames so that
    # a downstream EventClipFilter.slice sees them -- FILTER_PRIORITY runs
    # static_frame (1) before event_clip (3), matching v1's check_episode
    # order where static/scene removal is computed before events are split.)
    # --------------------------------------------------------------------- #

    def slice_data(self, episode: Episode) -> List[Episode]:
        from dataclasses import replace

        if not self.slice_precompute:
            return [episode]
        # Respect a pre-populated curated list; don't overwrite.
        if episode.no_static_frames is not None:
            return [episode]
        # Only the action-keyed online modes can compute static/scene here.
        if self.normalize_mode == "all_keys_minmax":
            return [episode]

        full = list(range(episode.st_frame, episode.ed_frame))
        if not full:
            return [episode]

        no_static, scene = self._compute(episode, full)
        if no_static is None:
            # No action data -> leave episode untouched (apply() will no-op too).
            return [episode]
        return [
            replace(
                episode,
                no_static_frames=no_static,
                scene_change_frames=scene,
            )
        ]

    def _compute(
        self,
        episode: Episode,
        frame_indices: List[int],
    ) -> Tuple[Optional[List[int]], Optional[List[int]]]:
        """Single normalize_mode dispatch; always returns ``(keep, scene)``.

        ``keep is None`` signals "no action data" -- ``apply()`` passes frames
        through unchanged and ``slice()`` leaves the episode unstamped.
        ``scene`` is ``None`` when the mode has no scene support (legacy
        ``all_keys_minmax``). Both outputs come from one normalized-action
        matrix, exactly as v1's
        ``_remove_static_frames_and_scene_change_frames``.
        """
        if self.normalize_mode == "global_stats":
            return self._compute_with_normalizer(episode, frame_indices)
        if self.normalize_mode == "keyed_minmax":
            return self._compute_keyed_minmax(episode, frame_indices)
        # all_keys_minmax: legacy per-episode min-max over ALL numeric keys.
        return self._compute_legacy(episode, frame_indices), None

    # --------------------------------------------------------------------- #
    # Core interface
    # --------------------------------------------------------------------- #

    def apply_data(
        self,
        episode: Episode,
        frame_indices: Optional[FilterResult] = None,
    ) -> FilterResult:
        if frame_indices is None:
            frame_indices = list(range(episode.st_frame, episode.ed_frame))

        if not frame_indices:
            return frame_indices

        # ---- Fast path: use pre-computed result if available ----
        if episode.no_static_frames is not None:
            precomputed = set(episode.no_static_frames)
            return [i for i in frame_indices if i in precomputed]

        # ---- Compute from action data ----
        keep, _ = self._compute(episode, frame_indices)
        # keep=None means "no action data": pass through unchanged.
        return frame_indices if keep is None else keep

    def _maybe_build_scene_cols(
        self,
        action_data: Dict[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        """Flat column positions of the scene-change dims in the concatenated
        normalized-action vector (v1 offset walk over ``action_keys``).

        For each key, dim = raw array dim (else declared ``_key_dims`` fallback,
        matching the stacked matrix width). A selected sub-dim ``d`` maps to
        ``offset + d`` only when ``d < dim`` and the key is actually present in
        ``action_data`` -- so scene_change_dims referencing keys absent from the
        config's action_keys produce no columns (v1 parity: those events are
        never dropped)."""
        if not self.scene_change_dims or not self.action_keys:
            return None
        # Column widths must mirror _stack_raw_actions exactly: missing keys
        # occupy _key_dims.get(key, 1) NaN columns, and rotation keys occupy
        # their *converted* width (e.g. euler 3 -> rotation_6d 6) -- otherwise
        # every downstream offset shifts and scene changes are tested on the
        # wrong dims.
        rotation_width = {"euler": 3, "quaternion": 4, "rotation_6d": 6}
        cols: List[int] = []
        offset = 0
        for key in self.action_keys:
            if key in action_data:
                arr = action_data[key]
                dim = arr.shape[1] if arr.ndim >= 2 else 1
                if self.rotation_repr and key in self.rotation_keys:
                    dim = rotation_width.get(self.rotation_repr, dim)
            else:
                dim = int(self._key_dims.get(key, 1))
            if key in self.scene_change_dims and key in action_data:
                for d in self.scene_change_dims[key]:
                    if d < dim:
                        cols.append(offset + d)
            offset += dim
        return np.asarray(cols, dtype=np.int64) if cols else None

    # --------------------------------------------------------------------- #
    # Global normalizer path (matches v1 wallx_processor behaviour)
    # --------------------------------------------------------------------- #

    def _compute_with_normalizer(
        self,
        episode: Episode,
        frame_indices: List[int],
    ) -> Tuple[Optional[List[int]], Optional[List[int]]]:
        """Static frame removal using global normalizer -- matches v1.

        Builds a single ``(N, D)`` raw-action matrix for all candidate frames
        and runs **one** vectorized normalize call (vs the legacy per-frame
        loop). Output is bit-identical to the per-frame version because every
        operation (NaN-mask, normalize, relative-key replace) is element-wise.

        Returns ``(no_static, scene_change)``; see :meth:`_compute` for the
        ``None`` conventions.
        """
        from ..common.action_keys import build_present_mask

        assert self.action_keys is not None
        assert self._normalizer is not None

        action_data = self._load_keyed_action_data(episode)
        if action_data is None:
            logger.debug(
                "StaticFrameFilter: no action data for %s, skipping",
                episode.path,
            )
            return None, None

        if not frame_indices:
            return frame_indices, []

        dataset_type = episode.episode_type or default_dataset_type()
        if dataset_type is None:
            raise ValueError(
                "episode_type is required; set it explicitly or provide "
                "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
            )
        end_effector_type = getattr(episode, "end_effector_type", None)
        present_mask = build_present_mask(self.action_keys, action_data)

        # Build is_relative mask once per filter instance.
        if self._is_relative_mask is None:
            self._is_relative_mask = self._build_relative_mask(
                self.action_keys, action_data, key_dims=self._key_dims,
            )

        raw_actions = self._stack_raw_actions(episode, action_data, frame_indices)
        if raw_actions is None:
            return frame_indices, []

        n_frames = len(frame_indices)
        nan_mask = np.isnan(raw_actions)
        clean = raw_actions.copy()
        clean[nan_mask] = 0.0
        norm = self._normalizer.normalize(
            clean, self.action_keys, dataset_type,
            key_present_mask=present_mask,
            end_effector_type=end_effector_type,
        )
        norm[nan_mask] = 0.0

        # For relative/velocity keys, use raw values (v1 compat).
        if self._is_relative_mask is not None and self._is_relative_mask.any():
            raw_clean = raw_actions.copy()
            raw_clean[np.isnan(raw_clean)] = 0.0
            norm[:, self._is_relative_mask] = raw_clean[:, self._is_relative_mask]

        norm_actions = [norm[i] for i in range(n_frames)]
        sc_cols = self._maybe_build_scene_cols(action_data)
        return self._greedy_select(
            frame_indices, norm_actions, episode, sc_cols=sc_cols,
        )

    def _stack_raw_actions(
        self,
        episode: Episode,
        action_data: Dict[str, np.ndarray],
        frame_indices: List[int],
    ) -> Optional[np.ndarray]:
        """Stack a ``(N, D)`` raw-action matrix over ``action_keys`` for the
        given frames, sampling each action at ``action_st = frame_idx + 1``
        (clamped) per v1 semantics, with optional batched rotation conversion.
        Missing keys are NaN-filled (stats coverage handled by the caller).
        """
        from ..processors.action.rotation import RotationConverter

        assert self.action_keys is not None
        n_frames = len(frame_indices)
        action_sts = np.asarray(
            self.action_indices_for_video(
                episode,
                [idx + 1 for idx in frame_indices],
            ),
            dtype=np.int64,
        )

        column_blocks: List[np.ndarray] = []
        for key in self.action_keys:
            if key not in action_data:
                dim = self._key_dims.get(key, 1)
                column_blocks.append(np.full((n_frames, dim), np.nan))
                continue
            arr = action_data[key]
            if arr.ndim == 1:
                arr = arr[:, np.newaxis]
            sts = np.minimum(action_sts, arr.shape[0] - 1)
            block = arr[sts]  # (N, dim)
            if self.rotation_repr and key in self.rotation_keys:
                block = RotationConverter.convert(
                    block, self.rotation_source_repr, self.rotation_repr,
                )
            column_blocks.append(block)

        if not column_blocks:
            return None
        return np.concatenate(column_blocks, axis=1)  # (N, D)

    def _compute_keyed_minmax(
        self,
        episode: Episode,
        frame_indices: List[int],
    ) -> Tuple[Optional[List[int]], Optional[List[int]]]:
        """No global normalizer, but ``action_keys`` is set: per-episode min-max
        over ONLY those keys.

        Restricts the static-motion signal to the configured channels (e.g.
        master arm joints + gripper) instead of every numeric key in the episode
        JSON (the behaviour of :meth:`_compute_legacy`). Keys are read via
        :meth:`_load_keyed_action_data`, which resolves the ``key[:-1]`` slice
        DSL, so a derived/relative model key mapped to a raw JSON column works.
        All dims are treated as absolute (diff-vs-last); no velocity/relative
        mask is built here.
        """
        action_data = self._load_keyed_action_data(episode)
        if action_data is None:
            logger.debug(
                "StaticFrameFilter: no action data for %s, skipping",
                episode.path,
            )
            return None, None

        if not frame_indices:
            return frame_indices, []

        raw_actions = self._stack_raw_actions(episode, action_data, frame_indices)
        if raw_actions is None:
            return frame_indices, []

        clean = raw_actions.copy()
        clean[np.isnan(clean)] = 0.0

        # Per-episode min-max -> [0, 1] (same scheme as the legacy path).
        a_min = clean.min(axis=0)
        a_max = clean.max(axis=0)
        a_range = a_max - a_min
        a_range[a_range < 1e-8] = 1.0
        norm = (clean - a_min) / a_range

        norm_actions = [norm[i] for i in range(len(frame_indices))]
        sc_cols = self._maybe_build_scene_cols(action_data)
        return self._greedy_select(
            frame_indices, norm_actions, episode, sc_cols=sc_cols,
        )

    # --------------------------------------------------------------------- #
    # Legacy per-episode min-max path
    # --------------------------------------------------------------------- #

    def _compute_legacy(
        self,
        episode: Episode,
        frame_indices: List[int],
    ) -> List[int]:
        """Fallback: per-episode min-max normalization."""
        action_array = self._load_action_array(episode)
        if action_array is None:
            logger.debug(
                "StaticFrameFilter: no action data for %s, skipping",
                episode.path,
            )
            return frame_indices

        total = len(frame_indices)
        if total == 0:
            return []

        max_idx = action_array.shape[0] - 1
        safe_indices = self.action_indices_for_video(episode, frame_indices)
        safe_indices = [min(idx, max_idx) for idx in safe_indices]
        actions = action_array[safe_indices]  # (N, D)

        # Per-episode min-max → [0, 1]
        a_min = actions.min(axis=0)
        a_max = actions.max(axis=0)
        a_range = a_max - a_min
        a_range[a_range < 1e-8] = 1.0
        normalised = (actions - a_min) / a_range

        norm_actions = [normalised[i] for i in range(total)]
        keep, _ = self._greedy_select(frame_indices, norm_actions, episode)
        return keep

    # --------------------------------------------------------------------- #
    # Shared greedy selection (used by both paths)
    # --------------------------------------------------------------------- #

    def _greedy_select(
        self,
        frame_indices: List[int],
        norm_actions: List[np.ndarray],
        episode: Episode,
        sc_cols: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], List[int]]:
        """Greedy frame selection matching v1 logic; returns ``(keep, scene)``.

        Scene-change frames are those whose per-frame ``diff`` exceeds the
        threshold on any ``sc_cols`` column (v1 ``remove_scene_changes``,
        computed from the same diff vector). With ``sc_cols`` None/empty the
        scene list is always empty at zero cost.
        """
        total = len(frame_indices)
        if total == 0:
            return [], []

        # Tail protection boundary
        # v1 uses: origin_frames[i] > num_frames * remove_static_ratio
        # where remove_static_ratio = 1.0 - keep_tail_ratio
        # We replicate with strictly-greater (>) to match v1.
        num_frames = episode.ed_frame - episode.st_frame
        tail_boundary = num_frames * (1.0 - self.keep_tail_ratio)

        keep: List[int] = [frame_indices[0]]  # always keep first
        scene_change: List[int] = []
        last_selected_idx = 0
        track_scene = sc_cols is not None and sc_cols.size > 0

        for i in range(1, total):
            if norm_actions[i].size == 0:
                continue

            if self.mode == "strict":
                # Diff vs last selected (v1 compat)
                abs_diff = np.abs(norm_actions[i] - norm_actions[last_selected_idx])

                # For relative/velocity keys: use |current| instead of |diff|
                if self._is_relative_mask is not None and self._is_relative_mask.any():
                    rel_diff = np.abs(norm_actions[i])
                    diff = np.where(self._is_relative_mask, rel_diff, abs_diff)
                else:
                    diff = abs_diff

                exceeds = (diff > self.threshold).any()
            else:
                # ratio mode
                diff = np.abs(norm_actions[i]).mean()
                exceeds = diff > self.threshold

            if exceeds or frame_indices[i] > tail_boundary:
                keep.append(frame_indices[i])
                last_selected_idx = i

            # Scene change: sample the same diff vector at the selected columns.
            # ratio mode reduces diff to a scalar, so scene columns need strict
            # mode; guard on ndim to stay safe.
            if track_scene and getattr(diff, "ndim", 0) >= 1:
                flat = np.asarray(diff).reshape(-1)
                if flat.shape[0] > int(sc_cols.max()):
                    if (flat[sc_cols] > self.threshold).any():
                        scene_change.append(frame_indices[i])

        return keep, scene_change

    # --------------------------------------------------------------------- #
    # Data loading helpers
    # --------------------------------------------------------------------- #

    def _build_relative_mask(
        self,
        action_keys: List[str],
        action_data: Dict[str, np.ndarray],
        key_dims: Optional[Dict[str, int]] = None,
    ) -> np.ndarray:
        """Build a boolean mask: True for dimensions of *relative* keys.

        A key is relative when its name contains any of
        ``self.relative_key_substrings`` (default ``("velocity",)``).  Relative
        dims use their raw values compared via ``|value|`` instead of
        ``|value - last_selected|`` -- right for per-step quantities such as
        velocities, wrong for any pose key (see ``__init__``).
        """
        dims: List[bool] = []
        for key in action_keys:
            if key_dims is not None and key in key_dims:
                # Use the model-space dimension when provided. This matches the
                # stacked matrix after padding and rotation conversion.
                dim = int(key_dims[key])
            elif key in action_data:
                arr = action_data[key]
                # Infer per-key dimension from raw data for legacy/list configs.
                if arr.ndim == 1:
                    dim = 1
                elif arr.ndim == 2:
                    dim = arr.shape[1]
                else:
                    dim = arr.shape[-1]
            else:
                continue
            is_rel = any(s in key for s in self.relative_key_substrings)
            dims.extend([is_rel] * dim)
        return np.array(dims, dtype=bool)

    def _load_keyed_action_data(
        self, episode: Episode,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Load action data as {key: np.ndarray} from episode JSON."""
        # in-process shared load (discovery/slice/apply/event sub-episodes
        # parse the same file once); the shallow copy isolates the cache:
        # velocity injects target keys into the dict and must not write into
        # the shared object.
        from ._episode_meta import episode_json_path, load_keyed_frames
        json_path = episode_json_path(episode.path)
        if not os.path.isfile(json_path):
            json_path = os.path.join(episode.path, "metadata.json")
        cached = load_keyed_frames(json_path)
        if cached is None:
            return None
        raw = dict(cached)

        if self._velocity_enabled:
            from x2robot_dataset_v2.utils.velocity import (
                maybe_compute_velocity_decomposed,
            )
            raw = maybe_compute_velocity_decomposed(
                raw,
                source_keys=self._velocity_source_keys,
                compute_from=self._velocity_compute_from,
                compute_config=self._velocity_compute_config,
                target_key=self._velocity_target_key,
            )

        # Resolve key mapping
        key_mapping = episode.action_key_mapping or self.action_key_mapping

        # Reuse the canonical slice-DSL resolver (handles ``key[:-1]``) so the
        # filter reads the same raw columns as ActionProcessor. Without this a
        # mapping like ``master_right_joint_pos[:-1]`` would miss via a literal
        # dict lookup and the key would be silently dropped. Lazy import avoids
        # any import cycle.
        from ..processors.action.action_processor import _load_raw_key_array

        result: Dict[str, np.ndarray] = {}
        for model_key in (self.action_keys or []):
            # main: list-valued mapping (multi-dataset configs); pick first
            # present candidate. bus: route each candidate through the slice-DSL
            # resolver so ``key[:-1]`` specs work.
            mapped = key_mapping.get(model_key, model_key) if key_mapping else model_key
            candidates = mapped if isinstance(mapped, list) else [mapped]
            arr = None
            for raw_key in candidates:
                try:
                    arr = _load_raw_key_array(raw, raw_key)
                except (ValueError, TypeError):
                    arr = None
                if arr is not None:
                    break
            if arr is None:
                continue
            result[model_key] = arr

        return result if result else None

    def _load_action_array(self, episode: Episode) -> Optional[np.ndarray]:
        """Load and concatenate all action arrays from the episode JSON.

        Returns a 2-D array of shape ``(num_total_frames, D)`` where *D* is the
        total action dimensionality (all keys concatenated), or ``None`` on
        failure.  Used by the legacy (no-normalizer) path.
        """
        from ._episode_meta import (episode_json_path,
                                    load_action_array_legacy)
        json_path = episode_json_path(episode.path)
        if not os.path.isfile(json_path):
            return None
        return load_action_array_legacy(json_path)   # byte-identical semantics, cached
