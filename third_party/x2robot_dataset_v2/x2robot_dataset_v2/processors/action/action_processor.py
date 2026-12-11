"""ActionProcessor -- unified action + proprioception processing.

Handles:
- Action JSON loading and caching
- Observation (history) and prediction (future) window extraction
- Delta (relative) action computation
- Rotation representation conversion (euler / quaternion / 6D / axis-angle)
- Action discretization (uniform bins / mu-law)
- State augmentation (dropout + noise injection)
- Proprioception normalization (merged from former ProprioProcessor)
- Multiple action modes: flow / ar / trajectory

Backward compatible: the ``process()`` signature is unchanged.
"""

from __future__ import annotations

import json
import logging
import os
import random as _random
import re
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from x2robot_utils.constants.registry import REGISTRY_DEFAULT, default_dataset_type
from x2robot_dataset_v2.common.av_sync import video_to_action_indices
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.action.base import (
    BaseActionProcessor,
    register_action_processor,
)
from x2robot_dataset_v2.processors.action.numeric_policy import (
    NATIVE_V2,
    WALLX_V1,
    build_action_numeric_policy,
)
from x2robot_dataset_v2.common.normalizer import (
    ActionNormalizerBase,
    build_action_normalizer,
    _ActionNormalizer,  # noqa: F401  backward-compat re-export
)
from x2robot_dataset_v2.processors.action.rotation import (
    RotationConverter,  # noqa: F401  backward-compat re-export
    _RotationConverter,  # noqa: F401  backward-compat re-export
)

logger = logging.getLogger(__name__)


# Matches x2robot_dataset v1 ``data_preprocessing`` slice specs, e.g.
# ``master_right_joint_pos[:-1]`` (drop duplicate gripper dim in joint_pos).
_RAW_KEY_SLICE_PATTERN = re.compile(r"^(.+)\[(-?\d+)?:(-?\d+)?\]$")


def _array_from_raw_values(raw_values: Any) -> np.ndarray:
    arr = np.array(raw_values, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    return arr


def _load_raw_key_array(
    raw_data: Dict[str, Any], raw_key_spec: str
) -> Optional[np.ndarray]:
    """Resolve a flat JSON key or slice spec (``key[:-1]``) to a (T, D) array."""
    slice_match = _RAW_KEY_SLICE_PATTERN.match(raw_key_spec)
    if slice_match is None:
        raw_values = raw_data.get(raw_key_spec)
        if raw_values is None:
            return None
        return _array_from_raw_values(raw_values)

    base_key = slice_match.group(1)
    s_str, e_str = slice_match.group(2), slice_match.group(3)
    start = int(s_str) if s_str not in (None, "") else None
    end = int(e_str) if e_str not in (None, "") else None
    raw_values = raw_data.get(base_key)
    if raw_values is None:
        return None
    arr = _array_from_raw_values(raw_values)
    return arr[:, start:end].copy()


# ======================================================================
# Module-level helper
# ======================================================================


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %.3f", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", name, raw, default)
        return default


def _pad_with_value(
    arr: np.ndarray, pad_size: int, padding_dir: str = "right"
) -> np.ndarray:
    """Pad *arr* along axis 0 by repeating the edge value."""
    if pad_size <= 0:
        return arr
    if len(arr) == 0:
        return arr
    if padding_dir == "left":
        pad = np.repeat(arr[:1], pad_size, axis=0)
        return np.concatenate([pad, arr], axis=0)
    else:
        pad = np.repeat(arr[-1:], pad_size, axis=0)
        return np.concatenate([arr, pad], axis=0)


# ======================================================================
# Internal helper classes (private, not exported)
# ======================================================================


class _ActionDiscretizer:
    """Discretize continuous actions into integer bin indices.

    Supports two modes:

    - ``"uniform"``: Uniform quantization into ``num_bins`` bins over
      ``[low, high]``.
    - ``"mu_law"``: Mu-law companding before uniform quantization.
      Provides higher resolution near zero.

    Parameters
    ----------
    num_bins : int
        Number of discrete bins (default 256).
    low : float
        Lower bound of the action range.
    high : float
        Upper bound of the action range.
    mode : str
        ``"uniform"`` or ``"mu_law"``.
    mu : float
        Mu parameter for mu-law companding (only used when ``mode="mu_law"``).
    """

    def __init__(
        self,
        num_bins: int = 256,
        low: float = -1.0,
        high: float = 1.0,
        mode: str = "uniform",
        mu: float = 255.0,
    ) -> None:
        self.num_bins = num_bins
        self.low = low
        self.high = high
        self.mode = mode
        self.mu = mu

    def _mu_law_encode(self, x: np.ndarray) -> np.ndarray:
        """Apply mu-law companding: sign(x) * ln(1 + mu*|x|) / ln(1 + mu)."""
        return np.sign(x) * np.log1p(self.mu * np.abs(x)) / np.log1p(self.mu)

    def _mu_law_decode(self, y: np.ndarray) -> np.ndarray:
        """Inverse mu-law: sign(y) * (1/mu) * ((1+mu)^|y| - 1)."""
        return np.sign(y) * (1.0 / self.mu) * (np.power(1.0 + self.mu, np.abs(y)) - 1.0)

    def discretize(self, actions: np.ndarray) -> np.ndarray:
        """Map continuous actions to integer bin indices.

        Parameters
        ----------
        actions : np.ndarray
            Continuous action values.

        Returns
        -------
        np.ndarray
            Integer bin indices in ``[0, num_bins - 1]``.
        """
        clipped = np.clip(actions, self.low, self.high)
        # Normalize to [-1, 1]
        normalized = 2.0 * (clipped - self.low) / (self.high - self.low) - 1.0
        if self.mode == "mu_law":
            normalized = self._mu_law_encode(normalized)
        # Map to [0, num_bins - 1]
        bins = ((normalized + 1.0) / 2.0 * (self.num_bins - 1)).astype(np.int64)
        return np.clip(bins, 0, self.num_bins - 1)

    def undiscretize(self, tokens: np.ndarray) -> np.ndarray:
        """Map integer bin indices back to continuous values.

        Parameters
        ----------
        tokens : np.ndarray
            Integer bin indices.

        Returns
        -------
        np.ndarray
            Reconstructed continuous action values.
        """
        normalized = tokens.astype(np.float64) / (self.num_bins - 1) * 2.0 - 1.0
        if self.mode == "mu_law":
            normalized = self._mu_law_decode(normalized)
        return normalized * (self.high - self.low) / 2.0 + (self.high + self.low) / 2.0


class _StateAugmentor:
    """State augmentation via random dropout and noise injection.

    Used to improve robustness of proprioception input during training.

    Parameters
    ----------
    dropout_prob : float
        Probability of dropping the entire state vector to zero.
    augmentation_ratio : float
        Probability of applying noise injection per-sample.
    noise_std : float
        Standard deviation of additive Gaussian noise.
    augmentation_dims : list of int or None
        Which dimensions to apply augmentation to. ``None`` means all.
    """

    def __init__(
        self,
        dropout_prob: float = 0.0,
        augmentation_ratio: float = 0.0,
        noise_std: float = 0.01,
        augmentation_dims: Optional[List[int]] = None,
    ) -> None:
        self.dropout_prob = dropout_prob
        self.augmentation_ratio = augmentation_ratio
        self.noise_std = noise_std
        self.augmentation_dims = augmentation_dims

    def augment(
        self,
        state: np.ndarray,
        rng: Optional[np.random.RandomState] = None,
    ) -> np.ndarray:
        """Apply dropout and/or noise to the state.

        Parameters
        ----------
        state : np.ndarray
            State array, shape ``(T, D)`` or ``(D,)``.
        rng : np.random.RandomState or None
            Random number generator for reproducibility.

        Returns
        -------
        np.ndarray
            Augmented state (copy, never modifies input).
        """
        if rng is None:
            rng = np.random.RandomState()

        result = state.copy()

        # Full dropout
        if self.dropout_prob > 0 and rng.random() < self.dropout_prob:
            return np.zeros_like(result)

        # Noise injection
        if self.augmentation_ratio > 0 and rng.random() < self.augmentation_ratio:
            noise = rng.normal(0, self.noise_std, size=result.shape)
            if self.augmentation_dims is not None:
                mask = np.zeros_like(result)
                if result.ndim == 1:
                    mask[self.augmentation_dims] = 1.0
                else:
                    mask[:, self.augmentation_dims] = 1.0
                noise = noise * mask
            result = result + noise

        return result


# ======================================================================
# Main ActionProcessor
# ======================================================================


@register_action_processor("default")
class ActionProcessor(BaseActionProcessor):
    """Unified action + proprioception processor.

    Handles the full action processing pipeline:

    1. Load raw action data from episode JSON (with caching)
    2. Extract observation (history) and prediction (future) windows
    3. Delta (relative) action computation
    4. Optional rotation representation conversion
    5. Optional action discretization
    6. Optional state augmentation
    7. Proprioception normalization (NaN mask + optional normalizer)
    8. Multiple action modes: default, flow, ar, trajectory

    The former ``ProprioProcessor`` logic is now integrated here.

    Parameters
    ----------
    normalizer_config :
        If not None, a dict passed to :func:`build_action_normalizer`.
        The ``type`` key selects the normalizer (``"min_max"``, ``"z_score"``,
        ``"none"``; defaults to ``"min_max"``).  Example::

            {"type": "min_max", "stats_file": "/path/to/stats.json",
             "min_key": "q001", "delta_key": "delta_001",
             "skip_dataset_types": ["x2_multimodal"]}

        The normalizer is applied to proprioception and (optionally) action data.
        Can be provided via ``globals.normalizer_config`` in YAML.
    predict_action_keys :
        Ordered list of model-level action keys for prediction.
    obs_action_keys :
        Ordered list of model-level action keys for observation.
    action_horizon :
        Number of future steps in the prediction window.
    low_dim_obs_horizon :
        Number of past steps in the observation window.
    action_key_mapping :
        Default ``{model_key: raw_json_key}`` mapping. The value may also be
        a list of candidate raw keys, in which case the loader uses the first
        candidate present in the raw JSON. Useful when a single config covers
        multiple datasets that name the same physical quantity differently.
        Can be overridden per-episode via ``Episode.action_key_mapping``.
        Can be provided via ``globals.action_key_mapping`` in YAML.
    action_horizon_ar :
        If > 0, produce a separate ``action_ar`` output by slicing
        the first ``action_horizon_ar`` steps from ``action``.
        ``action_horizon`` is automatically extended to cover both.
    rotation_repr :
        Target rotation representation for rotation keys.
        One of ``"euler"`` | ``"quaternion"`` | ``"rotation_6d"`` |
        ``"axis_angle"`` | ``None`` (no conversion).
        Can be provided via ``globals.rotation_repr`` in YAML.
    rotation_source_repr :
        Source rotation representation in the raw data (default ``"euler"``).
        Can be provided via ``globals.rotation_source_repr`` in YAML.
    rotation_keys :
        Which action keys contain rotation data to convert.
        Can be provided via ``globals.rotation_keys`` in YAML.
    discretizer_config :
        If not None, a dict configuring ``_ActionDiscretizer``:
        ``{"num_bins": 256, "low": -1.0, "high": 1.0, "mode": "uniform"}``.
    augmentor_config :
        If not None, a dict configuring ``_StateAugmentor``:
        ``{"dropout_prob": 0.1, "augmentation_ratio": 0.1, ...}``.
    compute_velocity_decomposed :
        If not None / not falsy, derive ``velocity_decomposed`` from raw
        chassis data while loading the action JSON (mobile-platform support
        previously only available in ``x2robot_dataset`` v1). Recognized
        forms::

            compute_velocity_decomposed: true   # opt-in with v1 defaults

            compute_velocity_decomposed:        # full form
              enabled: true
              source_keys: [velocity_decomposed_odom, velocity_decomposed]
              compute_from: car_pose
              target_key: velocity_decomposed
              compute_config:                   # forwarded to
                sampling_hz: 20                 # process_car_pose_to_base_velocity
                outlier_threshold: 3
                jump_threshold: 1.0
                smooth_iterations: 3
                strong_smooth: true
                velocity_limits:
                  vx: [-0.5, 0.5]
                  vy: [-0.5, 0.5]
                  vyaw: [-1.6, 1.6]

        Defaults match v1 byte-for-byte. Disabled (``False`` / absent) is
        the default; existing pipelines see no behavior change.
    """

    NUMERIC_COMPATIBILITY_DEFAULT = NATIVE_V2

    def __init__(
        self,
        normalizer_config: Optional[Dict[str, Any]] = None,
        predict_action_keys: Optional[Union[List[str], Dict[str, int]]] = None,
        obs_action_keys: Optional[Union[List[str], Dict[str, int]]] = None,
        action_key_mapping: Optional[Dict[str, Union[str, List[str]]]] = None,
        master_follower: Optional[Dict[str, Any]] = None,
        # --- Window strategy (carries all temporal and padding params) ---
        window_strategy: Optional[Any] = None,
        # --- Rotation conversion ---
        rotation_repr: Optional[str] = None,
        rotation_source_repr: str = "euler",
        rotation_keys: Optional[List[str]] = None,
        # --- Self-relative keys (anchor = the predict key's OWN value at the obs
        # frame, NOT the paired obs_action_key). Opt-in; default keeps the legacy
        # behavior (relative to the paired obs key, e.g. master relative to follow).
        # Used to predict master[t+1+k] - master[t] (master's own motion) while the
        # state proprio stays follow — removes the variable master/follow lag from
        # the first step without conditioning on master (unavailable at serving).
        self_relative_keys: Optional[List[str]] = None,
        # --- Discretization ---
        discretizer_config: Optional[Dict[str, Any]] = None,
        # --- State augmentation ---
        augmentor_config: Optional[Dict[str, Any]] = None,
        # --- velocity_decomposed derivation (mobile platform; v1-compat) ---
        compute_velocity_decomposed: Optional[Union[bool, Dict[str, Any]]] = None,
        # --- action NPY sidecar validation ---
        sidecar_validate_ratio: float = 0.0,
        sidecar_validation_report_path: Optional[str] = None,
        # --- Subtask boundary clipping ---
        trunc_action_with_instruction: bool = False,
        # --- Dexterous-hand vendor remap (scatter raw DOF -> human-22) ---
        hand_joint_remap_keys: Optional[List[str]] = None,
        # Explicit action numeric/missing-DOF contract. Supported values are
        # "native_v2" and bit-exact "wallx_v1".
        numeric_compatibility: Optional[str] = None,
        # Deprecated boolean alias retained for existing data configs.
        v1_numeric_parity: Optional[bool] = None,
        # --- Backward compat (ignored if window_strategy is provided) ---
        action_horizon: int = 10,
        action_horizon_flow: int = 0,
        action_horizon_ar: int = 0,
        low_dim_obs_horizon: int = 1,
    ) -> None:
        # Parse predict/obs keys: accept both list and {key: dim} dict.
        # The dict form carries authoritative per-key dimensions used as
        # the normalizer fallback when stats are absent for a dataset type.
        pred_keys_input = predict_action_keys or {}
        obs_keys_input = obs_action_keys or {}
        if isinstance(pred_keys_input, dict):
            self.predict_action_keys: List[str] = list(pred_keys_input.keys())
            _pred_dims: Dict[str, int] = dict(pred_keys_input)
        else:
            self.predict_action_keys = list(pred_keys_input)
            _pred_dims = {}
        if isinstance(obs_keys_input, dict):
            self.obs_action_keys: List[str] = list(obs_keys_input.keys())
            _obs_dims: Dict[str, int] = dict(obs_keys_input)
        else:
            self.obs_action_keys = list(obs_keys_input)
            _obs_dims = {}
        # Merged key_dims covers both predict and obs keys
        self._key_dims: Dict[str, int] = {**_pred_dims, **_obs_dims}

        requested_compatibility = (
            self.NUMERIC_COMPATIBILITY_DEFAULT
            if numeric_compatibility is None
            else str(numeric_compatibility).strip().lower()
        )
        if v1_numeric_parity is not None:
            legacy_compatibility = WALLX_V1 if bool(v1_numeric_parity) else NATIVE_V2
            if (
                numeric_compatibility is not None
                and requested_compatibility != legacy_compatibility
            ):
                raise ValueError(
                    "numeric_compatibility and deprecated "
                    "v1_numeric_parity select different action contracts: "
                    f"{requested_compatibility!r} != "
                    f"{legacy_compatibility!r}"
                )
            requested_compatibility = legacy_compatibility
        self._numeric_policy = build_action_numeric_policy(requested_compatibility)
        self.numeric_compatibility = self._numeric_policy.name
        # Public compatibility alias for callers that still inspect the old
        # attribute. Internal behavior is delegated to the policy.
        self.v1_numeric_parity = self._numeric_policy.is_wallx_v1

        # Normalizer -- inject key_dims so fallback dims are authoritative.
        self._normalizer: Optional[ActionNormalizerBase] = None
        if normalizer_config:
            normalizer_config = self._numeric_policy.prepare_normalizer_config(
                normalizer_config
            )
            self._normalizer = build_action_normalizer(
                normalizer_config, key_dims=self._key_dims or None
            )
        self.action_key_mapping = action_key_mapping or {}
        # Dexterous-hand keys that must be scattered to the canonical human-22
        # layout via a per-source ``end_effector_type`` vendor tag.
        self._hand_remap_keys = set(
            hand_joint_remap_keys
            if hand_joint_remap_keys is not None
            else ["follow_left_hand_joint_pos", "follow_right_hand_joint_pos"]
        )

        # Temporal params: prefer window_strategy, fall back to explicit params
        ws = window_strategy
        self.action_horizon = (
            getattr(ws, "action_horizon", action_horizon) if ws else action_horizon
        )
        self.action_horizon_ar = (
            getattr(ws, "action_horizon_ar", action_horizon_ar)
            if ws
            else action_horizon_ar
        )
        self.low_dim_obs_horizon = (
            getattr(ws, "obs_horizon", low_dim_obs_horizon)
            if ws
            else low_dim_obs_horizon
        )
        # Padding policy: read from window_strategy (window: block in YAML)
        self.left_padding = ws.left_padding if ws is not None else True
        self.right_padding = ws.right_padding if ws is not None else True
        # Ensure action_horizon covers ar
        if self.action_horizon_ar > 0:
            self.action_horizon = max(self.action_horizon, self.action_horizon_ar)

        # Rotation converter
        self.rotation_repr = rotation_repr
        self.rotation_source_repr = rotation_source_repr
        self.rotation_keys = set(rotation_keys) if rotation_keys else set()
        self.self_relative_keys = (
            set(self_relative_keys) if self_relative_keys else set()
        )
        self._rotation_converter = RotationConverter()

        # Discretizer
        self._discretizer: Optional[_ActionDiscretizer] = None
        if discretizer_config:
            self._discretizer = _ActionDiscretizer(**discretizer_config)

        # Augmentor
        self._augmentor: Optional[_StateAugmentor] = None
        if augmentor_config:
            self._augmentor = _StateAugmentor(**augmentor_config)

        # velocity_decomposed derivation config (off by default)
        from x2robot_dataset_v2.common.action_derivations import (
            resolve_velocity_decomposed_config,
        )

        self._velocity_enabled = False
        self._velocity_source_keys: List[str] = []
        self._velocity_compute_from: Optional[str] = None
        self._velocity_target_key: str = "velocity_decomposed"
        self._velocity_compute_config: Optional[Dict[str, Any]] = None
        velocity_spec = resolve_velocity_decomposed_config(compute_velocity_decomposed)
        if velocity_spec is not None and velocity_spec.enabled:
            self._velocity_enabled = True
            self._velocity_source_keys = list(velocity_spec.source_keys)
            self._velocity_compute_from = velocity_spec.compute_from
            self._velocity_target_key = velocity_spec.target_key
            self._velocity_compute_config = velocity_spec.compute_config

        # Subtask-boundary clipping: when True, the future window is clipped
        # so it does not cross the current frame's subtask end boundary
        # (``period_ed`` written by the text processor). The right-padding
        # logic in ``_extract_prediction_window`` then refills to ``horizon``
        # using the last valid value.
        self.trunc_action_with_instruction = trunc_action_with_instruction

        # Cache: {episode_path: {key: np.ndarray}}
        self._action_cache: Dict[str, Dict[str, np.ndarray]] = OrderedDict()
        self._action_io_info_cache: Dict[str, Dict[str, Any]] = {}
        self._action_cache_sizes: Dict[str, int] = {}
        self._action_cache_bytes = 0
        self._action_cache_max_bytes = max(0, _env_int("X2ROBOT_ACTION_CACHE_MAX_MIB", 64)) * 2**20
        self._action_cache_max_entries = max(0, _env_int("X2ROBOT_ACTION_CACHE_MAX_ENTRIES", 64))
        self._last_action_io_info: Optional[Dict[str, Any]] = None
        self.slow_action_warn_s = _env_float("X2ROBOT_SLOW_ACTION_WARN_S", 2.0)
        self._slow_action_warn_max = _env_int("X2ROBOT_SLOW_IO_WARN_MAX", 200)
        self._slow_action_warn_count = 0
        self.sidecar_validate_ratio = max(0.0, min(1.0, float(sidecar_validate_ratio)))
        self.sidecar_validation_report_path = sidecar_validation_report_path

        # Compute output keys dynamically based on configuration
        keys = {
            "action",
            "unnorm_action",
            "obs",
            "proprioception",
            "unnorm_proprioception",
            "agent_pos_mask",
            # Per-frame [ah] bool flagging real future timesteps vs right-pad.
            # Consumed by pi0 (mask_padded_action_loss); other epilogues pass through.
            "action_valid_mask",
        }
        if self.action_horizon_ar > 0:
            keys.add("action_ar")
        if self._discretizer is not None:
            keys.add("action_tokens")
        self._output_keys = frozenset(keys)
        self._master_follower = None
        if master_follower:
            from .master_follower import MasterFollowerStreams

            if self.self_relative_keys:
                raise ValueError(
                    "master_follower requires follower anchors, not self_relative_keys"
                )
            self._master_follower = MasterFollowerStreams(
                master_follower, self.predict_action_keys, self.obs_action_keys
            )
            self._output_keys |= {"master_follower_lag", "observation_valid_mask"}

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline entry: extract context from data dict, run process().

        If the sample has no episode with action JSON, return data unchanged.
        """
        episode = data.get("_episode")
        if episode is None:
            return data

        _rng_py = data.get("_rng")  # random.Random seeded from tagged_idx
        _np_rng = (
            np.random.RandomState(_rng_py.getrandbits(32))
            if _rng_py is not None
            else None
        )
        self._last_action_io_info = None
        t0 = time.perf_counter()
        recovery_kwargs = {}
        if "_takeover_target_bounds" in data:
            recovery_kwargs = {
                "takeover_target_bounds": data["_takeover_target_bounds"],
                "takeover_recovery": True,
            }
        result = self.process(
            episode,
            frame_idx=data.get("frame_idx", 0),
            local_idx=data.get("_frame_local_idx", 0),
            is_train=data.get("_is_train", True),
            rng=_np_rng,
            period_ed=data.get("period_ed"),
            **recovery_kwargs,
        )
        duration_s = time.perf_counter() - t0
        self._maybe_warn_slow_action_processing(
            episode=episode,
            frame_idx=data.get("frame_idx", 0),
            local_idx=data.get("_frame_local_idx", 0),
            period_ed=data.get("period_ed"),
            duration_s=duration_s,
        )
        if result:
            data.update(result)
        data.pop("_takeover_target_bounds", None)
        return data

    def _maybe_warn_slow_action_processing(
        self,
        *,
        episode: Episode,
        frame_idx: int,
        local_idx: int,
        period_ed: Optional[int],
        duration_s: float,
    ) -> None:
        threshold_s = self.slow_action_warn_s
        if threshold_s <= 0.0 or duration_s < threshold_s:
            return
        if self._slow_action_warn_count >= self._slow_action_warn_max:
            return
        self._slow_action_warn_count += 1

        info = self._last_action_io_info or {}
        logger.warning(
            "Slow action processing: duration=%.3fs threshold=%.3fs "
            "episode_path=%s frame_idx=%s local_idx=%s period_ed=%s "
            "storage=%s cache_hit=%s action_load_s=%s json_path=%s "
            "npy_path=%s meta_path=%s sidecar_status=%s "
            "predict_keys=%s obs_keys=%s action_horizon=%d obs_horizon=%d "
            "hint=check action sidecar npy/meta availability and whether "
            "memmap random access or JSON fallback is causing tail latency",
            duration_s,
            threshold_s,
            episode.path,
            frame_idx,
            local_idx,
            period_ed,
            info.get("storage", "<unknown>"),
            info.get("cache_hit", "<unknown>"),
            info.get("load_duration_s", "<unknown>"),
            info.get("json_path", "<unknown>"),
            info.get("npy_path", "<unknown>"),
            info.get("meta_path", "<unknown>"),
            info.get("sidecar_status", "<unknown>"),
            self.predict_action_keys,
            self.obs_action_keys,
            self.action_horizon,
            self.low_dim_obs_horizon,
        )

    # ------------------------------------------------------------------
    # Public API (backward compatible)
    # ------------------------------------------------------------------

    def process(
        self,
        episode: Episode,
        frame_idx: int,
        local_idx: int,
        is_train: bool = True,
        rng: Optional[np.random.RandomState] = None,
        period_ed: Optional[int] = None,
        takeover_target_bounds=None,
        takeover_recovery: bool = False,
    ) -> Dict[str, Any]:
        """Extract action windows and proprioception for the given frame.

        Parameters
        ----------
        episode :
            Episode metadata.  ``episode.no_static_frames`` (set by the
            filter chain during dataset construction) provides the list of
            valid frame indices; falls back to the full
            ``[st_frame, ed_frame)`` range when ``None``.
        frame_idx :
            Actual frame index in the video.
        local_idx :
            Index within the episode's valid frame list.
        is_train :
            Whether this is training mode (affects augmentation).
        rng :
            Optional random state for reproducible augmentation.
        period_ed :
            Subtask end boundary (exclusive upper bound on frame index)
            written by the text processor's ``_get_frame_instruction``.
            When ``trunc_action_with_instruction=True`` and this is not
            ``None``, future frames ``>= period_ed`` are dropped before
            slicing the action window. The right-padding logic then
            refills to ``action_horizon`` using the last valid value.
            Text ranges are matched as half-open ranges, but the text
            processor passes ``end_frame + 1`` here so ``idx == end_frame``
            remains available as the boundary-reaching action.

        Returns
        -------
        dict with:
            ``action`` -- normalized prediction action ``(action_horizon, D_pred)``
            ``unnorm_action`` -- un-normalized prediction action (same shape)
            ``obs`` -- dict with ``agent_pos`` tensor ``(low_dim_obs_horizon, D_obs)``
            ``proprioception`` -- normalized proprioception tensor
            ``unnorm_proprioception`` -- original (un-normalized) proprioception
            ``agent_pos_mask`` -- mask of valid (non-NaN) values
            If ``action_horizon_ar > 0``: ``action_ar`` sliced from ``action``
            If discretizer configured: ``action_tokens`` integer tensor
        """
        action_data_pred, action_data_obs = self._load_actions(episode)
        if action_data_pred is None:
            return {}

        # Valid frames: from filter chain (episode.no_static_frames),
        # or full range as fallback when no filters are configured.
        valid_frames = episode.no_static_frames
        if valid_frames is None:
            valid_frames = list(range(episode.st_frame, episode.ed_frame))
        anchor_pos = int(getattr(episode, "iter_st", 0) or 0) + int(local_idx)

        # Compute observation and future frame indices
        obs_indices = valid_frames[
            max(anchor_pos - self.low_dim_obs_horizon + 1, 0) : anchor_pos + 1
        ]
        future_indices = valid_frames[
            anchor_pos + 1 : anchor_pos + 1 + self.action_horizon
        ]
        if self.trunc_action_with_instruction and period_ed is not None:
            future_indices = [idx for idx in future_indices if idx < period_ed]

        # Keep all window/annotation logic in video coordinates. Convert once,
        # immediately before indexing the raw action arrays.
        av_sync_lag = int(episode.av_sync_lag)
        obs_indices = video_to_action_indices(obs_indices, av_sync_lag)
        future_indices = video_to_action_indices(future_indices, av_sync_lag)
        observation_future_indices = list(future_indices)
        follower_predictions = action_data_pred

        window_inputs = self._window_extra_inputs(
            action_data_obs, obs_indices, future_indices
        )
        lag_metadata = None
        lag_valid = None
        if self._master_follower is not None:
            from x2robot_dataset_v2.common.master_follower_lag import (
                aligned_master_indices,
            )

            action_data_pred, lag_metadata = self._master_follower.resolve(
                episode,
                action_data_pred,
                action_data_obs,
                lambda mapping: self._load_prediction_mapping(episode, mapping),
            )
            if lag_metadata["source"] != "single_stream":
                future_indices, lag_valid = aligned_master_indices(
                    future_indices,
                    lag=lag_metadata["lag"],
                    length=len(next(iter(action_data_pred.values()))),
                )
                future_indices = future_indices.tolist()

        # Per-frame action_valid_mask: True for real future frames, False for
        # right-pad timesteps. pi0 consumes this in mask_padded_action_loss
        # for masked-mean loss reduce; other epilogues pass it through.
        valid_action_len = min(len(future_indices), self.action_horizon)
        action_valid_mask = torch.zeros(self.action_horizon, dtype=torch.bool)
        action_valid_mask[:valid_action_len] = True
        observation_valid_mask = action_valid_mask.clone()
        if lag_valid is not None:
            action_valid_mask[:valid_action_len] &= torch.from_numpy(
                lag_valid[:valid_action_len]
            )

        # -- Observation actions --
        obs_slices, obs_present_mask = self._extract_window(
            action_data_obs,
            self.obs_action_keys,
            obs_indices,
            self.low_dim_obs_horizon,
            "left",
        )

        # -- Prediction actions (default horizon) --
        predict_slices, predict_present_mask = self._extract_prediction_window(
            action_data_pred,
            future_indices,
            obs_slices,
            self.action_horizon,
            obs_indices=obs_indices,
        )

        if takeover_recovery:
            from x2robot_dataset_v2.common.takeover_recovery import supervision_masks

            bounds = (
                tuple(int(t) + av_sync_lag for t in takeover_target_bounds)
                if takeover_target_bounds is not None
                else None
            )
            action_supervised, video_supervised = supervision_masks(
                observation_future_indices, future_indices, bounds
            )
            if bounds is not None and not action_supervised.all():
                # Never expose idle master poses as autonomous action history.
                # Convert real follower execution using exactly the same
                # representation and chunk anchors as supervised targets.
                feedback, feedback_present = self._extract_prediction_window(
                    follower_predictions,
                    observation_future_indices,
                    obs_slices,
                    self.action_horizon,
                    obs_indices=obs_indices,
                )
                replace_rows = np.zeros(self.action_horizon, dtype=bool)
                replace_rows[:valid_action_len] = ~action_supervised[:valid_action_len]
                predict_slices = [
                    np.where(replace_rows[:, None], f, p)
                    for p, f in zip(predict_slices, feedback)
                ]
                predict_present_mask = [
                    a and b for a, b in zip(predict_present_mask, feedback_present)
                ]

        result = self._assemble_action_output(
            predict_slices=predict_slices,
            predict_present_mask=predict_present_mask,
            obs_slices=obs_slices,
            obs_present_mask=obs_present_mask,
            episode=episode,
            action_valid_mask=action_valid_mask,
            is_train=is_train,
            rng=rng,
            **window_inputs,
        )
        result.update(
            self._history_extra_inputs(
                episode=episode,
                predictions=action_data_pred,
                observations=action_data_obs,
                follower_predictions=follower_predictions,
                observation_indices=obs_indices,
                future_indices=observation_future_indices,
                lag_metadata=lag_metadata,
                takeover_target_bounds=takeover_target_bounds,
            )
        )
        if lag_metadata is not None:
            result["master_follower_lag"] = json.dumps(lag_metadata, sort_keys=True)
            result["observation_valid_mask"] = observation_valid_mask
        if takeover_recovery:
            result["action_supervision_mask"] = torch.zeros(
                self.action_horizon, dtype=torch.bool
            )
            result["observation_supervision_mask"] = torch.zeros(
                self.action_horizon, dtype=torch.bool
            )
            result["action_supervision_mask"][:valid_action_len] = torch.from_numpy(
                action_supervised[:valid_action_len]
            )
            result["observation_supervision_mask"][:valid_action_len] = (
                torch.from_numpy(video_supervised[:valid_action_len])
            )
        return result

    def _window_extra_inputs(self, action_data_obs, obs_indices, future_indices):
        """Subclass seam for additional observations on the unshifted timeline."""
        return {}

    def _history_extra_inputs(self, **inputs):
        return {}

    def _load_prediction_mapping(self, episode, mapping):
        json_path = self._find_action_json(episode)
        if json_path is None:
            raise ValueError(f"episode {episode.path!r} has no action source")
        values = self._load_actions_from_sidecar(
            episode, json_path, key_mapping=mapping
        )
        if values is None or not set(mapping).issubset(values):
            values = self._load_actions_from_json(
                episode, json_path, key_mapping=mapping
            )
        return values, json_path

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
    ) -> Dict[str, Any]:
        """Normalize the extracted windows and build the result dict.

        Shared tail of :meth:`process`; also used by window-shape variants
        (e.g. the ``vga_event`` processor, which computes different indices
        but assembles the output identically).
        """
        action_np = (
            np.concatenate(predict_slices, axis=1) if predict_slices else np.empty((0,))
        )
        obs_action = (
            torch.from_numpy(np.concatenate(obs_slices, axis=1))
            if obs_slices
            else torch.empty(0)
        )

        # -- Normalize prediction action --
        # NaN->0 before normalization (matches wall-x v1 batch-level order)
        dataset_type = episode.episode_type
        end_effector_type = getattr(episode, "end_effector_type", None)
        action_nan_mask = (
            np.isnan(action_np)
            if action_np.size > 0
            else np.zeros_like(action_np, dtype=bool)
        )
        if self._normalizer is not None and action_np.size > 0:
            unnorm_action = torch.from_numpy(action_np.copy())
            action_np_clean = action_np.copy()
            action_np_clean[action_nan_mask] = 0.0
            norm_arr = self._normalizer.normalize(
                action_np_clean,
                self.predict_action_keys,
                dataset_type,
                key_present_mask=predict_present_mask,
                end_effector_type=end_effector_type,
            )
            norm_arr = self._numeric_policy.finalize_normalized_action(
                norm_arr, action_nan_mask
            )
            action = torch.from_numpy(norm_arr)
        else:
            action = (
                torch.from_numpy(action_np) if action_np.size > 0 else torch.empty(0)
            )
            unnorm_action = action.clone()

        action, unnorm_action = self._numeric_policy.finalize_action_tensors(
            action, unnorm_action
        )

        result: Dict[str, Any] = {
            "action": action,
            "unnorm_action": unnorm_action,
            "action_valid_mask": action_valid_mask,
            "obs": {"agent_pos": obs_action[: self.low_dim_obs_horizon, :]},
        }
        if action_np.size > 0:
            dof_mask = self._numeric_policy.explicit_dof_mask(action_nan_mask)
            if dof_mask is not None:
                result["dof_mask"] = dof_mask

        # -- AR action: slice from the already-normalized action --
        if self.action_horizon_ar > 0 and action.numel() > 0:
            result["action_ar"] = action[: self.action_horizon_ar]

        # -- Discretization (operates on normalized action) --
        if self._discretizer is not None and action.numel() > 0:
            result["action_tokens"] = torch.from_numpy(
                self._discretizer.discretize(action.numpy())
            )

        # -- Proprioception (merged from ProprioProcessor) --
        agent_pos = result["obs"].get("agent_pos")
        if agent_pos is not None and agent_pos.numel() > 0:
            propri_result = self._process_proprioception(
                agent_pos,
                dataset_type,
                is_train=is_train,
                rng=rng,
                key_present_mask=obs_present_mask,
                end_effector_type=end_effector_type,
            )
            result.update(propri_result)

        return result

    # ------------------------------------------------------------------
    # Proprioception processing (merged from ProprioProcessor)
    # ------------------------------------------------------------------

    def _process_proprioception(
        self,
        agent_pos: torch.Tensor,
        dataset_name: Optional[str] = REGISTRY_DEFAULT,
        is_train: bool = True,
        rng: Optional[np.random.RandomState] = None,
        key_present_mask: Optional[List[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Normalize proprioception data, generate NaN mask, apply augmentation.

        Parameters
        ----------
        agent_pos :
            Observation action tensor ``(obs_horizon, D)``.
        dataset_name :
            Dataset type string for normalizer dispatch.  When omitted, the
            deployment registry's ``default_dataset_type`` is used.
        is_train :
            Whether training mode (affects augmentation).
        rng :
            Random state for augmentation.
        key_present_mask :
            Per-key presence flags from :meth:`_extract_window` for
            ``obs_action_keys``.  Forwarded to the normalizer for stats
            coverage validation.

        Returns
        -------
        dict with ``proprioception``, ``unnorm_proprioception``, ``agent_pos_mask``.
        """
        result: Dict[str, Any] = {}

        if dataset_name is REGISTRY_DEFAULT:
            dataset_name = default_dataset_type()
            if dataset_name is None:
                raise ValueError(
                    "dataset_name is required; set it explicitly or provide "
                    "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
                )

        if not isinstance(agent_pos, torch.Tensor):
            agent_pos = torch.tensor(agent_pos, dtype=torch.float32)

        # NaN mask
        agent_pos_mask = (~torch.isnan(agent_pos)).float()
        agent_pos = agent_pos.clone()
        agent_pos.nan_to_num_(nan=0.0)

        result["unnorm_proprioception"] = agent_pos.clone()
        result["agent_pos_mask"] = agent_pos_mask

        # State augmentation (training only)
        if is_train and self._augmentor is not None:
            augmented = self._augmentor.augment(agent_pos.numpy(), rng=rng)
            agent_pos = torch.from_numpy(augmented).float()

        # Normalization
        if self._normalizer is not None:
            norm_arr = self._normalizer.normalize(
                agent_pos.numpy(),
                self.obs_action_keys,
                dataset_name,
                key_present_mask=key_present_mask,
                end_effector_type=end_effector_type,
            )
            result["proprioception"] = self._numeric_policy.finalize_proprioception(
                torch.from_numpy(norm_arr)
            )
        else:
            result["proprioception"] = agent_pos

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _convert_rotation(self, values: np.ndarray) -> np.ndarray:
        """Convert rotations under the selected compatibility contract."""
        return self._numeric_policy.convert_rotation(
            values,
            self.rotation_source_repr,
            self.rotation_repr,
        )

    def _relative_rotation(
        self,
        rotations: np.ndarray,
        state: np.ndarray,
    ) -> np.ndarray:
        return self._numeric_policy.relative_rotation(
            rotations,
            state,
            self.rotation_repr,
        )

    def _infer_key_dim(self, key: str, default: Optional[int] = 1) -> Optional[int]:
        """Infer the output dimension for a key (after rotation conversion).

        Returns ``default`` when the width is not *authoritatively* known
        (no rotation repr, no declared ``key_dims`` entry, no normalizer
        stats). Callers that fill missing keys pass ``default=1``; callers
        that truncate raw windows pass ``default=None`` so that list-form
        (undeclared) keys keep their natural raw width instead of being
        silently sliced to a single column.
        """
        if self.rotation_repr and key in self.rotation_keys:
            if self.rotation_repr == "rotation_6d":
                return 6
            elif self.rotation_repr == "quaternion":
                return 4
            elif self.rotation_repr == "axis_angle":
                return 3
        # Authoritative key_dims (from predict/obs_action_keys dict in YAML)
        if key in self._key_dims:
            return self._key_dims[key]
        # Try normalizer stats
        if self._normalizer is not None and hasattr(self._normalizer, "_stats"):
            for dtype_stats in self._normalizer._stats.values():
                key_stats = dtype_stats.get(key, {})
                for v in key_stats.values():
                    if isinstance(v, list):
                        return len(v)
        return default  # not authoritative

    def _apply_hand_remap(
        self, episode: Episode, model_key: str, arr: np.ndarray
    ) -> np.ndarray:
        """Mandatory scatter for a dexterous-hand key: require a vendor tag."""
        vendor = getattr(episode, "end_effector_type", None)
        if not vendor:
            raise ValueError(
                f"Episode {episode.path!r}: dexterous-hand key {model_key!r} requires "
                f"an end_effector_type tag and a matching entry in the deployment's "
                f"X2ROBOT_HAND_REMAPS_PATH table."
            )
        return self._remap_hand_joints(arr, vendor)

    def _assert_key_width(
        self, episode: Episode, model_key: str, arr: np.ndarray
    ) -> None:
        """Strict width check: loaded feature width must equal the declared dim.

        Only applies to keys declared in dict form (``{key: dim}``). Rotation
        keys are skipped because their width changes during downstream
        rotation-representation conversion.
        """
        expected = self._key_dims.get(model_key)
        if expected is None:
            return
        if self.rotation_repr and model_key in self.rotation_keys:
            return
        width = 1 if arr.ndim == 1 else arr.shape[1]
        if width != expected:
            raise ValueError(
                f"Episode {episode.path!r}: action key {model_key!r} has raw "
                f"feature width {width} != declared dim {expected} in "
                f"predict/obs_action_keys. Fix the data or the declared dim "
                f"(silent tail-padding is not supported)."
            )

    def _remap_hand_joints(self, arr: np.ndarray, vendor: str) -> np.ndarray:
        """Scatter a vendor's raw hand-joint vector onto the canonical human-22.

        ``arr`` is ``(T, raw_dof)``. Returns ``(T, 22)`` where canonical slot
        ``c`` is filled from ``arr[:, canon_to_raw[c]]`` (NaN where the vendor
        lacks that DOF). The interior NaN slots are excluded from the loss by
        the epilogue's ``dof_mask = ~isnan(action)``.
        """
        from x2robot_dataset_v2.processors.action.hand_joint_maps import (
            HUMAN_HAND_DOF,
            get_remap,
        )

        spec = get_remap(vendor)
        if spec is None:
            raise ValueError(
                f"Unknown end_effector_type {vendor!r}; provide its hand remap "
                f"table through the X2ROBOT_HAND_REMAPS_PATH configuration."
            )
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        raw_dof = spec["raw_dof"]
        canon_to_raw = spec["canon_to_raw"]
        if arr.shape[1] != raw_dof:
            raise ValueError(
                f"end_effector_type[{vendor!r}]: raw feature width {arr.shape[1]} "
                f"!= expected raw_dof {raw_dof}. Check the data or the vendor table."
            )
        out = np.full((arr.shape[0], HUMAN_HAND_DOF), np.nan, dtype=arr.dtype)
        for c, raw_idx in enumerate(canon_to_raw):
            if raw_idx is not None:
                out[:, c] = arr[:, raw_idx]
        return out

    def _extract_window(
        self,
        action_data: Dict[str, np.ndarray],
        keys: List[str],
        indices: List[int],
        target_len: int,
        pad_dir: str,
    ) -> Tuple[List[np.ndarray], List[bool]]:
        """Extract and pad a window for the given keys.

        Returns
        -------
        (slices, present_mask)
            ``present_mask[i]`` is True iff ``keys[i]`` had real raw data
            (i.e. the slice carries actual values rather than NaN-padding).
            Pass it to ``normalizer.normalize(..., key_present_mask=mask)``.
        """
        slices = []
        present_mask: List[bool] = []
        for key in keys:
            if key not in action_data:
                # Fill with NaN for missing keys (matches V1 behavior)
                dim = self._infer_key_dim(key)
                slices.append(np.full((target_len, dim), np.nan))
                present_mask.append(False)
                continue
            window = action_data[key][indices]
            if window.ndim == 1:
                window = window[:, np.newaxis]

            # Rotation conversion
            if self.rotation_repr and key in self.rotation_keys:
                window = self._convert_rotation(window)

            # Truncate to authoritative declared dim.
            # X2 raw quirk: the 7th (last) column of master_*_joint_pos /
            # follow_*_joint_pos duplicates the separate *_gripper field (dup
            # gripper, X2 on-disk legacy).  When the yaml declares ``key: dim``
            # in dict form, cut to the declared dim and drop the dup column;
            # list form / matching dim never enters this branch, so it stays
            # backward compatible.
            target_dim = self._infer_key_dim(key, default=None)
            if (
                target_dim is not None
                and window.ndim >= 2
                and window.shape[-1] > target_dim
            ):
                window = window[..., :target_dim]

            if window.shape[0] < target_len:
                pad_n = target_len - window.shape[0]
                if pad_dir == "left" and self.left_padding:
                    window = _pad_with_value(window, pad_n, padding_dir="left")
                elif pad_dir == "right" and self.right_padding:
                    window = _pad_with_value(window, pad_n, padding_dir="right")
            slices.append(window)
            present_mask.append(True)
        return slices, present_mask

    def _extract_prediction_window(
        self,
        action_data: Dict[str, np.ndarray],
        future_indices: List[int],
        obs_slices: List[np.ndarray],
        horizon: int,
        obs_indices: Optional[List[int]] = None,
    ) -> Tuple[List[np.ndarray], List[bool]]:
        """Extract prediction action window with delta computation.

        Returns
        -------
        (predict_slices, present_mask)
            See :meth:`_extract_window` for ``present_mask`` semantics.
        """
        predict_slices = []
        present_mask: List[bool] = []
        for idx, key in enumerate(self.predict_action_keys):
            if key not in action_data:
                # Fill with NaN for missing keys (matches V1 behavior)
                dim = self._infer_key_dim(key)
                predict_slices.append(np.full((horizon, dim), np.nan))
                present_mask.append(False)
                continue
            window = action_data[key][future_indices]
            if window.ndim == 1:
                window = window[:, np.newaxis]
            # Rotation conversion (before padding to avoid converting already-converted fills)
            if self.rotation_repr and key in self.rotation_keys:
                if window.shape[0] > 0:
                    window = self._convert_rotation(window)

            # Truncate to authoritative declared dim (parallels _extract_window).
            # key point: truncate first, then take the delta, so pred and
            # obs_slices[idx] subtract element-wise at the same dim.
            # obs_slices already went through the _extract_window truncate.
            target_dim = self._infer_key_dim(key, default=None)
            if (
                target_dim is not None
                and window.ndim >= 2
                and window.shape[-1] > target_dim
            ):
                window = window[..., :target_dim]

            if window.shape[0] < horizon and self.right_padding:
                if window.shape[0] == 0:
                    # no future frames at the episode end: zero-fill at the
                    # predict-side authoritative dim.  The old code took the
                    # fill from ``obs_slices[idx][-1:]``, but predict_action_keys
                    # and obs_action_keys are two independent lists (order and
                    # dims may differ), so looking up the obs list by the
                    # predict idx yields a fill of the wrong dim and
                    # `np.concatenate(predict_slices, axis=1)` no longer matches
                    # the normalizer's ``predict_action_keys`` view -> broadcast
                    # error.  Zero-filling to ``_infer_key_dim(key)`` keeps the
                    # shape right.
                    out_dim = self._infer_key_dim(key)
                    fill = np.zeros((1, out_dim))
                    window = np.repeat(fill, horizon, axis=0)
                else:
                    pad_n = horizon - window.shape[0]
                    window = _pad_with_value(window, pad_n, padding_dir="right")

            pred_window = window.copy()

            # Delta computation for relative keys
            if "relative" in key and obs_slices and idx < len(obs_slices):
                if (
                    key in self.self_relative_keys
                    and obs_indices is not None
                    and len(obs_indices) > 0
                ):
                    # Self-relative: anchor = THIS key's own value at the obs frame
                    # (e.g. master[t]) -> delta = master[t+1+k] - master[t] (the
                    # key's own motion), instead of subtracting the paired obs key
                    # (follow[t]). Removes the variable master/follow lag from step 0
                    # while the state proprio stays follow.
                    anchor = action_data[key][obs_indices[-1:]]
                    if anchor.ndim == 1:
                        anchor = anchor[:, np.newaxis]
                    # The anchor is read RAW from action_data, so it has NOT gone
                    # through the rotation-repr conversion that ``pred_window`` /
                    # ``obs_slices`` already had. Convert it the same way, otherwise
                    # compute_relative_rotation_6d mixes conventions (e.g. a
                    # column-layout anchor against a row-layout window). No-op when
                    # rotation_source_repr == rotation_repr.
                    if (
                        self.rotation_repr
                        and key in self.rotation_keys
                        and anchor.shape[0] > 0
                    ):
                        anchor = self._convert_rotation(anchor)
                    obs_last = anchor
                else:
                    obs_last = obs_slices[idx][-1:]
                if self.rotation_repr and key in self.rotation_keys:
                    # SO(3) relative rotation: R_rel = R_abs @ R_state^T
                    pred_window = self._relative_rotation(pred_window, obs_last[0])
                else:
                    pred_window = pred_window - obs_last

            predict_slices.append(pred_window)
            present_mask.append(True)
        return predict_slices, present_mask

    def _cache_actions(self, key, data, info=None):
        """Bound worker-local retention; oversized episodes still load normally.

        Count backing arrays, not only sliced views. Object arrays are not cached
        because nbytes does not include their referenced Python payloads.
        """
        owners = {}
        for array in data.values():
            if array.dtype.hasobject:
                return
            owner = array
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            owners[id(owner)] = owner
        size = sum(a.nbytes for a in owners.values())
        if key in self._action_cache:
            self._action_cache.pop(key)
            self._action_cache_bytes -= self._action_cache_sizes.pop(key)
            self._action_io_info_cache.pop(key, None)
        if (not self._action_cache_max_entries or
                size > self._action_cache_max_bytes or not self._action_cache_max_bytes):
            return
        while self._action_cache and (
            len(self._action_cache) >= self._action_cache_max_entries
            or self._action_cache_bytes + size > self._action_cache_max_bytes
        ):
            old, _ = self._action_cache.popitem(last=False)
            self._action_cache_bytes -= self._action_cache_sizes.pop(old)
            self._action_io_info_cache.pop(old, None)
        self._action_cache[key] = data
        self._action_cache_sizes[key] = size
        self._action_cache_bytes += size
        if info is not None:
            self._action_io_info_cache[key] = info

    def _load_actions(
        self, episode: Episode
    ) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
        """Load per-key action arrays, preferring same-directory NPY sidecars,
        with caching.

        RL ingest's in-memory ``frames_override`` fast-path lives on
        :class:`~x2robot_dataset_v2.processors.action.rl_action_processor.RLActionProcessor`,
        not here — the SL base only reads from disk / cache.
        """
        t0 = time.perf_counter()
        cache_key = episode.path

        if cache_key in self._action_cache:
            self._action_cache.move_to_end(cache_key)
            cached = self._action_cache[cache_key]
            info = dict(self._action_io_info_cache.get(cache_key, {}))
            info["cache_hit"] = True
            info["load_duration_s"] = time.perf_counter() - t0
            self._last_action_io_info = info
            return cached, cached

        json_path = self._find_action_json(episode)
        if json_path is None:
            self._last_action_io_info = {
                "storage": "none",
                "cache_hit": False,
                "load_duration_s": time.perf_counter() - t0,
                "episode_path": episode.path,
                "sidecar_status": "action_json_missing",
            }
            return None, None

        npy_path, meta_path = self._sidecar_paths(json_path)
        sidecar_files_exist = os.path.isfile(npy_path) and os.path.isfile(meta_path)
        action_data = self._load_actions_from_sidecar(episode, json_path)
        if action_data is not None:
            self._maybe_validate_sidecar_actions(episode, json_path, action_data)
            info = {
                "storage": "sidecar_npy",
                "cache_hit": False,
                "load_duration_s": time.perf_counter() - t0,
                "episode_path": episode.path,
                "json_path": json_path,
                "npy_path": npy_path,
                "meta_path": meta_path,
                "sidecar_status": "loaded",
            }
            self._cache_actions(cache_key, action_data, info)
            self._last_action_io_info = info
            return action_data, action_data

        action_data = self._load_actions_from_json(episode, json_path)
        if action_data is None:
            self._last_action_io_info = {
                "storage": "none",
                "cache_hit": False,
                "load_duration_s": time.perf_counter() - t0,
                "episode_path": episode.path,
                "json_path": json_path,
                "npy_path": npy_path,
                "meta_path": meta_path,
                "sidecar_status": (
                    "invalid_or_unreadable" if sidecar_files_exist else "missing"
                ),
                "json_status": "load_failed",
            }
            return None, None

        info = {
            "storage": "json_fallback",
            "cache_hit": False,
            "load_duration_s": time.perf_counter() - t0,
            "episode_path": episode.path,
            "json_path": json_path,
            "npy_path": npy_path,
            "meta_path": meta_path,
            "sidecar_status": (
                "invalid_or_unreadable" if sidecar_files_exist else "missing"
            ),
        }
        self._cache_actions(cache_key, action_data, info)
        self._last_action_io_info = info
        return action_data, action_data

    @staticmethod
    def _find_action_json(episode: Episode) -> Optional[str]:
        folder_name = os.path.basename(episode.path)
        candidates = (
            os.path.join(episode.path, f"{folder_name}.json"),
            os.path.join(episode.path, "metadata.json"),
        )
        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    @staticmethod
    def _sidecar_paths(json_path: str) -> Tuple[str, str]:
        npy_path = os.path.splitext(json_path)[0] + ".npy"
        return npy_path, f"{npy_path}.meta.json"

    def _required_model_keys(self) -> List[str]:
        return list(dict.fromkeys(self.predict_action_keys + self.obs_action_keys))

    def _load_actions_from_json(
        self,
        episode: Episode,
        json_path: str,
        *,
        key_mapping: Optional[Dict[str, str]] = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError, ValueError):
            return None

        # Support nested format: {"name":..., "total":N, "data":[{"key": val, ...}, ...]}
        # Convert to flat format: {"key": [val, val, ...], ...}
        if "data" in raw_data and isinstance(raw_data.get("data"), list):
            frames = raw_data["data"]
            if frames:
                flat: Dict[str, list] = {}
                for key in frames[0].keys():
                    flat[key] = [frame[key] for frame in frames]
                raw_data = flat

        # Optional: derive velocity_decomposed from raw chassis fields. Runs
        # *before* key lookup so it appears as just another raw key.
        if self._velocity_enabled:
            from x2robot_dataset_v2.utils.velocity import (
                maybe_compute_velocity_decomposed,
            )

            raw_data = maybe_compute_velocity_decomposed(
                raw_data,
                source_keys=self._velocity_source_keys,
                compute_from=self._velocity_compute_from,
                compute_config=self._velocity_compute_config,
                target_key=self._velocity_target_key,
            )

        # Determine key mapping: per-episode override or global default
        explicit_mapping = key_mapping is not None
        if key_mapping is None:
            key_mapping = episode.action_key_mapping or self.action_key_mapping

        # Build action arrays for all configured keys
        action_data: Dict[str, np.ndarray] = {}

        for model_key in (
            key_mapping if explicit_mapping else self._required_model_keys()
        ):
            # main: list-valued mapping (multi-dataset configs). bus: route each
            # candidate through the slice-DSL resolver so ``key[:-1]`` specs
            # (e.g. drop the duplicate gripper dim in joint_pos) resolve. First
            # candidate that yields data wins.
            mapped = key_mapping.get(model_key, model_key) if key_mapping else model_key
            candidates = mapped if isinstance(mapped, list) else [mapped]
            arr = None
            for raw_key in candidates:
                arr = _load_raw_key_array(raw_data, raw_key)
                if arr is not None:
                    break
            if arr is None:
                # Absent raw column → drop this key from action_data (tolerant
                # by design): downstream _extract_window /
                # _extract_prediction_window fill it with NaN and set
                # present_mask=False, mirroring a scalar-mapping miss.
                continue

            if model_key in self._hand_remap_keys:
                arr = self._apply_hand_remap(episode, model_key, arr)
            self._assert_key_width(episode, model_key, arr)
            action_data[model_key] = arr

        return action_data

    def _load_actions_from_sidecar(
        self,
        episode: Episode,
        json_path: str,
        *,
        key_mapping: Optional[Dict[str, str]] = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        npy_path, meta_path = self._sidecar_paths(json_path)
        if not (os.path.isfile(npy_path) and os.path.isfile(meta_path)):
            return None

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            matrix = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        except (OSError, json.JSONDecodeError, ValueError):
            return None

        if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
            return None

        shape = meta.get("shape")
        try:
            if (
                isinstance(shape, list)
                and len(shape) == 2
                and tuple(int(v) for v in shape) != tuple(matrix.shape)
            ):
                return None
        except (TypeError, ValueError):
            return None

        columns_by_raw: Dict[str, Tuple[int, int]] = {}
        columns_by_model: Dict[str, Tuple[int, int]] = {}
        for column in meta.get("columns", []):
            if not isinstance(column, dict):
                continue
            try:
                start = int(column["start"])
                end = int(column["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if start < 0 or end <= start or end > matrix.shape[1]:
                continue
            raw_key = column.get("raw_key")
            if isinstance(raw_key, str):
                columns_by_raw[raw_key] = (start, end)
            model_key = column.get("model_key")
            if isinstance(model_key, str):
                columns_by_model[model_key] = (start, end)

        explicit_mapping = key_mapping is not None
        if key_mapping is None:
            key_mapping = episode.action_key_mapping or self.action_key_mapping
        action_data: Dict[str, np.ndarray] = {}

        # Derive velocity_decomposed from raw chassis columns (e.g.
        # velocity_decomposed_odom) on the fast sidecar path too. The JSON path
        # runs this before key lookup so the result is "just another raw key";
        # here we collect it into `derived_raw` and let the candidate lookup
        # below find it the same way. Without this, an npy that only stores
        # velocity_decomposed_odom yields NaN chassis velocity.
        # v1 source priority: velocity_decomposed_odom -> velocity_decomposed
        # -> derive from car_pose.
        derived_raw: Dict[str, np.ndarray] = {}
        if self._velocity_enabled:
            src: Dict[str, np.ndarray] = {}
            wanted = list(self._velocity_source_keys)
            if self._velocity_compute_from:
                wanted.append(self._velocity_compute_from)
            for raw_key in wanted:
                bounds = columns_by_raw.get(raw_key)
                if bounds is not None:
                    s, e = bounds
                    src[raw_key] = np.asarray(matrix[:, s:e], dtype=np.float64)
            if src:
                from x2robot_dataset_v2.utils.velocity import (
                    maybe_compute_velocity_decomposed,
                )

                src = maybe_compute_velocity_decomposed(
                    src,
                    self._velocity_source_keys,
                    self._velocity_compute_from,
                    self._velocity_compute_config,
                    self._velocity_target_key,
                )
                if self._velocity_target_key in src:
                    derived_raw[self._velocity_target_key] = src[
                        self._velocity_target_key
                    ]

        for model_key in (
            key_mapping if explicit_mapping else self._required_model_keys()
        ):
            mapped = key_mapping.get(model_key, model_key) if key_mapping else model_key
            candidates = mapped if isinstance(mapped, list) else [mapped]
            # Prefer a derived array (found via the same candidates as a raw
            # column), else fall back to the npy matrix columns.
            arr = next((derived_raw[c] for c in candidates if c in derived_raw), None)
            if arr is None:
                # An explicit master mapping must never be satisfied by an old
                # model-key column whose contents may still be follower data.
                bounds = None if explicit_mapping else columns_by_model.get(model_key)
                if bounds is None:
                    bounds = next(
                        (columns_by_raw[c] for c in candidates if c in columns_by_raw),
                        None,
                    )
                if bounds is None:
                    continue
                start, end = bounds
                arr = np.asarray(matrix[:, start:end])
            if model_key in self._hand_remap_keys:
                arr = self._apply_hand_remap(episode, model_key, arr)
            self._assert_key_width(episode, model_key, arr)
            action_data[model_key] = arr

        return action_data or None

    def _maybe_validate_sidecar_actions(
        self,
        episode: Episode,
        json_path: str,
        sidecar_actions: Dict[str, np.ndarray],
    ) -> None:
        if self.sidecar_validate_ratio <= 0.0:
            return
        if _random.random() >= self.sidecar_validate_ratio:
            return

        json_actions = self._load_actions_from_json(episode, json_path)
        if json_actions is None:
            self._write_sidecar_validation_record(
                {
                    "episode_path": episode.path,
                    "json_path": json_path,
                    "npy_path": self._sidecar_paths(json_path)[0],
                    "ok": False,
                    "reason": "json_load_failed",
                }
            )
            return

        mismatches: List[Dict[str, Any]] = []
        for key in self._required_model_keys():
            sidecar_arr = sidecar_actions.get(key)
            json_arr = json_actions.get(key)
            if sidecar_arr is None or json_arr is None:
                if sidecar_arr is not json_arr:
                    mismatches.append(
                        {
                            "key": key,
                            "reason": "missing_key",
                            "sidecar_present": sidecar_arr is not None,
                            "json_present": json_arr is not None,
                        }
                    )
                continue

            sidecar_np = self._canonical_validation_array(sidecar_arr)
            json_np = self._canonical_validation_array(json_arr)
            if sidecar_np.shape != json_np.shape:
                mismatches.append(
                    {
                        "key": key,
                        "reason": "shape_mismatch",
                        "sidecar_shape": list(sidecar_np.shape),
                        "json_shape": list(json_np.shape),
                    }
                )
                continue

            json_cast = json_np.astype(sidecar_np.dtype, copy=False)
            if not np.array_equal(sidecar_np, json_cast, equal_nan=True):
                mismatches.append(
                    {
                        "key": key,
                        "reason": "value_mismatch",
                        "shape": list(sidecar_np.shape),
                        "sidecar_dtype": str(sidecar_np.dtype),
                        "json_dtype": str(json_np.dtype),
                        "comparison_dtype": str(sidecar_np.dtype),
                    }
                )

        if mismatches:
            self._write_sidecar_validation_record(
                {
                    "episode_path": episode.path,
                    "json_path": json_path,
                    "npy_path": self._sidecar_paths(json_path)[0],
                    "ok": False,
                    "mismatches": mismatches,
                }
            )

    @staticmethod
    def _canonical_validation_array(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr)
        if out.ndim == 1:
            return out[:, np.newaxis]
        return out

    def _write_sidecar_validation_record(self, record: Dict[str, Any]) -> None:
        if not self.sidecar_validation_report_path:
            logger.warning("Action sidecar validation failed: %s", record)
            return
        try:
            report_dir = os.path.dirname(self.sidecar_validation_report_path)
            if report_dir:
                os.makedirs(report_dir, exist_ok=True)
            with open(self.sidecar_validation_report_path, "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning(
                "Failed to write action sidecar validation report %s: %s",
                self.sidecar_validation_report_path,
                exc,
            )


__all__ = [
    "ActionProcessor",
    "_pad_with_value",
    "RotationConverter",
    "_RotationConverter",  # backward-compat alias (re-exported from rotation.py)
    "_ActionDiscretizer",
    "_ActionNormalizer",  # backward-compat re-export from normalizer module
    "_StateAugmentor",
]
