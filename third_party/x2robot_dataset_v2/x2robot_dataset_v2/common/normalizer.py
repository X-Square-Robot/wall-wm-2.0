"""Action normalizers -- pluggable per-DOF normalization strategies.

This module lives in ``common/`` because normalizers are shared across
multiple subsystems (action processing, static-frame filtering, etc.).

All normalizers share the same interface (normalize / unnormalize) and are
instantiated via :func:`build_action_normalizer` which dispatches on the
``type`` field of ``normalizer_config``.

Supported types
---------------
``min_max`` (default)
    Maps each DOF to ``[-1, 1]`` using pre-computed min / delta statistics::

        normalized = (x - min) / delta * 2 - 1

``z_score``
    Standardizes each DOF to zero mean and unit variance using pre-computed
    mean / std statistics::

        normalized = (x - mean) / std

``none``
    Identity passthrough -- data is returned unchanged.  Useful when
    normalization is handled upstream or for debugging.

YAML example
------------
.. code-block:: yaml

    normalizer_config:
      type: min_max          # optional -- "min_max" is the default
      stats_file: /path/to/stats.json
      min_key: "q001"
      delta_key: "delta_001"
      strict_stats: false    # optional; raise on missing real-data stats when true

    normalizer_config:
      type: z_score
      stats_file: /path/to/stats.json
      mean_key: "mean"
      std_key: "std"

    normalizer_config:
      type: none
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ======================================================================
# Base class
# ======================================================================


class ActionNormalizerBase(ABC):
    """Abstract base for all action normalizers.

    Subclasses must implement :meth:`normalize` and :meth:`unnormalize`.
    """

    @abstractmethod
    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Map raw action data to a normalized representation.

        Parameters
        ----------
        key_present_mask :
            Optional per-key boolean flags from
            :func:`x2robot_dataset_v2.common.action_keys.build_present_mask`.
            When provided, stats-based subclasses use it to validate that
            keys carrying real data have entries in the stats file.  Keys
            marked ``False`` are NaN-padded by the caller and may safely
            miss stats.
        end_effector_type :
            Optional second-level key for stats lookup
            (``stats[dataset_type][end_effector_type][action_key]``).
            When ``None`` or not present in the stats, falls back to the
            flat ``stats[dataset_type][action_key]`` format for backward
            compatibility with existing stats files.
        """
        ...

    @abstractmethod
    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`normalize`."""
        ...


# ======================================================================
# Shared helper: stats-file loading and caching
# ======================================================================


class _StatsFileNormalizerBase(ActionNormalizerBase):
    """Mixin: loads a JSON stats file and caches per-dataset-type vectors.

    Stats coverage validation
    -------------------------
    When :meth:`normalize` is called with a ``key_present_mask`` (typically
    produced by :func:`x2robot_dataset_v2.common.action_keys.build_present_mask`),
    each key's coverage is checked once per ``(dataset_type, action_keys, mask)``
    tuple.  Missing stats on **real data** keys (mask True) trigger:

    * ``strict_stats=True``  -- raise :class:`KeyError`
    * ``strict_stats=False`` -- log a warning (default)

    Keys marked ``False`` (NaN-padded by the caller) silently use the fallback
    vectors; their normalized values are overwritten by NaN downstream so the
    fallback content never reaches the loss.
    """

    def __init__(
        self,
        stats_file: str,
        skip_dataset_types: Optional[List[str]] = None,
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        stats_dtype: str = "float64",
    ) -> None:
        self.skip_dataset_types = set(skip_dataset_types or [])
        self.strict_stats = strict_stats
        with open(stats_file) as f:
            self._stats: Dict[str, Dict[str, Dict[str, list]]] = json.load(f)
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}
        # Authoritative key→dim mapping (e.g. from predict_action_keys dict).
        # When a key is absent from the stats for the current dataset type,
        # this is used as the fallback dim instead of guessing 1.
        self._key_dims: Dict[str, int] = key_dims or {}
        # De-duplicate validation work: same (dataset_type, keys, mask) triple
        # is checked at most once per normalizer instance.
        # Loose Tuple typing: the validation token gained end_effector_type
        # (now a 4-tuple), so the precise per-element annotation would be stale.
        self._validation_cache: Set[Tuple] = set()
        # Warn-once set for whole-dataset_type-missing (see
        # _warn_or_raise_missing_dataset_type).
        self._missing_dataset_type_seen: Set[str] = set()
        if stats_dtype not in ("float32", "float64"):
            raise ValueError(
                "normalizer stats_dtype must be 'float32' or 'float64', "
                f"got {stats_dtype!r}"
            )
        self._stats_dtype = np.dtype(stats_dtype)

    def _stat_keys_required(self) -> Tuple[str, str]:
        """Subclass declares the two stat-file keys it consumes.

        e.g. ``MinMaxNormalizer`` returns ``(self.min_key, self.delta_key)``.
        """
        raise NotImplementedError

    def _resolve_ds_stats(
        self, dataset_type: str, end_effector_type: Optional[str]
    ) -> Dict[str, Dict[str, list]]:
        """Return the action-key → stat dict for (dataset_type, end_effector_type).

        Supports two formats in the same JSON file:
        - New: ``stats[dataset_type][end_effector_type][action_key]``
        - Legacy: ``stats[dataset_type][action_key]``

        If *end_effector_type* is provided and exists as a key under
        ``stats[dataset_type]``, the new two-level path is used.  Otherwise
        falls back to the flat legacy path (backward compatible).
        """
        dt_stats = self._stats.get(dataset_type, {})
        if end_effector_type is not None:
            eet_stats = dt_stats.get(end_effector_type)
            if eet_stats is not None:
                return eet_stats
        return dt_stats

    def _validate_coverage(
        self,
        action_keys: Sequence[str],
        dataset_type: str,
        key_present_mask: Sequence[bool],
        end_effector_type: Optional[str] = None,
    ) -> None:
        """Check stats coverage; raise (strict) or warn for missing real-data keys."""
        if dataset_type in self.skip_dataset_types:
            return
        token = (
            dataset_type,
            end_effector_type or "",
            tuple(action_keys),
            tuple(key_present_mask),
        )
        if token in self._validation_cache:
            return
        self._validation_cache.add(token)

        ds_stats = self._resolve_ds_stats(dataset_type, end_effector_type)
        sa, sb = self._stat_keys_required()
        missing: List[str] = []
        for k, present in zip(action_keys, key_present_mask):
            if not present:
                continue
            ks = self._resolve_stats_entry(ds_stats, k, sa, sb)
            if sa not in ks or sb not in ks:
                missing.append(k)
        if not missing:
            return
        msg = (
            f"Normalizer stats missing on REAL (non-padding) data: "
            f"dataset_type={dataset_type!r}, keys={missing}, "
            f"required_stat_keys=({sa!r}, {sb!r}). "
            f"Add entries to the stats file, list the dataset_type in "
            f"normalizer_config.skip_dataset_types, or remove the keys "
            f"from your action config."
        )
        if self.strict_stats:
            raise KeyError(msg)
        logger.warning(msg)

    def _warn_or_raise_missing_dataset_type(self, dataset_type: str) -> None:
        """Whole ``dataset_type`` absent from the stats file.

        Distinct from a single missing key (intentional for e.g. rotation_6D):
        a missing dataset_type means EVERY key falls back to ``default_range``,
        i.e. values pass through un-normalized + clipped, silently corrupting
        the model's proprio/action space. This fires even with no
        ``key_present_mask`` (the serving path never passes one), so it catches
        a wrong ``norm_key``/``dataset_type`` that ``_validate_coverage`` misses.
        Warn once per dataset_type (or raise under ``strict_stats``).
        """
        if dataset_type in self._missing_dataset_type_seen:
            return
        self._missing_dataset_type_seen.add(dataset_type)
        msg = (
            f"Normalizer stats file has NO entry for dataset_type={dataset_type!r} "
            f"(available: {sorted(self._stats)}). EVERY action/proprio key will "
            f"fall back to default_range — values pass through UN-normalized and "
            f"clipped, which silently corrupts the model's proprio/action space. "
            f"This is almost always a wrong norm_key/dataset_type. Fix the norm_key, "
            f"add the dataset_type to the stats file, or list it in "
            f"skip_dataset_types."
        )
        if self.strict_stats:
            raise KeyError(msg)
        logger.warning(msg)

    @staticmethod
    def _infer_dim(key_stats: Dict[str, list]) -> int:
        """Infer DOF dimension from any list-valued stat entry."""
        for v in key_stats.values():
            if isinstance(v, list):
                return len(v)
        return 1

    @staticmethod
    def _resolve_stats_entry(
        ds_stats: Dict[str, Dict[str, list]],
        key: str,
        key_a: str,
        key_b: str,
    ) -> Dict[str, list]:
        """Return the stats dict for *key*, with silent ``master_`` → ``follow_`` fallback.

        ``action_key_mapping`` commonly routes ``master_*_relative`` keys back
        to the same raw JSON field as their ``follow_*`` counterpart, so stats
        files frequently carry only the ``follow_*`` entry.  Returning the
        ``follow_*`` stats keeps normalization anchored to real statistics
        rather than collapsing to the default ``(-1, 1)`` range.
        """
        ks = ds_stats.get(key, {})
        if key_a in ks and key_b in ks:
            return ks
        if key.startswith("master_"):
            alt = "follow_" + key[len("master_") :]
            alt_ks = ds_stats.get(alt, {})
            if key_a in alt_ks and key_b in alt_ks:
                return alt_ks
        return ks

    def _get_two_vecs(
        self,
        action_keys: List[str],
        dataset_type: str,
        key_a: str,
        key_b: str,
        default_a: float,
        default_b: float,
        cache_name: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build or retrieve cached (vec_a, vec_b) for the given keys."""
        cache_key = f"{cache_name}:{dataset_type}:{end_effector_type or ''}:{','.join(action_keys)}"
        if cache_key in self._cache:
            c = self._cache[cache_key]
            return c["a"], c["b"]

        if dataset_type not in self._stats:
            self._warn_or_raise_missing_dataset_type(dataset_type)
        ds_stats = self._resolve_ds_stats(dataset_type, end_effector_type)
        parts_a: List[np.ndarray] = []
        parts_b: List[np.ndarray] = []

        for k in action_keys:
            ks = self._resolve_stats_entry(ds_stats, k, key_a, key_b)
            if key_a in ks and key_b in ks:
                va = np.array(ks[key_a], dtype=self._stats_dtype)
                vb = np.array(ks[key_b], dtype=self._stats_dtype)
                # Truncate to authoritative declared dim if stats wider than
                # declared. Pairs with ActionProcessor._extract_window truncate
                # so concatenated min/delta vec matches truncated data column
                # count under numpy broadcast. No-op when key_dims unset (list
                # form yaml) or when stats dim equals declared dim.
                # Truncate on the DOF axis (last). A per-step stat is 2-D
                # ``[T, d]`` — using len(va) would slice along T (time) instead
                # of d, corrupting the vector; ``shape[-1]`` / ``[..., :declared]``
                # is correct for both 1-D ``[d]`` and 2-D ``[T, d]``.
                declared = self._key_dims.get(k)
                if declared is not None and va.shape[-1] > declared:
                    va = va[..., :declared]
                    vb = vb[..., :declared]
            else:
                # Priority: explicit key_dims > infer from current ds stats
                dim = self._key_dims.get(k) or self._infer_dim(ks)
                va = np.full(dim, default_a, dtype=self._stats_dtype)
                vb = np.full(dim, default_b, dtype=self._stats_dtype)
            parts_a.append(va)
            parts_b.append(np.maximum(vb, 1e-6))

        # Per-step support: a per-key stat may be 1-D ``[d]`` (per-DOF, legacy)
        # or 2-D ``[T, d]`` (per-step — each action-chunk step has its own
        # min/delta). If ANY key is per-step, assemble a ``[T, D_total]`` vector
        # (tiling any per-DOF keys across T) and concatenate on the DOF axis;
        # otherwise ``[D_total]`` exactly as before. ``normalize`` /
        # ``unnormalize`` are element-wise + broadcast, so ``[T, D]`` applies
        # cleanly to ``(T, D)`` and ``(B, T, D)`` action tensors with no further
        # change. Auto-detected from the stats file → training and serving share
        # one file and stay consistent with no separate flag.
        if any(p.ndim == 2 for p in parts_a):
            t_steps = {p.shape[0] for p in parts_a if p.ndim == 2}
            if len(t_steps) != 1:
                raise ValueError(
                    f"Inconsistent per-step T across keys {list(action_keys)}: "
                    f"{sorted(t_steps)}"
                )
            t = t_steps.pop()

            def _to_per_step(p: np.ndarray) -> np.ndarray:
                return (
                    p if p.ndim == 2 else np.broadcast_to(p[None, :], (t, p.shape[0]))
                )

            vec_a = np.concatenate([_to_per_step(p) for p in parts_a], axis=-1)
            vec_b = np.concatenate([_to_per_step(p) for p in parts_b], axis=-1)
        else:
            vec_a = np.concatenate(parts_a)
            vec_b = np.concatenate(parts_b)
        self._cache[cache_key] = {"a": vec_a, "b": vec_b}
        return vec_a, vec_b


# ======================================================================
# Concrete normalizers
# ======================================================================


class MinMaxNormalizer(_StatsFileNormalizerBase):
    """Per-DOF min-max normalizer → ``[-1, 1]``.

    Parameters
    ----------
    stats_file :
        Path to JSON: ``{dataset_type: {action_key: {stat_key: [...], ...}}}``.
    min_key :
        Statistic to use as lower bound (e.g. ``"q001"`` for 1st percentile).
    delta_key :
        Statistic to use as range (e.g. ``"delta_001"`` for 99th–1st percentile).
    skip_dataset_types :
        Dataset types to pass through without normalization.
    default_range :
        ``(min, max)`` fallback when a key is missing from the stats file.
    """

    def __init__(
        self,
        stats_file: str,
        min_key: str = "q001",
        delta_key: str = "delta_001",
        skip_dataset_types: Optional[List[str]] = None,
        default_range: Tuple[float, float] = (-1.0, 1.0),
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        clip: bool = True,
        stats_dtype: str = "float64",
    ) -> None:
        super().__init__(
            stats_file,
            skip_dataset_types,
            key_dims,
            strict_stats,
            stats_dtype,
        )
        self.min_key = min_key
        self.delta_key = delta_key
        self.default_range = default_range
        # clip:
        #   True  (default): clamp normalized output to [-1, 1]. Existing behavior;
        #       robust against stats-range outliers at the cost of losing tail info.
        #   False: no clamp. Matches the JAX baseline, which does not clip;
        #       required when aligning preprocessing bit-exact with the JAX
        #       pipeline.
        self.clip = clip

    def _stat_keys_required(self) -> Tuple[str, str]:
        return (self.min_key, self.delta_key)

    def _get_params(
        self,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_two_vecs(
            action_keys,
            dataset_type,
            self.min_key,
            self.delta_key,
            self.default_range[0],
            self.default_range[1] - self.default_range[0],
            cache_name="minmax",
            end_effector_type=end_effector_type,
        )

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Normalize to ``[-1, 1]``."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        min_vec, delta_vec = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        normalized = (data - min_vec) / delta_vec * 2.0 - 1.0
        if self.clip:
            normalized = np.clip(normalized, -1.0, 1.0)
        return normalized

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`normalize`."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        min_vec, delta_vec = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        return (data + 1.0) / 2.0 * delta_vec + min_vec


class ZScoreNormalizer(_StatsFileNormalizerBase):
    """Per-DOF z-score normalizer → zero mean, unit variance.

    Parameters
    ----------
    stats_file :
        Path to JSON: ``{dataset_type: {action_key: {stat_key: [...], ...}}}``.
    mean_key :
        Statistic to use as mean (e.g. ``"mean"``).
    std_key :
        Statistic to use as standard deviation (e.g. ``"std"``).
    skip_dataset_types :
        Dataset types to pass through without normalization.
    default_mean :
        Fallback mean when a key is missing from the stats file.
    default_std :
        Fallback std when a key is missing from the stats file.
    """

    def __init__(
        self,
        stats_file: str,
        mean_key: str = "mean",
        std_key: str = "std",
        skip_dataset_types: Optional[List[str]] = None,
        default_mean: float = 0.0,
        default_std: float = 1.0,
        key_dims: Optional[Dict[str, int]] = None,
        strict_stats: bool = False,
        stats_dtype: str = "float64",
    ) -> None:
        super().__init__(
            stats_file,
            skip_dataset_types,
            key_dims,
            strict_stats,
            stats_dtype,
        )
        self.mean_key = mean_key
        self.std_key = std_key
        self.default_mean = default_mean
        self.default_std = default_std

    def _stat_keys_required(self) -> Tuple[str, str]:
        return (self.mean_key, self.std_key)

    def _get_params(
        self,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._get_two_vecs(
            action_keys,
            dataset_type,
            self.mean_key,
            self.std_key,
            self.default_mean,
            self.default_std,
            cache_name="zscore",
            end_effector_type=end_effector_type,
        )

    def get_mean_std(
        self,
        action_keys: List[str],
        dataset_type: str,
        end_effector_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Public accessor for the raw ``(mean, std)`` vectors -- for a
        caller that needs the numbers themselves (e.g. to re-anchor a
        derived quantity) rather than a normalize/unnormalize call, while
        still going through this stats file's real ``dataset_type``
        resolution, ``strict_stats`` fail-loud behavior, and two-level
        ``end_effector_type`` lookup instead of hand-rolling its own."""
        return self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Standardize: ``(x - mean) / std``."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        mean_vec, std_vec = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        return (data - mean_vec) / std_vec

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        """Inverse of :meth:`normalize`."""
        if dataset_type in self.skip_dataset_types:
            return data
        if key_present_mask is not None:
            self._validate_coverage(
                action_keys,
                dataset_type,
                key_present_mask,
                end_effector_type=end_effector_type,
            )
        mean_vec, std_vec = self._get_params(
            action_keys, dataset_type, end_effector_type=end_effector_type
        )
        return data * std_vec + mean_vec


class NoneNormalizer(ActionNormalizerBase):
    """Identity normalizer -- passes data through unchanged.

    Useful when normalization is handled upstream or during debugging.
    Accepts (and ignores) any extra keyword arguments so it can be
    constructed uniformly via :func:`build_action_normalizer`.
    """

    def __init__(self, **kwargs: Any) -> None:
        pass

    def normalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        return data

    def unnormalize(
        self,
        data: np.ndarray,
        action_keys: List[str],
        dataset_type: str,
        key_present_mask: Optional[Sequence[bool]] = None,
        end_effector_type: Optional[str] = None,
    ) -> np.ndarray:
        return data


# ======================================================================
# Factory
# ======================================================================

_NORMALIZER_REGISTRY: Dict[str, type] = {
    "min_max": MinMaxNormalizer,
    "z_score": ZScoreNormalizer,
    "none": NoneNormalizer,
}


def build_action_normalizer(
    config: Dict[str, Any],
    key_dims: Optional[Dict[str, int]] = None,
) -> ActionNormalizerBase:
    """Construct an :class:`ActionNormalizerBase` from a config dict.

    The ``type`` key selects the normalizer class; all remaining keys are
    forwarded as constructor arguments.  ``type`` defaults to ``"min_max"``
    for backward compatibility.

    Parameters
    ----------
    config :
        Dict with at least ``stats_file`` (for stats-based normalizers) and
        optional ``type`` (``"min_max"`` | ``"z_score"`` | ``"none"``).
    key_dims :
        Optional ``{action_key: dim}`` mapping supplied by the caller
        (e.g. from ``predict_action_keys`` dict in YAML).  Passed to
        stats-based normalizers so the fallback dimension is authoritative
        rather than guessed from the stats file.

    Raises
    ------
    KeyError
        If ``type`` names an unregistered normalizer.

    Examples
    --------
    .. code-block:: python

        cfg = {"type": "min_max", "stats_file": "/path/to/stats.json",
               "min_key": "q001", "delta_key": "delta_001"}
        normalizer = build_action_normalizer(cfg, key_dims={"my_key": 3})

        cfg = {"type": "z_score", "stats_file": "/path/to/stats.json"}
        normalizer = build_action_normalizer(cfg)

        cfg = {"type": "none"}
        normalizer = build_action_normalizer(cfg)
    """
    norm_type = config.get("type", "min_max")
    if norm_type not in _NORMALIZER_REGISTRY:
        raise KeyError(
            f"Unknown normalizer type '{norm_type}'. "
            f"Available: {list(_NORMALIZER_REGISTRY.keys())}"
        )
    cls = _NORMALIZER_REGISTRY[norm_type]
    kwargs = {k: v for k, v in config.items() if k != "type"}
    if key_dims is not None and issubclass(cls, _StatsFileNormalizerBase):
        kwargs.setdefault("key_dims", key_dims)
    return cls(**kwargs)


def register_normalizer(name: str, cls: type) -> None:
    """Register a custom normalizer class under *name*.

    Call this before :func:`build_action_normalizer` is invoked.

    Example::

        from x2robot_dataset_v2.common.normalizer import (
            ActionNormalizerBase, register_normalizer,
        )

        class MyNormalizer(ActionNormalizerBase):
            ...

        register_normalizer("my_norm", MyNormalizer)
    """
    _NORMALIZER_REGISTRY[name] = cls


# Backward-compat alias used by existing code that imports _ActionNormalizer
_ActionNormalizer = MinMaxNormalizer

__all__ = [
    "ActionNormalizerBase",
    "MinMaxNormalizer",
    "ZScoreNormalizer",
    "NoneNormalizer",
    "build_action_normalizer",
    "register_normalizer",
    "_ActionNormalizer",
]
