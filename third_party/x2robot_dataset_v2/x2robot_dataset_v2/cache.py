"""Persistent disk cache for per-topic filtered episode lists.

Cache granularity
-----------------
One gzip-compressed JSON file per topic directory.  The cache key is a
SHA-256 hash of the topic path, train/val split ratio, and each filter's
declared cache-identity params (``BaseFilter.cache_key_params`` -- e.g.
``static_frame`` declares ``mode``/``threshold`` plus scene-change params,
``event_clip`` declares all params).  Undeclared filter configuration is
intentionally excluded so cache files remain reusable across unrelated
config revisions; force ``rebuild: true`` or use a new cache directory when
such a change must invalidate existing entries.

Why train+val in one file
-------------------------
The split must happen *before* filtering (to ensure sub-episodes created
by EventClipFilter / TakeoverFilter stay in the same partition).  So both
splits are filtered in a single pass on cache-miss and stored together,
eliminating the need to rebuild when switching between train and val.

Metadata stripped from cache
----------------------------
Fields that identify *what the data is* (``task_name``, ``source_type``,
``instruction``, ``cam_mapping``, ``action_key_mapping``) are **not stored** in the cache
file at all.  They describe source-config intent, not filtering outcomes,
and YAML is their single source of truth on every load.  Stripping them
before serialization keeps the cache from carrying stale metadata that
would otherwise need re-injection after each load.

Multi-process safety
--------------------
``save()`` writes to a ``.tmp`` sibling and atomically renames it, so
concurrent writers from different training nodes are safe.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from x2robot_utils.constants.registry import pretrain_multimodal_cache_path_markers

from .common.episode import Episode

logger = logging.getLogger(__name__)

# Increment when Episode.to_dict() / from_dict() schema changes in a way
# that breaks backward-compatible loading. Adding/removing fields with
# dataclass defaults does NOT require a bump -- ``from_dict`` tolerates
# missing keys, and any inject step on the load path will overwrite stale
# values from older cache files.
_SCHEMA_VERSION = 1

# Fields stripped before serialization: source-config metadata that YAML
# is the single source of truth for. Storing them would only let stale
# values linger after a YAML edit. Old cache files that still contain
# these keys remain readable -- the inject step overwrites them.
_CACHE_OMIT_FIELDS = (
    "task_name",
    "source_type",
    "cam_mapping",
    "instruction",
    "action_key_mapping",
    "end_effector_type",
)
_LEGACY_FAILED_CACHE_PROBE_BYTES = 16 * 1024
_PRETRAIN_MULTIMODAL_CACHE_KEY_TRAIN_RATIO = 0.95


def _strip_metadata(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in _CACHE_OMIT_FIELDS}


# Top-level to_config() fields that are not filter params.  Scope fields are
# excluded from cache identity (historical behavior: scoping a filter reuses
# existing caches).
_FILTER_CONFIG_META_KEYS = frozenset(
    ("type", "params", "scope_source_types", "scope_types", "scope_tasks")
)


def _cache_key_filter_configs(filter_configs: list) -> list:
    """Project each filter config onto its declared cache-identity params.

    Which params affect cache identity is declared BY EACH FILTER CLASS
    (``BaseFilter.CACHE_KEY_FIELDS`` / ``cache_key_params``); this module
    holds no per-filter knowledge.  Cached payloads are the **post-slice**
    episode lists, so a filter must declare every param that changes what
    ``slice()``/``apply()`` bakes into the payload.  Filters that declare
    nothing (``cache_key_params`` returns ``None``) are excluded, so their
    config revisions reuse existing caches.
    """
    from x2robot_dataset_v2.filters.base_filter import filter_class_for_type

    result = []
    for cfg in filter_configs or []:
        if not isinstance(cfg, dict):
            continue
        ftype = cfg.get("type")
        filter_cls = filter_class_for_type(ftype)
        if filter_cls is None:
            continue
        params = cfg.get("params", {})
        if not isinstance(params, dict):
            params = {}
        # Backward-compatible with older tests/callers that passed flattened
        # filter configs ({"type": ..., "mode": ...}) instead of
        # FilterChain.to_config(); nested params win on collision.
        merged = {
            k: v for k, v in cfg.items() if k not in _FILTER_CONFIG_META_KEYS
        }
        merged.update(params)
        key_params = filter_cls.cache_key_params(merged)
        if key_params is None:
            continue
        # Normalize alias spellings (e.g. pre-rename "report") to the class's
        # canonical filter_type so both spellings map to one key.
        key_cfg: dict = {"type": filter_cls.filter_type or ftype}
        if key_params:
            key_cfg["params"] = key_params
        result.append(key_cfg)
    return result


def _pre_slice_filter_configs(filter_configs: list) -> list:
    """FROZEN historical projection: static_frame ``mode``/``threshold`` only.

    This reproduces, byte for byte, the key formula used before
    slice-relevant params (event_clip, scene_change_dims, ...) joined the
    primary key -- solely so :meth:`EpisodeCache.compute_pre_slice_key` can
    locate cache files written by that era.  It is deliberately hardcoded
    (NOT protocol-driven): the historical formula must never drift when
    filters evolve.  Do not extend; delete together with the pre-slice
    transitional lookup.
    """
    result = []
    for cfg in filter_configs or []:
        if not isinstance(cfg, dict) or cfg.get("type") != "static_frame":
            continue
        params = cfg.get("params", {})
        if not isinstance(params, dict):
            params = {}
        key_params = {}
        for name in ("mode", "threshold"):
            if name in params:
                key_params[name] = params[name]
            elif name in cfg:
                key_params[name] = cfg[name]
        key_cfg = {"type": "static_frame"}
        if key_params:
            key_cfg["params"] = key_params
        result.append(key_cfg)
    return result


def _pre_stats_filter_configs(filter_configs: list) -> list:
    """DERIVED projection: the current formula minus normalizer identity.

    Unlike :func:`_pre_slice_filter_configs` (a frozen historical formula),
    this intentionally tracks the live projection so it always equals "the
    primary key before ``normalizer_config`` joined static_frame's cache
    identity".  Used only for the transitional
    ``X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS=1`` lookup.
    """
    result = []
    for cfg in _cache_key_filter_configs(filter_configs):
        if cfg.get("type") == "static_frame" and "params" in cfg:
            params = {
                k: v for k, v in cfg["params"].items()
                if k != "normalizer_config"
            }
            cfg = {"type": cfg["type"]}
            if params:
                cfg["params"] = params
        result.append(cfg)
    return result


def _cache_key_train_ratio(topic_path: str, train_ratio: float) -> float:
    """Return the train split ratio used only for cache identity.

    Note: VQA/multimodal cache warmup is intentionally run
    with ``train_test_split=1.0`` so all multimodal samples are written into
    the train partition for pretraining.  Mixed action+multimodal pretraining
    configs commonly use ``train_test_split=0.95`` globally, so topics under a
    multimodal cache path marker from the domain registry pin the cache key to
    0.95 to let those full-train VQA cache files be reused by later mixed
    training configs.  The cache payload still contains the split produced by
    the warmup config.  Without a configured marker the given ratio is used.
    """
    markers = pretrain_multimodal_cache_path_markers()
    if not markers:
        return train_ratio
    real_topic = os.path.realpath(topic_path)
    if any(marker in real_topic for marker in markers):
        return _PRETRAIN_MULTIMODAL_CACHE_KEY_TRAIN_RATIO
    return train_ratio


def _normalize_episode_list_cache_entries(entries: List[Any]) -> List[Any]:
    """Normalize episode-list cache identities without filesystem I/O."""
    normalized = []
    seen = set()
    for entry in entries:
        if isinstance(entry, dict):
            item: Dict[str, Any] = {
                "path": os.path.abspath(entry["path"]),
            }
            if "trainable_frames" in entry:
                item["trainable_frames"] = list(entry["trainable_frames"])
            if entry.get("av_sync_lag"):
                item["av_sync_lag"] = int(entry["av_sync_lag"])
            key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
            if key not in seen:
                seen.add(key)
                normalized.append(item)
        else:
            item = os.path.abspath(entry)
            key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
            if key not in seen:
                seen.add(key)
                normalized.append(item)
    return sorted(
        normalized,
        key=lambda item: (
            item["path"] if isinstance(item, dict) else item,
            json.dumps(item, sort_keys=True, ensure_ascii=False, default=str),
        ),
    )


def _is_legacy_failed_cache_file(path: str) -> bool:
    """Return whether a small cache file is an old ``status=failed`` entry."""
    try:
        if os.path.getsize(path) > _LEGACY_FAILED_CACHE_PROBE_BYTES:
            return False
        with gzip.open(path, "rt", encoding="utf-8") as f:
            prefix = f.read(512)
    except Exception:
        return False
    return '"status": "failed"' in prefix or '"status":"failed"' in prefix


class EpisodeCache:
    """Gzip-JSON cache for per-topic filtered episode lists.

    Parameters
    ----------
    cache_dir:
        Directory where ``<key>.json.gz`` files are stored.
        ``~`` is expanded.
    rebuild:
        When *True*, cache files are ignored on load (always a miss) but
        are still written after filtering.  Use ``rebuild: true`` in YAML
        to force a one-time rebuild without manually deleting files.
    skip_miss:
        When *True*, callers may treat cache misses as empty results instead
        of rebuilding them.  This is intended for cache-only training runs.
    """

    def __init__(
        self,
        cache_dir: str,
        rebuild: bool = False,
        skip_miss: bool = False,
    ) -> None:
        self.cache_dir = os.path.realpath(os.path.expanduser(cache_dir))
        self.rebuild = rebuild
        self.skip_miss = skip_miss
        os.makedirs(self.cache_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Key computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_key(
        topic_path: str,
        filter_configs: list,
        train_ratio: float,
        topic_slice_identity: Optional[dict] = None,
    ) -> str:
        """Compute a stable SHA-256 cache key.

        Parameters
        ----------
        topic_path:
            Absolute (real) path to the topic directory.
        filter_configs:
            Serialised filter-chain config as returned by
            ``FilterChain.to_config()``. Each entry is projected onto the
            params its filter class declares via ``cache_key_params``; all
            other filter settings are ignored.
        train_ratio:
            Train fraction used in the deterministic split.
        topic_slice_identity:
            Per-topic overrides that change slicing but live outside the
            (global) filter chain -- e.g. ``hq_caption`` /
            ``no_subtask_generation``. Folded into the key only when it has
            entries, so topics that set nothing keep their previous key (and
            existing cache files stay valid).
        """
        key_data = {
            "_v": _SCHEMA_VERSION,
            "topic_path": os.path.realpath(topic_path),
            "filters": _cache_key_filter_configs(filter_configs),
            "train_ratio": round(_cache_key_train_ratio(topic_path, train_ratio), 8),
        }
        if topic_slice_identity:
            key_data["topic_slice_identity"] = topic_slice_identity
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_filter_sensitive_key(
        topic_path: str,
        filter_configs: list,
        train_ratio: float,
        topic_slice_identity: Optional[dict] = None,
    ) -> str:
        """Compute the legacy key that included the full filter chain."""
        key_data = {
            "_v": _SCHEMA_VERSION,
            "topic_path": os.path.realpath(topic_path),
            "filters": filter_configs,
            "train_ratio": round(train_ratio, 8),
        }
        if topic_slice_identity:
            key_data["topic_slice_identity"] = topic_slice_identity
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_episode_list_key(
        paths: List[Any],
        filter_configs: list,
        split_spec: object,
    ) -> str:
        """Cache key for a curated episode-list group.

        Unlike :meth:`compute_key`, there is no single topic directory --
        the key is derived from the sorted set of episode real-paths so
        that the same curated list (regardless of declaration order) maps
        to a single cache file.

        Parameters
        ----------
        paths:
            List of episode directory paths, or cache identity dicts with
            ``path`` and optional ``trainable_frames``.
        filter_configs:
            Serialised filter-chain config, projected per filter class via
            ``cache_key_params`` (see :meth:`compute_key`).
        split_spec:
            Partition directive passed to
            :meth:`X2RobotFrameIndex.from_episode_list`.
        """
        # Note: use ``abspath`` (pure string) rather than ``realpath``; the
        # latter hits the filesystem per call and scales to minutes for a
        # 100k+ curated list on NFS. Since the caller is expected to pass
        # consistent, canonical paths, ``abspath`` gives the same stability
        # without any I/O.
        entries = _normalize_episode_list_cache_entries(paths)
        key_data = {
            "_v": _SCHEMA_VERSION,
            "kind": "episode_list",
            "episode_paths": entries,
            "filters": _cache_key_filter_configs(filter_configs),
            "split_spec": split_spec,
        }
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_episode_list_filter_sensitive_key(
        paths: List[Any],
        filter_configs: list,
        split_spec: object,
    ) -> str:
        """Compute the legacy curated-list key that included the full filters."""
        entries = _normalize_episode_list_cache_entries(paths)
        key_data = {
            "_v": _SCHEMA_VERSION,
            "kind": "episode_list",
            "episode_paths": entries,
            "filters": filter_configs,
            "split_spec": split_spec,
        }
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_pre_slice_key(
        topic_path: str,
        filter_configs: list,
        train_ratio: float,
        topic_slice_identity: Optional[dict] = None,
    ) -> str:
        """Transitional key: the historical static-only scheme.

        Caches written before slice-relevant params (event_clip,
        scene_change_dims, ...) joined the primary key used this form. It is
        only consulted when ``X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS=1`` -- the
        operator asserting those files were built by the *same* config --
        because by construction it cannot distinguish slicing variants.
        """
        key_data = {
            "_v": _SCHEMA_VERSION,
            "topic_path": os.path.realpath(topic_path),
            "filters": _pre_slice_filter_configs(filter_configs),
            "train_ratio": round(_cache_key_train_ratio(topic_path, train_ratio), 8),
        }
        if topic_slice_identity:
            key_data["topic_slice_identity"] = topic_slice_identity
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_episode_list_pre_slice_key(
        paths: List[Any],
        filter_configs: list,
        split_spec: object,
    ) -> str:
        """Episode-list variant of :meth:`compute_pre_slice_key`."""
        entries = _normalize_episode_list_cache_entries(paths)
        key_data = {
            "_v": _SCHEMA_VERSION,
            "kind": "episode_list",
            "episode_paths": entries,
            "filters": _pre_slice_filter_configs(filter_configs),
            "split_spec": split_spec,
        }
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_pre_stats_key(
        topic_path: str,
        filter_configs: list,
        train_ratio: float,
        topic_slice_identity: Optional[dict] = None,
    ) -> str:
        """Transitional key: the primary scheme minus normalizer identity.

        Caches written before the stats-content fingerprint joined
        static_frame's cache identity used this form.  Consulted only when
        ``X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS=1`` -- the operator asserting
        those files were built with the SAME stats content the current
        config points at.
        """
        key_data = {
            "_v": _SCHEMA_VERSION,
            "topic_path": os.path.realpath(topic_path),
            "filters": _pre_stats_filter_configs(filter_configs),
            "train_ratio": round(_cache_key_train_ratio(topic_path, train_ratio), 8),
        }
        if topic_slice_identity:
            key_data["topic_slice_identity"] = topic_slice_identity
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_episode_list_pre_stats_key(
        paths: List[Any],
        filter_configs: list,
        split_spec: object,
    ) -> str:
        """Episode-list variant of :meth:`compute_pre_stats_key`."""
        entries = _normalize_episode_list_cache_entries(paths)
        key_data = {
            "_v": _SCHEMA_VERSION,
            "kind": "episode_list",
            "episode_paths": entries,
            "filters": _pre_stats_filter_configs(filter_configs),
            "split_spec": split_spec,
        }
        raw = json.dumps(key_data, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def key_candidates(*keys: Optional[str]) -> List[str]:
        """Ordered dedup of lookup keys; ``None``/empty entries are skipped.

        Pure primitive. The fallback-key POLICY -- which keys participate and
        the ``X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS`` gate for the transitional
        pre-slice key -- lives at the lookup sites
        (``frame_index._topic_cache_lookup_keys`` /
        ``_episode_list_cache_lookup_keys``).
        """
        candidates: List[str] = []
        for key in keys:
            if key and key not in candidates:
                candidates.append(key)
        return candidates

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def load(
        self, key: str
    ) -> Optional[Tuple[List[Episode], List[Episode]]]:
        """Return ``(train_eps, val_eps)`` or *None* on miss / mismatch.

        Returns *None* when:
        - ``rebuild=True``
        - the cache file does not exist
        - the stored schema version does not match ``_SCHEMA_VERSION``
        - the file is corrupted / unreadable
        """
        status, payload, _meta = self.load_with_status(key)
        if status == "hit":
            return payload
        return None

    def load_with_status(
        self, key: str,
    ) -> Tuple[
        str,
        Optional[Tuple[List[Episode], List[Episode]]],
        Optional[Dict[str, Any]],
    ]:
        """Load a cache entry and expose its status.

        Returns ``("hit", (train, val), metadata)`` for normal episode-list
        cache entries and ``("miss", None, None)`` for absent / bypassed /
        incompatible / corrupt files.

        Legacy ``status="failed"`` entries are treated as misses. Runtime
        failures must not become cache hits; deterministic negative results
        should use a separate negative-cache schema with explicit invalidation.
        """
        if self.rebuild:
            return "miss", None, None
        path = os.path.join(self.cache_dir, f"{key}.json.gz")
        if not os.path.exists(path):
            return "miss", None, None
        try:
            profile_load = (
                os.environ.get("X2ROBOT_EPISODE_CACHE_PROFILE_LOAD") == "1"
            )
            load_t0 = time.perf_counter() if profile_load else 0.0
            read_s = 0.0
            json_s = 0.0
            if profile_load:
                read_t0 = time.perf_counter()
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    raw = f.read()
                read_s = time.perf_counter() - read_t0
                json_t0 = time.perf_counter()
                data = json.loads(raw)
                json_s = time.perf_counter() - json_t0
            else:
                with gzip.open(path, "rt", encoding="utf-8") as f:
                    data = json.load(f)

            if data.get("_v") != _SCHEMA_VERSION:
                logger.debug("Cache schema mismatch, ignoring %s", path)
                return "miss", None, None
            if data.get("status") == "failed":
                if profile_load:
                    logger.debug(
                        "Ignoring legacy failed episode cache: %s total=%.3fs "
                        "read=%.3fs json=%.3fs",
                        path, time.perf_counter() - load_t0, read_s, json_s,
                    )
                return "miss", None, None
            if data.get("status") not in (None, "ok"):
                logger.debug("Cache status mismatch, ignoring %s", path)
                return "miss", None, None

            rebuild_t0 = time.perf_counter() if profile_load else 0.0
            train_eps = [Episode.from_dict(d) for d in data["train"]]
            val_eps = [Episode.from_dict(d) for d in data["val"]]
            if profile_load:
                now = time.perf_counter()
                logger.debug(
                    "Loaded episode cache: %s train=%d val=%d total=%.3fs "
                    "read=%.3fs json=%.3fs episode_rebuild=%.3fs",
                    path, len(train_eps), len(val_eps),
                    now - load_t0, read_s, json_s, now - rebuild_t0,
                )
            return "hit", (train_eps, val_eps), data
        except Exception as exc:
            logger.warning("Failed to load episode cache %s: %s", path, exc)
            return "miss", None, None

    def exists(self, key: str) -> bool:
        """Return whether a cache file is present and not bypassed by rebuild.

        This is intentionally a lightweight existence check. Cache warmup jobs
        use it to resume partial work without deserializing every existing
        ``.json.gz`` payload into memory on every distributed rank. Tiny legacy
        ``status="failed"`` files are probed and treated as misses because
        runtime failures must not become reusable cache hits.
        """
        if self.rebuild:
            return False
        path = os.path.join(self.cache_dir, f"{key}.json.gz")
        return os.path.exists(path) and not _is_legacy_failed_cache_file(path)

    def save(
        self,
        key: str,
        train_eps: List[Episode],
        val_eps: List[Episode],
    ) -> None:
        """Atomically write ``(train_eps, val_eps)`` to ``<key>.json.gz``.

        Writes to a ``.tmp`` sibling first, then ``os.replace``-renames it
        so that concurrent writers on different nodes are safe.
        """
        path = os.path.join(self.cache_dir, f"{key}.json.gz")
        tmp = path + f".tmp.{os.getpid()}"
        data = {
            "_v": _SCHEMA_VERSION,
            "train": [_strip_metadata(ep.to_dict()) for ep in train_eps],
            "val": [_strip_metadata(ep.to_dict()) for ep in val_eps],
        }
        try:
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, path)
            logger.debug(
                "Saved episode cache: %s  (%d train, %d val)",
                path, len(train_eps), len(val_eps),
            )
        except Exception as exc:
            logger.warning("Failed to save episode cache %s: %s", path, exc)
            try:
                os.unlink(tmp)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: dict) -> Optional["EpisodeCache"]:
        """Build from a ``cache:`` config dict; return *None* if disabled.

        Expected YAML shape::

            cache:
              enabled: true
              dir: ~/.cache/x2robot_dataset_v2   # optional
              rebuild: false                      # optional
              skip_miss: false                    # optional
        """
        if not cfg.get("enabled", False):
            return None
        return cls(
            cache_dir=cfg.get("dir", "~/.cache/x2robot_dataset_v2"),
            rebuild=cfg.get("rebuild", False),
            skip_miss=cfg.get("skip_miss", False),
        )
