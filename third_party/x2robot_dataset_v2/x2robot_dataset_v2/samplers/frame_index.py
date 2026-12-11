"""X2RobotFrameIndex -- global frame index with O(log N) episode resolution."""

from __future__ import annotations

import functools
import hashlib
import json
import numbers
import os
import random
import re
import time
import traceback as _traceback
import zlib
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from x2robot_dataset_v2.common.constants import (
    _MULTIMODAL_DATASET_NAMES,
)
from x2robot_dataset_v2.common.av_sync import (
    apply_av_sync_to_episode_dict,
    av_sync_config_from_data_config,
    resolve_av_sync_lag,
)
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.episode_identity import (
    canonicalize_dataset_type,
    load_robot_type_map,
    resolve_topic_identity,
    robot_type_map_file_from_config,
)
from x2robot_utils.constants.registry import default_dataset_type
from x2robot_dataset_v2.samplers.shared_episode_catalog import (
    SharedEpisodeCatalog,
    make_episode_catalog_key,
)


# Module-level collector for per-topic discovery errors.
# Enable via ``set_discovery_error_collector(list)``; disable by passing
# ``None``. When enabled, Phase 3 of ``X2RobotFrameIndex.from_yaml`` appends
# one dict per failed topic instead of letting the exception propagate, so
# bulk cache-warmup scripts can record failures without aborting the run.
_discovery_error_collector: Optional[List[Dict[str, Any]]] = None
_filter_workers_env_warning_emitted = False


class UnknownDatasetTypeError(ValueError):
    """Raised when a topic declares an unsupported dataset_type."""


def _infer_source_type(dataset_type: Optional[str]) -> str:
    if dataset_type in _MULTIMODAL_DATASET_NAMES:
        return "multimodal"
    return "action"


def _resolve_filter_workers(data_config: Any = None) -> int:
    """Resolve filter worker count from dataset config, env fallback, or default."""
    configured: Any = None
    if data_config is not None:
        if isinstance(data_config, dict):
            configured = data_config.get("filter_workers")
        else:
            configured = getattr(data_config, "filter_workers", None)

    if configured is None:
        env_value = os.environ.get("X2ROBOT_FILTER_WORKERS")
        if env_value is not None:
            global _filter_workers_env_warning_emitted
            if not _filter_workers_env_warning_emitted:
                from x2robot_dataset_v2.log import logger

                logger.warning(
                    "X2ROBOT_FILTER_WORKERS is deprecated and will be removed "
                    "in a future release; set dataset.filter_workers in the "
                    "data config instead."
                )
                _filter_workers_env_warning_emitted = True
            configured = env_value
        else:
            configured = 1

    try:
        workers = int(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "dataset.filter_workers must be a positive integer "
            f"(got {configured!r})."
        ) from exc
    if workers < 1:
        raise ValueError(
            "dataset.filter_workers must be a positive integer "
            f"(got {workers!r})."
        )
    return workers


def set_discovery_error_collector(
    collector: Optional[List[Dict[str, Any]]],
) -> None:
    """Register (or clear) a list to receive per-topic discovery errors.

    Pass a list to start collecting; pass ``None`` to stop. When unset,
    failed topics still get an ``logger.error`` entry and an empty result
    (no cache written), but no structured record is kept.
    """
    global _discovery_error_collector
    _discovery_error_collector = collector


def _runtime_option(data_config: Any, name: str, default: Any = None) -> Any:
    runtime: Any = {}
    if isinstance(data_config, dict):
        runtime = data_config.get("runtime", {}) or {}
    elif data_config is not None:
        runtime = getattr(data_config, "runtime", {}) or {}
    if isinstance(runtime, dict):
        return runtime.get(name, default)
    return getattr(runtime, name, default)


def discovery_split_and_horizon(data_config: Any = None) -> Tuple[float, int]:
    """``(train_test_split, action_horizon)`` as episode discovery reads them off
    a data config: the split defaults to 0.95; the horizon may be top-level, in
    ``window:`` or in ``action_processor:`` and defaults to 10. Shared by the
    indexed builders and the streaming live probe so both discover with the
    same "an episode must be longer than the action horizon" rule."""
    train_test_split = 0.95
    action_horizon = 10
    if data_config is not None:
        if isinstance(data_config, dict):
            train_test_split = data_config.get("train_test_split", 0.95)
            action_horizon = (
                data_config.get("action_horizon")
                or (data_config.get("window") or {}).get("action_horizon")
                or (data_config.get("action_processor") or {}).get("action_horizon")
                or 10
            )
        else:
            train_test_split = getattr(data_config, "train_test_split", 0.95)
            action_horizon = getattr(data_config, "action_horizon", 10)
    return float(train_test_split), int(action_horizon)


def get_rank_and_world_size(
    *, disable_distributed_discovery: bool = False,
) -> Tuple[int, int]:
    """Return ``(rank, world_size)`` from torch.distributed or env vars.

    Falls back to ``(0, 1)`` in non-distributed settings.
    """
    # Producer-only training intentionally constructs the dataset on only one
    # rank per sequence-parallel group. Any default-world object collective here
    # would hang because receiver ranks skip dataset construction, so the caller
    # can force the frame-index discovery/cache path to run independently.
    if disable_distributed_discovery:
        return 0, 1

    try:
        import torch.distributed as dist
        if dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    # Fallback: env vars set by torchrun / deepspeed before dist.init
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, world_size


def distributed_collectives_available() -> bool:
    """Return whether object collectives can be used right now."""
    try:
        import torch.distributed as dist
        return bool(dist.is_available() and dist.is_initialized())
    except Exception:
        return False


def _format_seconds(seconds: float) -> str:
    if seconds < 0 or not np.isfinite(seconds):
        return "unknown"
    seconds_i = int(seconds)
    hours, rem = divmod(seconds_i, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


def _progress_log_every(total: int) -> int:
    if total <= 0:
        return 1
    return max(1, min(1000, total // 20 or 1))


def _source_type_for_episode(episode: Episode) -> str:
    source_type = getattr(episode, "source_type", None)
    if source_type:
        return str(source_type)
    return _infer_source_type(getattr(episode, "episode_type", ""))


def _dedup_keys(keys: List[Optional[str]]) -> List[str]:
    out: List[str] = []
    for key in keys:
        if key and key not in out:
            out.append(key)
    return out


def _topic_slice_identity(topic_cfg, topic_path=None, data_config=None):
    """Per-topic overrides that change slicing but sit outside the filter chain.

    Keys are emitted only when they change the discovered episode slices, so
    unaffected topics keep their pre-existing cache key.
    """
    identity = {}
    for key in ("hq_caption", "no_subtask_generation"):
        val = topic_cfg.get(key)
        if val is not None:
            identity[key] = bool(val)

    if topic_path is not None:
        if av_sync_config_from_data_config(data_config) is None:
            return identity
        source_type = topic_cfg.get("source_type")
        dataset_type = topic_cfg.get("episode_type")
        if not source_type:
            if dataset_type is None:
                dataset_type = _classify_dataset_type(
                    topic_path, data_config=data_config
                )
            source_type = _infer_source_type(dataset_type)
        if source_type == "action":
            lag = resolve_av_sync_lag(topic_path, data_config, episode_type=dataset_type)
            if lag:
                identity["av_sync_lag"] = lag
    return identity


def _topic_cache_lookup_keys(
    episode_cache: Any,
    primary_key: str,
    topic_path: str,
    filter_configs: list,
    train_test_split: float,
    topic_slice_identity: Optional[dict] = None,
) -> List[str]:
    """Ordered lookup-key candidates for a topic cache entry.

    Single home for the fallback-key policy: primary -> legacy full-filter
    key -> (opt-in) pre-slice transitional key. ``getattr``-tolerant so
    simplified cache stubs in tests only need ``compute_key``/``load``/
    ``save``. The pre-slice key is COMPUTED only when
    ``X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS=1`` -- without the opt-in it would
    be discarded anyway, at the price of a realpath + sha256 per lookup.
    """
    keys: List[Optional[str]] = [primary_key]
    legacy_fn = getattr(episode_cache, "compute_filter_sensitive_key", None)
    if legacy_fn is not None:
        keys.append(legacy_fn(
            topic_path, filter_configs, train_test_split, topic_slice_identity
        ))
    if os.environ.get("X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS") == "1":
        pre_stats_fn = getattr(episode_cache, "compute_pre_stats_key", None)
        if pre_stats_fn is not None:
            keys.append(pre_stats_fn(
                topic_path, filter_configs, train_test_split,
                topic_slice_identity,
            ))
    if os.environ.get("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS") == "1":
        pre_fn = getattr(episode_cache, "compute_pre_slice_key", None)
        if pre_fn is not None:
            keys.append(pre_fn(
                topic_path, filter_configs, train_test_split,
                topic_slice_identity,
            ))
    return _dedup_keys(keys)


def _episode_list_cache_lookup_keys(
    episode_cache: Any,
    primary_key: str,
    entries: list,
    filter_configs: list,
    split_spec: Any,
) -> List[str]:
    """Episode-list variant of :func:`_topic_cache_lookup_keys`."""
    keys: List[Optional[str]] = [primary_key]
    legacy_fn = getattr(
        episode_cache, "compute_episode_list_filter_sensitive_key", None
    )
    if legacy_fn is not None:
        keys.append(legacy_fn(entries, filter_configs, split_spec))
    if os.environ.get("X2ROBOT_CACHE_ACCEPT_PRE_STATS_KEYS") == "1":
        pre_stats_fn = getattr(
            episode_cache, "compute_episode_list_pre_stats_key", None
        )
        if pre_stats_fn is not None:
            keys.append(pre_stats_fn(entries, filter_configs, split_spec))
    if os.environ.get("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS") == "1":
        pre_fn = getattr(
            episode_cache, "compute_episode_list_pre_slice_key", None
        )
        if pre_fn is not None:
            keys.append(pre_fn(entries, filter_configs, split_spec))
    return _dedup_keys(keys)


def _window_strategy_from_config(data_config: Any):
    """Build the same strategy used by materialization, or None."""
    if data_config is None:
        return None
    if isinstance(data_config, dict):
        window_cfg_dict = data_config.get("window")
        if not isinstance(window_cfg_dict, dict):
            return None
    else:
        window_cfg_dict = getattr(data_config, "window", None)
        if not isinstance(window_cfg_dict, dict):
            return None

    from x2robot_dataset_v2.strategies.window_strategy import (
        strategy_from_window_cfg,
    )

    # Same assembly the dataset uses for the live strategy -- anchor policy
    # and window computation must see identical params.
    return strategy_from_window_cfg(window_cfg_dict)


def _window_anchor_policy_from_config(data_config: Any) -> Tuple[int, int, bool]:
    """Return ``(left_margin, right_margin, single_anchor)`` for the window config."""
    strategy = _window_strategy_from_config(data_config)
    if strategy is None:
        return 0, 0, False
    left_margin, right_margin = strategy.required_margins
    return int(left_margin), int(right_margin), bool(strategy.single_anchor)


def _required_window_margins_from_config(data_config: Any) -> Tuple[int, int]:
    left_margin, right_margin, _ = _window_anchor_policy_from_config(data_config)
    return left_margin, right_margin


def _apply_window_anchor_margins(
    episodes: List[Episode],
    data_config: Any,
    *,
    strategy=None,
) -> List[Episode]:
    """Apply window margins to trainable anchor positions only.

    ``no_static_frames`` remains the full filtered context list used by
    processors to slice observation/future windows. ``iter_st`` / ``iter_ed``
    and ``num_frames`` define the local anchor positions exposed by
    :class:`X2RobotFrameIndex`.

    When the configured window strategy declares ``single_anchor`` (e.g.
    ``event_window``), each action episode is collapsed to exactly one anchor
    at its first valid frame -- one sample per (sub-)episode per epoch.
    A strategy with ``sampling_anchor_count`` instead exposes virtual slots;
    its ``prepare_sample`` maps each slot to a real legal window start.
    """
    strategy = strategy if strategy is not None else _window_strategy_from_config(data_config)
    if strategy is None:
        return episodes
    left_margin, right_margin = strategy.required_margins
    single_anchor = strategy.single_anchor
    slot_count = getattr(strategy, "sampling_anchor_count", None)
    if left_margin <= 0 and right_margin <= 0 and not single_anchor and slot_count is None:
        return episodes

    trimmed: List[Episode] = []
    for ep in episodes:
        if _source_type_for_episode(ep) != "action":
            trimmed.append(ep)
            continue

        if slot_count is not None:
            # Virtual slots are mapped to real, legal starts by prepare_sample.
            # Keep the full filtered frame sequence for history/future reads.
            count = int(slot_count(ep))
            if count > 0:
                trimmed.append(replace(ep, iter_st=0, iter_ed=count, num_frames=count))
            continue

        context_len = (
            len(ep.no_static_frames)
            if ep.no_static_frames is not None
            else max(0, int(ep.ed_frame) - int(ep.st_frame))
        )
        base_st = max(0, int(getattr(ep, "iter_st", 0) or 0))
        raw_iter_ed = getattr(ep, "iter_ed", None)
        base_ed = context_len if raw_iter_ed is None else int(raw_iter_ed)
        base_st = min(base_st, context_len)
        base_ed = max(base_st, min(base_ed, context_len))

        iter_st = base_st + left_margin
        iter_ed = base_ed - right_margin
        if single_anchor:
            iter_ed = min(iter_ed, iter_st + 1)
        if iter_st >= iter_ed:
            continue
        trimmed.append(
            replace(
                ep,
                iter_st=iter_st,
                iter_ed=iter_ed,
                num_frames=iter_ed - iter_st,
            )
        )
    return trimmed


class X2RobotFrameIndex:
    """Maps a flat global index in ``[0, total_frames)`` to ``(Episode, local_frame_idx)``.

    Internally maintains a cumulative frame-count array and resolves lookups
    via ``np.searchsorted`` -- O(log N) where N is the number of episodes.
    For typical datasets (10k--100k episodes) this means ~17 comparisons.

    Each rank holds the **full** set of episodes.  Distributed sharding is
    handled externally by ``DistributedSampler`` (see ``X2RobotSampler``).
    """

    def __init__(self, episodes: List[Episode]) -> None:
        self._episodes: Optional[List[Episode]] = list(episodes)
        self._catalog: Optional[SharedEpisodeCatalog] = None
        self._num_episodes = len(self._episodes)
        frame_counts = [ep.num_frames for ep in self._episodes]
        self._cum_frames: np.ndarray = np.cumsum(frame_counts, dtype=np.int64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def total_frames(self) -> int:
        """Total number of trainable frames across all episodes."""
        if len(self._cum_frames) == 0:
            return 0
        return int(self._cum_frames[-1])

    @property
    def episodes(self) -> List[Episode]:
        if self._episodes is not None:
            return self._episodes
        if self._catalog is None:
            return []
        return [ep for ep in self._catalog.iter_episodes()]  # type: ignore[list-item]

    def iter_episodes(self):
        """Iterate episodes without materializing catalog-backed lists."""
        if self._episodes is not None:
            return iter(self._episodes)
        if self._catalog is None:
            return iter(())
        return self._catalog.iter_episodes()

    @property
    def num_episodes(self) -> int:
        return self._num_episodes

    def __len__(self) -> int:
        return self.total_frames

    def resolve(self, global_idx: int) -> Tuple[Episode, int]:
        """Resolve *global_idx* to ``(episode, local_frame_index)``.

        Raises ``IndexError`` if the index is out of range.
        """
        if global_idx < 0 or global_idx >= self.total_frames:
            raise IndexError(
                f"global_idx {global_idx} out of range [0, {self.total_frames})"
            )
        ep_idx = int(np.searchsorted(self._cum_frames, global_idx, side="right"))
        offset = int(self._cum_frames[ep_idx - 1]) if ep_idx > 0 else 0
        local_idx = global_idx - offset
        if self._catalog is not None:
            return self._catalog.resolve_episode(ep_idx), local_idx  # type: ignore[return-value]
        if self._episodes is None:
            raise RuntimeError("Frame index has no in-memory episodes or shared catalog")
        return self._episodes[ep_idx], local_idx

    def share_episode_catalog(
        self,
        *,
        cache_key: Optional[str] = None,
        namespace: str = "",
        source_name: str = "",
        root_dir: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Move episode metadata into a mmap-backed shared catalog.

        This keeps ``resolve`` behavior intact while making DataLoader worker
        pickles contain only a catalog handle instead of the full
        ``List[Episode]`` object graph.
        """
        if self._catalog is not None:
            return dict(self._catalog.manifest)
        if self._episodes is None:
            return None
        if cache_key is None:
            cache_key = make_episode_catalog_key(
                self._episodes,
                namespace=namespace,
                source_name=source_name,
            )
        catalog = SharedEpisodeCatalog.build_or_open(
            self._episodes,
            cache_key=cache_key,
            root_dir=root_dir,
        )
        manifest = dict(catalog.manifest)
        self._catalog = catalog
        self._num_episodes = catalog.num_episodes
        self._cum_frames = catalog.cum_frames
        self._episodes = None
        return manifest

    @classmethod
    def from_shared_catalog(
        cls,
        root: str | os.PathLike[str],
    ) -> "X2RobotFrameIndex":
        """Build a frame index handle from an existing shared catalog."""
        catalog = SharedEpisodeCatalog(root)
        obj = cls.__new__(cls)
        obj._episodes = None
        obj._catalog = catalog
        obj._num_episodes = catalog.num_episodes
        obj._cum_frames = catalog.cum_frames
        return obj

    # ------------------------------------------------------------------
    # Factory: build from YAML config paths
    # ------------------------------------------------------------------

    @classmethod
    def from_yaml(
        cls,
        config_paths: List[Dict[str, Any]],
        split: str = "train",
        data_config: Any = None,
        filter_chain: Any = None,
        episode_cache: Any = None,
    ) -> X2RobotFrameIndex:
        """Discover episodes from *config_paths*, split train/val.

        Every rank holds the **full** episode set.  Distributed sharding is
        delegated to ``DistributedSampler`` rather than being done here.

        Parameters
        ----------
        config_paths:
            List of dicts, each with at least ``"path"`` (topic directory) and
            optional ``"cam_mapping"``, ``"instruction"``, ``"task_name"``,
            ``"action_key_mapping"`` keys.
        split:
            ``"train"`` or ``"val"``.
        data_config:
            Configuration object with ``train_test_split`` (float) and
            optional ``action_horizon`` (int) used for frame validity.
            ``filter_workers`` controls FilterChain parallelism and defaults
            to 1.
        episode_cache:
            Optional :class:`~x2robot_dataset_v2.cache.EpisodeCache` instance.
            When provided, filtered episode lists are loaded from / saved to
            disk, keyed per topic directory.
        """
        train_test_split, action_horizon = discovery_split_and_horizon(data_config)
        filter_workers = _resolve_filter_workers(data_config)

        from x2robot_dataset_v2.log import logger

        # Pre-compute filter-chain config once. EpisodeCache projects it onto
        # each filter's declared cache-identity params (cache_key_params) so
        # undeclared filter revisions can reuse existing filtered episode lists.
        filter_configs: list = (
            filter_chain.to_config() if filter_chain is not None else []
        )

        num_topics = len(config_paths)
        all_train_eps: List[Episode] = []
        all_val_eps: List[Episode] = []

        # ── Distributed discovery ───────────────────────────────────────
        # With cache enabled and collectives initialized, each topic is owned
        # by exactly one rank for both cache-hit payload loading and cache-miss
        # rebuild. This avoids every rank deserializing every cache file.
        # The legacy fallback still shards cache misses only.
        disable_distributed_discovery = bool(
            _runtime_option(data_config, "disable_distributed_discovery", False)
        )
        rank, world_size = get_rank_and_world_size(
            disable_distributed_discovery=disable_distributed_discovery
        )
        collectives_available = (
            False
            if disable_distributed_discovery
            else distributed_collectives_available()
        )
        if world_size > 1 and not collectives_available:
            logger.warning(
                "Distributed environment reports world_size=%d but "
                "torch.distributed collectives are not initialized. Falling "
                "back to independent per-rank discovery/cache loading.",
                world_size,
            )
            rank, world_size = 0, 1
        distributed = world_size > 1 and collectives_available

        # Legacy fallback phase 1: resolve cache hits locally on every rank;
        # collect miss indices for distributed rebuild.
        cache_results: Dict[int, Tuple[List[Episode], List[Episode]]] = {}
        miss_indices: List[int] = []
        cache_hits = 0
        cache_misses_skipped = 0
        skipped_cache_hit_loads = 0
        skip_cache_miss = bool(getattr(episode_cache, "skip_miss", False))
        skip_cache_hit_load = (
            os.environ.get("X2ROBOT_CACHE_WARMUP_SKIP_CACHE_HIT_LOAD") == "1"
        )
        warmup_write_only = (
            os.environ.get("X2ROBOT_CACHE_WARMUP_WRITE_ONLY") == "1"
        )
        if skip_cache_hit_load and not warmup_write_only:
            logger.warning(
                "X2ROBOT_CACHE_WARMUP_SKIP_CACHE_HIT_LOAD=1 was set without "
                "X2ROBOT_CACHE_WARMUP_WRITE_ONLY=1. Disabling skip-cache-hit "
                "load because skipping payloads outside write-only cache "
                "warmup would drop cache-hit topics from the dataset."
            )
            skip_cache_hit_load = False
        if warmup_write_only:
            logger.info(
                "Cache warmup write-only mode is enabled. This mode is "
                "intended only for tools.cache_warmup bulk cache generation; "
                "do not enable it for training or general dataset construction. "
                "It may skip cache-hit payload validation and will skip "
                "distributed result gathering plus full dataset assembly."
            )

        distributed_cache_hit_load_once = (
            episode_cache is not None
            and distributed
            and not warmup_write_only
            and not skip_cache_hit_load
            and os.environ.get("X2ROBOT_DISTRIBUTED_CACHE_HIT_LOAD_ONCE", "1")
            not in {"0", "false", "False", "no", "NO"}
        )
        if distributed_cache_hit_load_once:
            return _from_yaml_distributed_owned_topics(
                cls,
                config_paths=config_paths,
                split=split,
                data_config=data_config,
                filter_chain=filter_chain,
                episode_cache=episode_cache,
                filter_configs=filter_configs,
                train_test_split=train_test_split,
                action_horizon=action_horizon,
                filter_workers=filter_workers,
                rank=rank,
                world_size=world_size,
            )

        lookup_t0 = time.monotonic()
        lookup_last_log = lookup_t0
        lookup_log_every = _progress_log_every(num_topics)

        if episode_cache is not None:
            logger.info(
                "  Cache lookup start: topics=%d rank=%d/%d "
                "skip_cache_hit_load=%s warmup_write_only=%s skip_miss=%s",
                num_topics, rank, world_size,
                skip_cache_hit_load, warmup_write_only, skip_cache_miss,
            )

        for t_idx, topic_cfg in enumerate(config_paths):
            topic_path = topic_cfg["path"]
            cache_hit = False

            if episode_cache is not None:
                slice_identity = _topic_slice_identity(
                    topic_cfg, topic_path, data_config
                )
                cache_key = episode_cache.compute_key(
                    topic_path, filter_configs, train_test_split, slice_identity,
                )
                cache_key_candidates = _topic_cache_lookup_keys(
                    episode_cache, cache_key,
                    topic_path, filter_configs, train_test_split,
                    slice_identity,
                )
                if skip_cache_hit_load and any(
                    episode_cache.exists(k) for k in cache_key_candidates
                ):
                    cache_hits += 1
                    skipped_cache_hit_loads += 1
                    logger.debug(
                        "  Cache hit  : topic %d/%d  %s  (payload load skipped)",
                        t_idx + 1, num_topics, topic_path,
                    )
                    cache_hit = True
                else:
                    status = "miss"
                    cached = None
                    for candidate_key in cache_key_candidates:
                        if hasattr(episode_cache, "load_with_status"):
                            status, cached, _ = episode_cache.load_with_status(
                                candidate_key
                            )
                        else:
                            cached = episode_cache.load(candidate_key)
                            status = "hit" if cached is not None else "miss"
                        if status == "hit" and cached is not None:
                            break
                    if status == "hit" and cached is not None:
                        train_eps, val_eps = cached
                        train_eps = _inject_topic_metadata(
                            train_eps, topic_cfg, data_config=data_config
                        )
                        val_eps = _inject_topic_metadata(
                            val_eps, topic_cfg, data_config=data_config
                        )
                        cache_results[t_idx] = (train_eps, val_eps)
                        cache_hits += 1
                        logger.debug(
                            "  Cache hit  : topic %d/%d  %s  (%d train, %d val)",
                            t_idx + 1, num_topics, topic_path,
                            len(train_eps), len(val_eps),
                        )
                        cache_hit = True

            if not cache_hit and skip_cache_miss:
                cache_misses_skipped += 1
                logger.debug(
                    "  Cache miss skipped: topic %d/%d  %s",
                    t_idx + 1, num_topics, topic_path,
                )
            elif not cache_hit:
                miss_indices.append(t_idx)

            if episode_cache is not None:
                done = t_idx + 1
                now = time.monotonic()
                if (
                    done == num_topics
                    or done % lookup_log_every == 0
                    or now - lookup_last_log >= 60
                ):
                    elapsed = max(now - lookup_t0, 1e-9)
                    rate = done / elapsed
                    eta = (num_topics - done) / rate if rate > 0 else -1
                    logger.info(
                        "  Cache lookup progress: %d/%d (%.1f%%) "
                        "hits=%d skipped_payloads=%d skipped_misses=%d misses=%d "
                        "rate=%.1f topics/s elapsed=%s eta=%s",
                        done, num_topics, done / num_topics * 100.0,
                        cache_hits, skipped_cache_hit_loads,
                        cache_misses_skipped,
                        len(miss_indices), rate,
                        _format_seconds(elapsed), _format_seconds(eta),
                    )
                    lookup_last_log = now

        if episode_cache is not None:
            elapsed = time.monotonic() - lookup_t0
            logger.info(
                "  Cache lookup done: topics=%d hits=%d "
                "skipped_payloads=%d skipped_misses=%d misses=%d elapsed=%s",
                num_topics, cache_hits, skipped_cache_hit_loads,
                cache_misses_skipped,
                len(miss_indices), _format_seconds(elapsed),
            )

        # Phase 2: distribute cache-miss topics across ranks.
        my_miss_indices = [
            idx for i, idx in enumerate(miss_indices)
            if i % world_size == rank
        ]

        if distributed and miss_indices:
            # Build per-rank assignment summary (visible on rank 0).
            rank_counts = [0] * world_size
            for i in range(len(miss_indices)):
                rank_counts[i % world_size] += 1
            assignment = ", ".join(
                f"rank {r}: {c}" for r, c in enumerate(rank_counts)
            )
            logger.info(
                "  Distributed discovery: %d cache-miss topics across %d ranks "
                "(%s)",
                len(miss_indices), world_size, assignment,
            )

        # Phase 3: each rank discovers only its assigned topics.
        # Result: {topic_idx: (train_eps, val_eps)} for this rank's portion.
        my_discovered: Dict[int, Tuple[List[Episode], List[Episode]]] = {}
        local_contract_errors: Dict[int, Dict[str, Any]] = {}
        local_total = len(my_miss_indices)
        local_failed = 0
        discover_t0 = time.monotonic()
        discover_last_log = discover_t0
        discover_log_every = _progress_log_every(local_total)
        # bus: wall-clock start for the aggregate "[profile] frame-index
        # discovery total" summary logged after Phase 5 (orthogonal to main's
        # per-iteration progress logging above).
        _t_disc_start = time.time()

        if miss_indices:
            logger.info(
                "  Discovery assigned: rank=%d/%d local_misses=%d "
                "total_misses=%d cache_hits=%d "
                "skipped_payloads=%d skipped_misses=%d",
                rank, world_size, local_total, len(miss_indices), cache_hits,
                skipped_cache_hit_loads, cache_misses_skipped,
            )

        for local_pos, t_idx in enumerate(my_miss_indices, start=1):
            topic_cfg = config_paths[t_idx]
            topic_path = topic_cfg["path"]
            try:
                my_discovered[t_idx] = _discover_topic_episode_lists(
                    t_idx=t_idx,
                    topic_cfg=topic_cfg,
                    num_topics=num_topics,
                    data_config=data_config,
                    train_test_split=train_test_split,
                    action_horizon=action_horizon,
                    filter_chain=filter_chain,
                    filter_workers=filter_workers,
                    filter_configs=filter_configs,
                    episode_cache=episode_cache,
                )
            except UnknownDatasetTypeError as exc:
                local_contract_errors[t_idx] = {
                    "topic_idx": t_idx,
                    "topic_path": topic_path,
                    "rank": rank,
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc),
                }
                my_discovered[t_idx] = ([], [])
                local_failed += 1
            except Exception as exc:
                # Runtime failure is not cacheable. Record it for observability
                # and let this run continue with an empty result for the topic.
                logger.error(
                    "  Topic %d/%d FAILED: %s  %s: %s",
                    t_idx + 1, num_topics, topic_path,
                    type(exc).__name__, exc,
                )
                if _discovery_error_collector is not None:
                    _discovery_error_collector.append({
                        "topic_idx": t_idx,
                        "topic_path": topic_path,
                        "rank": rank,
                        "error_type": type(exc).__name__,
                        "error_msg": str(exc),
                        "traceback": _traceback.format_exc(),
                    })
                my_discovered[t_idx] = ([], [])
                local_failed += 1

            now = time.monotonic()
            if (
                local_pos == 1
                or local_pos == local_total
                or local_pos % discover_log_every == 0
                or now - discover_last_log >= 60
            ):
                elapsed = max(now - discover_t0, 1e-9)
                rate = local_pos / elapsed
                eta = (local_total - local_pos) / rate if rate > 0 else -1
                pct = local_pos / local_total * 100.0 if local_total else 100.0
                logger.info(
                    "  Discovery progress: rank=%d/%d local=%d/%d (%.1f%%) "
                    "global_topic=%d/%d cache_hits=%d total_misses=%d "
                    "skipped_payloads=%d skipped_misses=%d failed=%d "
                    "rate=%.2f topics/s elapsed=%s eta=%s",
                    rank, world_size, local_pos, local_total, pct,
                    t_idx + 1, num_topics, cache_hits, len(miss_indices),
                    skipped_cache_hit_loads, cache_misses_skipped,
                    local_failed, rate,
                    _format_seconds(elapsed), _format_seconds(eta),
                )
                discover_last_log = now

        if warmup_write_only:
            if local_contract_errors:
                first_idx = min(local_contract_errors)
                first = local_contract_errors[first_idx]
                raise UnknownDatasetTypeError(first["error_msg"])
            logger.info(
                "  Discovery write-only done: rank=%d/%d local_processed=%d "
                "local_failed=%d cache_hits=%d skipped_payloads=%d "
                "skipped_misses=%d total_misses=%d; skipping all-gather "
                "and dataset assembly",
                rank, world_size, local_total, local_failed,
                cache_hits, skipped_cache_hit_loads,
                cache_misses_skipped,
                len(miss_indices),
            )
            return cls([])

        # Phase 4: all-gather discovered results across ranks.
        if distributed and miss_indices:
            import torch.distributed as dist
            gather_payload = {
                "results": my_discovered,
                "contract_errors": local_contract_errors,
            }
            gathered: List[Dict[str, Any]] = [
                None  # type: ignore[list-item]
            ] * world_size
            dist.all_gather_object(gathered, gather_payload)
            # Merge all ranks' discoveries into one dict.
            all_discovered: Dict[int, Tuple[List[Episode], List[Episode]]] = {}
            all_contract_errors: Dict[int, Dict[str, Any]] = {}
            for rank_payload in gathered:
                all_discovered.update(rank_payload.get("results") or {})
                all_contract_errors.update(
                    rank_payload.get("contract_errors") or {}
                )
        else:
            all_discovered = my_discovered
            all_contract_errors = local_contract_errors

        if all_contract_errors:
            first_idx = min(all_contract_errors)
            first = all_contract_errors[first_idx]
            raise UnknownDatasetTypeError(first["error_msg"])

        # Phase 5: assemble final episode lists in original topic order.
        for t_idx in range(num_topics):
            if t_idx in cache_results:
                train_eps, val_eps = cache_results[t_idx]
            elif t_idx in all_discovered:
                train_eps, val_eps = all_discovered[t_idx]
            else:
                # Should not happen -- defensive skip.
                continue
            all_train_eps.extend(train_eps)
            all_val_eps.extend(val_eps)

        logger.info(
            "[profile] frame-index discovery total: %.1fs over %d cache-miss topics "
            "-> %d train + %d val episodes",
            time.time() - _t_disc_start, len(my_miss_indices),
            len(all_train_eps), len(all_val_eps),
        )
        episodes = all_train_eps if split == "train" else all_val_eps
        episodes = _apply_window_anchor_margins(episodes, data_config)
        return cls(episodes)

    # ------------------------------------------------------------------
    # Factory: build from an explicit list of episode entries
    # ------------------------------------------------------------------

    @classmethod
    def from_episode_list(
        cls,
        episode_entries: List[Dict[str, Any]],
        split: str = "train",
        data_config: Any = None,
        filter_chain: Any = None,
        episode_cache: Any = None,
        split_spec: Any = "both",
    ) -> X2RobotFrameIndex:
        """Build from an explicit list of episode entries (curated subset).

        No topic-dir scanning is performed. Each entry must contain a ``path``
        pointing at an episode directory; optional keys
        (``task_name``, ``cam_mapping``, ``instruction``, ``action_key_mapping``,
        ``episode_type``) provide per-episode metadata overriding any
        source/global defaults.

        Parameters
        ----------
        episode_entries:
            List of dicts with at least ``"path"``.
        split:
            ``"train"`` or ``"val"`` -- which half the caller wants returned.
        data_config:
            Same shape as for ``from_yaml`` (``train_test_split`` /
            ``action_horizon`` / ``filter_workers``).
        filter_chain:
            Optional FilterChain applied per episode.
        episode_cache:
            Optional :class:`EpisodeCache`. Topic-level cache is tried first
            by grouping entries on their parent topic and matching against
            cached train+val episodes. Episode-list cache remains a fallback,
            keyed by the sorted set of episode paths + filter config +
            split_spec; metadata overrides are re-applied on load so renaming
            a task_name does not invalidate the cache.
        split_spec:
            Accepted compatibility/cache-identity directive
            (``"both"`` / ``"train"`` / ``"val"`` / ``"ratio"`` / float).
            Curated episode lists are treated as train-only selections:
            ``split="train"`` returns all selected episodes, while
            ``split="val"`` returns an empty index. The explicit new
            ``"val_only"`` directive instead exposes the entire curated
            held-out list only to validation, without re-splitting it.
        """
        if split_spec == "val_only":
            if split != "val":
                return cls([])
            # Reuse the curated-list build/cache path. Its default behavior is
            # train-only irrespective of the legacy split directive; changing
            # that behavior would silently change existing training corpora.
            return cls.from_episode_list(
                episode_entries, split="train", data_config=data_config,
                filter_chain=filter_chain, episode_cache=episode_cache,
                split_spec="train",
            )
        train_test_split, action_horizon = discovery_split_and_horizon(data_config)
        filter_workers = _resolve_filter_workers(data_config)

        from x2robot_dataset_v2.log import logger

        filter_configs: list = (
            filter_chain.to_config() if filter_chain is not None else []
        )

        num_entries = len(episode_entries)

        # Resolve ``"ratio"`` to the concrete numeric ratio from data_config,
        # so the actual split fraction is part of the cache key. Without this,
        # bumping ``train_test_split`` in the YAML would NOT invalidate the
        # cache (key would still be the literal string ``"ratio"``).
        resolved_split_spec: Any = (
            round(float(train_test_split), 8)
            if split_spec == "ratio" else split_spec
        )
        _validate_episode_list_split_spec(split_spec)

        # Cache lookup ----------------------------------------------------
        matched_from_topic_cache: List[Episode] = []
        remaining_entries = list(episode_entries)
        cache_key: Optional[str] = None
        if episode_cache is not None:
            matched_from_topic_cache, remaining_entries, topic_cache_stats = (
                _load_episode_entries_from_topic_cache(
                    episode_entries=episode_entries,
                    episode_cache=episode_cache,
                    filter_configs=filter_configs,
                    train_test_split=train_test_split,
                    data_config=data_config,
                )
            )
            logger.info(
                "  Topic cache reuse for episode list: topics=%d "
                "topic_hits=%d topic_misses=%d matched=%d remaining=%d",
                topic_cache_stats["topics"],
                topic_cache_stats["topic_hits"],
                topic_cache_stats["topic_misses"],
                len(matched_from_topic_cache),
                len(remaining_entries),
            )
            if not remaining_entries:
                episodes = matched_from_topic_cache if split == "train" else []
                return cls(_apply_window_anchor_margins(episodes, data_config))

            episode_cache_entries = _episode_list_cache_entries(
                episode_entries, data_config
            )
            cache_key = episode_cache.compute_episode_list_key(
                episode_cache_entries,
                filter_configs,
                resolved_split_spec,
            )
            cache_key_candidates = _episode_list_cache_lookup_keys(
                episode_cache, cache_key,
                episode_cache_entries,
                filter_configs, resolved_split_spec,
            )
            cached = None
            for candidate_key in cache_key_candidates:
                cached = episode_cache.load(candidate_key)
                if cached is not None:
                    break
            if cached is not None:
                train_eps, val_eps = cached
                cached_eps = _select_cached_episode_entries(
                    train_eps + val_eps,
                    remaining_entries,
                    data_config=data_config,
                )
                logger.info(
                    "  Cache hit  : episode list remaining "
                    "(%d entries, %d matched)",
                    len(remaining_entries),
                    len(cached_eps),
                )
                train_eps = matched_from_topic_cache + cached_eps
                episodes = train_eps if split == "train" else []
                return cls(_apply_window_anchor_margins(episodes, data_config))
            if getattr(episode_cache, "skip_miss", False):
                logger.info(
                    "  Cache miss skipped: episode list remaining "
                    "(%d entries, %d topic-cache matched)",
                    len(remaining_entries),
                    len(matched_from_topic_cache),
                )
                episodes = matched_from_topic_cache if split == "train" else []
                return cls(_apply_window_anchor_margins(episodes, data_config))

        # Build raw dicts -------------------------------------------------
        # Thread-pool I/O: 125k+ curated episodes on NFS are bound by
        # syscall latency, not CPU. A modest pool overlaps stat/open/read
        # across episodes and cuts wall time by ~20-30x on typical NFS.
        # Also cache ``_classify_dataset_type`` per parent dir so the topic-
        # level ``report.json`` is only read once per unique parent.
        io_workers = int(os.environ.get("X2ROBOT_EPISODE_IO_WORKERS", "64"))
        logger.info(
            "  Building episode list: %d entries "
            "(split_spec=%r, io_workers=%d)",
            num_entries, split_spec, io_workers,
        )

        classify_cache: Dict[str, Optional[str]] = {}

        def _classify_cached(parent: str) -> Optional[str]:
            if parent in classify_cache:
                return classify_cache[parent]
            dtype = _classify_dataset_type(parent, data_config=data_config)
            classify_cache[parent] = dtype
            return dtype

        def _build_one(
            entry: Dict[str, Any],
        ) -> Optional[Dict[str, Any]]:
            ep_path = entry["path"]
            cam_mapping = entry.get("cam_mapping", {})
            raw = _build_episode_raw_dict(ep_path, cam_mapping, action_horizon)
            if raw is None:
                return None
            episode_type_override = entry.get("episode_type")
            if episode_type_override:
                dataset_type = episode_type_override
            else:
                dataset_type = _classify_cached(os.path.dirname(ep_path))
                if dataset_type is None:
                    # Unknown report.json dataset_type -- drop this episode.
                    return None
            source_type = entry.get("source_type") or _infer_source_type(dataset_type)
            raw.setdefault("cam_mapping", cam_mapping)
            raw.setdefault("task_name", entry.get("task_name", "others"))
            raw.setdefault("episode_type", dataset_type)
            raw.setdefault("source_type", source_type)
            instruction = entry.get("instruction")
            if instruction is not None:
                raw.setdefault("instruction", instruction)
            action_key_mapping = entry.get("action_key_mapping")
            if action_key_mapping is not None:
                raw.setdefault("action_key_mapping", action_key_mapping)
            trainable_frames = entry.get("trainable_frames")
            if trainable_frames is not None:
                normalized = _normalize_trainable_frames(
                    trainable_frames,
                    episode_path=ep_path,
                    st_frame=raw["st_frame"],
                    ed_frame=raw["ed_frame"],
                )
                if not normalized:
                    return None
                raw["no_static_frames"] = normalized
                raw["num_frames"] = len(normalized)
            if source_type == "action":
                apply_av_sync_to_episode_dict(
                    raw,
                    resolve_av_sync_lag(
                        os.path.dirname(ep_path), data_config, episode_type=dataset_type
                    ),
                )
                if raw["num_frames"] <= 0:
                    return None
            return raw

        from concurrent.futures import ThreadPoolExecutor

        raw_episodes: List[Dict[str, Any]] = []
        skipped_paths: List[str] = []
        log_every = max(1, len(remaining_entries) // 10)
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            for i, (entry, raw) in enumerate(
                zip(remaining_entries, pool.map(_build_one, remaining_entries))
            ):
                if raw is None:
                    skipped_paths.append(entry["path"])
                    continue
                raw_episodes.append(raw)
                if (i + 1) % log_every == 0 or i + 1 == len(remaining_entries):
                    logger.info(
                        "    Episode list progress: %d/%d (%.0f%%, kept=%d, skipped=%d)",
                        i + 1, len(remaining_entries),
                        (i + 1) / len(remaining_entries) * 100,
                        len(raw_episodes), len(skipped_paths),
                    )

        if skipped_paths:
            logger.warning(
                "  Episode list: %d/%d entries skipped (first 5: %s)",
                len(skipped_paths), num_entries, skipped_paths[:5],
            )

        # Curated episode lists are treated as train-only selections. Topic
        # cache train/val partitions are only reuse sources, not output splits.
        built_eps = [_dict_to_episode(d) for d in raw_episodes]
        if filter_chain is not None:
            built_eps = _apply_filter_chain(
                filter_chain, built_eps, filter_workers=filter_workers
            )
        train_eps = matched_from_topic_cache + built_eps
        val_eps: List[Episode] = []

        if episode_cache is not None and cache_key is not None:
            episode_cache.save(cache_key, train_eps, val_eps)

        episodes = train_eps if split == "train" else val_eps
        episodes = _apply_window_anchor_margins(episodes, data_config)
        return cls(episodes)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"episodes": [ep.to_dict() for ep in self.episodes]}

    @classmethod
    def from_state_dict(cls, state: dict) -> X2RobotFrameIndex:
        episodes = [Episode.from_dict(d) for d in state["episodes"]]
        return cls(episodes)


# ======================================================================
# Module-level helpers (not part of the class API)
# ======================================================================


def _from_yaml_distributed_owned_topics(
    cls,
    *,
    config_paths: List[Dict[str, Any]],
    split: str,
    data_config: Any,
    filter_chain: Any,
    episode_cache: Any,
    filter_configs: list,
    train_test_split: float,
    action_horizon: int,
    filter_workers: int,
    rank: int,
    world_size: int,
) -> X2RobotFrameIndex:
    """Distributed from_yaml path where each topic payload is loaded once.

    The legacy distributed path only sharded cache misses; every rank still
    deserialized every cache-hit payload from shared storage. At large
    pretraining scale that creates an NFS storm and repeats gzip/json/Episode
    rebuild work world_size times. Here, topic ownership is deterministic
    (``topic_idx % world_size``): the owner rank loads a cache hit or rebuilds
    a miss, then all ranks exchange owned topic results once. Only the
    requested split is included in the exchanged payload; otherwise building a
    val dataset would all-gather the full train payload again.
    """
    from x2robot_dataset_v2.log import logger
    import torch.distributed as dist

    num_topics = len(config_paths)
    owned_indices = [
        t_idx for t_idx in range(num_topics) if t_idx % world_size == rank
    ]
    logger.info(
        "  Distributed cache payload owner mode: topics=%d rank=%d/%d "
        "local_topics=%d disable_with=X2ROBOT_DISTRIBUTED_CACHE_HIT_LOAD_ONCE=0",
        num_topics, rank, world_size, len(owned_indices),
    )

    local_results: Dict[int, Tuple[List[Episode], List[Episode]]] = {}
    local_contract_errors: Dict[int, Dict[str, Any]] = {}
    cache_hits = 0
    cache_misses = 0
    cache_misses_skipped = 0
    skip_cache_miss = bool(getattr(episode_cache, "skip_miss", False))
    local_failed = 0
    progress_every = _progress_log_every(len(owned_indices))
    t0 = time.monotonic()
    last_log = t0

    for local_pos, t_idx in enumerate(owned_indices, start=1):
        topic_cfg = config_paths[t_idx]
        topic_path = topic_cfg["path"]
        slice_identity = _topic_slice_identity(
            topic_cfg, topic_path, data_config
        )
        cache_key = episode_cache.compute_key(
            topic_path, filter_configs, train_test_split, slice_identity,
        )
        cache_key_candidates = _topic_cache_lookup_keys(
            episode_cache, cache_key,
            topic_path, filter_configs, train_test_split, slice_identity,
        )

        try:
            status = "miss"
            cached = None
            for candidate_key in cache_key_candidates:
                if hasattr(episode_cache, "load_with_status"):
                    status, cached, _ = episode_cache.load_with_status(candidate_key)
                else:
                    cached = episode_cache.load(candidate_key)
                    status = "hit" if cached is not None else "miss"
                if status == "hit" and cached is not None:
                    break

            if status == "hit" and cached is not None:
                train_eps, val_eps = cached
                train_eps = _inject_topic_metadata(
                    train_eps, topic_cfg, data_config=data_config
                )
                val_eps = _inject_topic_metadata(
                    val_eps, topic_cfg, data_config=data_config
                )
                if split == "train":
                    local_results[t_idx] = (train_eps, [])
                elif split == "val":
                    local_results[t_idx] = ([], val_eps)
                else:
                    local_results[t_idx] = (train_eps, val_eps)
                cache_hits += 1
                logger.debug(
                    "  Cache hit(owner): topic %d/%d  %s  (%d train, %d val)",
                    t_idx + 1, num_topics, topic_path,
                    len(train_eps), len(val_eps),
                )
            elif skip_cache_miss:
                cache_misses += 1
                cache_misses_skipped += 1
                local_results[t_idx] = ([], [])
                logger.debug(
                    "  Cache miss skipped(owner): topic %d/%d  %s",
                    t_idx + 1, num_topics, topic_path,
                )
            else:
                cache_misses += 1
                train_eps, val_eps = _discover_topic_episode_lists(
                    t_idx=t_idx,
                    topic_cfg=topic_cfg,
                    num_topics=num_topics,
                    data_config=data_config,
                    train_test_split=train_test_split,
                    action_horizon=action_horizon,
                    filter_chain=filter_chain,
                    filter_workers=filter_workers,
                    filter_configs=filter_configs,
                    episode_cache=episode_cache,
                )
                if split == "train":
                    val_eps = []
                elif split == "val":
                    train_eps = []
                local_results[t_idx] = (train_eps, val_eps)
        except UnknownDatasetTypeError as exc:
            local_contract_errors[t_idx] = {
                "topic_idx": t_idx,
                "topic_path": topic_path,
                "rank": rank,
                "error_type": type(exc).__name__,
                "error_msg": str(exc),
            }
            local_results[t_idx] = ([], [])
            local_failed += 1
        except Exception as exc:
            logger.error(
                "  Topic %d/%d FAILED: %s  %s: %s",
                t_idx + 1, num_topics, topic_path,
                type(exc).__name__, exc,
            )
            if _discovery_error_collector is not None:
                _discovery_error_collector.append({
                    "topic_idx": t_idx,
                    "topic_path": topic_path,
                    "rank": rank,
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc),
                    "traceback": _traceback.format_exc(),
                })
            local_results[t_idx] = ([], [])
            local_failed += 1

        now = time.monotonic()
        if (
            local_pos == len(owned_indices)
            or local_pos % progress_every == 0
            or now - last_log >= 60
        ):
            elapsed = max(now - t0, 1e-9)
            rate = local_pos / elapsed
            eta = (len(owned_indices) - local_pos) / rate if rate > 0 else -1
            logger.info(
                "  Distributed cache owner progress: rank=%d/%d local=%d/%d "
                "(%.1f%%) hits=%d misses=%d skipped_misses=%d failed=%d "
                "rate=%.2f topics/s elapsed=%s eta=%s",
                rank, world_size, local_pos, len(owned_indices),
                local_pos / len(owned_indices) * 100.0
                if owned_indices else 100.0,
                cache_hits, cache_misses, cache_misses_skipped,
                local_failed, rate,
                _format_seconds(elapsed), _format_seconds(eta),
            )
            last_log = now

    gather_payload = {
        "results": local_results,
        "contract_errors": local_contract_errors,
    }
    gathered: List[Dict[str, Any]] = [None] * world_size  # type: ignore[list-item]
    gather_t0 = time.monotonic()
    dist.all_gather_object(gathered, gather_payload)
    logger.info(
        "  Distributed cache owner gather done: rank=%d/%d elapsed=%s",
        rank, world_size, _format_seconds(time.monotonic() - gather_t0),
    )

    all_results: Dict[int, Tuple[List[Episode], List[Episode]]] = {}
    all_contract_errors: Dict[int, Dict[str, Any]] = {}
    for payload in gathered:
        all_results.update(payload.get("results") or {})
        all_contract_errors.update(payload.get("contract_errors") or {})
    del gathered

    if all_contract_errors:
        first_idx = min(all_contract_errors)
        first = all_contract_errors[first_idx]
        raise UnknownDatasetTypeError(first["error_msg"])

    all_train_eps: List[Episode] = []
    all_val_eps: List[Episode] = []
    for t_idx in range(num_topics):
        train_eps, val_eps = all_results.get(t_idx, ([], []))
        all_train_eps.extend(train_eps)
        all_val_eps.extend(val_eps)

    episodes = all_train_eps if split == "train" else all_val_eps
    episodes = _apply_window_anchor_margins(episodes, data_config)
    return cls(episodes)


def _validate_episode_list_split_spec(split_spec: Any) -> None:
    is_ratio_value = (
        isinstance(split_spec, (int, float))
        and not isinstance(split_spec, bool)
    )
    if split_spec is None or is_ratio_value:
        return
    if isinstance(split_spec, str) and split_spec in {
        "both", "train", "val", "ratio",
    }:
        return
    raise ValueError(
        f"Unknown split_spec {split_spec!r}; expected one of "
        f"'both' / 'train' / 'val' / 'ratio' / float in (0, 1]."
    )


def _normalize_trainable_frames(
    value: Any,
    *,
    episode_path: str,
    st_frame: int,
    ed_frame: int,
) -> List[int]:
    """Validate and normalize episode-list ``trainable_frames``."""
    if not isinstance(value, list):
        raise ValueError(
            "episode-list trainable_frames must be a list of integer frame "
            f"indices: episode={episode_path!r}, got {type(value).__name__}"
        )
    frames: List[int] = []
    seen = set()
    for pos, frame in enumerate(value):
        if isinstance(frame, bool) or not isinstance(frame, numbers.Integral):
            raise ValueError(
                "episode-list trainable_frames must contain integer frame "
                f"indices: episode={episode_path!r} pos={pos} value={frame!r}"
            )
        frame_int = int(frame)
        if frame_int < int(st_frame) or frame_int >= int(ed_frame):
            raise ValueError(
                "episode-list trainable_frames frame index out of bounds: "
                f"episode={episode_path!r} pos={pos} value={frame_int} "
                f"bounds=[{st_frame}, {ed_frame})"
            )
        if frame_int in seen:
            continue
        seen.add(frame_int)
        frames.append(frame_int)
    frames.sort()
    return frames


def _episode_list_cache_entries(
    episode_entries: List[Dict[str, Any]],
    data_config: Any = None,
) -> List[Any]:
    """Return cache identities, including explicit trainable-frame subsets."""
    identities: List[Any] = []
    for entry in episode_entries:
        path = entry["path"]
        lag = _topic_slice_identity(
            entry, os.path.dirname(path), data_config
        ).get("av_sync_lag", 0)
        if "trainable_frames" not in entry and not lag:
            identities.append(path)
            continue
        identity = {"path": path}
        if "trainable_frames" in entry:
            identity["trainable_frames"] = list(
                entry.get("trainable_frames") or []
            )
        if lag:
            identity["av_sync_lag"] = lag
        identities.append(identity)
    return identities


def _load_episode_entries_from_topic_cache(
    *,
    episode_entries: List[Dict[str, Any]],
    episode_cache: Any,
    filter_configs: list,
    train_test_split: float,
    data_config: Any = None,
) -> Tuple[List[Episode], List[Dict[str, Any]], Dict[str, int]]:
    """Reuse topic-level cache entries for a curated episode list.

    Cached train and val partitions are both treated as reusable sources.
    Output split semantics are handled by ``from_episode_list``; this helper
    only answers which requested entries are already represented in topic
    cache payloads.
    """
    from collections import defaultdict

    entries_by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in episode_entries:
        entries_by_topic[os.path.dirname(entry["path"])].append(entry)

    matched: List[Episode] = []
    remaining: List[Dict[str, Any]] = []
    topic_hits = 0
    topic_misses = 0
    episode_type_by_topic: Dict[str, Optional[str]] = {}
    end_effector_type_by_topic: Dict[str, Optional[str]] = {}

    for topic_path, entries in entries_by_topic.items():
        # Curated-list entries share a topic; the slice identity is per-topic.
        slice_identity = _topic_slice_identity(
            entries[0], topic_path, data_config
        ) if entries else {}
        cache_key = episode_cache.compute_key(
            topic_path, filter_configs, train_test_split, slice_identity,
        )
        cache_key_candidates = _topic_cache_lookup_keys(
            episode_cache, cache_key,
            topic_path, filter_configs, train_test_split, slice_identity,
        )

        cached = None
        for candidate_key in cache_key_candidates:
            cached = episode_cache.load(candidate_key)
            if cached is not None:
                break

        if cached is None:
            topic_misses += 1
            remaining.extend(entries)
            continue

        topic_hits += 1
        train_eps, val_eps = cached
        cached_by_path = {
            os.path.abspath(ep.path): ep for ep in train_eps + val_eps
        }
        for entry in entries:
            cached_ep = cached_by_path.get(os.path.abspath(entry["path"]))
            if cached_ep is None:
                remaining.append(entry)
            else:
                injected = _inject_single_episode_metadata(
                    cached_ep,
                    entry,
                    data_config=data_config,
                    episode_type_by_topic=episode_type_by_topic,
                    end_effector_type_by_topic=end_effector_type_by_topic,
                )
                if injected.num_frames > 0:
                    matched.append(injected)

    stats = {
        "topics": len(entries_by_topic),
        "topic_hits": topic_hits,
        "topic_misses": topic_misses,
    }
    return matched, remaining, stats


def _select_cached_episode_entries(
    cached_episodes: List[Episode],
    episode_entries: List[Dict[str, Any]],
    data_config: Any = None,
) -> List[Episode]:
    """Select requested entries from an episode-list cache payload."""
    cached_by_path = {
        os.path.abspath(ep.path): ep for ep in cached_episodes
    }
    selected: List[Episode] = []
    episode_type_by_topic: Dict[str, Optional[str]] = {}
    end_effector_type_by_topic: Dict[str, Optional[str]] = {}
    for entry in episode_entries:
        ep = cached_by_path.get(os.path.abspath(entry["path"]))
        if ep is not None:
            injected = _inject_single_episode_metadata(
                ep,
                entry,
                data_config=data_config,
                episode_type_by_topic=episode_type_by_topic,
                end_effector_type_by_topic=end_effector_type_by_topic,
            )
            if injected.num_frames > 0:
                selected.append(injected)
    return selected


# Per-topic Episode attributes: the ONE place that turns a ``paths[]`` entry (plus
# the data config) into the fields every Episode of that topic carries. The indexed
# discovery below and the streaming live probe (streaming/probe.py) both go through
# it, so an Episode built on either path has the same episode_type / source_type /
# task_name / cam_mapping / instruction / action_key_mapping / end_effector_type /
# hq_caption / no_subtask_generation and the same av_sync lag.
_TOPIC_OPTIONAL_FIELDS = (
    "action_supervised", "caption_path", "caption_only",
    "instruction",
    "action_key_mapping",
    "end_effector_type",
    "hq_caption",
    "no_subtask_generation",
)


def resolve_topic_episode_fields(
    topic_cfg: Dict[str, Any], data_config: Any = None
) -> Dict[str, Any]:
    """Resolve the per-topic Episode fields for one ``paths[]`` entry.

    ``episode_type`` comes from the entry or, failing that, the topic's
    report.json (``_classify_dataset_type``); ``source_type`` from the entry or
    the type; ``end_effector_type`` from the entry or report.json; the av_sync
    lag from the data config's table for action sources (0 otherwise). Optional
    fields absent from the entry are absent from the result, so ``setdefault``
    on the raw episode dict leaves discovery-provided values alone.
    """
    topic_path = topic_cfg["path"]
    dataset_type = topic_cfg.get("episode_type") or _classify_dataset_type(
        topic_path, data_config=data_config
    )
    source_type = topic_cfg.get("source_type") or _infer_source_type(dataset_type)
    fields: Dict[str, Any] = {
        "episode_type": dataset_type,
        "source_type": source_type,
        "task_name": topic_cfg.get("task_name", "others"),
        "cam_mapping": topic_cfg.get("cam_mapping", {}),
        "av_sync_lag": (
            resolve_av_sync_lag(topic_path, data_config, episode_type=dataset_type)
            if source_type == "action" and dataset_type is not None and topic_cfg.get("action_supervised", True)
            else 0
        ),
    }
    # YAML source config takes priority; fall back to report.json field
    end_effector_type = topic_cfg.get("end_effector_type") or _read_report_eet(topic_path)
    if end_effector_type is not None:
        fields["end_effector_type"] = end_effector_type
    for key in ("instruction", "action_key_mapping", "action_supervised", "caption_path", "caption_only"):
        if topic_cfg.get(key) is not None:
            fields[key] = topic_cfg[key]
    # Per-topic event-caption policy (v1 vg_processor topic_item flags). Absent
    # -> None -> EventClipFilter uses its constructor default.
    for key in ("hq_caption", "no_subtask_generation"):
        if topic_cfg.get(key) is not None:
            fields[key] = bool(topic_cfg[key])
    return fields


def apply_topic_episode_fields(ep: Dict[str, Any], fields: Dict[str, Any]) -> None:
    """Stamp resolved topic fields onto one raw episode dict (in place): crop the
    range for the av_sync lag of an action source, then ``setdefault`` the rest."""
    if fields["source_type"] == "action":
        apply_av_sync_to_episode_dict(ep, fields["av_sync_lag"])
    for key in ("cam_mapping", "task_name", "episode_type", "source_type"):
        ep.setdefault(key, fields[key])
    for key in _TOPIC_OPTIONAL_FIELDS:
        if key in fields:
            ep.setdefault(key, fields[key])


def _discover_topic_episode_lists(
    *,
    t_idx: int,
    topic_cfg: Dict[str, Any],
    num_topics: int,
    data_config: Any,
    train_test_split: float,
    action_horizon: int,
    filter_chain: Any,
    filter_workers: int,
    filter_configs: list,
    episode_cache: Any,
) -> Tuple[List[Episode], List[Episode]]:
    """Discover, split, filter, and optionally cache one topic."""
    from x2robot_dataset_v2.log import logger

    topic_path = topic_cfg["path"]
    fields = resolve_topic_episode_fields(topic_cfg, data_config)
    cam_mapping = fields["cam_mapping"]
    dataset_type = fields["episode_type"]
    source_type = fields["source_type"]
    av_sync_lag = fields["av_sync_lag"]

    logger.info("  Discovering: topic %d/%d  %s", t_idx + 1, num_topics, topic_path)

    if dataset_type is None:
        raise UnknownDatasetTypeError(
            "Unknown dataset_type in report.json for topic "
            f"{topic_path!r}. Add the dataset_type to "
            "common/constants.py or set a valid episode_type "
            "override in the data config."
        )

    if dataset_type in _MULTIMODAL_DATASET_NAMES:
        global_chunk_size = 200
        if data_config is not None and isinstance(data_config, dict):
            global_chunk_size = data_config.get("multimodal_chunk_size", 200)
        chunk_size = topic_cfg.get("multimodal_chunk_size", global_chunk_size)
        raw_episodes = _discover_multimodal_episodes(
            topic_path, dataset_type, chunk_size,
        )
    else:
        raw_episodes = _discover_episodes_default(
            topic_path, cam_mapping, action_horizon
        )

    logger.debug("    Found %d raw episodes in %s", len(raw_episodes), topic_path)
    if not raw_episodes:
        raise ValueError(
            "No valid episodes discovered under configured path "
            f"{topic_path!r}. `paths[].path` must point to a topic "
            "directory whose direct children are episode directories "
            "containing <episode_name>.json; parent-directory "
            "auto-expansion is not supported."
        )

    for ep in raw_episodes:
        apply_topic_episode_fields(ep, fields)

    train_raw, val_raw = _deterministic_train_val_split(
        raw_episodes, train_test_split
    )

    train_eps = [_dict_to_episode(d) for d in train_raw]
    val_eps = [_dict_to_episode(d) for d in val_raw]

    if filter_chain is not None:
        try:
            train_eps = _apply_filter_chain(
                filter_chain,
                train_eps,
                filter_workers=filter_workers,
                flush_filter_reports=False,
            )
            val_eps = _apply_filter_chain(
                filter_chain,
                val_eps,
                filter_workers=filter_workers,
                flush_filter_reports=False,
            )
        finally:
            _flush_multimodal_reports(
                filter_chain,
                context={"topic_path": topic_path, "topic_idx": t_idx},
            )

    if episode_cache is not None:
        cache_key = episode_cache.compute_key(
            topic_path, filter_configs, train_test_split,
            _topic_slice_identity(topic_cfg, topic_path, data_config),
        )
        episode_cache.save(cache_key, train_eps, val_eps)

    return train_eps, val_eps


_UNKNOWN_DTYPES_WARNED: set = set()
_DATASET_TYPE_CONFLICTS_WARNED: set = set()


def _classify_dataset_type(
    topic_path: str,
    data_config: Any = None,
) -> Optional[str]:
    """Resolve a canonical dataset type from report, layout, or robot-id map.

    Priority is ``report.json`` > recognized path layout > legacy robot-id
    mapping > the registry's ``default_dataset_type``. Returns ``None`` when
    the selected value is unknown or no default is configured. Topic discovery treats ``None`` as a data-contract error;
    curated episode-list discovery skips unknown entries. A one-time warning is
    logged per unknown label for diagnostics.
    """
    report_path = os.path.join(topic_path, "report.json")
    report_dtype: Optional[str] = None
    try:
        with open(report_path, "r") as f:
            report = json.load(f)
        value = report.get("dataset_type")
        if value is not None:
            report_dtype = str(value)
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    # Collection and Open Action paths encode their identity directly and must
    # not depend on the legacy shared mapping file being mounted. Load that map
    # only after the path resolver identifies a legacy layout.
    identity = resolve_topic_identity(topic_path, robot_type_map={})
    if identity.layout == "legacy":
        map_file = robot_type_map_file_from_config(data_config)
        robot_type_map = load_robot_type_map(map_file)
        identity = resolve_topic_identity(
            topic_path, robot_type_map=robot_type_map
        )
    inferred_dtype: Optional[str] = None
    if identity.layout in ("collection", "legacy"):
        inferred_dtype = identity.robot_type

    report_canonical = canonicalize_dataset_type(report_dtype)
    inferred_canonical = canonicalize_dataset_type(inferred_dtype)
    if (
        report_canonical is not None
        and inferred_canonical is not None
        and report_canonical != inferred_canonical
    ):
        conflict_key = (topic_path, report_dtype, inferred_dtype)
        if conflict_key not in _DATASET_TYPE_CONFLICTS_WARNED:
            _DATASET_TYPE_CONFLICTS_WARNED.add(conflict_key)
            try:
                from x2robot_dataset_v2.log import logger

                logger.warning(
                    "Dataset type conflict for %s: report.json=%r -> %s, "
                    "path/robot-map=%r -> %s; using report.json",
                    topic_path,
                    report_dtype,
                    report_canonical,
                    inferred_dtype,
                    inferred_canonical,
                )
            except Exception:
                pass

    if report_dtype is not None:
        dtype = report_dtype
        canonical = report_canonical
    elif inferred_dtype is not None:
        dtype = inferred_dtype
        canonical = inferred_canonical
    elif identity.layout == "legacy":
        # Unrecognized legacy paths use the deployment-configured default.
        return default_dataset_type()
    else:
        # Open datasets must declare their type in report.json. Recognized
        # collection paths always provide a raw robot type above.
        dtype = identity.robot_type or identity.layout
        canonical = None

    if canonical is not None:
        return canonical

    if dtype not in _UNKNOWN_DTYPES_WARNED:
        _UNKNOWN_DTYPES_WARNED.add(dtype)
        try:
            from x2robot_dataset_v2.log import logger
            logger.warning(
                "Unknown dataset_type %r in %s; excluding matching "
                "episodes from the dataset. Register it in "
                "common/constants.py (_X2_DATASET_NAMES / _RD_DATASET_NAMES "
                "/ _EX_DATASET_NAMES / _ACTION_DATASET_NAMES) if it should "
                "be trainable.",
                dtype, report_path,
            )
        except Exception:
            pass
    return None


@functools.lru_cache(maxsize=None)
def _read_report_eet(topic_path: str) -> Optional[str]:
    """Read ``end_effector_type`` from ``report.json`` at *topic_path*.

    Returns the raw string value, or ``None`` when the field is absent or
    the file is unreadable.  Used as the data-side default; an explicit
    ``end_effector_type`` in the YAML source config takes priority.
    Memoized per path: the episode-list cache-hit path calls this once per
    episode, but one read per topic is enough.
    """
    report_path = os.path.join(topic_path, "report.json")
    try:
        with open(report_path, "r") as f:
            return json.load(f).get("end_effector_type") or None
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# Pattern matching the ``"total": <int>`` field in an episode JSON.
# The field is emitted near the top of the file, so a 4 KiB head read is
# enough to extract it without parsing the full multi-MB JSON.
_EPISODE_TOTAL_RE = re.compile(rb'"total"\s*:\s*(-?\d+)')


def _build_episode_raw_dict(
    episode_dir: str,
    cam_mapping: Dict[str, str],
    action_horizon: int,
) -> Optional[Dict[str, Any]]:
    """Build a raw episode dict from a single episode directory.

    Validates the ``<name>/<name>.json`` file exists, required camera ``.mp4``
    files are present, and ``total`` in the JSON exceeds ``action_horizon``.
    Returns ``None`` if any check fails (caller skips / warns as appropriate).

    Shared by ``_discover_episodes_default`` (topic-scan path) and
    ``X2RobotFrameIndex.from_episode_list`` (curated-list path).

    NFS-friendly: uses exactly **1 readdir + 1 open+partial-read** per episode
    (not ``isdir`` + ``isfile`` + ``listdir`` + full-file json.load). On a
    1.8 MB episode JSON we read only the first 4 KiB to extract ``total``.
    """
    import logging
    log = logging.getLogger(__name__)

    # Single readdir: enumerate all children; skip non-dirs via OSError.
    try:
        children = os.listdir(episode_dir)
    except OSError:
        return None

    ep_name = os.path.basename(os.path.normpath(episode_dir))
    json_filename = f"{ep_name}.json"
    child_set = set(children)
    if json_filename not in child_set:
        return None

    required_cameras = set(cam_mapping.keys()) if cam_mapping else set()
    if required_cameras:
        mp4_files = {
            c[:-4] for c in child_set if c.endswith(".mp4")
        }
        missing = required_cameras - mp4_files
        if missing:
            log.warning(
                "Episode %s skipped: missing camera files %s "
                "(have %s, need %s)",
                episode_dir, missing, mp4_files, required_cameras,
            )
            return None

    # Fast total extract: read only the file head (typically 4 KiB is plenty
    # since ``total`` is emitted near the top of the JSON). Fall back to
    # ``json.load`` on a full read for pathological layouts where the
    # ``total`` key is pushed past the head buffer.
    json_path = os.path.join(episode_dir, json_filename)
    try:
        with open(json_path, "rb") as f:
            head = f.read(4096)
            m = _EPISODE_TOTAL_RE.search(head)
            if m is not None:
                total_frames = int(m.group(1))
            else:
                # Fallback: full parse. Rare; e.g. pretty-printed JSON with a
                # huge leading ``data`` array before ``total``.
                f.seek(0)
                data = json.load(f)
                total_frames = data.get("total", 0)
    except (OSError, json.JSONDecodeError, Exception):
        return None

    if total_frames <= action_horizon:
        return None

    st_frame = 0
    # ed_frame is the exclusive upper bound: all downstream readers
    # use ``range(st_frame, ed_frame)`` and ``min(.., ed_frame - 1)``
    # as the clamp for the last valid index. Setting it to
    # ``total_frames - 1`` (inclusive last) silently dropped the final
    # frame of every episode and shrank ``action_valid_mask`` by 1
    # at the end-of-episode boundary.
    ed_frame = total_frames
    num_frames = ed_frame - st_frame

    return {
        "path": episode_dir,
        "length": total_frames,
        "num_frames": num_frames,
        "st_frame": st_frame,
        "ed_frame": ed_frame,
    }


def _discover_episodes_default(
    topic_path: str,
    cam_mapping: Dict[str, str],
    action_horizon: int,
) -> List[Dict[str, Any]]:
    """Scan *topic_path* (single level) and discover valid episodes.

    Each episode is a **direct** subdirectory of *topic_path* containing
    ``<subdir>.json`` and the required camera ``.mp4`` files.
    Only the immediate children are inspected -- no recursive walk.
    """
    result: List[Dict[str, Any]] = []

    try:
        entries = sorted(os.listdir(topic_path))
    except OSError:
        return result

    for sub_dir in entries:
        sub_dir_path = os.path.join(topic_path, sub_dir)
        raw = _build_episode_raw_dict(sub_dir_path, cam_mapping, action_horizon)
        if raw is not None:
            result.append(raw)

    return result


def _deterministic_train_val_split(
    episodes: List[Dict[str, Any]],
    train_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic, frame-proportional train/val split.

    Uses a fixed seed derived from the first episode path so that all ranks
    produce the same split.
    """
    if not episodes:
        return [], []

    # Group by topic (parent path)
    topic_groups: Dict[str, List[Dict[str, Any]]] = {}
    for ep in episodes:
        parent = os.path.dirname(ep["path"])
        topic_groups.setdefault(parent, []).append(ep)

    train_list: List[Dict[str, Any]] = []
    val_list: List[Dict[str, Any]] = []

    for topic_path, eps in sorted(topic_groups.items()):
        seed = (zlib.adler32(topic_path.encode("utf-8")) ^ 10233) & 0xFFFFFFFF
        rng = random.Random(seed)
        eps = eps[:]
        rng.shuffle(eps)

        total_frames = sum(e["num_frames"] for e in eps)
        target_train = int(total_frames * train_ratio)

        acc_train = 0
        for ep in eps:
            if acc_train + ep["num_frames"] <= target_train:
                train_list.append(ep)
                acc_train += ep["num_frames"]
            else:
                val_list.append(ep)

    return train_list, val_list


def _set_multimodal_report_deferred(chain: Any, enabled: bool) -> None:
    for f in getattr(chain, "filters", []) or []:
        setter = getattr(f, "set_multimodal_report_deferred", None)
        if setter is not None:
            setter(enabled)


def _drain_multimodal_reports(chain: Any) -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    for idx, f in enumerate(getattr(chain, "filters", []) or []):
        drain = getattr(f, "drain_multimodal_consistency_reports", None)
        if drain is None:
            continue
        payload = drain()
        if payload:
            reports.append({"filter_index": idx, "payload": payload})
    return reports


def _merge_multimodal_reports(
    chain: Any, reports: Optional[List[Dict[str, Any]]],
) -> None:
    for item in reports or []:
        try:
            idx = int(item["filter_index"])
            payload = item.get("payload") or {}
            f = (getattr(chain, "filters", []) or [])[idx]
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        merge = getattr(f, "merge_multimodal_consistency_reports", None)
        if merge is not None:
            merge(payload)


def _flush_multimodal_reports(
    chain: Any,
    *,
    context: Optional[Mapping[str, Any]] = None,
) -> None:
    for f in getattr(chain, "filters", []) or []:
        flush = getattr(f, "flush_multimodal_consistency_reports", None)
        if flush is not None:
            flush(context=context)


def _filter_chain_apply_one(
    chain: Any, episode: Episode,
) -> Tuple[List[Episode], List[Dict[str, Any]]]:
    """Run *chain* on *episode* and return the resulting (possibly-sliced)
    list of Episode objects with ``no_static_frames`` / ``num_frames`` set.

    No external side effects: filters may keep lazy caches or buffered
    diagnostics, but file writes are deferred to the parent process.
    """
    validate_output = not bool(
        getattr(chain, "guarantees_sorted_unique_output", False)
    )
    if hasattr(chain, "slice_and_apply"):
        pairs = chain.slice_and_apply(episode)
        if validate_output:
            for sub_ep, filtered_frames in pairs:
                _validate_filter_result_sorted_unique(sub_ep, filtered_frames)
        result = [
            replace(
                sub_ep,
                no_static_frames=filtered_frames,
                num_frames=len(filtered_frames),
            )
            for sub_ep, filtered_frames in pairs
        ]
        return result, _drain_multimodal_reports(chain)
    filtered = chain.apply(episode)
    if not filtered:
        return [], _drain_multimodal_reports(chain)
    if validate_output:
        _validate_filter_result_sorted_unique(episode, filtered)
    result = [
        replace(
            episode,
            no_static_frames=filtered,
            num_frames=len(filtered),
        )
    ]
    return result, _drain_multimodal_reports(chain)


def _validate_filter_result_sorted_unique(
    episode: Episode,
    frames: List[int],
) -> None:
    prev: Optional[int] = None
    for pos, frame in enumerate(frames):
        if isinstance(frame, bool) or not isinstance(frame, numbers.Integral):
            raise ValueError(
                "FilterResult must contain integer absolute frame indices: "
                f"episode={episode.path!r} pos={pos} value={frame!r} "
                f"type={type(frame).__name__}"
            )
        frame_int = int(frame)
        if frame_int < int(episode.st_frame) or frame_int >= int(episode.ed_frame):
            raise ValueError(
                "FilterResult frame index out of episode bounds: "
                f"episode={episode.path!r} pos={pos} value={frame_int} "
                f"bounds=[{episode.st_frame}, {episode.ed_frame})"
            )
        if prev is not None and frame_int <= prev:
            raise ValueError(
                "FilterResult must be strictly increasing and duplicate-free: "
                f"episode={episode.path!r} pos={pos} prev={prev} value={frame_int}"
            )
        prev = frame_int


# Module-level holder for the filter chain, populated via fork() into every
# worker process. Using a global + fork avoids having to pickle the chain
# object (which may contain un-picklable closures like a Normalizer).
_worker_filter_chain: Any = None


def _worker_filter_initializer() -> None:
    """Clear parent-side report buffers inherited by forked workers."""
    if _worker_filter_chain is not None:
        _drain_multimodal_reports(_worker_filter_chain)


def _worker_filter_apply(episode: Episode) -> Tuple[List[Episode], List[Dict[str, Any]]]:
    """ProcessPool worker: run the pre-seeded chain on one episode."""
    return _filter_chain_apply_one(_worker_filter_chain, episode)


def _apply_filter_chain(
    chain: Any,
    episodes: List[Episode],
    *,
    filter_workers: Optional[int] = None,
    flush_filter_reports: bool = True,
    report_context: Optional[Mapping[str, Any]] = None,
) -> List[Episode]:
    """Apply a FilterChain to a list of episodes, producing filtered episodes.

    Uses ``slice_and_apply`` for two-phase processing: first slice episodes
    into sub-episodes (e.g. takeover segments, event clips), then apply
    frame-level filtering on each sub-episode.

    Parallelism: per-episode filter runs are CPU-bound (each episode JSON is
    multi-MB and ``json.load`` + numpy action-delta computations hold the
    GIL in pure-Python code). A ThreadPoolExecutor does not scale here,
    so we shell out to a **ProcessPoolExecutor** instead: each worker has
    its own interpreter. On Linux we use the ``fork`` start method and
    hand the chain via a module-level global so it does not need to be
    picklable. The first episode is processed serially as a prewarm pass
    to populate any lazy chain-internal caches (e.g.
    ``StaticFrameFilter._is_relative_mask``) before the fork -- forked
    children inherit the warmed state.

    Defaults to single-process dispatch. Set ``dataset.filter_workers`` above
    1 for explicit cache-warmup / preprocessing parallelism, or leave it at
    the default in training jobs to avoid multiplying CPU workers across
    DataLoader / torchrun processes. ``X2ROBOT_FILTER_WORKERS`` remains as a
    deprecated fallback for direct helper calls without a data config. Tiny
    batches also stay serial because process setup would dominate.
    """
    from x2robot_dataset_v2.log import logger

    total = len(episodes)
    frames_before = sum(ep.num_frames for ep in episodes)

    if total == 0:
        logger.info("  Filter result: 0 episodes (empty input)")
        return []

    if filter_workers is None:
        filter_workers = _resolve_filter_workers()
    logger.info(
        "  Filtering %d episodes (workers=%d, mode=%s)",
        total, filter_workers,
        "serial" if filter_workers <= 1 or total <= 2 else "process-pool",
    )

    results_per_ep: List[List[Episode]] = [None] * total  # type: ignore[list-item]
    _set_multimodal_report_deferred(chain, True)
    try:
        # Prewarm on episode[0] so any lazy caches populate pre-fork.
        results_per_ep[0], reports = _filter_chain_apply_one(chain, episodes[0])
        _merge_multimodal_reports(chain, reports)

        if total > 1 and filter_workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor, as_completed

            global _worker_filter_chain
            _worker_filter_chain = chain  # inherited by fork() children

            log_interval = max(1, total // 10)
            completed = 1

            ctx = multiprocessing.get_context("fork")
            try:
                with ProcessPoolExecutor(
                    max_workers=filter_workers,
                    mp_context=ctx,
                    initializer=_worker_filter_initializer,
                ) as pool:
                    futures = {
                        pool.submit(_worker_filter_apply, episodes[i]): i
                        for i in range(1, total)
                    }
                    for fut in as_completed(futures):
                        idx = futures[fut]
                        results_per_ep[idx], reports = fut.result()
                        _merge_multimodal_reports(chain, reports)
                        completed += 1
                        if completed % log_interval == 0 or completed == total:
                            logger.info(
                                "    Filter progress: %d/%d (%.0f%%)",
                                completed, total, completed / total * 100,
                            )
            finally:
                _worker_filter_chain = None
        elif total > 1:
            # Serial fallback (workers <= 1): still need to process eps[1:].
            for i in range(1, total):
                results_per_ep[i], reports = _filter_chain_apply_one(
                    chain, episodes[i]
                )
                _merge_multimodal_reports(chain, reports)
    finally:
        _set_multimodal_report_deferred(chain, False)
        if flush_filter_reports:
            _flush_multimodal_reports(chain, context=report_context)

    result: List[Episode] = []
    rejected = 0
    for per_ep in results_per_ep:
        if not per_ep:
            rejected += 1
            continue
        result.extend(per_ep)

    frames_after = sum(ep.num_frames for ep in result)
    logger.info(
        "  Filter result: %d -> %d episodes, %d -> %d frames (%.1f%% kept, %d rejected)",
        total, len(result), frames_before, frames_after,
        frames_after / frames_before * 100 if frames_before > 0 else 0,
        rejected,
    )
    return result


def _discover_multimodal_episodes(
    topic_path: str,
    dataset_type: str,
    chunk_size: int = 200,
) -> List[Dict[str, Any]]:
    """Discover multimodal episodes by chunking data.json or indexed JSONL.

    Each multimodal topic directory contains ``data.json`` (list of samples) and
    ``images/image_XXXX.zip`` (one ZIP per physical chunk).  Each physical chunk
    becomes one Episode.

    Indexed JSONL topics contain ``data.jsonl`` + ``data.index`` +
    ``manifest.json``.  They are chunked logically, but each sample is loaded by
    seeking to the indexed JSONL byte offset at runtime.

    Parameters
    ----------
    topic_path:
        Directory containing ``data.json`` and ``images/``.
    dataset_type:
        Multimodal dataset type identifier (e.g. ``"x2_multimodal"``).
    chunk_size:
        Physical chunk size (each ZIP covers this many items).
    """
    if topic_path.endswith(".jsonl"):
        jsonl_path = topic_path
        jsonl_root = os.path.dirname(topic_path)
    else:
        jsonl_root = topic_path
        jsonl_path = os.path.join(topic_path, "data.jsonl")
    index_path = os.path.join(jsonl_root, "data.index")
    manifest_path = os.path.join(jsonl_root, "manifest.json")

    if (
        os.path.isfile(jsonl_path)
        and os.path.isfile(index_path)
        and os.path.isfile(manifest_path)
    ):
        from x2robot_dataset_v2.readers.multimodal_jsonl_reader import (
            get_indexed_jsonl_sample_count,
        )

        total_items = get_indexed_jsonl_sample_count(jsonl_path)
        chunks: List[Dict[str, Any]] = []
        for st_index in range(0, total_items, chunk_size):
            ed_index = min(st_index + chunk_size, total_items)
            length = ed_index - st_index
            chunks.append({
                "path": jsonl_path,
                "num_frames": length,
                "st_index": st_index,
                "ed_index": ed_index,
                "st_frame": 0,
                "ed_frame": length,
                "length": length,
                "episode_type": dataset_type,
                "source_type": "multimodal",
            })
        return chunks

    data_path = os.path.join(topic_path, "data.json")

    try:
        with open(data_path, "r") as f:
            data_list = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        import logging
        logging.getLogger(__name__).warning(
            "Cannot read multimodal data.json at %s: %s", data_path, e
        )
        return []

    total_items = len(data_list)
    chunks: List[Dict[str, Any]] = []

    for st_index in range(0, total_items, chunk_size):
        ed_index = min(st_index + chunk_size, total_items)
        length = ed_index - st_index
        img_path = os.path.join(
            topic_path, f"images/image_{(st_index // chunk_size):04d}.zip"
        )
        chunks.append({
            "path": data_path,
            "img_path": img_path,
            "num_frames": length,
            "st_index": st_index,
            "ed_index": ed_index,
            "st_frame": 0,
            "ed_frame": length,
            "length": length,
            "episode_type": dataset_type,
            "source_type": "multimodal",
        })

    return chunks


def _inject_topic_metadata(
    episodes: List[Episode],
    topic_cfg: Dict[str, Any],
    data_config: Any = None,
) -> List[Episode]:
    """Apply source-config metadata fields to cached episodes.

    ``task_name`` / ``source_type`` / ``cam_mapping`` / ``instruction`` /
    ``action_key_mapping`` are stripped from cache files
    (see ``cache._CACHE_OMIT_FIELDS``); YAML
    is their single source of truth. This function unconditionally writes
    them from the current ``topic_cfg`` -- if the YAML omits a field, the
    Episode dataclass default applies (no fallback to a stale cached value).
    ``episode_type`` is re-resolved from current YAML/report/path metadata so a
    cache generated before a robot-type mapping update cannot retain a stale
    classification.
    """
    from dataclasses import replace

    result: List[Episode] = []
    episode_type_override = topic_cfg.get("episode_type")
    episode_type = episode_type_override or _classify_dataset_type(
        topic_cfg["path"], data_config=data_config
    )
    if episode_type is None:
        raise UnknownDatasetTypeError(
            f"Cannot resolve dataset type for cached topic {topic_cfg['path']!r}"
        )
    for ep in episodes:
        source_type = topic_cfg.get("source_type") or _infer_source_type(episode_type)
        # YAML source config takes priority; fall back to report.json field
        eet = topic_cfg.get("end_effector_type") or _read_report_eet(topic_cfg["path"])
        overrides: Dict[str, Any] = {
            "task_name": topic_cfg.get("task_name", "others"),
            "source_type": source_type,
            "cam_mapping": topic_cfg.get("cam_mapping", {}),
            "instruction": topic_cfg.get("instruction", None),
            "action_key_mapping": topic_cfg.get("action_key_mapping", None),
            "end_effector_type": eet,
            "episode_type": episode_type,
        }
        result.append(replace(ep, **overrides))
    return result


def _inject_episode_metadata(
    episodes: List[Episode],
    path_to_entry: Dict[str, Dict[str, Any]],
    data_config: Any = None,
) -> List[Episode]:
    """Apply per-episode metadata from current entries (post-cache-load).

    Mirror of ``_inject_topic_metadata`` for the episode-list path: source
    metadata fields are stripped from cache, so YAML entries are the only
    source. Episodes whose path is not in *path_to_entry* (e.g. sub-episodes
    produced by a filter that rewrote the path) are passed through unchanged.
    """
    result: List[Episode] = []
    for ep in episodes:
        entry = path_to_entry.get(ep.path)
        if entry is None:
            result.append(ep)
            continue
        episode_type = entry.get("episode_type") or _classify_dataset_type(
            os.path.dirname(ep.path), data_config=data_config
        )
        if episode_type is None:
            raise UnknownDatasetTypeError(
                f"Cannot resolve dataset type for cached episode {ep.path!r}"
            )
        overrides: Dict[str, Any] = {
            "task_name": entry.get("task_name", "others"),
            "source_type": entry.get("source_type")
            or _infer_source_type(episode_type),
            "cam_mapping": entry.get("cam_mapping", {}),
            "instruction": entry.get("instruction", None),
            "action_key_mapping": entry.get("action_key_mapping", None),
            "end_effector_type": entry.get("end_effector_type", None),
            "episode_type": episode_type,
        }
        result.append(replace(ep, **overrides))
    return result


def _inject_single_episode_metadata(
    episode: Episode,
    entry: Dict[str, Any],
    data_config: Any = None,
    episode_type_by_topic: Optional[Dict[str, Optional[str]]] = None,
    end_effector_type_by_topic: Optional[Dict[str, Optional[str]]] = None,
) -> Episode:
    topic_path = os.path.dirname(episode.path)
    episode_type = entry.get("episode_type")
    if not episode_type:
        if episode_type_by_topic is None:
            episode_type = _classify_dataset_type(
                topic_path, data_config=data_config
            )
        else:
            if topic_path not in episode_type_by_topic:
                episode_type_by_topic[topic_path] = _classify_dataset_type(
                    topic_path, data_config=data_config
                )
            episode_type = episode_type_by_topic[topic_path]
    if episode_type is None:
        raise UnknownDatasetTypeError(
            f"Cannot resolve dataset type for cached episode {episode.path!r}"
        )
    end_effector_type = entry.get("end_effector_type")
    if not end_effector_type:
        if end_effector_type_by_topic is None:
            end_effector_type = _read_report_eet(topic_path)
        else:
            if topic_path not in end_effector_type_by_topic:
                end_effector_type_by_topic[topic_path] = _read_report_eet(
                    topic_path
                )
            end_effector_type = end_effector_type_by_topic[topic_path]
    overrides: Dict[str, Any] = {
        "task_name": entry.get("task_name", "others"),
        "source_type": entry.get("source_type")
        or _infer_source_type(episode_type),
        "cam_mapping": entry.get("cam_mapping", {}),
        "instruction": entry.get("instruction", None),
        "action_key_mapping": entry.get("action_key_mapping", None),
        # Same priority as discovery: YAML entry first, report.json fallback.
        # Cache strips this field, so it must be re-injected on cache hits.
        "end_effector_type": end_effector_type,
        "episode_type": episode_type,
    }
    if "trainable_frames" in entry:
        trainable_frames = _normalize_trainable_frames(
            entry["trainable_frames"],
            episode_path=episode.path,
            st_frame=episode.st_frame,
            ed_frame=episode.ed_frame,
        )
        overrides["no_static_frames"] = trainable_frames
        overrides["num_frames"] = len(trainable_frames)
    return replace(episode, **overrides)


def _dict_to_episode(d: Dict[str, Any]) -> Episode:
    """Convert a discovery dict to an ``Episode`` dataclass."""
    # Only pass keys that Episode accepts
    import dataclasses

    valid_fields = {f.name for f in dataclasses.fields(Episode)}
    filtered = {k: v for k, v in d.items() if k in valid_fields}
    # Ensure required fields have defaults.
    if "episode_type" not in filtered:
        fallback = default_dataset_type()
        if fallback is None:
            raise ValueError(
                "episode_type is missing and no default is configured; set "
                "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
            )
        filtered["episode_type"] = fallback
    filtered.setdefault("task_name", "others")
    filtered.setdefault("source_type", _infer_source_type(filtered["episode_type"]))
    return Episode(**filtered)
