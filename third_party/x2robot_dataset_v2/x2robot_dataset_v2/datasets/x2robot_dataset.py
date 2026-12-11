"""X2RobotDataset -- standard PyTorch map-style dataset with N data-source support.

Users compose the dataset by plugging in individual sub-processors for
image, text, action, and proprioception.  There is no monolithic
"FrameProcessor" -- each concern is independently replaceable.
"""

from __future__ import annotations

import json
import os
import copy
import sys
import traceback
from collections import abc
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.utils.data
from PIL import Image

from x2robot_dataset_v2.common.yaml_env import (
    load_dataset_yaml,
    resolve_dataset_path,
    resolve_include_path,
)

import logging
import time as _time

from x2robot_dataset_v2.log import logger

from x2robot_dataset_v2.processors import (
    _PROCESSOR_FACTORY_REGISTRY,
    register_processor_factory,
)
from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_sampler import (
    BaseSampler,
    X2RobotSampler,
    combine_seed,
    permute_index,
)
from x2robot_dataset_v2.samplers.shared_episode_catalog_config import (
    SharedEpisodeCatalogConfig,
    share_episode_catalogs,
    source_entries_by_name,
)
from x2robot_dataset_v2.strategies.window_strategy import (
    WindowStrategy,
    strategy_from_window_cfg,
)


class _BadSample:
    """Sentinel returned when sample-level tolerance handles a bad item."""

    def __init__(self, record: Dict[str, Any]) -> None:
        self.record = record


# Public-by-convention batch marker consumed by distributed trainers.  Keep it
# a plain mapping key so DataLoader workers can serialize it without importing
# a project-specific sentinel class in the trainer process.
ALL_BAD_BATCH_KEY = "_x2robot_all_bad_batch"


def _apply_bad_sample_tolerance_cfg(dataset, cfg: Dict[str, Any],
                                    config_dir: str) -> None:
    """Wire ``dataset.bad_sample_tolerance`` onto a dataset instance.

    Shared by the indexed factory (``from_config``) and the streaming factory
    (``streaming.config.build_streaming_from_cfg``), so a malformed episode
    is tolerated on both paths when tolerance is enabled in the config."""
    bad_sample_cfg = cfg.get("bad_sample_tolerance") or {}
    if not bad_sample_cfg:
        return
    if not isinstance(bad_sample_cfg, dict):
        raise ValueError("dataset.bad_sample_tolerance must be a mapping")
    if not bool(bad_sample_cfg.get("enabled", False)):
        return
    report_path = bad_sample_cfg.get("report_path")
    if not report_path:
        raise ValueError(
            "dataset.bad_sample_tolerance.enabled=true requires report_path"
        )
    report_path = resolve_dataset_path(report_path, config_dir)
    dataset.enable_bad_sample_tolerance(
        report_path,
        include_traceback=bool(bad_sample_cfg.get("include_traceback", True)),
        max_traceback_chars=int(bad_sample_cfg.get("max_traceback_chars", 8000)),
    )
    dataset._bad_sample_max_retries = int(bad_sample_cfg.get("max_retries", 16))
    partial_policy = bad_sample_cfg.get("partial_batch_policy", "substitute")
    if partial_policy not in {"substitute", "refill"}:
        raise ValueError("partial_batch_policy must be substitute or refill")
    dataset._bad_sample_partial_batch_policy = partial_policy
    all_bad_policy = str(
        bad_sample_cfg.get("all_bad_batch_policy", "raise")
    ).strip().lower()
    if all_bad_policy not in {"raise", "synchronized_skip"}:
        raise ValueError(
            "dataset.bad_sample_tolerance.all_bad_batch_policy "
            "must be 'raise' or 'synchronized_skip', got "
            f"{all_bad_policy!r}"
        )
    dataset._bad_sample_all_bad_batch_policy = all_bad_policy
    logger.info(
        "Bad-sample tolerance: report_path=%s max_retries=%d "
        "all_bad_batch_policy=%s",
        report_path, dataset._bad_sample_max_retries,
        dataset._bad_sample_all_bad_batch_policy,
    )


_VGA_PACKING_CONTRACT_KEYS = (
    "segment_pack_budget_frames",
    "max_segments_per_sample",
    "consecutive_event_sampling",
)


def _resolve_vga_packing_contract(
    sampler_cfg: Dict[str, Any],
    epilogue_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Give the VGA sampler and epilogue one validated packing contract.

    The sampler owns pack formation, so its effective values are authoritative.
    Repeating the same values in epilogue params is allowed for compatibility;
    conflicting values fail during config loading instead of producing packs
    that the epilogue later rejects or interprets differently.
    """
    resolved = dict(epilogue_cfg)
    if (
        sampler_cfg.get("type", "default") != "vga_packing"
        or resolved.get("type") != "vga_packing"
    ):
        return resolved

    sampler_values = {
        "segment_pack_budget_frames": int(
            sampler_cfg.get("segment_pack_budget_frames", 0) or 0
        ),
        "max_segments_per_sample": int(
            sampler_cfg.get("max_segments_per_sample")
            if sampler_cfg.get("max_segments_per_sample") is not None
            else sampler_cfg.get("batch_size", 1)
        ),
        "consecutive_event_sampling": bool(
            sampler_cfg.get("consecutive_event_sampling", False)
        ),
    }
    normalizers = {
        "segment_pack_budget_frames": lambda value: int(value or 0),
        "max_segments_per_sample": lambda value: int(value or 0),
        "consecutive_event_sampling": bool,
    }
    params = dict(resolved.get("params", {}) or {})
    for key in _VGA_PACKING_CONTRACT_KEYS:
        if key in params:
            epilogue_value = normalizers[key](params[key])
            if epilogue_value != sampler_values[key]:
                raise ValueError(
                    "VGA packing config conflict for "
                    f"{key!r}: sampler resolves to {sampler_values[key]!r}, "
                    f"but processors.epilogue.params sets "
                    f"{epilogue_value!r}. Configure packing controls only "
                    "under dataset.sampler, or repeat the same value."
                )
        params[key] = sampler_values[key]
    resolved["params"] = params
    return resolved


def _resolve_sources_include(cfg: Dict[str, Any], base_dir: str) -> Dict[str, Any]:
    """Expand dataset-level ``sources_include`` files into ``sources``.

    Include files may contain ``sources:`` and ``tasks:`` at the top level, or
    under a ``dataset:`` wrapper.  Included sources are appended after inline
    sources.  ``tasks`` are merged into ``sampler.task_balance.counts_per_task``
    when that field is absent.
    """
    include_paths = resolve_include_path(
        cfg.get("sources_include") or [], base_dir
    )
    if isinstance(include_paths, str):
        include_paths = [include_paths]
    if not include_paths:
        return cfg

    out = copy.deepcopy(cfg)
    merged_sources = list(out.get("sources", []))
    merged_tasks: Dict[str, Any] = {}

    for path in include_paths:
        included = load_dataset_yaml(path)
        included_cfg = included.get("dataset", included)
        included_sources = included_cfg.get("sources", [])
        if not isinstance(included_sources, list):
            raise ValueError(f"sources_include {path!r} has non-list sources")
        merged_sources.extend(copy.deepcopy(included_sources))
        included_tasks = included_cfg.get("tasks", {})
        if included_tasks:
            if not isinstance(included_tasks, dict):
                raise ValueError(f"sources_include {path!r} has non-dict tasks")
            merged_tasks.update(included_tasks)

    out["sources"] = merged_sources
    sampler_cfg = out.get("sampler", {})
    task_balance = sampler_cfg.get("task_balance")
    if isinstance(task_balance, dict) and merged_tasks:
        # Only inject into strategies whose constructor declares the param;
        # unconditional injection forced every strategy to accept an unused
        # kwarg (TypeError otherwise). An explicitly configured
        # counts_per_task still reaches (and errors on) a strategy that
        # cannot use it.
        if _strategy_accepts_counts_per_task(task_balance.get("type", "power_law")):
            task_balance.setdefault("params", {})
            task_balance["params"].setdefault("counts_per_task", merged_tasks)
    return out


def _strategy_accepts_counts_per_task(strategy_type: str) -> bool:
    """Does the registered task-balance strategy take ``counts_per_task``?"""
    import inspect

    from x2robot_dataset_v2.samplers.task_balance import TASK_BALANCE_REGISTRY

    cls = TASK_BALANCE_REGISTRY.get(strategy_type)
    if cls is None:
        return False  # unknown type: let from_config raise its own clear error
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False
    if "counts_per_task" in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class X2RobotDataset(torch.utils.data.Dataset):
    """Random-access robot dataset with global frame indexing.

    Supports **N data sources** with independent episode catalogs.
    Each ``__getitem__`` call receives a *tagged index* that encodes both
    the source identity and the local frame position.

    Processing is driven by a **pipeline** -- an ordered list of named
    processors.  Each ``__getitem__`` call loads raw data, then pipes it
    through the resolved processor chain::

        data = _load_raw_data(...)
        for proc in _resolve_chain(source):
            data = proc(data)

    Parameters
    ----------
    sources :
        Ordered list of ``DataSource`` instances.
    decoder :
        Video frame decoder (av, torchcodec, or decord backend).
    processors :
        ``{name: Processor}`` dict of global processors.  Names match
        the pipeline order (e.g. ``"vision"``).
    window_strategy :
        Strategy for computing which frame indices to decode.
    config :
        Data configuration object (or raw YAML dict).
    is_train :
        Whether to enable training-time augmentations.
    pipeline :
        Execution order as a sequence of processor names.
        Defaults to ``DEFAULT_PIPELINE``.
    """

    # Default pipeline execution order.
    DEFAULT_PIPELINE = (
        "vision",
        "text",
        "action",
        "grounding",
        "metadata",
    )

    def __init__(
        self,
        sources: List[DataSource],
        decoder: X2RobotFrameDecoder,
        processors: Optional[Dict[str, Any]] = None,
        window_strategy: Optional[WindowStrategy] = None,
        config: Any = None,
        is_train: bool = True,
        pipeline: Optional[Sequence[str]] = None,
        # --- Backward-compat kwargs (fed into processors dict) ---
        **kwargs: Any,
    ) -> None:
        self.sources = sources
        self.decoder = decoder
        self.window_strategy = window_strategy
        self.config = config
        self.is_train = is_train

        # Build processors dict: explicit dict takes priority, then kwargs
        from x2robot_dataset_v2.processors.metadata_processor import MetadataProcessor
        self._processors: Dict[str, Any] = dict(processors or {})
        # Map old long-form kwarg names to new short registry keys
        _KWARG_ALIASES = {
            "vision_processor": "vision",
            "action_processor": "action",
            "text_processor": "text",
            "grounding_processor": "grounding",
            "epilogue_processor": "epilogue",
            "metadata_processor": "metadata",
        }
        # Accept any processor kwarg; remap old names to new short names
        for key, val in kwargs.items():
            canonical = _KWARG_ALIASES.get(key, key)
            if val is not None:
                self._processors.setdefault(canonical, val)
        # MetadataProcessor is always present
        self._processors.setdefault("metadata", MetadataProcessor())

        self._pipeline_order: Tuple[str, ...] = (
            tuple(pipeline) if pipeline else self.DEFAULT_PIPELINE
        )

        # Batch-level post-processing (set by from_config if configured)
        self.epilogue = None
        # Bin-assembly seam. ``None`` -> _default_bin_assembler (nested collate +
        # epilogue). The AsyncPackedDataLoader injects a packing (materialize/
        # concat) variant here so collate_fn stays agnostic to how a bin is
        # assembled. Must be a module-level function reference (picklable into
        # worker subprocesses), never a closure or bound method.
        self._bin_assembler = None
        self.generators: List = []  # List[Generator] -- run in collate_fn

        # Debug logging (disabled by default; enable via enable_debug_logging())
        self._debug_log_dir: Optional[str] = None
        self._debug_slow_sample_threshold_s: float = 0.0
        self._debug_log_sample_starts: bool = False
        self._bad_sample_tolerance_enabled: bool = False
        self._bad_sample_report_path: Optional[str] = None
        self._bad_sample_include_traceback: bool = True
        self._bad_sample_max_traceback_chars: int = 8000
        # Retry N different indices before yielding a _BadSample (bs=1 needs this).
        self._bad_sample_max_retries: int = 16
        # Visibility counters for the retry path (per process; DataLoader
        # workers hold their own copies). Substituted bad samples never reach
        # collate's _bad_sample_count, so without these the bad-rate is
        # invisible outside the passive JSONL shard files.
        self._bad_sample_seen: int = 0
        self._bad_sample_substituted: int = 0
        self._epoch: int = 0
        # ``raise`` preserves fail-fast behavior for generic callers.  A
        # distributed trainer may opt into ``synchronized_skip`` and vote
        # across all ranks before fetching the next pack.
        self._bad_sample_all_bad_batch_policy: str = "raise"

        self._offsets = self._compute_offsets()

    # ------------------------------------------------------------------
    # Top-level factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_path: Union[str, Dict[str, Any]],
        *,
        split: str = "train",
        is_train: bool = True,
        training_checkpoint: str | None = None,
    ) -> Tuple["X2RobotDataset", "BaseSampler"]:
        """Build a complete Dataset + Sampler from a single YAML config.

        This is the **recommended entry point** for most users.  One call
        replaces all manual component construction::

            dataset, sampler = X2RobotDataset.from_config("data.yml")
            loader_kwargs = (
                {"batch_sampler": sampler.as_batch_sampler()}
                if hasattr(sampler, "as_batch_sampler")
                else {"sampler": sampler, "batch_size": sampler.batch_size}
            )
            loader = DataLoader(
                dataset,
                collate_fn=dataset.collate_fn,
                num_workers=4,
                **loader_kwargs,
            )

        YAML example::

            dataset:
              sampler:
                type: default
                batch_size: 8
                seed: 42
                task_balance:
                  type: power_law
                  params: {alpha: 0.3}

              # Optional: shared params referenced by params.use_globals
              globals:
                normalizer_config: {stats_file: /path/to/stats.json, ...}
                rotation_repr: rotation_6d

              processors:
                text:    {type: embodied}
                action:  {predict_action_keys: [...]}
                epilogue: {type: vla, params: {max_seq_length: 2048}}

              sources:
                - name: action
                  paths: [...]

        Parameters
        ----------
        config_path :
            Path to a ``data.yml`` file, **or** an already-parsed dict.
        split :
            ``"train"`` or ``"val"``.
        is_train :
            Whether to enable training-time augmentations.
        training_checkpoint :
            Committed exact streaming checkpoint directory. This is a runtime
            handoff, not a dataset YAML setting; invalid artifacts fail closed.

        Returns
        -------
        (dataset, sampler) :
            Ready-to-use ``X2RobotDataset`` and ``BaseSampler``.

        Notes
        -----
        The ``processors.epilogue`` config key provides batch-level post-
        processing.  It runs post-collation (in ``collate_fn``) and is built
        automatically from the ``processors: {epilogue: ...}`` YAML section.

        The optional ``globals:`` section declares shared params (e.g.
        ``action_key_mapping``, ``rotation_repr``, ``normalizer_config``).
        Processors and filters consume them explicitly with
        ``params.use_globals``; explicit global references must not conflict
        with local params for the same constructor argument.
        """
        from x2robot_dataset_v2.common.torch_multiprocessing import (
            configure_file_descriptor_limit,
            configure_torch_multiprocessing_sharing,
        )
        configure_file_descriptor_limit()
        configure_torch_multiprocessing_sharing()

        # --- Suppress INFO/DEBUG on non-main ranks ---
        from x2robot_dataset_v2.log import suppress_non_main_rank
        suppress_non_main_rank()

        # --- Parse config ---
        if isinstance(config_path, dict):
            config = copy.deepcopy(config_path)
            logger.info("Loading dataset from dict config")
            config_dir = os.getcwd()
        else:
            logger.info("Loading dataset from %s", config_path)
            config = load_dataset_yaml(config_path)
            config_dir = os.path.dirname(os.path.abspath(config_path))

        cfg = _resolve_sources_include(config["dataset"], config_dir)
        av_sync_cfg = cfg.get("av_sync")
        if isinstance(av_sync_cfg, dict) and av_sync_cfg.get("table_path"):
            av_sync_cfg["table_path"] = resolve_dataset_path(
                av_sync_cfg["table_path"], config_dir
            )
        if training_checkpoint is not None and cfg.get("dataset_type") != "streaming":
            raise ValueError("Exact training checkpoints require a streaming dataset")
        # dataset_type dispatch: default indexed (existing YAMLs unchanged);
        # streaming takes the shared-components + scheduler-bootstrap
        # assembly line (streaming/config.py).
        if cfg.get("dataset_type") == "streaming":
            from x2robot_dataset_v2.streaming.config import (
                build_streaming_from_cfg)
            return build_streaming_from_cfg(
                cls, cfg, config_dir=config_dir, split=split,
                is_train=is_train, training_checkpoint=training_checkpoint)

        from x2robot_dataset_v2.datasets.config_validation import (
            validate_action_filter_consistency,
            validate_source_processor_scope,
        )
        validate_source_processor_scope(cfg)
        validate_action_filter_consistency(cfg)

        comps = cls._components_from_cfg(cfg)
        window_cfg = comps["window_cfg"]
        decoder = comps["decoder"]
        strategy = comps["strategy"]
        globals_dict = comps["globals_dict"]
        processors = comps["processors"]
        pipeline_order = comps["pipeline_order"]
        vision_processor = comps["vision_processor"]
        filter_chain = comps["filter_chain"]
        processors_cfg = comps["processors_cfg"]
        available_keys = comps["available_keys"]

        # --- Episode cache (optional) ---
        from x2robot_dataset_v2.cache import EpisodeCache
        episode_cache = EpisodeCache.from_config(cfg.get("cache", {}))
        if episode_cache is not None:
            logger.info(
                "Episode cache: dir=%s  rebuild=%s  skip_miss=%s",
                episode_cache.cache_dir,
                episode_cache.rebuild,
                getattr(episode_cache, "skip_miss", False),
            )

        # --- Shared episode catalog runtime (optional) ---
        # It controls mmap-backed Episode metadata sharing so DataLoader
        # workers do not each hold a full Python List[Episode] object graph.
        shared_catalog_cfg = SharedEpisodeCatalogConfig.from_dataset_cfg(cfg)
        shared_manifest_sources: Dict[str, Dict[str, Any]] = {}
        if shared_catalog_cfg.open_manifest_only:
            shared_manifest_sources = source_entries_by_name(
                shared_catalog_cfg.load_manifest(
                    split=split, config_path=config_path, dataset_cfg=cfg
                )
            )

        # --- Build sources ---
        if "sources" not in cfg:
            raise ValueError(
                "Dataset config must contain a 'sources' list. "
                "See examples/ for the expected YAML schema."
            )

        sources = []
        for src_cfg in cfg["sources"]:
            src_name = src_cfg["name"]
            logger.info("Building source '%s' ...", src_name)
            if shared_catalog_cfg.open_manifest_only:
                manifest_entry = shared_manifest_sources.get(src_name)
                if manifest_entry is None:
                    raise ValueError(
                        f"Shared catalog manifest {shared_catalog_cfg.manifest_path!r} "
                        f"does not contain source {src_name!r}."
                    )
                catalog_root = manifest_entry.get("catalog_root")
                if not catalog_root:
                    raise ValueError(
                        f"Shared catalog manifest source {src_name!r} "
                        "is missing catalog_root."
                    )
                src = DataSource.from_shared_catalog(
                    name=src_name,
                    source_config=src_cfg,
                    catalog_root=str(catalog_root),
                )
            else:
                src = DataSource.from_config(
                    name=src_name,
                    source_config=src_cfg,
                    split=split,
                    data_config=cfg,
                    filter_chain=filter_chain,
                    episode_cache=episode_cache,
                )

            # Build per-source processor overrides from YAML (registry-driven).
            # Three cases per processor key:
            #   absent  → not declared (inherit global at resolve time)
            #   null    → anti-define (explicitly disabled)
            #   {dict}  → build instance (local override)
            src_processors_cfg = src_cfg.get("processors", {})
            for proc_name, builder in _PROCESSOR_FACTORY_REGISTRY.items():
                if proc_name in src_processors_cfg:
                    val = src_processors_cfg[proc_name]
                    if val is None:
                        src.set_processor(proc_name, None)
                    else:
                        val_cfg = dict(val)
                        val_cfg["_globals"] = globals_dict
                        src.set_processor(proc_name, builder(val_cfg))

            n_episodes = src.num_episodes
            n_frames = src.total_frames
            logger.info(
                "  Source '%s': %d episodes, %d frames (%s)",
                src_name, n_episodes, n_frames, src.source_type,
            )
            sources.append(src)

        # --- Assemble Dataset ---
        dataset = cls(
            sources=sources,
            decoder=decoder,
            processors=processors,
            window_strategy=strategy,
            config=config,
            is_train=is_train,
            pipeline=pipeline_order,
        )
        # Store window config for downstream access
        dataset.window_config = window_cfg

        _apply_bad_sample_tolerance_cfg(dataset, cfg, config_dir)

        # --- Epilogue (batch-level post-processing) ---
        epi_cfg = processors_cfg.get("epilogue")
        if epi_cfg:
            from x2robot_dataset_v2.processors.epilogue import (
                EpilogueProcessor,
            )
            epi_cfg = _resolve_vga_packing_contract(
                cfg.get("sampler", {}) or {},
                epi_cfg,
            )
            dataset.epilogue = EpilogueProcessor.from_config(
                epi_cfg, window_strategy=strategy,
            )
            if (
                epi_cfg.get("type") == "vga_packing"
                and dataset._bad_sample_tolerance_enabled
                and dataset._bad_sample_max_retries > 0
            ):
                # An arbitrary replacement index can cross episode/camera
                # boundaries and silently corrupt a sampler-formed pack.
                # Keep the _BadSample instead: collate_fn removes that event
                # and safely emits a shorter variable-K pack.
                logger.info(
                    "VGA packing disables cross-index bad-sample retries; "
                    "failed events are removed from their pack"
                )
                dataset._bad_sample_max_retries = 0
            logger.info(
                "Epilogue: %s (type=%s)",
                type(dataset.epilogue).__name__, epi_cfg.get("type", "vla"),
            )
            # Validate that sample-level keys cover epilogue requirements
            try:
                dataset.epilogue.validate_inputs(available_keys)
            except Exception:
                pass  # epilogue may need runtime params not available at init

        # --- Generators (data-independent random quantities) ---
        gen_cfgs = cfg.get("generators", [])
        if gen_cfgs:
            from x2robot_dataset_v2.generators import Generator as _Gen
            dataset.generators = _Gen.build_generators(gen_cfgs)
            logger.debug(
                "Generators: %s",
                [type(g).__name__ for g in dataset.generators],
            )

        # --- Assemble Sampler ---
        if "sampler" not in cfg:
            raise ValueError(
                "Dataset config must contain a 'sampler' block. "
                "Example: sampler: {type: default, batch_size: 8, seed: 42}"
            )
        sampler_cfg = dict(cfg["sampler"])  # copy to avoid mutation
        if sampler_cfg.get("type", "default") == "vga_packing":
            # Budget accounting must use the exact same window implementation
            # as decode (including max-clip and 1+4n post-padding).
            sampler_cfg["_window_strategy"] = strategy
        sampler = BaseSampler.from_config(sources, sampler_cfg)

        # Expose batch_size on dataset for convenience
        dataset.batch_size = sampler.batch_size

        # --- Summary (suppressed on non-main ranks by logger level) ---
        if logger.isEnabledFor(logging.INFO):
            total_frames = sum(s.total_frames for s in sources)
            total_episodes = sum(s.num_episodes for s in sources)
            total_batches = getattr(
                sampler,
                "num_batches",
                len(dataset) // sampler.batch_size,
            )
            sep = "\u2550" * 55
            logger.info(sep)
            logger.info("  X2RobotDataset initialized")
            logger.info(sep)
            logger.info("  Sources:")
            for i, s in enumerate(sources):
                ne = s.num_episodes
                nf = s.total_frames
                logger.info(
                    "    [%d] %-30s %-12s %8d frames (%d episodes)",
                    i, s.name, s.source_type, nf, ne,
                )
            if filter_chain:
                logger.info("  Filters: %s", filter_chain)
            logger.info(
                "  Pipeline: %s",
                " -> ".join(pipeline_order),
            )
            if dataset.epilogue:
                logger.info("  Epilogue: %s", type(dataset.epilogue).__name__)
            if dataset.generators:
                logger.info(
                    "  Generators: %s",
                    [type(g).__name__ for g in dataset.generators],
                )
            logger.info(
                "  Sampler: batch_size=%d, total_batches=%d",
                sampler.batch_size, total_batches,
            )
            logger.info(
                "  Total: %d sources, %d episodes, %d frames",
                len(sources), total_episodes, total_frames,
            )
            logger.info(sep)

        if shared_catalog_cfg.should_export_catalogs:
            # All ranks hold the full episode list after all_gather. Catalog
            # files live on shared Lustre where flock is not exclusive across
            # nodes — 24 ranks rmtree+write the same dir → ENOTEMPTY.
            from x2robot_dataset_v2.samplers.frame_index import (
                distributed_collectives_available,
                get_rank_and_world_size,
            )
            rank, world = get_rank_and_world_size()
            if rank == 0:
                namespace = shared_catalog_cfg.namespace_for(config_path, split)
                logger.info(
                    "Exporting shared episode catalog (rank 0 only): namespace=%s",
                    namespace,
                )
                manifest_sources = share_episode_catalogs(
                    dataset.sources,
                    namespace=namespace,
                    root_dir=shared_catalog_cfg.root_dir,
                )
                shared_catalog_cfg.write_manifest(
                    split=split,
                    namespace=namespace,
                    sources=manifest_sources,
                    config_path=config_path,
                )
            elif world > 1:
                logger.info(
                    "Skipping shared episode catalog export on rank %d/%d",
                    rank, world,
                )
            if world > 1 and distributed_collectives_available():
                import torch.distributed as dist
                dist.barrier()

        return dataset, sampler

    # ------------------------------------------------------------------
    # torch.utils.data.Dataset interface
    # ------------------------------------------------------------------

    @classmethod
    def _components_from_cfg(cls, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Shared assembly of window / decoder / globals / processors (incl.
        the pipeline connectivity check) / FilterChain, used by both the
        indexed and the streaming from_config path.  Streaming side: see
        streaming/config.py — the FilterChain feeds the ingest probe (rank0,
        once per episode), the other components are injected into every
        rank's StreamingDataset (per sample)."""
        # --- Window config (single source of truth for temporal params) ---
        window_cfg = None
        if "window" in cfg:
            from x2robot_dataset_v2.common.window_config import WindowConfig
            window_cfg = WindowConfig.from_config(cfg["window"])
            logger.debug("Window config: %s", window_cfg)

        # --- Decoder ---
        backend = cfg.get("decoder_backend", "av")
        decoder_cache_size = cfg.get("decoder_cache_size")
        decoder = X2RobotFrameDecoder(
            backend=backend,
            cache_size=(
                int(decoder_cache_size)
                if decoder_cache_size is not None
                else None
            ),
        )
        logger.debug("Decoder backend: %s cache_size=%d", backend, decoder.cache_size)

        # --- WindowStrategy ---
        # WindowStrategy carries visual window params (for VisionProcessor),
        # action/obs horizon params (for ActionProcessor & Epilogue), and
        # padding policy (left_padding / right_padding).
        # The strategy type and all params come from the window: YAML block.
        strategy = None
        if window_cfg is not None:
            # Single assembly point shared with frame_index's anchor policy
            # (see strategy_from_window_cfg) -- keep them from drifting.
            strategy = strategy_from_window_cfg(
                cfg["window"], window_config=window_cfg
            )

        # --- Extract globals ---
        from x2robot_dataset_v2.common.globals_config import (
            extract_globals,
            merge_globals_into_params,
        )
        globals_dict = extract_globals(cfg)

        # --- Build global processors from YAML (registry-driven) ---
        processors: Dict[str, Any] = {}
        processors_cfg = cfg.get("processors", {})
        for proc_name, builder in _PROCESSOR_FACTORY_REGISTRY.items():
            if proc_name not in processors_cfg:
                continue
            proc_cfg = dict(processors_cfg[proc_name])  # copy to avoid mutation

            # Pass globals so from_config can pick what it needs
            proc_cfg["_globals"] = globals_dict

            # Inject window params into processors that need them
            if window_cfg is not None:
                params = proc_cfg.setdefault("params", {}) if "type" in proc_cfg else proc_cfg
                if proc_name == "text":
                    if "action_chunk_size" not in params:
                        params["action_chunk_size"] = window_cfg.action_horizon
                elif proc_name == "action":
                    # ActionProcessor reads horizons from window_strategy at runtime
                    params["window_strategy"] = strategy

            processors[proc_name] = builder(proc_cfg)
            logger.debug("Built processor '%s': %s", proc_name, type(processors[proc_name]).__name__)

        # For episode discovery, VisionProcessor is used as the processor arg
        vision_processor = processors.get("vision")

        # --- Chain validate processor pipeline ---
        pipeline_order = tuple(cfg.get("pipeline", cls.DEFAULT_PIPELINE))
        available_keys = frozenset({
            "uid", "frame", "dataset_name",
        })
        for name in pipeline_order:
            proc = processors.get(name)
            if proc is not None:
                proc.validate_inputs(available_keys)
                available_keys = available_keys | proc.output_keys

        # --- FilterChain (optional) ---
        filter_configs = cfg.get("filters", [])
        from x2robot_dataset_v2.filters import (
            AngleOutlierFilter,
            EventClipFilter,
            FilterChain,
            RejectFilter,
            StaticFrameFilter,
            StaticWindowFilter,
            TakeoverFilter,
            WindowMarginFilter,
        )

        def _legacy_report_factory(*args, **kwargs):
            # Legacy YAML key `type: report` → emit one-shot rename warning,
            # then construct a regular RejectFilter. Same instance, same
            # cache key — only the YAML key string is deprecated.
            kwargs.setdefault("_legacy_name", "type:report")
            return RejectFilter(*args, **kwargs)

        # Mirror RejectFilter's signature so merge_globals_into_params'
        # constructor-signature filtering still works through the alias
        # (currently a no-op since RejectFilter accepts no GLOBAL_KEYS,
        # but keeps future-added globals injection consistent).
        import inspect as _inspect
        _legacy_report_factory.__signature__ = _inspect.signature(RejectFilter)

        _FILTER_MAP = {
            "reject": RejectFilter,                # primary key
            "report": _legacy_report_factory,      # legacy YAML alias
            "static_frame": StaticFrameFilter,
            "static_window": StaticWindowFilter,
            "static_removal": StaticFrameFilter,   # alias for backward compat
            "takeover": TakeoverFilter,
            "angle_outlier": AngleOutlierFilter,
            "event_clip": EventClipFilter,
            "window_margin": WindowMarginFilter,
        }
        filters = []
        for fc in filter_configs:
            ftype = fc["type"]
            fparams = dict(fc.get("params", {}))
            # Backward-compat: translate old static_removal param names
            if ftype == "static_removal":
                if "strict" in fparams:
                    fparams.setdefault("mode", "strict" if fparams.pop("strict") else "ratio")
                if "ratio" in fparams:
                    # old remove_static_ratio → keep_tail_ratio = 1.0 - ratio
                    fparams.setdefault("keep_tail_ratio", 1.0 - fparams.pop("ratio"))
            if ftype in _FILTER_MAP:
                # Inject globals into filter params (only keys the filter accepts)
                filter_cls = _FILTER_MAP[ftype]
                fparams = merge_globals_into_params(
                    globals_dict, fparams, constructor=filter_cls
                )
                f = _FILTER_MAP[ftype](**fparams)
                # Optional scope: restrict filter to matching episodes
                inc_types = fc.get("include_episode_types")
                inc_tasks = fc.get("include_task_names")
                inc_source_types = fc.get("include_source_types")
                if (
                    inc_types is not None
                    or inc_tasks is not None
                    or inc_source_types is not None
                ):
                    f.set_scope(
                        include_episode_types=inc_types,
                        include_task_names=inc_tasks,
                        include_source_types=inc_source_types,
                    )
                filters.append(f)

        filter_chain = FilterChain(filters) if filters else None
        if filter_chain:
            logger.info("Filters: %s", filter_chain)

        return dict(
            window_cfg=window_cfg, decoder=decoder, strategy=strategy,
            globals_dict=globals_dict, processors=processors,
            pipeline_order=pipeline_order,
            vision_processor=vision_processor, filter_chain=filter_chain,
            # the two intermediates the downstream epilogue assembly/checks still need
            processors_cfg=processors_cfg, available_keys=available_keys,
        )

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, tagged_idx: int) -> Union[Dict[str, Any], _BadSample]:
        """Process a sample, retrying different indices on bad samples.

        With ``bad_sample_tolerance`` enabled, a sample that raises during
        processing (e.g. a corrupt/undecodable episode) is recorded and a
        DIFFERENT index is tried — up to ``max_retries`` times — before
        giving up and returning a ``_BadSample``. This is essential for
        ``batch_size=1`` (event-mode) training: without it, one bad episode
        empties the batch and kills the run. v1's producer-thread pool retried
        implicitly; this reproduces that resilience. Retry indices are a
        deterministic large-stride walk so the sequence is reproducible and
        jumps across topics (a neighbour is often in the same bad topic).
        """
        if not self._bad_sample_tolerance_enabled:
            return self._getitem_once(tagged_idx)
        n = len(self)
        result: Union[Dict[str, Any], _BadSample] = self._getitem_once(tagged_idx)
        if not isinstance(result, _BadSample):
            return result
        first_record = result.record
        attempt = 0
        while isinstance(result, _BadSample) and attempt < self._bad_sample_max_retries:
            attempt += 1
            # Feistel permutation (frame_sampler primitive): a bijection per
            # attempt, so retries from a contiguous bad region scatter instead
            # of shifting together by one global stride.
            retry_idx = permute_index(
                tagged_idx, n, combine_seed("bad-sample-retry", attempt)
            )
            result = self._getitem_once(retry_idx)
        self._warn_bad_sample(
            first_record, attempt, substituted=not isinstance(result, _BadSample)
        )
        return result

    def _getitem_once(self, tagged_idx: int) -> Union[Dict[str, Any], _BadSample]:
        source, local_idx = self._resolve_source(tagged_idx)
        episode, frame_local_idx = source.frame_index.resolve(local_idx)
        return self._materialize(
            episode, frame_local_idx, tagged_idx=tagged_idx, source=source
        )

    def _materialize(
        self,
        episode: Any,
        frame_local_idx: int,
        *,
        tagged_idx: int,
        source: DataSource,
    ) -> Union[Dict[str, Any], _BadSample]:
        """Materialize one sample from ``(episode, frame_local_idx)``.

        This is the shared seam between the indexed path (``__getitem__``:
        global index -> episode/frame via the frame index) and any path that
        already knows which episode/frame to sample (e.g. a streaming dataset
        driven by scheduler leases).  Everything downstream of index
        resolution lives here: context-dict construction, the processor
        pipeline, bad-sample tolerance, and debug/profiling bookkeeping.

        Contract for callers other than ``__getitem__``:

        - ``episode`` must provide ``.path`` and ``.cam_mapping``
          (plus whatever the configured processors read from it).
        - ``source`` must provide ``.name``, ``.source_type`` and
          ``.resolve_processor(name, default)`` -- a lightweight shim is fine.
        - ``tagged_idx`` seeds the per-sample RNG (mixed with the epoch), so
          it must be stable across runs for reproducibility; it also tags
          debug and bad-sample records.
        """
        debug_log_dir = self._debug_log_dir
        should_record_timing = (
            debug_log_dir is not None or self._bad_sample_tolerance_enabled
        )
        debug_start_t = _time.perf_counter() if should_record_timing else 0.0
        worker_info = (
            torch.utils.data.get_worker_info() if should_record_timing else None
        )
        worker_id = worker_info.id if worker_info is not None else 0

        def _write_debug_record(record: Dict[str, Any]) -> None:
            if debug_log_dir is None:
                return
            try:
                log_path = os.path.join(debug_log_dir, f"worker_{worker_id}.jsonl")
                with open(log_path, "a") as _f:
                    _f.write(json.dumps(record) + "\n")
            except Exception:
                pass  # never let debug logging crash training

        debug_base_record: Optional[Dict[str, Any]] = None
        if debug_log_dir is not None:
            debug_base_record = {
                "worker_id": worker_id,
                "pid": os.getpid(),
                "tagged_idx": int(tagged_idx),
                "source_name": source.name,
                "source_type": source.source_type,
                "episode_path": str(episode.path),
                "frame_local_idx": int(frame_local_idx),
            }
            if self._debug_log_sample_starts:
                _write_debug_record(
                    {
                        **debug_base_record,
                        "event": "sample_start",
                        "ts": _time.time(),
                    }
                )

        # Context dict -- processors read what they need, load their own data
        # _rng: deterministic per-sample RNG derived from the tagged index so
        # that text/action augmentation is reproducible across runs given the
        # same sampler seed.  Processors retrieve it via data.get("_rng").
        import random as _random
        # Epoch enters the seed so per-sample stochastic choices (CFG drop,
        # distribute caption pick, random clip start) re-roll every epoch --
        # critical in event mode where single_anchor pins each event to one
        # tagged index. epoch=0 keeps the historical seed exactly.
        _rng = _random.Random(tagged_idx + self._epoch * 2654435761)
        data: Dict[str, Any] = {
            "_episode": episode,
            "_tagged_idx": int(tagged_idx),
            "_source_name": source.name,
            "_source_type": source.source_type,
            "_is_train": self.is_train,
            "_cam_mapping": episode.cam_mapping,
            "_frame_local_idx": frame_local_idx,
            "_decoder": self.decoder,
            "_window_strategy": self.window_strategy,
            "_config": self.config,
            "_rng": _rng,
        }

        profiling = getattr(self, "_profiling", False)
        if profiling:
            data["_profile"] = {}
        debug_processor_s: Optional[Dict[str, float]] = (
            {} if should_record_timing else None
        )

        try:
            prepare_sample = getattr(self.window_strategy, "prepare_sample", None)
            if prepare_sample is not None:
                data = prepare_sample(data)
            for name in self._pipeline_order:
                proc = source.resolve_processor(name, self._processors.get(name))
                if proc is None:
                    continue
                if profiling or debug_processor_s is not None:
                    _t0 = _time.perf_counter()
                data = proc(data)
                if profiling or debug_processor_s is not None:
                    _dur = _time.perf_counter() - _t0
                    if profiling:
                        data["_profile"][name] = _dur
                    if debug_processor_s is not None:
                        debug_processor_s[name] = _dur
        except Exception as exc:
            if debug_base_record is not None:
                _write_debug_record(
                    {
                        **debug_base_record,
                        "event": "sample_error",
                        "ts": _time.time(),
                        "duration_s": _time.perf_counter() - debug_start_t,
                        "processor_s": debug_processor_s or {},
                        "error": repr(exc),
                    }
                )
            if self._bad_sample_tolerance_enabled:
                record = self._build_bad_sample_record(
                    exc=exc,
                    tagged_idx=tagged_idx,
                    source=source,
                    episode=episode,
                    frame_local_idx=frame_local_idx,
                    worker_id=worker_id,
                    duration_s=_time.perf_counter() - debug_start_t,
                    processor_s=debug_processor_s or {},
                )
                self._write_bad_sample_record(record)
                return _BadSample(record)
            raise

        # Debug logging: record which sample was loaded and by which worker
        if debug_base_record is not None:
            duration_s = _time.perf_counter() - debug_start_t
            threshold_s = self._debug_slow_sample_threshold_s
            if (
                threshold_s <= 0.0
                or duration_s >= threshold_s
                or self._debug_log_sample_starts
            ):
                _write_debug_record(
                    {
                        **debug_base_record,
                        "event": "sample_done",
                        "ts": _time.time(),
                        "duration_s": duration_s,
                        "processor_s": debug_processor_s or {},
                    }
                )

        return data

    # ------------------------------------------------------------------
    # Collation
    # ------------------------------------------------------------------

    def collate_fn(self, batch: List[Any]) -> Dict[str, Any]:
        """Collate samples into a batched dict, then apply epilogue + generators.

        Pass this as ``collate_fn`` to ``torch.utils.data.DataLoader``::

            DataLoader(dataset, collate_fn=dataset.collate_fn, ...)

        Steps:
        1. Nested collation (stack tensors, merge dicts, flatten image lists)
        2. Epilogue processing (tokenization, masks, etc.) if configured
        3. Run all generators (flow_time, noise, cfg_mask, etc.)
        """
        requested_batch_size = len(batch)
        bad_samples = [s for s in batch if isinstance(s, _BadSample)]
        if bad_samples:
            batch = [s for s in batch if not isinstance(s, _BadSample)]
            if not batch:
                if self._bad_sample_all_bad_batch_policy == "synchronized_skip":
                    records = [sample.record for sample in bad_samples]
                    return {
                        ALL_BAD_BATCH_KEY: True,
                        "_requested_batch_size": requested_batch_size,
                        "_bad_sample_count": len(bad_samples),
                        "_bad_sample_episode_paths": sorted(
                            {
                                str(record.get("episode_path", ""))
                                for record in records
                                if record.get("episode_path")
                            }
                        ),
                    }
                message = (
                    f"all {requested_batch_size} samples in this DataLoader batch "
                    "failed during sample processing"
                )
                if self._bad_sample_report_path:
                    base, ext = os.path.splitext(self._bad_sample_report_path)
                    message += f"; see {base}.r*.p*{ext or '.jsonl'}"
                raise RuntimeError(message)

        debug_log_dir = self._debug_log_dir
        debug_batch_t0 = _time.perf_counter() if debug_log_dir is not None else 0.0
        debug_worker_info = (
            torch.utils.data.get_worker_info() if debug_log_dir is not None else None
        )
        debug_worker_id = debug_worker_info.id if debug_worker_info is not None else 0
        debug_source_types: Dict[str, int] = {}
        debug_source_names: List[str] = []
        for s in batch:
            if isinstance(s, abc.Mapping):
                st = s.get("_source_type", "unknown")
                sn = s.get("dataset_name", s.get("_source_name", "unknown"))
            else:
                st = "unknown"
                sn = "unknown"
                debug_source_types[st] = debug_source_types.get(st, 0) + 1
            debug_source_names.append(sn)

        profiling = getattr(self, "_profiling", False)
        if profiling:
            budget = getattr(self, "_profile_budget", 0)
            counter = getattr(self, "_profile_batch_counter", 0)
            if budget > 0 and counter >= budget:
                self.disable_profiling()
                profiling = False

        # Collect sample-level profiles before collation merges them
        sample_profiles = None
        if profiling:
            sample_profiles = [s.pop("_profile", {}) for s in batch]
        # Assemble the collated batch through the injectable bin-assembly seam.
        # Default = nested collate + epilogue; the AsyncPackedDataLoader injects a
        # packing (materialize/concat) variant. collate_fn stays agnostic to how
        # a bin is assembled.
        assembler = self._bin_assembler or _default_bin_assembler
        collated, collate_dur, epilogue_dur = assembler(
            self,
            batch,
            requested_batch_size=requested_batch_size,
            bad_samples=bad_samples,
            profiling=profiling,
            debug_log_dir=debug_log_dir,
            debug_worker_id=debug_worker_id,
            debug_source_types=debug_source_types,
            debug_source_names=debug_source_names,
        )

        if profiling or debug_log_dir is not None:
            t0 = _time.perf_counter()

        # Seed generators deterministically from batch content for reproducibility
        if self.generators:
            _gen_ref = collated.get(self.generators[0].requires_key)
            if _gen_ref is not None and hasattr(_gen_ref, "shape"):
                _gen_seed = int(torch.sum(_gen_ref[:, 0].float()).item() * 1e6) & 0x7FFFFFFF
                torch.manual_seed(_gen_seed)

        for gen in self.generators:
            if gen.requires_key and gen.requires_key not in collated:
                continue
            if gen.output_key in collated:
                logger.debug(
                    "Skipping generator %s because output key %r already exists",
                    type(gen).__name__,
                    gen.output_key,
                )
                continue
            ref = collated.get(gen.requires_key)
            if ref is not None and hasattr(ref, "shape"):
                bs, device = ref.shape[0], ref.device
            else:
                bs = len(batch)
                device = torch.device("cpu")
            collated[gen.output_key] = gen(bs, device=device)

        gen_dur = 0.0
        if profiling or debug_log_dir is not None:
            gen_dur = _time.perf_counter() - t0

        if debug_log_dir is not None:
            try:
                batch_record = {
                    "event": "batch_done",
                    "ts": _time.time(),
                    "worker_id": debug_worker_id,
                    "pid": os.getpid(),
                    "batch_size": len(batch),
                    "requested_batch_size": requested_batch_size,
                    "bad_sample_count": len(bad_samples),
                    "source_types": debug_source_types,
                    "source_names": debug_source_names,
                    "duration_s": _time.perf_counter() - debug_batch_t0,
                    "collate_nested_s": collate_dur,
                    "epilogue_s": epilogue_dur,
                    "generators_s": gen_dur,
                }
                log_path = os.path.join(debug_log_dir, "batches.jsonl")
                with open(log_path, "a") as _f:
                    _f.write(json.dumps(batch_record) + "\n")
            except Exception:
                pass

        if profiling:
            from x2robot_dataset_v2.profiling import format_profile_report
            import sys

            epilogue_profile = collated.pop("_epilogue_profile", None)
            batch_profile = {
                "collate_nested": collate_dur,
                "epilogue_total": epilogue_dur,
                "generators": gen_dur,
            }
            report = format_profile_report(
                sample_profiles, batch_profile, epilogue_profile,
                batch_idx=self._profile_batch_counter,
            )
            print(report, file=sys.stderr, flush=True)
            self._profile_batch_counter += 1
        else:
            # Clean up any _epilogue_profile that leaked when profiling
            # was disabled mid-batch (shouldn't happen, but defensive)
            collated.pop("_epilogue_profile", None)

        return collated

    # ------------------------------------------------------------------
    # Profiling
    # ------------------------------------------------------------------

    def enable_profiling(self, n_batches: int = 0) -> None:
        """Enable pipeline profiling.

        Parameters
        ----------
        n_batches:
            Number of batches to profile.  ``0`` means unlimited.
            Must be set **before** creating the DataLoader (workers
            fork the dataset state at iterator creation time).
        """
        self._profiling = True
        self._profile_budget = n_batches
        self._profile_batch_counter = 0

    def disable_profiling(self) -> None:
        """Disable pipeline profiling."""
        self._profiling = False

    # ------------------------------------------------------------------
    # Debug logging
    # ------------------------------------------------------------------

    def enable_debug_logging(
        self,
        log_dir: str,
        *,
        slow_sample_threshold_s: float = 0.0,
        log_sample_starts: bool = False,
    ) -> None:
        """Enable per-sample debug logging to JSONL files.

        Each DataLoader worker writes to its own file::

            {log_dir}/worker_0.jsonl   # worker 0 samples
            {log_dir}/worker_1.jsonl   # worker 1 samples
            ...
            {log_dir}/batches.jsonl    # collate_fn batch summaries

        Each line in ``worker_N.jsonl`` is a JSON object::

            {
              "ts": 1712345678.123,
              "worker_id": 0,
              "tagged_idx": 42,
              "source_name": "action",
              "source_type": "action",
              "episode_path": "/path/to/episode",
              "frame_local_idx": 7,
              "duration_s": 0.123
            }

        Each line in ``batches.jsonl``::

            {
              "ts": 1712345678.456,
              "batch_size": 8,
              "source_types": {"action": 6, "multimodal": 2},
              "source_names": ["action", "action", "mm", ...]
            }

        Parameters
        ----------
        log_dir:
            Directory to write JSONL files into (created if absent).
            Must be set **before** creating the DataLoader so workers
            inherit the flag.
        slow_sample_threshold_s:
            If greater than 0, only completed samples whose processing time is
            at least this threshold are logged.  Errors are always logged.
        log_sample_starts:
            Also write ``sample_start`` records before processor execution.
            Useful for diagnosing a worker that is currently stuck on a sample.
        """
        os.makedirs(log_dir, exist_ok=True)
        self._debug_log_dir = log_dir
        self._debug_slow_sample_threshold_s = max(
            0.0, float(slow_sample_threshold_s)
        )
        self._debug_log_sample_starts = bool(log_sample_starts)

    def enable_bad_sample_tolerance(
        self,
        report_path: str,
        *,
        include_traceback: bool = True,
        max_traceback_chars: int = 8000,
    ) -> None:
        """Skip sample-level failures and append each failure to a JSONL report."""
        report_path = resolve_dataset_path(report_path, os.getcwd())
        parent = os.path.dirname(os.path.abspath(report_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._bad_sample_tolerance_enabled = True
        self._bad_sample_report_path = report_path
        self._bad_sample_include_traceback = bool(include_traceback)
        self._bad_sample_max_traceback_chars = max(0, int(max_traceback_chars))

    def set_epoch(self, epoch: int) -> None:
        """Mix *epoch* into per-sample RNG seeds (call beside sampler.set_epoch).

        Without it, seeds derive from tagged_idx alone and every stochastic
        per-sample decision repeats identically across epochs.
        """
        self._epoch = int(epoch)

    def disable_bad_sample_tolerance(self) -> None:
        """Restore default fail-fast behavior for sample-level errors."""
        self._bad_sample_tolerance_enabled = False
        self._bad_sample_report_path = None

    def _build_bad_sample_record(
        self,
        *,
        exc: Exception,
        tagged_idx: int,
        source: DataSource,
        episode: Any,
        frame_local_idx: int,
        worker_id: int,
        duration_s: float,
        processor_s: Dict[str, float],
    ) -> Dict[str, Any]:
        episode_path = str(getattr(episode, "path", ""))
        record: Dict[str, Any] = {
            "event": "bad_sample",
            "ts": _time.time(),
            "pid": os.getpid(),
            "rank": _env_int("RANK"),
            "local_rank": _env_int("LOCAL_RANK"),
            "world_size": _env_int("WORLD_SIZE"),
            "worker_id": int(worker_id),
            "tagged_idx": int(tagged_idx),
            "source_name": source.name,
            "source_type": source.source_type,
            "episode_path": episode_path,
            "topic_path": os.path.dirname(episode_path),
            "episode_name": os.path.basename(episode_path),
            "frame_local_idx": int(frame_local_idx),
            "duration_s": duration_s,
            "processor_s": processor_s,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "error_repr": repr(exc),
        }
        if self._bad_sample_include_traceback:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            max_chars = self._bad_sample_max_traceback_chars
            if max_chars and len(tb) > max_chars:
                tb = tb[-max_chars:]
                record["traceback_truncated"] = True
            record["traceback"] = tb
        return record

    def _write_bad_sample_record(self, record: Dict[str, Any]) -> None:
        path = self._bad_sample_report_path
        if not path:
            return
        _append_jsonl_record(self._bad_sample_shard_path(path), record)

    def _bad_sample_shard_path(self, base_path: str) -> str:
        """Per-process shard of the report path (``<base>.r<rank>.p<pid>.jsonl``).

        Concurrent appends from many ranks/nodes to one cpfs file interleave
        mid-line (flock does not exclude across NFS/FUSE nodes), corrupting
        records. One file per writer process needs no locking; consumers
        glob ``<base>.r*.p*<ext>`` (plus ``<base>`` itself for old runs).
        """
        pid = os.getpid()
        cached = getattr(self, "_bad_sample_shard_cache", None)
        if cached is not None and cached[0] == pid:
            return cached[1]
        rank = int(os.environ.get("RANK", "0") or 0)
        base, ext = os.path.splitext(base_path)
        shard = f"{base}.r{rank}.p{pid}{ext or '.jsonl'}"
        self._bad_sample_shard_cache = (pid, shard)
        return shard

    # First N substitutions warn individually; afterwards one suppression
    # notice, then silence (same pattern as frame_decoder._OOB_WARN_MAX).
    _BAD_SAMPLE_WARN_MAX = 20

    def _warn_bad_sample(
        self,
        record: Dict[str, Any],
        attempts: int,
        substituted: bool,
    ) -> None:
        """Active log signal for the retry path.

        The JSONL shard report is complete but passive, and a successful
        substitution hides the bad sample from collate's
        ``_bad_sample_count`` -- without a log line the bad-rate can climb
        unnoticed until training metrics degrade.
        """
        self._bad_sample_seen += 1
        report_hint = (
            self._bad_sample_shard_path(self._bad_sample_report_path)
            if self._bad_sample_report_path
            else "<report disabled>"
        )
        if not substituted:
            # Retry exhaustion is rare and serious: always log.
            logger.error(
                "Bad sample: episode=%s idx=%s (%s: %s); all %d retries also "
                "bad, yielding _BadSample (%d bad so far in this process; "
                "details: %s)",
                record.get("episode_path"),
                record.get("tagged_idx"),
                record.get("error_type"),
                record.get("error"),
                attempts,
                self._bad_sample_seen,
                report_hint,
            )
            return
        self._bad_sample_substituted += 1
        if self._bad_sample_seen > self._BAD_SAMPLE_WARN_MAX:
            if self._bad_sample_seen == self._BAD_SAMPLE_WARN_MAX + 1:
                logger.warning(
                    "Bad-sample substitutions exceed %d in this process; "
                    "suppressing further per-sample warnings (details keep "
                    "accumulating in %s)",
                    self._BAD_SAMPLE_WARN_MAX,
                    report_hint,
                )
            return
        logger.warning(
            "Bad sample: episode=%s idx=%s (%s: %s); substituted after %d "
            "attempt(s) (%d bad so far in this process; details: %s)",
            record.get("episode_path"),
            record.get("tagged_idx"),
            record.get("error_type"),
            record.get("error"),
            attempts,
            self._bad_sample_seen,
            report_hint,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_offsets(self) -> List[int]:
        """Cumulative frame counts across sources for tagged-index routing."""
        offsets = [0]
        for src in self.sources:
            offsets.append(offsets[-1] + src.total_frames)
        return offsets

    def _resolve_source(self, tagged_idx: int) -> Tuple[DataSource, int]:
        """Route a tagged index to the owning data source and its local index."""
        for i, src in enumerate(self.sources):
            if tagged_idx < self._offsets[i + 1]:
                return src, tagged_idx - self._offsets[i]
        raise IndexError(
            f"tagged_idx {tagged_idx} out of range [0, {self._offsets[-1]})"
        )

    def _resolve_chain(self, source: DataSource) -> List:
        """Build the processor chain for a source, respecting per-source overrides.

        Iterates ``_pipeline_order``, resolves each processor name via
        ``source.resolve_processor(name, global_fallback)``, and skips
        ``None`` entries (anti-defined or absent).
        """
        chain = []
        for name in self._pipeline_order:
            proc = source.resolve_processor(name, self._processors.get(name))
            if proc is not None:
                chain.append(proc)
        return chain



# ======================================================================
# Collation utility
# ======================================================================


def _env_int(name: str) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _append_jsonl_record(path: str, record: Dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            try:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            except Exception:
                pass
            try:
                f.write(line)
                f.flush()
            finally:
                try:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
    except Exception:
        logger.exception("Failed to append bad-sample record to %s", path)


def _default_bin_assembler(
    dataset,
    batch,
    *,
    requested_batch_size,
    bad_samples,
    profiling,
    debug_log_dir,
    debug_worker_id,
    debug_source_types,
    debug_source_names,
):
    """Default bin assembly: nested collate + ``epilogue.process_batch``.

    Returns ``(collated, collate_dur, epilogue_dur)``. This is the value of
    ``dataset._bin_assembler`` unless the AsyncPackedDataLoader injected a
    packing (materialize/concat) variant. Kept a module-level function (not a
    closure / bound method) so it is picklable into DataLoader worker processes.
    """
    timed = profiling or debug_log_dir is not None
    collate_dur = 0.0
    epilogue_dur = 0.0
    t0 = _time.perf_counter() if timed else None
    try:
        # Epilogue-level collation hook (e.g. the VGA event epilogue): lets an
        # epilogue customize how samples are collated. Absent -> plain nested
        # collate, byte-identical to the pre-hook behavior.
        collate_samples = (
            getattr(dataset.epilogue, "collate_samples", None)
            if dataset.epilogue is not None
            else None
        )
        if collate_samples is not None:
            collated = collate_samples(batch, _collate_nested)
        else:
            collated = _collate_nested(batch)
    except Exception as exc:
        _print_collate_error_record(
            batch,
            exc,
            worker_id=debug_worker_id,
            source_types=debug_source_types,
            source_names=debug_source_names,
        )
        raise
    _attach_compact_key_indices(collated, batch)
    if isinstance(collated, dict) and bad_samples:
        collated["_requested_batch_size"] = requested_batch_size
        collated["_bad_sample_count"] = len(bad_samples)
    if timed:
        collate_dur = _time.perf_counter() - t0
    epilogue = dataset.epilogue
    if epilogue is not None:
        if profiling:
            epilogue._profiling = True
        if timed:
            t0 = _time.perf_counter()
        collated = epilogue.process_batch(collated)
        if timed:
            epilogue_dur = _time.perf_counter() - t0
        if profiling:
            epilogue._profiling = False
    return collated, collate_dur, epilogue_dur


def _collate_nested(batch: List[Any], path: str = "$") -> Any:
    """Recursively collate a list of samples into a batched structure."""
    if not batch:
        return batch

    elem = batch[0]

    if isinstance(elem, torch.Tensor):
        try:
            return torch.stack(batch)
        except Exception as exc:
            raise ValueError(
                f"torch.stack failed at {path}: "
                f"shapes={_shape_list(batch)} dtypes={_dtype_list(batch)}"
            ) from exc

    if isinstance(elem, np.ndarray):
        try:
            return torch.from_numpy(np.stack(batch))
        except Exception as exc:
            raise ValueError(
                f"np.stack failed at {path}: "
                f"shapes={_shape_list(batch)} dtypes={_dtype_list(batch)}"
            ) from exc

    if isinstance(elem, (dict, abc.Mapping)):
        all_keys: set = set()
        for d in batch:
            all_keys |= set(d.keys())
        result = {}
        for key in all_keys:
            key_batch = [d[key] for d in batch if key in d]
            if key_batch:
                result[key] = _collate_nested(key_batch, f"{path}.{key}")
        return result

    if isinstance(elem, (tuple, list)):
        def _contains_pil_image(value: Any) -> bool:
            if isinstance(value, Image.Image):
                return True
            if isinstance(value, (tuple, list)):
                return any(_contains_pil_image(v) for v in value)
            return False

        if any(_contains_pil_image(sample) for sample in batch):
            # Per-sample image lists can legitimately be ragged, including
            # blank-image QA multimodal samples mixed with VQA samples.
            return batch
        return type(elem)(
            _collate_nested(list(samples), f"{path}[{i}]")
            for i, samples in enumerate(zip(*batch))
        )

    if isinstance(elem, Image.Image):
        return batch

    if isinstance(elem, (str, int, float)):
        return batch

    return batch


def _shape_list(batch: List[Any]) -> List[Any]:
    shapes = []
    for value in batch:
        shape = getattr(value, "shape", None)
        shapes.append(tuple(shape) if shape is not None else None)
    return shapes


def _dtype_list(batch: List[Any]) -> List[str]:
    dtypes = []
    for value in batch:
        dtype = getattr(value, "dtype", None)
        dtypes.append(str(dtype) if dtype is not None else type(value).__name__)
    return dtypes


def _sample_debug_summary(sample: Any) -> Dict[str, Any]:
    if not isinstance(sample, abc.Mapping):
        return {"type": type(sample).__name__}

    episode = sample.get("_episode")
    episode_path = getattr(episode, "path", None)
    summary: Dict[str, Any] = {
        "tagged_idx": sample.get("_tagged_idx"),
        "source_name": sample.get("_source_name"),
        "source_type": sample.get("_source_type"),
        "dataset_name": sample.get("dataset_name"),
        "episode_path": str(episode_path) if episode_path is not None else None,
        "frame_local_idx": sample.get("_frame_local_idx"),
        "frame_idx": sample.get("frame_idx"),
    }
    return summary


def _print_collate_error_record(
    batch: List[Any],
    exc: Exception,
    *,
    worker_id: int,
    source_types: Dict[str, int],
    source_names: List[str],
) -> None:
    try:
        record = {
            "event": "collate_error",
            "ts": _time.time(),
            "worker_id": worker_id,
            "pid": os.getpid(),
            "batch_size": len(batch),
            "source_types": source_types,
            "source_names": source_names,
            "error": repr(exc),
            "samples": [_sample_debug_summary(sample) for sample in batch],
        }
        print(
            "[X2RobotDataset collate error]\n"
            + json.dumps(record, ensure_ascii=False, indent=2),
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


_COMPACT_KEY_INDEX_FIELDS = {
    "action": "_action_sample_indices",
    "action_ar": "_action_ar_sample_indices",
    "proprioception": "_proprioception_sample_indices",
    "agent_pos_mask": "_agent_pos_mask_sample_indices",
    "generate_subtask": "_generate_subtask_sample_indices",
}


def _attach_compact_key_indices(
    collated: Any,
    batch: List[Dict[str, Any]],
) -> None:
    """Annotate collated compact fields with their original sample rows.

    ``_collate_nested`` intentionally collates dict keys from samples that have
    the key and skips samples that do not.  In mixed action+multimodal batches
    this makes action tensors compact/action-only while text and metadata stay
    full-batch.  Batch-level epilogues need the original row mapping to avoid
    silently pairing compact action rows with the wrong ``dataset_name``.
    """
    if not isinstance(collated, dict):
        return

    collated["_batch_sample_count"] = len(batch)
    for key, index_key in _COMPACT_KEY_INDEX_FIELDS.items():
        if key not in collated:
            continue
        indices = [
            i for i, sample in enumerate(batch)
            if isinstance(sample, abc.Mapping) and key in sample
        ]
        if len(indices) != len(batch):
            collated[index_key] = indices
