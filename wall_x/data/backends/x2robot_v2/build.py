"""x2robot_dataset_v2 loader bridge.

Builds a v2 ``X2RobotDataset`` + ``DataLoader`` from the refactored
``TrainConfig`` and wraps them so the FSDP trainer sees the same
``(dataset, dataloader, train_num)`` shape it gets from the v1 path.

Entry points:
- ``load_x2robot_v2(cfg)`` -- build from a typed ``TrainConfig`` or any
  dict with ``dataset_config_path`` + ``batch_size_per_gpu`` + ``seed``.
- ``load_x2robot_v2_dataset(data_config, **kwargs)`` -- dict-compat
  entry used by the ``get_dataset_cls()`` registry path.
"""

from __future__ import annotations

import copy
import gc
import inspect
import logging
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist

from wall_x.model.vga.segment_mode import resolve_segment_mode
from x2robot_dataset_v2.common.yaml_env import (
    load_dataset_yaml,
    resolve_dataset_path,
)

logger = logging.getLogger(__name__)


def _uses_sampler(config: Dict[str, Any] | None, sampler_type: str) -> bool:
    """Return whether a v2 config explicitly selects ``sampler_type``."""
    if not isinstance(config, dict):
        return False
    dataset = config.get("dataset")
    if not isinstance(dataset, dict):
        return False
    sampler = dataset.get("sampler")
    return isinstance(sampler, dict) and sampler.get("type") == sampler_type


def _first_frame_memory_enabled(cfg: Any) -> bool:
    """Read the VAP-only switch without affecting other model configs."""
    model = getattr(cfg, "model", None)
    if model is not None:
        return bool(getattr(model, "first_frame_memory_enabled", False))
    if isinstance(cfg, dict):
        raw_model = cfg.get("model", {})
        if isinstance(raw_model, dict):
            return bool(raw_model.get("first_frame_memory_enabled", False))
    return False


class _V2DatasetWrapper:
    """Trainer-facing wrapper that mimics v1's dataset attributes.

    Exposes the subset of the v1 dataset interface that FSDPTrainer
    actually calls into: ``get_train_dataloader()``,
    ``get_val_dataloader()``, ``global_train_iters`` (mp.Value), and
    ``__len__``. Anything else on v1's dataset (episode pool management,
    resume indices) is v2's responsibility now and should not be accessed
    from the trainer side.
    """

    def __init__(
        self,
        v2_dataset,
        train_dataloader: torch.utils.data.DataLoader,
        train_num: int,
        train_sampler=None,
        val_dataloader: torch.utils.data.DataLoader = None,
        val_num: int = 0,
        effective_data_config: Dict[str, Any] | None = None,
    ):
        self._v2_dataset = v2_dataset
        self._train_dataloader = train_dataloader
        self._train_sampler = train_sampler
        self._train_num = train_num
        self._val_dataloader = val_dataloader
        self.effective_data_config = effective_data_config
        self.synchronized_bad_batch_skip_enabled = (
            getattr(
                v2_dataset,
                "_bad_sample_all_bad_batch_policy",
                "raise",
            )
            == "synchronized_skip"
        )
        self.global_train_iters = mp.Value("i", train_num)
        self.global_val_iters = mp.Value("i", val_num)

    def __len__(self) -> int:
        return self._train_num

    def get_train_dataloader(self):
        return self._train_dataloader

    def get_val_dataloader(self):
        return self._val_dataloader

    def dataset_state_dict(self) -> Dict[str, Any]:
        """Return the per-rank v2 sampler resume state.

        x2robot_dataset_v2 tracks mid-epoch progress in the sampler via a
        per-rank ``consumed`` cursor. The trainer persists this state next to
        the model checkpoint and restores it before iteration resumes.
        """
        if self._train_sampler is None or not hasattr(
            self._train_sampler, "state_dict"
        ):
            return {}

        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        return {
            "backend": "x2robot_v2",
            "format_version": 1,
            "rank": rank,
            "world_size": world_size,
            "train_sampler": self._train_sampler.state_dict(),
        }

    def load_dataset_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore the v2 sampler state from a checkpoint payload."""
        if not state:
            return
        if state.get("backend") != "x2robot_v2":
            raise ValueError(
                "Cannot load non-x2robot_v2 dataset state into x2robot_v2 "
                f"wrapper: {state.get('backend')!r}"
            )
        sampler_state = state.get("train_sampler")
        if sampler_state is None:
            return
        if dist.is_initialized():
            current_rank = dist.get_rank()
            current_world_size = dist.get_world_size()
        else:
            current_rank = 0
            current_world_size = 1

        ckpt_world_size = state.get("world_size")
        if ckpt_world_size is not None and int(ckpt_world_size) != int(
            current_world_size
        ):
            logger.warning(
                "x2robot_v2 dataset state world_size mismatch: "
                "ckpt_world_size=%s, current_world_size=%s; "
                "skipping sampler resume",
                ckpt_world_size,
                current_world_size,
            )
            return

        ckpt_rank = state.get("rank")
        rank_mismatch = ckpt_rank is not None and int(ckpt_rank) != int(current_rank)
        if dist.is_initialized():
            # The skip decision MUST be identical on every rank: a rank-local
            # skip leaves some ranks at sample 0 while others resume mid-epoch,
            # so per-rank batch counts diverge and the first collective after
            # the shorter rank exhausts its loader hangs. Any-rank-mismatch ->
            # all ranks skip together.
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
            flag = torch.tensor(
                [1 if rank_mismatch else 0], dtype=torch.int64, device=device
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            rank_mismatch = bool(flag.item())
        if rank_mismatch:
            logger.warning(
                "x2robot_v2 dataset state rank mismatch on at least one rank "
                "(this rank: ckpt_rank=%s, current_rank=%s); skipping sampler "
                "resume on ALL ranks — data cursor restarts from epoch begin",
                ckpt_rank,
                current_rank,
            )
            return

        if self._train_sampler is None or not hasattr(
            self._train_sampler, "load_state_dict"
        ):
            logger.warning(
                "x2robot_v2 dataset state was provided but the train sampler "
                "does not support load_state_dict; skipping sampler resume"
            )
            return
        self._train_sampler.load_state_dict(sampler_state)

    def advance(self, n: int) -> None:
        """Mark ``n`` per-rank samples as consumed by a committed train step."""
        if self._train_sampler is not None and hasattr(self._train_sampler, "advance"):
            self._train_sampler.advance(n)

    def set_epoch(self, epoch: int) -> None:
        """Seed the per-epoch shuffle in the v2 sampler.

        ``X2RobotSampler.__iter__`` seeds its RNG as ``seed + self.epoch``
        (samplers/frame_sampler.py); without calling ``set_epoch`` every
        epoch draws the same shuffle order. v2's ``BaseSampler`` makes
        ``set_epoch`` abstract for this reason.
        """
        if self._train_sampler is not None and hasattr(
            self._train_sampler, "set_epoch"
        ):
            self._train_sampler.set_epoch(epoch)
        # Per-sample RNG epoch mixing (dataset v2 X2RobotDataset.set_epoch):
        # without it, event-mode stochastic choices (CFG drop, caption pick,
        # random clip start) repeat identically every epoch.
        if self._v2_dataset is not None and hasattr(self._v2_dataset, "set_epoch"):
            self._v2_dataset.set_epoch(epoch)

    def advance_train_sampler(self, n: int) -> None:
        if self._train_sampler is not None and hasattr(self._train_sampler, "advance"):
            self._train_sampler.advance(int(n))

    def save_checkpoint_state(self, ckpt_path: str, rank: int) -> None:
        if self._train_sampler is None or not hasattr(
            self._train_sampler, "state_dict"
        ):
            return
        torch.save(
            self._train_sampler.state_dict(),
            os.path.join(ckpt_path, f"sampler_state_rank_{rank}.pt"),
        )


class _PostprocessLoader:
    """Apply a postprocessor to every batch from an existing data loader."""

    def __init__(self, loader: torch.utils.data.DataLoader, fn) -> None:
        self._loader = loader
        self._fn = fn

    def __iter__(self):
        for batch in self._loader:
            yield self._fn(batch)

    def __len__(self) -> int:
        return len(self._loader)


def _init_data_worker(worker_id: int) -> None:
    # The trainer disables automatic Python GC during GPU compute. Forked
    # workers inherit that setting, but never run the trainer's periodic
    # collection. Keep their CPU decoding/processing lifecycle independent.
    gc.enable()
    # Releasing decoded clips does not necessarily return glibc's free heap
    # pages to the OS. Do this in workers, at most once a minute, rather than
    # clearing useful data caches or trimming after every sample. A GC stop
    # callback gives a CPU-side boundary without creating a background thread.
    import ctypes
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError):
        return  # Non-glibc platforms still get normal Python collection.
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    last_trim = time.monotonic()

    def release_free_pages(phase, info):
        nonlocal last_trim
        if phase != "stop":
            return
        now = time.monotonic()
        if now - last_trim >= 60:
            last_trim = now
            trim(0)

    gc.callbacks.append(release_free_pages)


def _build_dataloader(
    dataset,
    sampler,
    num_workers: int = 4,
    prefetch_factor: int = 4,
    pin_memory: bool = True,
    persistent_workers: bool | None = None,
    in_order: bool = False,
    generator: torch.Generator | None = None,
) -> torch.utils.data.DataLoader:
    if persistent_workers is None:
        persistent_workers = num_workers > 0
    elif num_workers == 0:
        persistent_workers = False
    elif persistent_workers and hasattr(dataset, "set_epoch"):
        logger.warning(
            "persistent_workers=True with a dataset that seeds per-sample RNG "
            "from set_epoch: workers keep epoch=%s forever, so random clip "
            "starts / CFG drops repeat identically every epoch",
            getattr(dataset, "_epoch", "?"),
        )

    # Batch samplers yield List[int] batches; PyTorch requires using
    # batch_sampler= in that case (no batch_size / shuffle / sampler /
    # drop_last). VGA event packing exposes its adapter via
    # ``as_batch_sampler`` to preserve variable-K pack boundaries.
    as_batch_sampler = getattr(sampler, "as_batch_sampler", None)
    if getattr(sampler, "is_batch_sampler", False):
        batch_sampler = sampler
    elif callable(as_batch_sampler):
        batch_sampler = as_batch_sampler()
    else:
        batch_sampler = None
    if batch_sampler is not None:
        kwargs = dict(
            batch_sampler=batch_sampler,
            collate_fn=dataset.collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
    else:
        kwargs = dict(
            batch_size=sampler.batch_size,
            sampler=sampler,
            collate_fn=dataset.collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
            persistent_workers=persistent_workers,
        )
    if num_workers > 0:
        kwargs["worker_init_fn"] = _init_data_worker
        kwargs["prefetch_factor"] = prefetch_factor
        if "in_order" in inspect.signature(torch.utils.data.DataLoader).parameters:
            kwargs["in_order"] = in_order
        elif in_order:
            logger.warning(
                "DataLoader does not support in_order; requested in_order=True is ignored"
            )
    return torch.utils.data.DataLoader(dataset, generator=generator, **kwargs)


def _dataset_config_path(cfg: Any) -> Optional[str]:
    """Dataset-config path from either a typed TrainConfig
    (``cfg.data.dataset_config_path``) or a plain dict (top level or under
    ``data``). Returns None when absent — never raises, so it is safe for
    logging.  ``getattr(cfg, "data", ...)`` alone is wrong for a dict cfg (a
    dict has no ``data`` attribute, only a ``"data"`` key)."""
    if hasattr(cfg, "data") and hasattr(cfg.data, "dataset_config_path"):
        return cfg.data.dataset_config_path
    if isinstance(cfg, dict):
        return cfg.get("dataset_config_path") or cfg.get("data", {}).get(
            "dataset_config_path"
        )
    return None


def _resolve_v2_dataset_config(cfg: Any) -> Tuple[Dict[str, Any], str]:
    """Return (v2_config_dict, source_path_for_logging).

    Accepts either:
    - TrainConfig (refactored typed config) with ``cfg.data.dataset_config_path``,
    - a plain dict with ``dataset_config_path`` at top level or under ``data``.
    """
    dcp = _dataset_config_path(cfg)
    if not dcp:
        raise ValueError(
            "x2robot_v2 requires data.dataset_config_path to be set "
            "(Path A: external v2 YAML). Path C (auto-generate from TrainConfig) "
            "is not yet wired up in v2_loader."
        )

    v2_config = load_dataset_yaml(dcp)

    dataset_cfg = v2_config.get("dataset") if isinstance(v2_config, dict) else None
    if isinstance(dataset_cfg, dict) and dataset_cfg.get("sources_include"):
        base_dir = os.path.dirname(os.path.abspath(dcp))
        includes = dataset_cfg["sources_include"]
        if isinstance(includes, str):
            includes = [includes]
        dataset_cfg["sources_include"] = [
            resolve_dataset_path(p, base_dir) for p in includes
        ]
    streaming_cfg = (
        dataset_cfg.get("streaming") if isinstance(dataset_cfg, dict) else None
    )
    if isinstance(streaming_cfg, dict):
        base_dir = os.path.dirname(os.path.abspath(dcp))
        includes = streaming_cfg.get("sources_include")
        if isinstance(includes, str):
            includes = [includes]
        if includes:
            streaming_cfg["sources_include"] = [
                resolve_dataset_path(p, base_dir) for p in includes
            ]
        inventory = streaming_cfg.get("inventory_file")
        if isinstance(inventory, str) and inventory:
            streaming_cfg["inventory_file"] = resolve_dataset_path(inventory, base_dir)
    return v2_config, dcp


def _read_hyperparam(cfg: Any, *names: str, default=None):
    """Pull a scalar out of either TrainConfig (nested) or a flat dict."""
    # TrainConfig path
    hp = getattr(cfg, "hyperparams", None)
    if hp is not None:
        for n in names:
            v = getattr(hp, n, None)
            if v is not None:
                return v
    # dict path (legacy)
    if isinstance(cfg, dict):
        for n in names:
            if n in cfg:
                return cfg[n]
    return default


def _read_data_option(cfg: Any, name: str, default=None):
    """Read one backend option from typed or raw ``data:`` config."""
    data = getattr(cfg, "data", None)
    if data is not None:
        value = getattr(data, name, None)
        if value is not None:
            return value
    raw_data = getattr(cfg, "_raw_data", None)
    if isinstance(raw_data, dict) and raw_data.get(name) is not None:
        return raw_data[name]
    if isinstance(cfg, dict):
        data_dict = cfg.get("data", {})
        nested = (
            data_dict.get(name)
            if isinstance(data_dict, dict) and data_dict.get(name) is not None
            else None
        )
        flat = cfg.get(name) if cfg.get(name) is not None else None
        if nested is not None and flat is not None and nested != flat:
            raise ValueError(
                f"Conflicting data option {name!r}: "
                f"data.{name}={nested!r}, top-level {name}={flat!r}"
            )
        if nested is not None:
            return nested
        if flat is not None:
            return flat
    return default


@dataclass(frozen=True)
class _V2PackingOptions:
    events_per_batch: int
    packing_drop_last: bool
    budget_frames: int
    max_segments: int
    consecutive: bool
    consecutive_stride: Optional[int]
    anchor_balanced: bool
    segment_mode: str


def _resolve_v2_packing_options(
    cfg: Any,
    sampler_cfg: Dict[str, Any],
    epilogue_params: Dict[str, Any],
) -> _V2PackingOptions:
    configured_k = _read_data_option(cfg, "segments_per_pack")
    events_per_batch = int(
        configured_k if configured_k is not None else sampler_cfg.get("batch_size", 1)
    )
    if events_per_batch < 1:
        raise ValueError(
            "data.segments_per_pack must be >= 1 for vga_packing, "
            f"got {events_per_batch}"
        )

    packing_drop_last = bool(
        _read_data_option(
            cfg,
            "packing_drop_last",
            default=sampler_cfg.get("packing_drop_last", True),
        )
    )
    budget_frames = int(
        _read_data_option(
            cfg,
            "segment_pack_budget_frames",
            default=sampler_cfg.get("segment_pack_budget_frames", 0),
        )
        or 0
    )
    if budget_frames < 0:
        raise ValueError(
            f"data.segment_pack_budget_frames must be >= 0, got {budget_frames}"
        )

    configured_max_segments = _read_data_option(
        cfg,
        "max_segments_per_sample",
        default=sampler_cfg.get("max_segments_per_sample"),
    )
    max_segments = int(
        events_per_batch if configured_max_segments is None else configured_max_segments
    )
    if max_segments < 1:
        raise ValueError(
            f"data.max_segments_per_sample must be >= 1, got {max_segments}"
        )

    consecutive = bool(
        _read_data_option(
            cfg,
            "consecutive_event_sampling",
            default=sampler_cfg.get("consecutive_event_sampling", False),
        )
    )
    consecutive_stride = _read_data_option(
        cfg,
        "consecutive_stride",
        default=sampler_cfg.get("consecutive_stride"),
    )
    if consecutive_stride is not None:
        consecutive_stride = int(consecutive_stride)
        if consecutive_stride < 1:
            raise ValueError(
                "data.consecutive_stride must be >= 1, " f"got {consecutive_stride}"
            )

    anchor_balanced = bool(
        _read_data_option(
            cfg,
            "consecutive_anchor_balanced",
            default=sampler_cfg.get("consecutive_anchor_balanced", False),
        )
    )
    if anchor_balanced and not (consecutive and budget_frames > 0):
        raise ValueError(
            "data.consecutive_anchor_balanced requires "
            "consecutive_event_sampling=true and "
            "segment_pack_budget_frames>0"
        )

    return _V2PackingOptions(
        events_per_batch=(max_segments if budget_frames > 0 else events_per_batch),
        packing_drop_last=packing_drop_last,
        budget_frames=budget_frames,
        max_segments=max_segments,
        consecutive=consecutive,
        consecutive_stride=consecutive_stride,
        anchor_balanced=anchor_balanced,
        segment_mode=resolve_segment_mode(
            cfg,
            packing_default="segment_isolated",
            extra_sources={
                "dataset.processors.epilogue.params.segment_mode": (
                    epilogue_params.get("segment_mode")
                ),
            },
        ),
    )


def _configure_v2_packing_sampler(
    sampler_cfg: Dict[str, Any],
    options: _V2PackingOptions,
) -> None:
    sampler_cfg.update(
        {
            "batch_size": options.events_per_batch,
            "packing_drop_last": options.packing_drop_last,
            "segment_pack_budget_frames": options.budget_frames,
            "max_segments_per_sample": options.max_segments,
            "consecutive_event_sampling": options.consecutive,
            "consecutive_anchor_balanced": options.anchor_balanced,
        }
    )
    if options.consecutive_stride is None:
        sampler_cfg.pop("consecutive_stride", None)
    else:
        sampler_cfg["consecutive_stride"] = options.consecutive_stride


def _configure_v2_packing_epilogue(
    epilogue_params: Dict[str, Any],
    options: _V2PackingOptions,
) -> None:
    epilogue_params.update(
        {
            "segment_mode": options.segment_mode,
            "segment_pack_budget_frames": options.budget_frames,
            "max_segments_per_sample": options.max_segments,
            "consecutive_event_sampling": options.consecutive,
        }
    )


def _configure_v2_batching(
    cfg: Any,
    v2_config: Dict[str, Any],
) -> Tuple[bool, int, int]:
    """Align dataset event batches with the model-facing outer batch.

    A ``vga_packing`` epilogue consumes K complete events and emits one packed
    model sample. Non-packing and adaptive-batch datasets retain the target
    branch's existing batch-size behavior.
    """
    dataset_cfg = v2_config.setdefault("dataset", {})
    sampler_cfg = dataset_cfg.setdefault("sampler", {})
    processors_cfg = dataset_cfg.get("processors", {}) or {}
    epilogue_cfg = processors_cfg.get("epilogue", {}) or {}
    epilogue_type = epilogue_cfg.get("type") if isinstance(epilogue_cfg, dict) else None
    model_batch_size = _read_hyperparam(cfg, "batch_size_per_gpu")

    if epilogue_type != "vga_packing":
        adaptive_enabled = sampler_cfg.get("adaptive_batch", {}).get("enabled", False)
        if model_batch_size is not None and not adaptive_enabled:
            sampler_cfg["batch_size"] = int(model_batch_size)
        events_per_batch = int(sampler_cfg.get("batch_size", 1))
        return (
            False,
            events_per_batch,
            int(model_batch_size if model_batch_size is not None else events_per_batch),
        )

    if model_batch_size is not None and int(model_batch_size) != 1:
        raise ValueError(
            "x2robot_v2 vga_packing emits one packed model sample per "
            "DataLoader batch; set hyperparams.batch_size_per_gpu=1, "
            f"got {model_batch_size}"
        )

    sampler_type = str(sampler_cfg.get("type", "default"))
    if sampler_type == "default":
        sampler_cfg["type"] = "vga_packing"
    elif sampler_type != "vga_packing":
        raise ValueError(
            "x2robot_v2 vga_packing requires dataset.sampler.type to be "
            f"'default' or 'vga_packing', got {sampler_type!r}"
        )
    epilogue_params = epilogue_cfg.setdefault("params", {})
    options = _resolve_v2_packing_options(cfg, sampler_cfg, epilogue_params)
    _configure_v2_packing_sampler(sampler_cfg, options)
    _configure_v2_packing_epilogue(epilogue_params, options)
    return True, options.events_per_batch, 1


def _inject_tokenizer_instances(
    data_config: Dict[str, Any],
    *,
    action_tokenizer=None,
    hf_processor=None,
    tokenizer=None,
) -> None:
    """Inject trainer-built tokenizer objects into v2 epilogue params."""
    epilogue = (
        data_config.setdefault("dataset", {})
        .setdefault("processors", {})
        .setdefault("epilogue", {})
    )
    params = epilogue.setdefault("params", {})
    if action_tokenizer is not None:
        params["action_tokenizer_instance"] = action_tokenizer
    if hf_processor is not None:
        params["hf_processor_instance"] = hf_processor
    if tokenizer is not None:
        params["tokenizer_instance"] = tokenizer


_EPILOGUE_SKIP_TOKENIZER_INJECTION = frozenset({"pi0", "vga", "vga_packing", "vga_mot"})


def _epilogue_needs_tokenizer_injection(data_config: Dict[str, Any]) -> bool:
    """Whether this dataset's epilogue consumes trainer-built tokenizer objects."""
    epilogue = (
        data_config.get("dataset", {}).get("processors", {}).get("epilogue", {})
        if isinstance(data_config, dict)
        else {}
    )
    etype = epilogue.get("type") if isinstance(epilogue, dict) else None
    return etype is not None and etype not in _EPILOGUE_SKIP_TOKENIZER_INJECTION


def _require_trainer_tokenizer_context(ctx: Any):
    """Return the trainer-built processor/tokenizer or fail before fallback load."""
    if ctx is None:
        raise RuntimeError(
            "x2robot_v2 training requires a BuildContext with the trainer-built "
            "processor/tokenizer. Refusing to let x2robot_dataset_v2 load a "
            "standalone tokenizer from processor_path."
        )

    hf_processor = getattr(ctx, "processor", None)
    tokenizer = getattr(ctx, "tokenizer", None) or getattr(
        hf_processor, "tokenizer", None
    )
    if hf_processor is None or tokenizer is None:
        raise RuntimeError(
            "x2robot_v2 training requires ctx.processor and its tokenizer to be "
            "built by wall_x.trainer.trainer_utils.load_wallx_processors. "
            "Refusing standalone dataset tokenizer loading because token IDs may "
            "diverge from the model embedding table."
        )

    return hf_processor, tokenizer


def _resolve_epilogue_action_tokenizer(ctx: Any):
    """Return the tokenizer interface expected by the v2 wallx epilogue."""
    tokenizer_mixin = getattr(ctx, "tokenizer_mixin", None)
    if tokenizer_mixin is not None:
        if not hasattr(tokenizer_mixin, "encode_to_tokens"):
            raise TypeError(
                "ctx.tokenizer_mixin must provide encode_to_tokens for wallx "
                f"epilogue action encoding, got {type(tokenizer_mixin).__name__}"
            )
        return tokenizer_mixin

    action_tokenizer = getattr(ctx, "train_action_tokenizer", None)
    if action_tokenizer is not None and not hasattr(
        action_tokenizer, "encode_to_tokens"
    ):
        raise TypeError(
            "ctx.train_action_tokenizer cannot be used for wallx epilogue action "
            "encoding because it does not provide encode_to_tokens; got "
            f"{type(action_tokenizer).__name__}. Pass ctx.tokenizer_mixin instead."
        )
    return action_tokenizer


def load_x2robot_v2(
    cfg: Any,
    ctx: Any = None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
) -> Tuple[_V2DatasetWrapper, torch.utils.data.DataLoader, int]:
    """Build v2 (wrapper, dataloader, train_num) from TrainConfig or dict.

    The third return value ``train_num`` is a snapshot of
    ``len(train_dataloader)`` at construction time. It matches
    ``wrapper.global_train_iters.value`` initially but does not track
    subsequent mutations — callers doing dynamic resampling should read
    from the mp.Value, not from this snapshot.
    """
    if (rank is None) != (world_size is None):
        raise ValueError(
            f"rank and world_size must be passed together; got rank={rank}, "
            f"world_size={world_size}"
        )
    from x2robot_dataset_v2 import X2RobotDataset

    total_t0 = time.perf_counter()
    v2_config, dcp = _resolve_v2_dataset_config(cfg)

    packing_enabled, events_per_batch, model_batch_size = _configure_v2_batching(
        cfg, v2_config
    )

    seed = _read_hyperparam(cfg, "seed", default=42)
    if seed is not None:
        v2_config.setdefault("dataset", {}).setdefault("sampler", {}).setdefault(
            "seed", seed
        )

    effective_data_config = copy.deepcopy(v2_config)

    from wall_x.distributed import (
        get_dp_world_size,
        get_dp_rank,
        get_sp_world_size,
        is_parallel_initialized,
    )

    # Shard the sampler over DP. This must run whenever the parallel groups are
    # initialized (train_fsdp always calls init_sequence_parallel up front), NOT
    # only when an explicit rank is passed -- the typed-trainer path reaches here
    # via build() with rank=None. If skipped, the sampler auto-detects
    # num_replicas=world_size and, under sequence parallelism (dp_world_size <
    # world_size), the SP-group peers receive DIFFERENT samples. SP requires the
    # identical sample on every peer, so mismatched samples deadlock the SP
    # all-to-all (NCCL collective-timeout).
    if is_parallel_initialized():
        sampler_cfg = v2_config.setdefault("dataset", {}).setdefault("sampler", {})
        sampler_cfg["num_replicas"] = int(get_dp_world_size())
        sampler_cfg["rank"] = int(get_dp_rank())
    elif rank is not None:
        sampler_cfg = v2_config.setdefault("dataset", {}).setdefault("sampler", {})
        sampler_cfg["num_replicas"] = int(world_size)
        sampler_cfg["rank"] = int(rank)

    from .episode_random_sampler import SAMPLER_NAME
    if _uses_sampler(v2_config, SAMPLER_NAME):
        from .episode_random_sampler import register_episode_random_window_sampler
        register_episode_random_window_sampler()

    if _epilogue_needs_tokenizer_injection(v2_config):
        hf_processor, tokenizer = _require_trainer_tokenizer_context(ctx)
        _inject_tokenizer_instances(
            v2_config,
            action_tokenizer=_resolve_epilogue_action_tokenizer(ctx),
            hf_processor=hf_processor,
            tokenizer=tokenizer,
        )

    if rank is None:
        # Same auto-detection the sampler applies; keeps rank-0 log gating
        # and the logged WORLD SIZE consistent with the actual sharding.
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

    if isinstance(cfg, dict):
        raw_data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else cfg
        num_workers = raw_data_cfg.get("num_workers", cfg.get("num_workers", 4))
        prefetch_factor = raw_data_cfg.get(
            "prefetch_factor", cfg.get("prefetch_factor", 4)
        )
        pin_memory = bool(raw_data_cfg.get("pin_memory", cfg.get("pin_memory", True)))
        persistent_workers = raw_data_cfg.get(
            "persistent_workers", cfg.get("persistent_workers")
        )
        in_order = bool(raw_data_cfg.get("in_order", cfg.get("in_order", False)))
        streaming_in_order = bool(raw_data_cfg.get(
            "streaming_in_order", cfg.get("streaming_in_order", True)
        ))
        build_val_dataset = bool(
            raw_data_cfg.get("build_val_dataset", cfg.get("build_val_dataset", True))
        )
    else:
        num_workers = getattr(cfg.data, "num_workers", 4)
        prefetch_factor = getattr(cfg.data, "prefetch_factor", 4)
        pin_memory = bool(getattr(cfg.data, "pin_memory", True))
        persistent_workers = getattr(cfg.data, "persistent_workers", None)
        in_order = bool(getattr(cfg.data, "in_order", False))
        streaming_in_order = bool(getattr(cfg.data, "streaming_in_order", True))
        build_val_dataset = bool(getattr(cfg.data, "build_val_dataset", True))

    dataset_t0 = time.perf_counter()
    model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else getattr(cfg, "model", None)
    critical_spec = v2_config.get("vap_critical_window_sampling")
    if critical_spec is not None:
        from .critical_window_sampling import CriticalWindowConfig, validate_contract
        critical_model_type = cfg.get("model_type") if isinstance(cfg, dict) else getattr(cfg, "model_type", None)
        validate_contract(
            v2_config, model_cfg, CriticalWindowConfig.from_dict(critical_spec),
            model_type=critical_model_type,
        )
    dataset, sampler = X2RobotDataset.from_config(
        v2_config,
        training_checkpoint=(getattr(ctx, "resume_state", None) or {}).get(
            "training_checkpoint") if ctx is not None else None,
    )
    if critical_spec is not None:
        from .critical_window_sampling import attach_critical_window_processor
        attach_critical_window_processor(
            dataset, v2_config, model_cfg, model_type=critical_model_type
        )
    if _first_frame_memory_enabled(cfg):
        from .first_frame_memory import attach_episode_first_observation_processor
        history_offsets = (
            model_cfg.get("history_offsets", ())
            if isinstance(model_cfg, dict)
            else getattr(model_cfg, "history_offsets", ())
        )
        attach_episode_first_observation_processor(dataset, history_offsets)
    if getattr(dataset, "training_checkpoint_payload", None) \
            and world_size > 1 and rank != 0:
        from x2robot_dataset_v2.streaming.checkpoint_io import (
            read_streaming_checkpoint_identity)
        rank_dir = os.path.join(
            dataset.training_checkpoint_payload, f"rank{rank}")
        if not os.path.isdir(rank_dir):
            raise FileNotFoundError(
                f"Missing per-rank exact streaming payload: {rank_dir}")
        dataset.training_checkpoint_identity = \
            read_streaming_checkpoint_identity(rank_dir)
        dataset.training_checkpoint_payload = rank_dir
    dataset_build_s = time.perf_counter() - dataset_t0
    if rank == 0:
        logger.info(
            "[V2DataTiming] dataset_from_config_s=%.3f config=%s",
            dataset_build_s,
            dcp,
        )
    # --- streaming (dataset_type: streaming): scheduler-made batches ---
    # Batch composition is decided by the scheduler embedded in rank0 (the
    # vga_packing semantics live in the lease client); the DataLoader is only a
    # conveyor: batch_size=None, collate already done on the dataset side.
    # An infinite stream has no natural epoch boundary: steps_per_epoch is for
    # progress display only; verify stops early via debug.max_steps (checked
    # inside the batch loop).
    if sampler is None and isinstance(dataset, torch.utils.data.IterableDataset):
        from x2robot_dataset_v2.streaming.conveyor import StreamingConveyorLoader

        if not streaming_in_order:
            raise ValueError(
                "Exact streaming replay requires streaming_in_order=True; "
                "unordered delivery has no deterministic checkpoint successor"
            )
        if persistent_workers:
            raise ValueError("Exact streaming replay requires persistent_workers=False")
        # `steps_per_epoch: null` in YAML means "default", not int(None)
        steps = int(
            (v2_config.get("dataset", {}).get("streaming", {}) or {}).get(
                "steps_per_epoch"
            )
            or 1000
        )
        # StreamingConveyorLoader owns the paused feeder startup. Its restore
        # must finish before new deals; persistent workers are incompatible.
        dl_kwargs: Dict[str, Any] = dict(
            batch_size=None, num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=False, in_order=True, steps=steps,
            worker_init_fn=_init_data_worker if num_workers > 0 else None,
        )
        if num_workers > 0:
            dl_kwargs["prefetch_factor"] = prefetch_factor

        train_dataloader = StreamingConveyorLoader(dataset, **dl_kwargs)
        if getattr(dataset, "training_checkpoint_payload", None):
            # Construction must not start a post-restore feeder. The Trainer
            # validates model/optimizer/cursor/RNG state before its explicit
            # scheduler + conveyor release.
            train_dataloader.validate_training_checkpoint()
            train_dataloader.conveyor._checkpoint_service = \
                dataset.scheduler_service
            train_dataloader.conveyor._capture_complete = True
        # val: streaming serves train only; val uses a separate indexed
        # config (data.val_dataset_config_path, usually the val manifest the
        # factory split wrote out).  Not built by default — same meaning as the
        # build_val_dataset switch.
        val_dataloader = None
        val_num = 0
        val_dcp = (
            raw_data_cfg.get("val_dataset_config_path")
            if isinstance(cfg, dict)
            else getattr(cfg.data, "val_dataset_config_path", None)
        )
        if val_dcp and build_val_dataset:
            val_dataset, val_sampler = X2RobotDataset.from_config(
                val_dcp, split="val", is_train=False
            )
            val_dataloader = _build_dataloader(
                val_dataset,
                val_sampler,
                num_workers=(
                    raw_data_cfg.get("val_num_workers", 0)
                    if isinstance(cfg, dict) else cfg.data.val_num_workers
                ),
                prefetch_factor=prefetch_factor,
                pin_memory=pin_memory,
                persistent_workers=False,
                in_order=True,
                generator=torch.Generator().manual_seed(10235),
            )
            val_num = len(val_dataloader)
            if rank == 0:
                logger.info(
                    "[V2DataTiming] streaming+indexed val: " "%d batches from %s",
                    val_num,
                    val_dcp,
                )
        wrapper = _V2DatasetWrapper(
            dataset,
            train_dataloader,
            steps,
            train_sampler=None,
            val_dataloader=val_dataloader,
            val_num=val_num,
            effective_data_config=effective_data_config,
        )
        if rank == 0:
            logger.info(
                "[V2DataTiming] streaming conveyor dataloader: "
                "workers=%d steps_per_epoch=%d in_order=%s",
                num_workers,
                steps,
                streaming_in_order,
            )
        return wrapper, train_dataloader, steps
    resume_state = getattr(ctx, "resume_state", None) if ctx is not None else None
    sampler_state_path = (resume_state or {}).get("sampler_state_path")
    if sampler_state_path and hasattr(sampler, "load_state_dict"):
        sampler_state_t0 = time.perf_counter()
        sampler.load_state_dict(torch.load(sampler_state_path, map_location="cpu"))
        if rank == 0:
            logger.info(
                "[V2DataTiming] sampler_state_load_s=%.3f path=%s",
                time.perf_counter() - sampler_state_t0,
                sampler_state_path,
            )
    dataloader_t0 = time.perf_counter()
    train_dataloader = _build_dataloader(
        dataset,
        sampler,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        in_order=in_order,
    )
    train_num = len(train_dataloader)
    train_dataloader_build_s = time.perf_counter() - dataloader_t0
    if rank == 0:
        logger.info(
            "[V2DataTiming] train_dataloader_build_s=%.3f train_batches=%d",
            train_dataloader_build_s,
            train_num,
        )

    val_dataloader = None
    val_num = 0
    val_build_s = 0.0
    if build_val_dataset:
        val_t0 = time.perf_counter()
        try:

            def _make_val_config():
                vc = copy.deepcopy(v2_config)
                if _epilogue_needs_tokenizer_injection(vc):
                    val_processor, val_tokenizer = _require_trainer_tokenizer_context(
                        ctx
                    )
                    _inject_tokenizer_instances(
                        vc,
                        action_tokenizer=_resolve_epilogue_action_tokenizer(ctx),
                        hf_processor=val_processor,
                        tokenizer=val_tokenizer,
                    )
                # VGA validation generates video per batch and takes
                # num_frames from the batch itself (vga_val), so a packed
                # multi-event val batch drives a budget-sized (e.g. 800f)
                # video generation that overruns inference index tables.
                # Validation always consumes single events.
                val_sampler_cfg = vc.get("dataset", {}).get("sampler")
                if (
                    isinstance(val_sampler_cfg, dict)
                    and val_sampler_cfg.get("type") == "vga_packing"
                ):
                    val_sampler_cfg["batch_size"] = 1
                    val_sampler_cfg["segment_pack_budget_frames"] = 0
                    val_sampler_cfg["max_segments_per_sample"] = 1
                    # _configure_v2_packing_epilogue stamped the TRAIN packing
                    # values into epilogue.params before this deepcopy; drop
                    # the contract keys so the v2-side check re-syncs them
                    # from the val sampler instead of raising a conflict.
                    val_epilogue_params = (
                        vc.get("dataset", {})
                        .get("processors", {})
                        .get("epilogue", {})
                        .get("params")
                    )
                    if isinstance(val_epilogue_params, dict):
                        for key in (
                            "segment_pack_budget_frames",
                            "max_segments_per_sample",
                            "consecutive_event_sampling",
                        ):
                            val_epilogue_params.pop(key, None)
                return vc

            def _val_manifest_missing(vc):
                """True when open_manifest_only points at a val manifest that
                doesn't exist on disk — opening it would block for the full
                manifest_wait_timeout_s (default 30 min) before dying."""
                try:
                    from x2robot_dataset_v2.samplers.shared_episode_catalog_config import (  # noqa: E501
                        SharedEpisodeCatalogConfig,
                    )
                except ImportError:
                    return False
                catalog_cfg = SharedEpisodeCatalogConfig.from_dataset_cfg(
                    vc.get("dataset", {})
                )
                if not (catalog_cfg.enabled and catalog_cfg.open_manifest_only):
                    return False
                # Mirror from_config's resolution: it receives this dict, so
                # path-derived namespaces resolve the same way here.
                manifest_path = (
                    catalog_cfg.manifest_path
                    or catalog_cfg.default_manifest_path(vc, "val")
                )
                return bool(manifest_path) and not os.path.exists(manifest_path)

            val_config = _make_val_config()
            if _val_manifest_missing(val_config):
                logger.warning(
                    "Shared catalog val manifest not found; building val "
                    "dataset without shared_episode_catalog."
                )
                val_dataset_cfg = val_config.get("dataset")
                if isinstance(val_dataset_cfg, dict):
                    val_dataset_cfg.pop("shared_episode_catalog", None)
            try:
                val_dataset, val_sampler = X2RobotDataset.from_config(
                    val_config,
                    split="val",
                    is_train=False,
                )
            except ValueError as e:
                if "manifest split mismatch" not in str(e):
                    raise
                # A pinned shared-catalog manifest only covers the train
                # split (catalog exports are per-split). Rebuild val without
                # the shared catalog rather than silently skipping
                # validation.
                logger.warning(
                    "Shared catalog manifest is train-split; rebuilding val "
                    "dataset without shared_episode_catalog: %s",
                    e,
                )
                val_config = _make_val_config()
                val_dataset_cfg = val_config.get("dataset")
                if isinstance(val_dataset_cfg, dict):
                    val_dataset_cfg.pop("shared_episode_catalog", None)
                val_dataset, val_sampler = X2RobotDataset.from_config(
                    val_config,
                    split="val",
                    is_train=False,
                )
            if len(val_dataset) > 0:
                val_dataloader = _build_dataloader(
                    val_dataset,
                    val_sampler,
                    num_workers=num_workers,
                    prefetch_factor=prefetch_factor,
                    pin_memory=pin_memory,
                    persistent_workers=persistent_workers,
                    in_order=in_order,
                )
                val_num = len(val_dataloader)
            else:
                # Empty val split — drop refs so any file handles / mmap are
                # released promptly instead of waiting for GC.
                del val_dataset, val_sampler
        except (ValueError, KeyError, FileNotFoundError) as e:
            # Missing / malformed val split is expected when the YAML only
            # declares train sources. Anything else propagates.
            logger.warning("No val split available: %s", e, exc_info=True)
        val_build_s = time.perf_counter() - val_t0
        if rank == 0:
            logger.info(
                "[V2DataTiming] val_build_s=%.3f val_batches=%d",
                val_build_s,
                val_num,
            )
    else:
        logger.info("Skipping x2robot_v2 val dataset build (build_val_dataset=False)")

    if rank == 0:
        logger.info(
            "\n%s\nV2 Data Loading Configuration:\n"
            "  RANK: %d\n  WORLD SIZE: %d\n"
            "  MODEL BATCH SIZE PER DEVICE: %d\n"
            "  EVENTS PER DATASET BATCH: %d\n"
            "  GLOBAL MODEL BATCH SIZE: %d\n  PACKING: %s\n"
            "  TRAIN BATCHES: %d\n  VAL BATCHES: %d\n"
            "  NUM WORKERS: %d\n  PREFETCH FACTOR: %d\n"
            "  PIN MEMORY: %s\n  PERSISTENT WORKERS: %s\n  IN ORDER: %s\n"
            "  BUILD VAL DATASET: %s\n  DATASET CONFIG: %s\n%s",
            "=" * 50,
            rank,
            world_size,
            model_batch_size,
            events_per_batch,
            model_batch_size * world_size,
            packing_enabled,
            train_num,
            val_num,
            num_workers,
            prefetch_factor,
            pin_memory,
            persistent_workers if persistent_workers is not None else num_workers > 0,
            in_order,
            build_val_dataset,
            dcp,
            "=" * 50,
        )
        logger.info(
            "[V2DataTiming] total_s=%.3f dataset_s=%.3f train_loader_s=%.3f "
            "val_s=%.3f",
            time.perf_counter() - total_t0,
            dataset_build_s,
            train_dataloader_build_s,
            val_build_s,
        )

    wrapper = _V2DatasetWrapper(
        dataset,
        train_dataloader,
        train_num,
        train_sampler=sampler,
        val_dataloader=val_dataloader,
        val_num=val_num,
        effective_data_config=effective_data_config,
    )
    if isinstance(resume_state, dict) and resume_state.get("dataset_state") is not None:
        wrapper.load_dataset_state_dict(resume_state["dataset_state"])
    return wrapper, train_dataloader, train_num


def build(cfg, ctx):
    """Backend Protocol entry — returns a ``DataBundle``."""
    from wall_x.data._bundle import DataBundle

    wrapper, train_dataloader, train_num = load_x2robot_v2(cfg, ctx=ctx)
    return DataBundle(
        dataset=wrapper,
        train_loader=train_dataloader,
        val_loader=wrapper.get_val_dataloader(),
        train_iters=train_num,
        val_iters=wrapper.global_val_iters.value,
        set_epoch=wrapper.set_epoch,
    )


def build_vga_train_data(cfg, rank, world_size, logger=None):
    """VGA(wan) op dispatched via ``data_backend().build_vga_train_data``."""
    wrapper, train_dataloader, train_num = load_x2robot_v2(
        cfg, ctx=None, rank=rank, world_size=world_size
    )
    if rank == 0 and logger is not None:
        dcp = _dataset_config_path(cfg)
        logger.info(
            "\n%s\n[x2robot_v2->VGA] Data Loading:\n"
            "✦ dataset_config: %s\n"
            "✦ world_size: %s\n"
            "✦ BATCHES PER RANK PER EPOCH (train_num): %s\n%s",
            "=" * 50,
            dcp,
            world_size,
            train_num,
            "=" * 50,
        )

    return wrapper, train_dataloader, train_num
