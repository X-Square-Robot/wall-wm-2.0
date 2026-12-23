"""Checkpoint save/load helpers for distributed training."""

from __future__ import annotations

import gc
import json
import logging
import os
import random
import re
import shutil
import time
from contextlib import contextmanager
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import yaml
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.nn.parallel import DistributedDataParallel as DDP

from wall_x.trainer.optimizer.dmuon import is_dmuon_model


def _packed_checkpoint_layout(model):
    """Load VGA layout conversion only for models with packed QKV projections."""
    return any(
        name.endswith(".self_attn.qkv.weight")
        for name, _ in model.named_parameters()
    )


def _strip_compiled_orig_mod_keys(state_dict):
    r"""Remove torch.compile's `_orig_mod` wrapper from checkpoint FQNs.

    Compiling a block module (VAP ``compile_blocks``) changes every parameter
    FQN under it to ``...\._orig_mod.param``.  The compile artifact is not
    part of the model identity, and a resume may build the eager module first,
    so save and load canonicalize it away.  Refuse an ambiguous collision
    instead of silently overwriting either value.
    """
    canonical = {}
    for key, value in state_dict.items():
        stripped = key.replace("._orig_mod.", ".")
        if stripped in canonical:
            raise ValueError(
                f"Duplicate checkpoint key after removing _orig_mod: {stripped}"
            )
        canonical[stripped] = value
    return canonical


def _strip_compiled_orig_mod_optimizer(state_dict):
    """Canonicalize the FQN sections of a DMuon optimizer state dict."""
    if not isinstance(state_dict, dict):
        return state_dict
    for section in ("fsdp", "dedicated", "dedicated_adamw"):
        value = state_dict.get(section)
        if isinstance(value, dict):
            state_dict[section] = _strip_compiled_orig_mod_keys(value)
    return state_dict


def _unpack_checkpoint_state(state_dict, model):
    if _packed_checkpoint_layout(model):
        from wall_x.model.vga.checkpoint_layout import unpack_state_dict

        return unpack_state_dict(state_dict, model)
    return state_dict


_module_logger = logging.getLogger(__name__)


def _noop_log(_msg: str, **_kw) -> None:
    pass


def _log(log_fn: Callable, message: str, *, level: int = logging.INFO) -> None:
    if level >= logging.WARNING:
        # log_fn callables (rank0 info/print wrappers) flatten the record level;
        # serious messages (cold-started optimizer, dropped state) must also go
        # out as real WARNING records so level-based filters/alerting see them.
        _module_logger.log(level, message)
    prefix = "WARNING: " if level >= logging.WARNING else ""
    log_fn(f"{prefix}{message}")


def _dict_section(config: dict, key: str) -> dict:
    section = config.get(key, {})
    return section if isinstance(section, dict) else {}


# ----------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------


def _is_fsdp2_model(model: torch.nn.Module) -> bool:
    """Detect FSDP2 independently of the current sharded/unsharded state.

    A no-grad preview can leave ordinary full parameters exposed. Their
    type is not a stable discriminator; fully_shard's FSDPModule mixin is.
    Check descendants too: containers need not themselves be fully_shard'ed.
    """
    if isinstance(model, DDP):
        return False
    from torch.distributed.fsdp import FSDPModule

    if any(isinstance(module, FSDPModule) for module in model.modules()):
        return True
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    for p in model.parameters():
        if isinstance(p, DTensor):
            return True
    return False


def _detect_legacy_fsdp1_format(checkpoint_path: str) -> bool:
    """True when the ckpt directory looks like a pre-migration FSDP1 save.

    Legacy: ``model.safetensors`` is present (rank-0 full state), but
    optimizer state lives in per-rank ``optimizer_rank{N}.pt`` files
    instead of a single ``optimizer.pt``. After the FSDP1 → FSDP2
    migration we cannot reshard those flat_param-keyed optim files into
    the new DTensor layout, so the legacy loader cold-starts the
    optimizer and warns.
    """
    if not os.path.isdir(checkpoint_path):
        return False
    if os.path.exists(os.path.join(checkpoint_path, "optimizer.pt")):
        return False
    try:
        return any(
            f.startswith("optimizer_rank") and f.endswith(".pt")
            for f in os.listdir(checkpoint_path)
        )
    except OSError:
        return False


# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------
# Checkpoint directory creation. Every rank used to call
# ``os.makedirs(ckpt_path, exist_ok=True)`` at the same instant. On a network
# filesystem (CPFS) a node can get EEXIST from mkdir -- another node created the
# directory a moment earlier -- while its own client cache does not show the
# directory yet. ``os.makedirs`` only swallows that error when
# ``os.path.isdir`` is true, so it re-raises FileExistsError; a write into the
# not-yet-visible directory fails the same way ("Parent directory ... does not
# exist"). A multi-node save observed this failure before any rank wrote its
# first file. Rank 0 now creates the directory and every other rank waits until the
# directory is visible from its own node before it writes. No collective is
# used, so a caller that saves from a subset of ranks cannot deadlock: after
# WALLX_CKPT_DIR_WAIT_S (default 120) a waiting rank creates the directory
# itself, with the same retry.
_CKPT_DIR_WAIT_ENV = "WALLX_CKPT_DIR_WAIT_S"
_CKPT_DIR_POLL_S = 0.2


def _dir_visible(path: str) -> bool:
    """True when *path* is a directory in THIS node's view of the filesystem.

    Listing the parent first makes network-filesystem clients drop a cached
    negative lookup of a directory that another node has just created.
    """
    try:
        with os.scandir(os.path.dirname(os.path.abspath(path))) as entries:
            for _ in entries:
                break
    except OSError:
        pass
    return os.path.isdir(path)


def _makedirs_tolerant(path: str, *, attempts: int = 50) -> None:
    """``os.makedirs(exist_ok=True)`` that survives the cross-node mkdir race."""
    last_error: Optional[OSError] = None
    for _ in range(attempts):
        try:
            os.makedirs(path, exist_ok=True)
        except (FileExistsError, FileNotFoundError) as e:
            # Lost the race to another node and its directory is not visible
            # here yet. Any other OSError (EACCES, EROFS, ENOSPC) is real, and
            # so is a regular file sitting at the path (a stale negative cache
            # keeps isfile False, so this only fires for a genuine blocker).
            if os.path.isfile(path):
                raise
            last_error = e
        if _dir_visible(path):
            return
        time.sleep(_CKPT_DIR_POLL_S)
    raise OSError(
        f"checkpoint directory {path} did not become visible on this node "
        f"after {attempts} attempts (last error: {last_error!r})"
    )


def _ensure_checkpoint_dir(ckpt_path: str, *, is_main: bool, log_fn: Callable) -> None:
    """Create *ckpt_path* on rank 0 first; other ranks wait until they see it."""
    distributed = dist.is_available() and dist.is_initialized()
    if is_main or not distributed:
        _makedirs_tolerant(ckpt_path)
        return
    wait_s = float(os.environ.get(_CKPT_DIR_WAIT_ENV, "120"))
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if _dir_visible(ckpt_path):
            return
        time.sleep(_CKPT_DIR_POLL_S)
    _log(
        log_fn,
        f"[Checkpoint] {ckpt_path} not visible on rank {dist.get_rank()} after "
        f"{wait_s:.0f}s; creating it from this rank.",
        level=logging.WARNING,
    )
    _makedirs_tolerant(ckpt_path)




def _write_checkpoint_config(config: dict, ckpt_path: str) -> None:
    """Persist the effective training config next to the checkpoint weights.

    ``sort_keys=False`` keeps tensor-layout mappings (task.dof_config /
    agent_pos_config) in insertion order: with yaml's default alphabetical
    sorting a bare virtual-tail key like ``action_padding`` moves to the
    head of the mapping, and every consumer that slices model tensors by
    this key order (harrix e2e_infer / serving) then reads a width-shifted
    layout. ``save_config()`` and the harrix exporter already write with
    ``sort_keys=False`` for the same reason.
    """
    with open(os.path.join(ckpt_path, "config.yml"), "w") as f:
        # safe_dump (no !!python/* tags) so the saved config loads with a plain
        # yaml.safe_load; sanitize first to coerce tuples/objects to safe types.
        from wall_x.config.loader import _sanitize_for_yaml

        yaml.safe_dump(
            _sanitize_for_yaml(config),
            f,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )


def save_checkpoint(
    *,
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    config: dict,
    rank: int,
    is_main: bool,
    epoch: int,
    global_step: int,
    seed: int,
    seed_across_ranks: str = "same",
    normalizer_action,
    normalizer_propri,
    dataset=None,
    grad_scaler=None,
    log_fn: Optional[Callable] = None,
    frozen_prefixes: Optional[Tuple[str, ...]] = None,
    ema_shadow: Optional[dict] = None,
    epoch_complete: Optional[bool] = None,
    save_trainable_only: bool = False,
) -> None:
    """Save model + optimizer + scheduler + metadata at *ckpt_path*.

    ``frozen_prefixes``: when set, model state-dict keys starting with any
    of these prefixes are excluded from the saved file. This is used for
    frozen-by-design submodules that should not be duplicated in every
    checkpoint. Loaders already use ``strict=False``.

    ``save_trainable_only``: FSDP2 only; leaves out the frozen parameters.
    The DMuon and DDP paths ignore it.
    """
    log_fn = log_fn or _noop_log
    # Rank 0 creates the directory, the other ranks wait until they can see it.
    # Replaces a plain FileExistsError guard for the
    # same stale-client-cache failure (see _ensure_checkpoint_dir; _ensure_dir_visible below
    # solved the same race with a poll on every rank and is kept for its callers).
    _ensure_checkpoint_dir(ckpt_path, is_main=is_main, log_fn=log_fn)

    if is_main:
        _save_training_checkpoint_metadata(
            ckpt_path=ckpt_path,
            config=config,
            epoch=epoch,
            global_step=global_step,
            epoch_complete=epoch_complete,
            seed=seed,
            seed_across_ranks=seed_across_ranks,
            world_size=_world_size_for_metadata(),
            normalizer_action=normalizer_action,
            normalizer_propri=normalizer_propri,
            grad_scaler=grad_scaler,
            log_fn=log_fn,
        )
    _save_rank_rng_state(ckpt_path, rank, write_legacy=is_main)

    if is_dmuon_model(model):
        _save_dmuon_state_dict(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            is_main=is_main,
            log_fn=log_fn,
            frozen_prefixes=frozen_prefixes,
        )
    elif _is_fsdp2_model(model):
        _save_fsdp2_full_state_dict(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            is_main=is_main,
            log_fn=log_fn,
            frozen_prefixes=frozen_prefixes,
            ema_shadow=ema_shadow,
            save_trainable_only=save_trainable_only,
        )
    else:
        # DDP or unwrapped (fallback).
        _save_ddp_state_dict(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            is_main=is_main,
            log_fn=log_fn,
            frozen_prefixes=frozen_prefixes,
        )

    # Per-rank dataset state (only when saving mid-epoch, step != 0).
    if dataset is not None and global_step != 0:
        _save_dataset_state(
            ckpt_path=ckpt_path, dataset=dataset, rank=rank, log_fn=log_fn
        )


def _streaming_loader(dataset, train_dataloader):
    if hasattr(dataset, "get_train_dataloader"):
        loader = dataset.get_train_dataloader()
    else:
        loader = train_dataloader
    if hasattr(loader, "capture_training_checkpoint_for_save"):
        return loader
    # Some training adapters retain the original loader on their data bundle.
    bundle = getattr(dataset, "last_data_bundle", None)
    loader = getattr(bundle, "train_loader", None)
    return loader if hasattr(loader, "capture_training_checkpoint_for_save") else None


def _publish_streaming_checkpoint(path: str, *, component_names=None) -> None:
    from x2robot_dataset_v2.streaming.checkpoint_io import publish_training_checkpoint
    publish_training_checkpoint(path, component_names=component_names)
    directory_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _publish_checkpoint_directory(stage: str, path: str) -> None:
    """Atomically expose a completed checkpoint and sync its parent entry."""
    if os.path.lexists(path):
        raise FileExistsError(f"Checkpoint already exists: {path}")
    try:
        os.replace(stage, path)
    except BaseException:
        # A completed marker inside an unpublished staging directory must not
        # authorize explicit resume from that directory. Keep all other files.
        from x2robot_dataset_v2.streaming.checkpoint_io import TRAINING_COMPLETE
        try:
            os.unlink(os.path.join(stage, TRAINING_COMPLETE))
        except FileNotFoundError:
            pass
        raise
    directory = os.path.dirname(os.path.abspath(path))
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def preflight_streaming_checkpoint_restore(
    *, checkpoint_path, restore_dataset_state, world_size,
) -> None:
    """Validate an exact checkpoint before mutating model, optimizer or RNG."""
    if not restore_dataset_state:
        return
    streaming = os.path.join(checkpoint_path, "streaming")
    if not os.path.lexists(streaming):
        return
    if not os.path.isdir(streaming) or os.path.islink(streaming):
        raise ValueError("The exact streaming checkpoint must be a real directory")
    # A missing manifest or completion marker is damage, not permission to
    # silently resume with different data ordering and scheduler state.
    resolve_streaming_checkpoint_path(
        checkpoint_path=checkpoint_path, restore_dataset_state=True,
        world_size=world_size)


def _save_training_checkpoint_metadata(
    *,
    ckpt_path: str,
    config: dict,
    epoch: int,
    global_step: int,
    epoch_complete: Optional[bool] = None,
    seed: int,
    seed_across_ranks: str = "same",
    world_size: int,
    normalizer_action,
    normalizer_propri,
    grad_scaler=None,
    log_fn: Callable,
) -> None:
    torch.save(
        {"seed": seed, "seed_across_ranks": seed_across_ranks},
        os.path.join(ckpt_path, "seed.pth"),
    )
    progress = {"global_step": global_step}
    if epoch_complete is not None:
        progress.update(progress_version=2, completed_optimizer_steps=global_step,
                        next_global_step=global_step, epoch_complete=epoch_complete)
    torch.save(progress, os.path.join(ckpt_path, "global_step.pth"))
    torch.save({"current_epoch": epoch}, os.path.join(ckpt_path, "current_epoch.pth"))

    # world_size: public metadata, used at resume to detect reshard.
    # Written unconditionally (previously sharded-mode only).
    torch.save({"world_size": world_size}, os.path.join(ckpt_path, "world_size.pth"))

    # GradScaler state (fp16 AMP only).
    if grad_scaler is not None:
        torch.save(grad_scaler.state_dict(), os.path.join(ckpt_path, "grad_scaler.pt"))

    _write_checkpoint_config(config, ckpt_path)

    model_cfg = _dict_section(config, "model")
    data_cfg = _dict_section(config, "data")

    # Copy processor files to checkpoint directory.
    processor_dir = model_cfg.get("processor_path") or config.get("processor_path")
    if processor_dir is None:
        # Backward compatibility: fall back to pretrained_qwen_vl_path.
        processor_dir = config.get("pretrained_qwen_vl_path")
        if processor_dir is not None:
            _log(
                log_fn,
                "'pretrained_qwen_vl_path' is deprecated for processor "
                "file copying, please use 'processor_path' instead.",
                level=logging.WARNING,
            )

    if processor_dir is not None:
        for filename in (
            "preprocessor_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
            "special_tokens_map.json",
            "vocab.json",
        ):
            src = os.path.join(processor_dir, filename)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(ckpt_path, filename))

    act_config_path = model_cfg.get("config_path") or config.get(
        "qwen_vl_act_config_path"
    )
    if act_config_path is not None:
        if os.path.exists(act_config_path):
            shutil.copy(act_config_path, os.path.join(ckpt_path, "config.json"))
            log_fn(f"[Checkpoint] Copied act config to {ckpt_path}/config.json")
        else:
            log_fn(f"[Checkpoint] WARNING: {act_config_path} not found, skipping.")

    norm_stats_path = data_cfg.get("norm_stats_path") or config.get("norm_stats_path")
    if norm_stats_path is not None:
        if os.path.exists(norm_stats_path):
            shutil.copy(norm_stats_path, os.path.join(ckpt_path, "norm_stats.json"))
            log_fn(f"[Checkpoint] Copied norm stats to {ckpt_path}/norm_stats.json")
        elif (data_cfg.get("dataset_type") or config.get("dataset_type")) == "lerobot":
            log_fn(f"[Checkpoint] WARNING: {norm_stats_path} not found, skipping.")

    # mot_enabled configs with no custom stats leave both normalizers unset
    # (see fsdp_trainer.py's normalizer construction) -- skip rather than
    # crash on `.state_dict()`, but say so, so an absent normalizer is a
    # visible, intentional fact about the checkpoint, not a silent gap.
    if normalizer_action is not None:
        torch.save(
            normalizer_action.state_dict(),
            os.path.join(ckpt_path, "normalizer_action.pth"),
        )
    else:
        log_fn(
            "[Checkpoint] normalizer_action is None; skipping normalizer_action.pth."
        )

    if normalizer_propri is not None:
        torch.save(
            normalizer_propri.state_dict(),
            os.path.join(ckpt_path, "normalizer_propri.pth"),
        )
    else:
        log_fn(
            "[Checkpoint] normalizer_propri is None; skipping normalizer_propri.pth."
        )

    _save_mot_chunk_relative_stats(ckpt_path, model_cfg, data_cfg, log_fn)


def _save_mot_chunk_relative_stats(
    ckpt_path: str, model_cfg: dict, data_cfg: dict, log_fn: Callable
) -> None:
    """MoT's chunk-relative action target / chunk-start proprio conditioning
    statistics are a DIFFERENT quantity than ``normalizer_action``/
    ``normalizer_propri`` above -- those are a ``dof_config``-keyed
    ``Normalizer`` the non-MoT action representation reads;
    ``fsdp_trainer.py``'s ``load_normalizer`` leaves them ``None`` for
    ``mot_enabled=True`` configs with no custom stats path precisely because
    MoT's data pipeline never reads them (see that method's own comment).
    What MoT actually normalizes with lives in the DATA yml's own
    ``processors.action.params.chunk_relative_targets`` block
    (``x2robot_dataset_v2.processors.action.
    chunk_relative_ee20_action_processor.ChunkRelativeEE20ActionProcessor``),
    resolved PER ROW from that row's own ``episode.episode_type`` -- for
    mixed-embodiment training this can be more than one ``(dataset_type,
    mean, std)`` pair, not a single global one.

    Re-reads ``data.dataset_config_path`` directly (independent of any live
    dataset/worker instance) and embeds, per declared ``dataset_type``, the
    RESOLVED ``(mean, std)`` -- i.e. exactly the numbers
    ``ChunkRelativeEE20ActionProcessor._get_chunk_relative_action_stats``
    itself computes and caches, not the raw stats file plus a label saying
    how to process it. When ``rotation_normalization ==
    identity_centered_scalar`` the processor applies
    ``chunk_relative_action.apply_identity_centered_rotation_convention``
    to the loaded ``(mean, std)`` before using it; calling the SAME two
    functions the processor calls (``load_chunk_relative_action_stats`` +
    ``apply_identity_centered_rotation_convention``, both imported below)
    keeps exactly one implementation of that transform, on the data side.
    The resolved numbers are written to
    ``mot_chunk_relative_resolved_stats.json`` (flat 20-wide ``mean``/
    ``std`` vectors per ``dataset_type``, ``CHUNK_RELATIVE_PREDICT_KEYS`` /
    ``ABS_PROPRIO_OBS_KEYS`` order); a consumer needs no notion of rotation
    conventions to use it -- just ``x * std + mean``.

    The raw stats files are deliberately NOT copied into the checkpoint:
    a raw copy sitting alongside the resolved numbers would be a second
    source of truth that can silently disagree (a reader denormalizing
    with the untransformed numbers). ``_provenance`` inside the resolved
    file records the ORIGINAL stats file paths (for audit only, not re-read
    by any loader) plus the ``rotation_normalization`` label.

    The fail-closed convention check (``load_chunk_relative_action_stats``
    cross-checking the declared ``rotation_normalization`` against the
    stats file's own ``_provenance.rotation_normalization``) catches a
    statistics file recomputed under one convention and declared as
    another AT TRAINING TIME, before any weights are spent."""
    if not model_cfg.get("mot_enabled", False):
        return
    if not data_cfg.get("mot_chunk_relative_action", False):
        return

    dataset_config_path = data_cfg.get("dataset_config_path")
    if not dataset_config_path or not os.path.exists(dataset_config_path):
        log_fn(
            "[Checkpoint] WARNING: model.mot_enabled and data."
            "mot_chunk_relative_action are set but data.dataset_config_path="
            f"{dataset_config_path!r} does not exist; skipping MoT "
            "chunk-relative stats embedding."
        )
        return
    with open(dataset_config_path) as f:
        dataset_yaml = yaml.safe_load(f) or {}
    dataset_section = dataset_yaml.get("dataset") or {}
    if dataset_section.get("sources_include"):
        # Pretraining recipes list their topics in `sources_include` files
        # (one per domain) instead of inline `sources`; expand them exactly
        # as X2RobotDataset.from_config does so every fed episode_type (and
        # gripper variant) is embedded, not silently skipped.
        from x2robot_dataset_v2.datasets.x2robot_dataset import (
            _resolve_sources_include,
        )

        dataset_section = _resolve_sources_include(
            dataset_section, os.path.dirname(os.path.abspath(dataset_config_path))
        )
    action_cfg = (dataset_section.get("processors") or {}).get("action") or {}
    if action_cfg.get("type") not in ("ee20chunkrel", "mixed_ee20chunkrel"):
        log_fn(
            "[Checkpoint] WARNING: data.mot_chunk_relative_action=True but "
            f"{dataset_config_path}'s processors.action.type is "
            f"{action_cfg.get('type')!r}, not 'ee20chunkrel'; the running "
            "dataset could not have produced mot_chunk_relative_action "
            "either -- skipping MoT chunk-relative stats embedding."
        )
        return
    targets = (action_cfg.get("params") or {}).get("chunk_relative_targets")
    if not targets:
        log_fn(
            "[Checkpoint] WARNING: data.mot_chunk_relative_action=True but "
            f"{dataset_config_path}'s processors.action.params."
            "chunk_relative_targets is unset; skipping MoT chunk-relative "
            "stats embedding."
        )
        return

    chunk_size = int(targets["chunk_size"])
    action_stats_path = str(targets["action_stats_path"])
    proprio_stats_path = str(targets["proprio_stats_path"])
    from x2robot_dataset_v2.processors.action.master_follower import (
        master_follower_contract,
    )

    stream_contract = master_follower_contract(
        (action_cfg.get("params") or {}).get("master_follower")
    )

    # The action TARGET's space (ChunkRelativeEE20ActionProcessor's own
    # `target_space`, default chunk_relative) must be the one the model was
    # configured for -- validate_mot_action_layout_dims already refused a
    # disagreement at startup; re-checked here because THIS file is what a
    # consumer reads, and a label that disagrees with the weights would be
    # the worst kind of silent error.
    target_space = str(targets.get("target_space", "chunk_relative"))
    model_target_space = str(model_cfg.get("mot_action_target_space", "chunk_relative"))
    if target_space != model_target_space:
        raise ValueError(
            "[Checkpoint] model.mot_action_target_space="
            f"{model_target_space!r} disagrees with {dataset_config_path}'s "
            f"chunk_relative_targets.target_space={target_space!r}; refusing "
            "to embed statistics labelled for a space the model was not "
            "trained in."
        )

    # Every dataset_type this recipe's sources actually declare (mixed-
    # embodiment training uses more than one) -- so inference can resolve
    # the same per-row stats training did, not just one. episode_type
    # follows x2robot_dataset_v2's own DataSource.from_config precedence
    # (samplers/data_source.py's _INHERIT_KEYS): globals < dataset-level <
    # source-level < per-path -- this recipe's own yml only sets it
    # per-path, but a source/dataset/globals-level default is a legal,
    # narrower declaration and must resolve the same way here.
    globals_default = (dataset_section.get("globals") or {}).get("episode_type")
    dataset_default = dataset_section.get("episode_type", globals_default)
    dataset_types = set()
    # (episode_type, end_effector_type) pairs: a per-topic end_effector_type
    # is a gripper hardware variant whose stats live under
    # stats[episode_type][end_effector_type] (v2 contract) -- embedded as
    # "<episode_type>/<end_effector_type>" when the file carries the entry.
    variant_pairs = set()
    for source in dataset_section.get("sources") or []:
        source_default = source.get("episode_type", dataset_default)
        source_supervised = source.get("action_supervised", dataset_section.get("action_supervised", True))
        source_eet = source.get("end_effector_type")
        paths = source.get("paths") or []
        if not paths and source_default and source_supervised:
            dataset_types.add(source_default)
            if source_eet:
                variant_pairs.add((source_default, str(source_eet)))
        for path_entry in paths:
            if not (path_entry or {}).get("action_supervised", source_supervised):
                continue
            episode_type = (path_entry or {}).get("episode_type", source_default)
            eet = (path_entry or {}).get("end_effector_type", source_eet)
            if episode_type:
                dataset_types.add(episode_type)
                if eet:
                    variant_pairs.add((episode_type, str(eet)))
    dataset_types = sorted(dataset_types)
    if not dataset_types:
        log_fn(
            f"[Checkpoint] WARNING: no dataset.sources[].episode_type found "
            f"in {dataset_config_path}; skipping MoT chunk-relative stats "
            "embedding."
        )
        return

    from x2robot_dataset_v2.processors.action.chunk_relative_action import (
        ABS_PROPRIO_OBS_KEYS,
        CHUNK_RELATIVE_PREDICT_KEYS,
        ROTATION_NORMALIZATION_IDENTITY_CENTERED,
        ROTATION_NORMALIZATION_ZSCORE,
        apply_identity_centered_rotation_convention,
        load_abs_proprio_zscore_stats,
        load_chunk_relative_action_stats,
        resolve_translation_companding,
        resolve_translation_step_scale,
    )

    # Default "zscore" mirrors ChunkRelativeEE20ActionProcessor's own
    # default. Only governs action_stats_path/mot_chunk_relative_action
    # (the action-TARGET rotation block) -- proprio_stats_path stays plain
    # zscore always, see chunk_relative_action's own module docstring.
    rotation_normalization = targets.get(
        "rotation_normalization", ROTATION_NORMALIZATION_ZSCORE
    )
    # Action-contract facts a consumer MUST invert (harrix vga_mot reads
    # them back from the embedded provenance): the frame the deltas are
    # expressed in and the raw->[0,1] gripper mapping. Defaults = world
    # frame, raw gripper units.
    frame = targets.get("frame", "world")
    normalization = str(targets.get("normalization", "zscore"))
    # The non-linear step the data side applies to the translation deltas
    # BEFORE the (mean, std) one: the model predicts the companded delta,
    # so a consumer that skips the inverse commands the wrong distance
    # (and not by a constant factor). Recorded in both files below;
    # load_chunk_relative_action_stats re-checks it against the stats
    # file's own provenance, so a file computed for a different companding
    # is refused here, at save time.
    translation_companding = resolve_translation_companding(
        targets.get("translation_companding")
    )
    # The raw-metre outlier bound the data side rejects a window on. Recorded
    # because serving needs it too: the companding inverse is a sinh, so a
    # normalized position the model should never emit expands to a distance no
    # arm can travel -- the consumer clamps the decoded delta to this.
    max_delta_m = targets.get("max_delta_m")
    max_delta_m = None if max_delta_m is None else float(max_delta_m)
    if max_delta_m is not None and not max_delta_m > 0:
        raise ValueError(
            f"[Checkpoint] chunk_relative_targets.max_delta_m must be > 0, got {max_delta_m!r}"
        )
    if translation_companding["type"] != "none" and target_space == "absolute":
        raise ValueError(
            "[Checkpoint] chunk_relative_targets.translation_companding="
            f"{translation_companding!r} is a chunk-relative contract but "
            "target_space='absolute'; refusing to embed it."
        )
    # The per-step divisor the data side applies to the translation deltas
    # before companding (mean velocity per step): a consumer that
    # skips the inverse commands 1/(k+1) of the distance at step k.
    translation_step_scale = resolve_translation_step_scale(
        targets.get("translation_step_scale")
    )
    if translation_step_scale["type"] != "none" and target_space == "absolute":
        raise ValueError(
            "[Checkpoint] chunk_relative_targets.translation_step_scale="
            f"{translation_step_scale!r} is a chunk-relative contract but "
            "target_space='absolute'; refusing to embed it."
        )
    gripper_ratio_by_domain = targets.get("gripper_ratio_by_domain")
    if gripper_ratio_by_domain is not None:
        gripper_ratio_by_domain = {
            str(k): [float(v[0]), float(v[1])]
            for k, v in dict(gripper_ratio_by_domain).items()
        }

    # Resolve, per declared dataset_type, EXACTLY the (mean, std) the
    # training processor itself uses -- see this function's own docstring.
    # load_chunk_relative_action_stats fails loud here (at save time, for
    # every declared dataset_type at once) on a (file, chunk_size,
    # dataset_type, rotation_normalization) combination the training
    # dataset itself could not have resolved, exactly as it would at the
    # first training row -- this IS the fail-closed convention check.
    resolved_stats: Dict[str, Dict[str, list]] = {}
    with open(action_stats_path) as _f:
        _action_stats_raw = json.load(_f)
    # Does the stats asset put EVERY domain on one physical scale? Then the
    # embedded action-TARGET statistics are a domain-independent constant, and a
    # consumer may serve this checkpoint on a robot whose dataset_type it does not
    # embed (harrix's normalizer re-derives the claim from the numbers before it
    # acts on it -- this flag only says the asset was built to make it true).
    shared_scale = bool(
        (_action_stats_raw.get("_provenance") or {}).get("shared_scale", False)
    )
    resolve_jobs = [(dt, None) for dt in dataset_types]
    for dt, eet in sorted(variant_pairs):
        if isinstance((_action_stats_raw.get(dt) or {}).get(eet), dict):
            resolve_jobs.append((dt, eet))
    embedded_types = []
    for dataset_type, eet in resolve_jobs:
        proprio_mean, proprio_std = load_abs_proprio_zscore_stats(
            proprio_stats_path,
            dataset_type=dataset_type,
            end_effector_type=eet,
            normalization=normalization,
        )
        if target_space == "absolute":
            # The absolute target is z-scored with the SAME absolute-state
            # statistics as the chunk-start proprio (the processor's own
            # absolute branch) -- so action_mean/std below ARE those
            # numbers, and a consumer's `x * std + mean` yields the pose.
            action_mean, action_std = proprio_mean, proprio_std
        else:
            action_mean, action_std = load_chunk_relative_action_stats(
                action_stats_path,
                master_follower=stream_contract,
                chunk_size=chunk_size,
                dataset_type=dataset_type,
                rotation_normalization=rotation_normalization,
                frame=frame,
                end_effector_type=eet,
                normalization=normalization,
                translation_companding=translation_companding,
                translation_step_scale=translation_step_scale,
            )
            if rotation_normalization == ROTATION_NORMALIZATION_IDENTITY_CENTERED:
                # Same usage-time transform ChunkRelativeEE20ActionProcessor.
                # _get_chunk_relative_action_stats applies at cache-population
                # time -- reused, not reimplemented, so there is exactly one
                # place this convention's math lives.
                action_mean, action_std = apply_identity_centered_rotation_convention(
                    action_mean, action_std
                )
        key = dataset_type if eet is None else f"{dataset_type}/{eet}"
        embedded_types.append(key)
        resolved_stats[key] = {
            "action_mean": action_mean.tolist(),
            "action_std": action_std.tolist(),
            "proprio_mean": proprio_mean.tolist(),
            "proprio_std": proprio_std.tolist(),
        }
    dataset_types = embedded_types

    resolved_stats_filename = "mot_chunk_relative_resolved_stats.json"
    with open(os.path.join(ckpt_path, resolved_stats_filename), "w") as f:
        json.dump(
            {
                **resolved_stats,
                "_provenance": {
                    "chunk_size": chunk_size,
                    "rotation_normalization": rotation_normalization,
                    # The target's space and, accordingly, the layout its
                    # action_mean/std are in: the *_relative delta keys
                    # for chunk_relative, the absolute keys for absolute.
                    "target_space": target_space,
                    "target_stream": "master" if stream_contract else "follower",
                    "master_follower": stream_contract,
                    "calibration_lag_window_counts": (
                        _action_stats_raw.get("_provenance") or {}
                    ).get("lag_window_counts", {}),
                    # v2 contract facts (see above); a consumer that ignores
                    # them decodes a body-frame checkpoint as world-frame.
                    "frame": frame,
                    # The translation deltas' non-linear pre-transform (see
                    # above): a consumer expands it back before composing
                    # the delta onto the observed pose.
                    "translation_companding": translation_companding,
                    "translation_step_scale": translation_step_scale,
                    # One physical scale for every domain (see above): what makes
                    # serving this checkpoint on an unseen robot legal.
                    "shared_scale": shared_scale,
                    # Raw-metre bound on one chunk's translation delta (see above).
                    "max_delta_m": max_delta_m,
                    # how (mean, std) were derived (zscore | q01_q99); the
                    # consumer's x*std+mean is the same either way -- recorded
                    # so a reader knows what the numbers are.
                    "normalization": normalization,
                    "gripper_ratio_by_domain": gripper_ratio_by_domain,
                    "action_keys": list(
                        ABS_PROPRIO_OBS_KEYS
                        if target_space == "absolute"
                        else CHUNK_RELATIVE_PREDICT_KEYS
                    ),
                    "proprio_keys": list(ABS_PROPRIO_OBS_KEYS),
                    # Audit-only pointers to the source files this was
                    # resolved from -- not re-read by any loader; the
                    # numbers above already ARE the resolved normalizer.
                    "source_action_stats_path": action_stats_path,
                    "source_proprio_stats_path": proprio_stats_path,
                },
            },
            f,
            indent=2,
        )
    with open(
        os.path.join(ckpt_path, "mot_chunk_relative_stats_manifest.json"), "w"
    ) as f:
        json.dump(
            {
                "chunk_size": chunk_size,
                "dataset_types": dataset_types,
                "resolved_stats_file": resolved_stats_filename,
                # Provenance/debugging only -- a consumer does not need this
                # label to use resolved_stats_file's numbers correctly.
                "rotation_normalization": rotation_normalization,
                # NOT provenance: a consumer must know whether the decoded
                # action is a delta to compose onto the observed anchor
                # (chunk_relative) or the pose itself (absolute).
                "target_space": target_space,
                "target_stream": "master" if stream_contract else "follower",
                "master_follower": stream_contract,
                "frame": frame,
                "translation_companding": translation_companding,
                "translation_step_scale": translation_step_scale,
                "shared_scale": shared_scale,
                "max_delta_m": max_delta_m,
                "normalization": normalization,
                "gripper_ratio_by_domain": gripper_ratio_by_domain,
            },
            f,
            indent=2,
        )
    log_fn(
        "[Checkpoint] Embedded MoT chunk-relative RESOLVED normalization "
        f"stats (chunk_size={chunk_size}, dataset_types={dataset_types}, "
        f"rotation_normalization={rotation_normalization!r}, frame={frame!r}, "
        f"gripper_ratio={'yes' if gripper_ratio_by_domain else 'raw'}) into "
        f"{ckpt_path}."
    )


def restore_rng_state(state: dict) -> None:
    """Restore a rank's Python, NumPy and torch streams without reseeding."""
    required = {"torch", "numpy", "python"}
    if not required <= state.keys():
        raise ValueError(f"Missing RNG state: {sorted(required - state.keys())}")
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def save_training_components(path, *, components, optimizers, schedulers,
                             counters, config, rank=0, loader=None,
                             checkpoint_timeout_s=60.0):
    """Publish a complete named-network checkpoint at an update boundary."""
    from pathlib import Path
    from wall_x.trainer.fsdp_trainer.train_step import unwrapped

    path = Path(path)
    stage = path.with_name(path.name + ".incomplete")
    if path.exists() or (rank == 0 and stage.exists()):
        raise FileExistsError(f"Checkpoint or incomplete staging already exists: {path}")
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    _ensure_checkpoint_dir(str(stage), is_main=rank == 0, log_fn=_noop_log)
    with streaming_checkpoint_for_save(
        loader=loader, directory=str(stage / "streaming"),
        world_size=world_size, rank=rank, timeout_s=checkpoint_timeout_s,
    ):
        _save_rank_rng_state(str(stage), rank, write_legacy=False)
        torch.save(components.data.state_dict(), stage / f"data_rank_{rank}.pt")
        if rank == 0:
            for name, optimizer in optimizers.items():
                state = {key: value.detach().cpu().contiguous()
                         for key, value in unwrapped(components.models[name]).state_dict().items()}
                save_file(state, str(stage / f"{name}.safetensors"))
                del state
                torch.save(optimizer.state_dict(), stage / f"{name}_optimizer.pt")
                torch.save(schedulers[name].state_dict(), stage / f"{name}_scheduler.pt")
            _save_training_checkpoint_metadata(
                ckpt_path=str(stage), config=config, epoch=0,
                global_step=counters[components.primary], epoch_complete=False,
                seed=components.identity.get("seed", 0), seed_across_ranks="different",
                world_size=world_size, normalizer_action=None, normalizer_propri=None,
                log_fn=_noop_log)
            (stage / "sampling.json").write_text(json.dumps(components.sampling, indent=2) + "\n")
        if dist.is_initialized():
            dist.barrier()
        if rank == 0:
            manifest = dict(format_version=2, primary=components.primary,
                            networks=list(optimizers), counters=dict(counters),
                            world_size=world_size, identity=components.identity,
                            sampling=components.sampling,
                            files={p.name: p.stat().st_size
                                   for p in stage.iterdir() if p.is_file()})
            (stage / "components.json").write_text(json.dumps(manifest, indent=2) + "\n")
            (stage / "COMPLETED").write_text("2\n")
            if loader is not None:
                _publish_streaming_checkpoint(str(stage), component_names=optimizers)
            _publish_checkpoint_directory(str(stage), str(path))
    if dist.is_initialized():
        dist.barrier()


def validate_training_components_checkpoint(path, *, identity, names, world_size, sampling=None):
    from pathlib import Path

    path = Path(path)
    if not (path / "COMPLETED").is_file():
        raise ValueError("Training component checkpoint is incomplete")
    manifest = json.loads((path / "components.json").read_text())
    canonical = lambda value: json.loads(json.dumps(value))
    if (manifest.get("format_version") != 2 or manifest["world_size"] != world_size
            or set(manifest["networks"]) != set(names)
            or manifest["primary"] not in names
            or canonical(manifest["identity"]) != canonical(identity)):
        raise ValueError("Resume requires the same networks, world size, teacher, recipe and data identity")
    required = {"sampling.json", "config.yml"}
    for name in names:
        required.update((f"{name}.safetensors", f"{name}_optimizer.pt", f"{name}_scheduler.pt"))
    for rank in range(world_size):
        required.update((f"rng_state_rank_{rank}.pt", f"data_rank_{rank}.pt"))
    if not required <= manifest["files"].keys():
        raise ValueError("Checkpoint manifest omits required training state")
    for name, size in manifest["files"].items():
        if Path(name).name != name or not (path / name).is_file() or (path / name).stat().st_size != size:
            raise ValueError(f"Missing or truncated checkpoint component: {name}")
    recorded_sampling = json.loads((path / "sampling.json").read_text())
    if (recorded_sampling != canonical(manifest["sampling"])
            or sampling is not None and recorded_sampling != canonical(sampling)):
        raise ValueError("Checkpoint sampling configuration does not match the recipe")
    if set(manifest["counters"]) != set(names) or any(
            not isinstance(n, int) or n < 0 for n in manifest["counters"].values()):
        raise ValueError("Invalid network update counters")
    return manifest


def load_training_components(path, *, components, optimizers, schedulers, rank=0,
                             restore_dataset_state=True):
    from pathlib import Path
    from wall_x.trainer.fsdp_trainer.train_step import unwrapped

    path = Path(path)
    manifest = validate_training_components_checkpoint(
        path, identity=components.identity, names=optimizers,
        world_size=dist.get_world_size() if dist.is_initialized() else 1, sampling=components.sampling)
    # A published streaming subtree mandates exact, complete restoration.
    # Do not silently downgrade to a sampler cursor merely because loader
    # discovery failed or the adapter forgot its exact-checkpoint handoff.
    preflight_streaming_checkpoint_restore(
        checkpoint_path=str(path), restore_dataset_state=restore_dataset_state,
        world_size=dist.get_world_size() if dist.is_initialized() else 1)
    bundle = getattr(components.data, "bundle", None)
    loader = _streaming_loader(getattr(bundle, "dataset", None),
                               getattr(bundle, "train_loader", None))
    if loader is not None and restore_dataset_state:
        if getattr(components.data, "exact_checkpoint", None) != str(path / "streaming"):
            raise ValueError("Exact component data was not constructed from this checkpoint")
        preflight_streaming_checkpoint_restore(
            checkpoint_path=str(path), restore_dataset_state=True,
            world_size=dist.get_world_size() if dist.is_initialized() else 1)
        # Verify every streaming tensor before mutating model, optimizer or RNG.
        # load_training_components still restores the scheduler/conveyor below.
        from x2robot_dataset_v2.streaming.checkpoint_io import (
            load_streaming_training_checkpoint)
        load_streaming_training_checkpoint(
            str(path / "streaming"), dataset_identity=loader._checkpoint_dataset_identity())
        loader.validate_training_checkpoint(
            training_checkpoint=str(path / "streaming"))
    data_state = torch.load(
        path / f"data_rank_{rank}.pt", map_location="cpu", weights_only=False)
    if not isinstance(data_state, dict):
        raise ValueError("Training data cursor must be a state dictionary")
    # These recipes expose one rank-local epoch and a sampler payload. Validate
    # their scalar boundary before model/optimizer state is committed; the
    # dataset-specific sampler is checked again by its own load_state_dict.
    epoch = data_state.get("epoch", 0)
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Training data cursor epoch must be a nonnegative integer")
    if data_state.get("mode") not in ("prepared", "streaming"):
        raise ValueError("Cannot resume a different data mode")
    if loader is not None and restore_dataset_state:
        if data_state.get("mode") != "streaming":
            raise ValueError("Cannot resume a different data mode")
    rng_state = _validate_rng_checkpoint(
        str(path), rank=rank, seed_across_ranks="different")
    prepared = {}
    model_states = {
        name: load_file(str(path / f"{name}.safetensors"))
        for name in optimizers
    }
    # Validate the complete serialized checkpoint before layout conversion.
    # Otherwise adding one packed tensor to the later network would hide the
    # same conflict in an earlier network and change which invalid state wins.
    for name, model_state in model_states.items():
        model = unwrapped(components.models[name])
        if _packed_checkpoint_layout(model):
            from wall_x.model.vga.checkpoint_layout import (
                validate_packed_projection_inputs)
            validate_packed_projection_inputs(model_state, model)
    for name in optimizers:
        model = unwrapped(components.models[name])
        # state_dict() uses the same portable q/k/v names as saving, whereas
        # the strict loader packs them internally. Compare like namespaces;
        # packing before this check rejects every valid packed VGA checkpoint.
        state_dict = _prepare_model_state(
            model,
            model_states[name],
            require_all=True,
            log_fn=_noop_log,
        )
        # strict=True reports unexpected keys and shape errors only after
        # copying valid tensors. Reject every incompatible tensor first.
        expected_state = model.state_dict()
        missing_keys = sorted(set(expected_state) - set(state_dict))
        unexpected_keys = sorted(set(state_dict) - set(expected_state))
        shape_mismatches = sorted(
            key for key in set(expected_state) & set(state_dict)
            if state_dict[key].shape != expected_state[key].shape
        )
        dtype_mismatches = sorted(
            key for key in set(expected_state) & set(state_dict)
            if state_dict[key].dtype != expected_state[key].dtype
        )
        if (missing_keys or unexpected_keys or shape_mismatches
                or dtype_mismatches):
            raise ValueError(
                f"Invalid component model state for {name}: "
                f"missing keys={missing_keys}; "
                f"unexpected model state keys={unexpected_keys}; "
                f"shape mismatches={shape_mismatches}; "
                f"dtype mismatches={dtype_mismatches}"
            )
        prepared[name] = (
            model,
            _pack_live_model_state(model, state_dict),
            torch.load(path / f"{name}_optimizer.pt",
                       map_location="cpu", weights_only=False, mmap=True),
            torch.load(path / f"{name}_scheduler.pt",
                       map_location="cpu", weights_only=False),
        )
    for name, optimizer in optimizers.items():
        model, state_dict, optimizer_state, scheduler_state = prepared[name]
        model.load_state_dict(state_dict, strict=True)
        optimizer.load_state_dict(optimizer_state)
        schedulers[name].load_state_dict(scheduler_state)
    if loader is not None and restore_dataset_state:
        loader.restore_training_checkpoint(
            training_checkpoint=str(path / "streaming"))
    if loader is not None and restore_dataset_state:
        components.data.load_state_dict(data_state, exact=True)
    else:
        components.data.load_state_dict(data_state)
    _resume_rng(str(path), _noop_log, seed_across_ranks="different")
    if loader is not None and restore_dataset_state:
        loader.resume_training_checkpoint_after_save()
    return manifest["counters"]


def _collect_rng_state() -> dict:
    rng_state = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        rng_state["cuda"] = torch.cuda.get_rng_state()
    return rng_state


def _ensure_dir_visible(
    path: str, *, log_fn: Callable = _noop_log, timeout_s: float = 120.0
) -> None:
    """makedirs(path) and block until THIS client can actually stat it.

    On cpfs/JFS a directory another node just created is known to the metadata
    server (mkdir -> EEXIST) before this node's dentry cache drops its negative
    entry (stat -> ENOENT). Python's makedirs(exist_ok=True) then raises
    FileExistsError, and torch.save right after fails with "Parent directory
    ... does not exist" (observed: one node created the step directory and
    every rank on another node failed). Listing the parent forces a fresh lookup; poll
    until the dir is visible instead of writing into a path we cannot see.
    """
    deadline = time.monotonic() + timeout_s
    warned = False
    while True:
        try:
            os.makedirs(path, exist_ok=True)
        except FileExistsError:
            if os.path.isfile(path):  # a real file blocks the path
                raise
        if os.path.isdir(path):
            return
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"checkpoint dir {path} not visible on this node after {timeout_s:.0f}s "
                "(stale filesystem dentry cache?)"
            )
        if not warned:
            warned = True
            _log(
                log_fn,
                f"checkpoint dir {path} not yet visible on this node; waiting for the "
                "filesystem cache to catch up",
                level=logging.WARNING,
            )
        try:
            os.listdir(os.path.dirname(path.rstrip("/")) or ".")  # refresh dentries
        except OSError:
            pass
        time.sleep(0.5)


def _save_rank_rng_state(ckpt_path: str, rank: int, *, write_legacy: bool) -> None:
    rng_state = _collect_rng_state()
    for attempt in range(3):
        try:
            torch.save(rng_state, os.path.join(ckpt_path, f"rng_state_rank_{rank}.pt"))
            if write_legacy:
                torch.save(rng_state, os.path.join(ckpt_path, "rng_state.pt"))
            return
        except (RuntimeError, FileNotFoundError):
            # A stale dentry cache (see _ensure_dir_visible) surfaces as either
            # FileNotFoundError or torch's RuntimeError("Parent directory ...
            # does not exist"). Rather than sniff the message, retry both kinds
            # twice after re-checking the dir; anything persistent re-raises.
            if attempt == 2:
                raise
            _ensure_dir_visible(ckpt_path)


def _portable_ema_state(model, model_sd, ema_full):
    """Overlay packed live EMA names before applying the portable layout."""
    if _packed_checkpoint_layout(model):
        from wall_x.model.vga.checkpoint_layout import pack_state_dict

        model_sd = pack_state_dict(model_sd, model, require_all=False)
    live = dict(model_sd)
    for name, value in ema_full.items():
        if name not in live:
            raise KeyError(f"EMA shadow key not in model state dict: {name}")
        live[name] = value
    return _unpack_checkpoint_state(live, model)


def _prepare_model_state(model, state_dict, *, require_all, log_fn):
    """Validate the portable namespace before restoring live parameters."""
    if not state_dict and not require_all:
        return state_dict
    if _packed_checkpoint_layout(model):
        from wall_x.model.vga.checkpoint_layout import (
            portable_parameter_names,
            unpack_state_dict,
        )

        expected = portable_parameter_names(model)
        state_dict = unpack_state_dict(state_dict, model)
        supplied = set(state_dict)
    else:
        expected = {
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        supplied = set(state_dict)
    missing = sorted(expected - supplied)
    if missing and require_all:
        raise KeyError(f"checkpoint is missing trainable parameters: {missing}")
    if missing:
        log_fn(f"[Checkpoint] Weights-only load leaves {len(missing)} parameters unchanged")
    return state_dict


def _pack_live_model_state(model, state_dict):
    """Convert a validated portable state to live packed parameter names."""
    if _packed_checkpoint_layout(model):
        from wall_x.model.vga.checkpoint_layout import pack_state_dict

        return pack_state_dict(state_dict, model, require_all=False)
    return state_dict


def _save_fsdp2_full_state_dict(
    *,
    ckpt_path: str,
    model,
    optimizer,
    lr_scheduler,
    is_main: bool,
    log_fn: Callable,
    frozen_prefixes: Optional[Tuple[str, ...]] = None,
    ema_shadow: Optional[dict] = None,
    save_trainable_only: bool = False,
) -> None:
    """Save FSDP2 model + optimizer as rank-0 full state dict.

    ``get_state_dict`` with ``full_state_dict=True, cpu_offload=True``
    gathers DTensors to full CPU tensors on rank 0 (other ranks get empty
    dicts). This is the cross-world-size-compatible format: on resume,
    ``set_state_dict`` with ``broadcast_from_rank0=True`` re-shards from
    rank 0's copy to whatever mesh the new run has.
    """
    options = StateDictOptions(
        full_state_dict=True, cpu_offload=True, ignore_frozen_params=save_trainable_only
    )
    model_sd, optim_sd = get_state_dict(model, optimizer, options=options)

    ema_sd = None
    if ema_shadow is not None:
        # full_tensor() is collective for DTensor; every rank participates.
        ema_full = {
            name: (
                value.full_tensor().cpu()
                if hasattr(value, "full_tensor")
                else value.detach().cpu()
            )
            for name, value in ema_shadow.items()
        }
        if is_main:
            ema_sd = _portable_ema_state(model, model_sd, ema_full)
        del ema_full

    if is_main:
        model_sd = _filter_frozen_prefixes(model_sd, frozen_prefixes, log_fn)
        model_sd = _strip_gemm_padding(model_sd, model, log_fn)
        model_sd_out = _make_contiguous_and_clone_shared(model_sd)
        save_file(model_sd_out, os.path.join(ckpt_path, "model.safetensors"))
        torch.save(optim_sd, os.path.join(ckpt_path, "optimizer.pt"))
        torch.save(lr_scheduler.state_dict(), os.path.join(ckpt_path, "scheduler.pt"))
        log_fn("[Checkpoint] Saved FSDP2 full state dict (rank 0)")

        if ema_sd is not None:
            ema_sd = _filter_frozen_prefixes(ema_sd, frozen_prefixes, log_fn)
            ema_sd = _strip_gemm_padding(ema_sd, model, log_fn)
            ema_sd_out = _make_contiguous_and_clone_shared(ema_sd)
            save_file(ema_sd_out, os.path.join(ckpt_path, "model_ema.safetensors"))
            log_fn("[Checkpoint] Saved EMA full state dict (model_ema.safetensors)")
            del ema_sd, ema_sd_out

    # Release the consolidated copy immediately; non-rank-0 already held {}.
    del model_sd, optim_sd
    gc.collect()


def _save_dmuon_state_dict(
    *,
    ckpt_path: str,
    model,
    optimizer,
    lr_scheduler,
    is_main: bool,
    log_fn: Callable,
    frozen_prefixes: Optional[Tuple[str, ...]] = None,
) -> None:
    """Save via DMuon's state-dict helpers (full tensors, HF-compatible keys)."""
    import dmuon

    model_sd = dmuon.get_model_state_dict(model, cpu_offload=True, rank0_only=True)
    optim_sd = dmuon.get_optimizer_state_dict(
        model, optimizer, cpu_offload=True, rank0_only=True
    )
    model_sd = _strip_compiled_orig_mod_keys(model_sd)
    optim_sd = _strip_compiled_orig_mod_optimizer(optim_sd)

    if is_main:
        model_sd = _unpack_checkpoint_state(model_sd, model)
        model_sd = _filter_frozen_prefixes(model_sd, frozen_prefixes, log_fn)
        model_sd = _strip_gemm_padding(model_sd, model, log_fn)
        model_sd = _make_contiguous_and_clone_shared(model_sd)
        save_file(model_sd, os.path.join(ckpt_path, "model.safetensors"))
        log_fn("[Checkpoint] Saved DMuon model state dict (full, rank0)")
        torch.save(optim_sd, os.path.join(ckpt_path, "optimizer.pt"))
        torch.save(lr_scheduler.state_dict(), os.path.join(ckpt_path, "scheduler.pt"))
        log_fn("[Checkpoint] Saved DMuon optimizer and scheduler state dict (rank0)")

    del model_sd, optim_sd
    gc.collect()


def _save_ddp_state_dict(
    *,
    ckpt_path: str,
    model,
    optimizer,
    lr_scheduler,
    is_main: bool,
    log_fn: Callable = _noop_log,
    frozen_prefixes: Optional[Tuple[str, ...]] = None,
) -> None:
    if not is_main:
        return
    base_model = model.module if isinstance(model, DDP) else model
    model_state = base_model.state_dict()
    model_state = _filter_frozen_prefixes(model_state, frozen_prefixes, log_fn)
    # DDP's state_dict() already triggers Qwen2_5_VLMLP._save_to_state_dict, so
    # this is a no-op here (shape-guarded/idempotent); kept for parity/safety.
    model_state = _strip_gemm_padding(model_state, base_model, log_fn)
    model_state_contiguous = _make_contiguous_and_clone_shared(model_state)
    save_file(model_state_contiguous, os.path.join(ckpt_path, "model.safetensors"))
    torch.save(optimizer.state_dict(), os.path.join(ckpt_path, "optimizer.pt"))
    torch.save(lr_scheduler.state_dict(), os.path.join(ckpt_path, "scheduler.pt"))


@contextmanager
def streaming_checkpoint_for_save(
    *, loader, directory: str, world_size: int, rank: int,
    timeout_s: float = 60.0,
):
    """Freeze and save streaming state before the model checkpoint is published."""
    capture = getattr(loader, "capture_training_checkpoint_for_save", None)
    if capture is None:
        yield None
        return
    if int(world_size) == 1:
        if int(rank) != 0:
            raise ValueError("The embedded scheduler owner must capture on rank zero")
        manifest = capture(directory, world_size=world_size, timeout_s=timeout_s)
    else:
        manifest = capture(
            directory, world_size=world_size, rank=rank, timeout_s=timeout_s)
    try:
        yield manifest
    finally:
        # A failed model save is not resumable, but the live stream must not
        # remain paused forever. The uncommitted staging directory is retained.
        if int(world_size) > 1:
            import torch.distributed as dist
            # The owner releases the scheduler before any non-zero rank can
            # resume its local feeder; otherwise a rank that reaches the next
            # batch first leases against a still-quiescent scheduler.
            dist.barrier()
            if int(rank) == 0:
                loader.resume_training_checkpoint_after_save()
            dist.barrier()
            if int(rank) != 0:
                loader.resume_training_checkpoint_after_save()
                conveyor = getattr(loader, "conveyor", None)
                if conveyor is not None and conveyor.pause.is_set():
                    loader.dataset.resume_feeder_after_checkpoint()
                    conveyor.resume()
        else:
            loader.resume_training_checkpoint_after_save()


def resolve_streaming_checkpoint_path(
    *, checkpoint_path: str, restore_dataset_state: bool, world_size: int
) -> Optional[str]:
    """Return a committed exact streaming handoff without changing restore policy."""
    if not restore_dataset_state:
        return None
    path = os.path.join(checkpoint_path, "streaming")
    if not os.path.lexists(path):
        return None
    # Import the public commit marker lazily so indexed training has no new
    # import-time dependency on the streaming backend.
    from x2robot_dataset_v2.streaming.checkpoint_io import (
        MANIFEST, verify_training_checkpoint_complete)
    if not os.path.isfile(os.path.join(path, MANIFEST)):
        raise ValueError("Exact streaming checkpoint manifest is missing")
    verify_training_checkpoint_complete(checkpoint_path)
    return path


def _save_dataset_state(
    *, ckpt_path: str, dataset, rank: int, log_fn: Callable
) -> None:
    """Save per-rank dataset resume state if the dataset supports it."""
    if hasattr(dataset, "dataset_state_dict"):
        state = dataset.dataset_state_dict()
        if state:
            state_path = os.path.join(ckpt_path, f"dataset_state_rank_{rank}.pt")
            torch.save(state, state_path)
            log_fn(f"[Checkpoint] Saved dataset state: {state_path}")
            return

    if hasattr(dataset, "save_checkpoint_state"):
        dataset.save_checkpoint_state(ckpt_path, rank)
        return

    if not hasattr(dataset, "save_episode_containers"):
        return
    ec_path = os.path.join(ckpt_path, f"episode_containers_rank_{rank}.pkl")
    dataset.save_episode_containers(ec_path)

    _t0 = time.time()
    while not (os.path.exists(ec_path) and os.path.getsize(ec_path) > 0):
        time.sleep(0.5)
        if time.time() - _t0 > 120:
            log_fn(
                f"WARNING: episode container checkpoint save timeout: {ec_path}",
            )
            break


def load_dataset_state(
    *,
    checkpoint_path: str,
    rank: int,
    current_world_size: int,
    log_fn: Optional[Callable] = None,
) -> Optional[dict]:
    """Load per-rank dataset resume state if present and compatible."""
    log_fn = log_fn or _noop_log
    state_path = os.path.join(checkpoint_path, f"dataset_state_rank_{rank}.pt")
    if not os.path.exists(state_path):
        return None

    state = torch.load(state_path, map_location="cpu", weights_only=False)
    ckpt_world_size = state.get("world_size")
    if ckpt_world_size is not None and int(ckpt_world_size) != int(current_world_size):
        _log(
            log_fn,
            "[Checkpoint] Dataset state world_size mismatch: "
            f"ckpt_world_size={ckpt_world_size}, current={current_world_size}. "
            "Skipping exact dataset resume because sampler consumed cursors "
            "are per-rank.",
            level=logging.WARNING,
        )
        return None

    log_fn(f"[Checkpoint] Loaded dataset state: {state_path}")
    return state


def _filter_frozen_prefixes(
    state_dict: dict,
    frozen_prefixes: Optional[Tuple[str, ...]],
    log_fn: Callable,
) -> dict:
    """Drop entries whose key starts with any frozen prefix.

    Used to exclude frozen-by-design submodules from checkpoints. Returns
    the input unchanged when no prefixes are configured or the dict is
    already empty (non-rank-0 case).
    """
    if not frozen_prefixes or not state_dict:
        return state_dict
    original = len(state_dict)
    filtered = {
        k: v for k, v in state_dict.items() if not k.startswith(frozen_prefixes)
    }
    log_fn(
        f"[Checkpoint] Filtered state dict: {len(filtered)}/{original} entries "
        f"(excluded {original - len(filtered)} frozen entries)"
    )
    return filtered


def _make_contiguous_and_clone_shared(state_dict: dict) -> dict:
    """Make tensors contiguous for safetensors, cloning any that share storage."""
    seen_data_ptrs = {}
    out = {}
    for k, v in state_dict.items():
        ptr = v.data_ptr()
        if ptr in seen_data_ptrs:
            v = v.clone()
        else:
            seen_data_ptrs[ptr] = k
        out[k] = v.contiguous() if v.is_floating_point() or v.is_complex() else v
    return out


def _strip_gemm_padding(
    state_dict: dict, model: torch.nn.Module, log_fn: Callable = _noop_log
) -> dict:
    """Slice GEMM-alignment padding out of a gathered full state dict in place.

    Modules like ``Qwen2_5_VLMLP`` pad ``intermediate_size`` to a multiple of
    128 (e.g. 3420 -> 3456) for cuBLAS efficiency and rely on their own
    ``_save_to_state_dict`` hook to strip the padding on save. That hook only
    fires for ``nn.Module.state_dict()`` (the DDP path); the FSDP2
    (``get_state_dict``) and DMuon (``get_model_state_dict``) paths gather
    DTensors directly and bypass it, so the padded rows leak into the saved
    checkpoint. This restores parity by stripping post-gather.

    The strip spec is derived from the model itself: any module exposing the
    padding contract (``padded_intermediate_size`` != ``intermediate_size``).
    This targets only the padded class and naturally excludes the non-padded
    LLM ``Qwen2MLP`` and Qwen3.5 ``Qwen3_5VisionMLP``, which share the
    ``gate_up_proj``/``down_proj`` names but carry no padding. The slice is
    shape-guarded (only acts when a dim still equals the padded size), so it is
    idempotent and safe to run even after the DDP hook already stripped.
    """
    if not state_dict:
        return state_dict

    def _resolve_key(suffix: str) -> Optional[str]:
        if suffix in state_dict:
            return suffix
        # Tolerate a wrapper prefix on the gathered FQN (defensive; FSDP2/DMuon
        # produce clean keys, so this rarely fires).
        matches = [k for k in state_dict if k.endswith("." + suffix)]
        return matches[0] if len(matches) == 1 else None

    stripped = 0
    for module_name, module in model.named_modules():
        orig = getattr(module, "intermediate_size", None)
        padded = getattr(module, "padded_intermediate_size", None)
        if orig is None or padded is None or orig == padded:
            continue

        # gate_up_proj is a fused [gate; up] concat along dim 0; split, drop each
        # half's padding rows, then re-concat. weight: [2*padded, h] -> [2*orig, h];
        # bias: [2*padded] -> [2*orig].
        for sub in ("gate_up_proj.weight", "gate_up_proj.bias"):
            key = _resolve_key(f"{module_name}.{sub}")
            if key is None:
                continue
            t = state_dict[key]
            if t.shape[0] == 2 * padded:
                gate, up = t.split([padded, padded], dim=0)
                state_dict[key] = torch.cat([gate[:orig], up[:orig]], dim=0)
                stripped += 1
            elif t.shape[0] != 2 * orig:
                log_fn(
                    f"[Checkpoint] WARNING: unexpected shape for '{key}': "
                    f"{tuple(t.shape)} (orig={orig}, padded={padded}); not stripped."
                )

        # down_proj.weight: [h, padded] -> [h, orig].
        key = _resolve_key(f"{module_name}.down_proj.weight")
        if key is not None:
            t = state_dict[key]
            if t.shape[1] == padded:
                state_dict[key] = t[:, :orig]
                stripped += 1
            elif t.shape[1] != orig:
                log_fn(
                    f"[Checkpoint] WARNING: unexpected shape for '{key}': "
                    f"{tuple(t.shape)} (orig={orig}, padded={padded}); not stripped."
                )

    if stripped:
        log_fn(f"[Checkpoint] Stripped GEMM padding from {stripped} tensor(s).")
    return state_dict


def _world_size_for_metadata() -> int:
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------


def load_weights(
    *,
    model: torch.nn.Module,
    resume_config: dict,
    model_class=None,
    log_fn: Optional[Callable] = None,
):
    """Load ``model`` weights from ``resume_config['ckpt']`` (file-level).

    Supports .safetensors / .pth sources and optional ``try_harder`` shape
    matching for action-preprocessor weights when action dims changed.
    """
    log_fn = log_fn or _noop_log
    src = resume_config["ckpt"]
    if src.endswith(".safetensors"):
        log_fn(f"Loading model from safetensors: {src}")
        state_dict = load_file(src)
    elif src.endswith(".pth"):
        checkpoint = torch.load(src, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"]
    else:
        raise ValueError(f"Unsupported checkpoint format: {src}")

    if model_class is not None and hasattr(model_class, "is_fused"):
        if not model_class.is_fused(state_dict):
            log_fn("Converting non-fused weights to fused format...")
            state_dict = model_class.convert_to_fused(state_dict)
        else:
            log_fn("The weights is fused, skipping conversion.")

    filtered_state_dict = _drop_checkpoint_normalizer_state(state_dict, log_fn)

    packed_layout = _packed_checkpoint_layout(model)
    if packed_layout:
        filtered_state_dict = _pack_live_model_state(
            model,
            _prepare_model_state(
                model,
                filtered_state_dict,
                require_all=bool(resume_config.get("require_trainable_complete", False)),
                log_fn=log_fn,
            ),
        )

    strict = bool(resume_config.get("strict", False))
    allowed_missing_keys = tuple(resume_config.get("allowed_missing_keys", ()))
    if allowed_missing_keys and not strict:
        raise ValueError("allowed_missing_keys requires strict model loading")
    if len(set(allowed_missing_keys)) != len(allowed_missing_keys):
        raise ValueError("allowed_missing_keys contains duplicate entries")
    if strict and resume_config.get("try_harder", False):
        raise ValueError("strict model loading is incompatible with try_harder")
    if allowed_missing_keys:
        model_state = (
            _unpack_checkpoint_state(model.state_dict(), model)
            if packed_layout else model.state_dict()
        )
        unknown_allowed = sorted(set(allowed_missing_keys) - set(model_state))
        if unknown_allowed:
            raise ValueError(
                "allowed_missing_keys contains keys absent from the target model: "
                + ", ".join(unknown_allowed)
            )
        for key in allowed_missing_keys:
            if key not in filtered_state_dict:
                filtered_state_dict[key] = model_state[key]
        if packed_layout:
            filtered_state_dict = _pack_live_model_state(model, filtered_state_dict)

    if resume_config.get("try_harder", False):
        log_fn("### try harder to squeeze checkpoint weights into new model ###")
        new_state_dict = reshape_compatible_state_dict(
            filtered_state_dict, model.state_dict(), log_fn=log_fn
        )
        err = model.load_state_dict(new_state_dict, strict=False)
    else:
        err = model.load_state_dict(filtered_state_dict, strict=strict)

    log_fn(f"err in load model: {err}")
    return model


def reshape_compatible_state_dict(
    state_dict: dict, model_sd: dict, log_fn: Optional[Callable] = None
) -> dict:
    """Pad / slice action-preprocessor weights to match target model shape."""
    log_fn = log_fn or _noop_log
    out = {}
    passed_through_unknown = 0
    for name, param in state_dict.items():
        if name not in model_sd:
            # Pass unknown keys through instead of dropping them: modules with
            # name-changing _load_from_state_dict hooks (e.g. qwen3_5's fused
            # qkv_proj/gate_up_proj/in_proj_zba consuming legacy split
            # q_proj/gate_proj/... keys) only see the checkpoint tensor if it
            # survives to load_state_dict. Dropping here would leave those
            # fused projections at random init while strict=False training
            # continues silently. Truly-unused keys are still tolerated by
            # strict=False downstream.
            log_fn(
                f"Key not in model state_dict (passing through for "
                f"_load_from_state_dict hooks / strict=False): {name}"
            )
            out[name] = param
            passed_through_unknown += 1
            continue
        # action_preprocessor/action_processor: action-dim changes (pad only).
        # embed_tokens/lm_head: vocab grow/shrink (append/remove-at-end), so the
        # same first-N slice handles both. These are bare nn.Embedding/nn.Linear
        # with no _load_from_state_dict hook, so a mismatch here would otherwise
        # crash load_state_dict(strict=False) (size mismatch still raises).
        if (
            "action_preprocessor" in name
            or "action_processor" in name
            or "embed_tokens" in name
            or "lm_head" in name
        ):
            if param.size() == model_sd[name].size():
                out[name] = param
                continue
            size_0 = param.size()
            size_1 = model_sd[name].size()
            # Action dims are concrete joints/channels and are NOT prefix-aligned,
            # so a larger action checkpoint must be padded explicitly, not sliced
            # (blind slicing would mismatch joints). Vocab is append/remove-at-end,
            # so a larger vocab checkpoint is safely clipped to the model's first
            # rows by the slice logic below.
            is_action = "action_preprocessor" in name or "action_processor" in name
            if is_action and any(
                old_dim > new_dim for old_dim, new_dim in zip(size_0, size_1)
            ):
                raise ValueError(
                    f"Shape mismatch for '{name}': checkpoint shape {tuple(size_0)} is "
                    f"larger than model shape {tuple(size_1)} in at least one dimension. "
                    "Loading a larger checkpoint into a smaller model is not supported here. "
                    "If the action dimension has changed, please configure action padding "
                    "in the dataset processor so checkpoint actions match the new action "
                    "size."
                )
            # Keep model init for the new dims of: normalizer buffers (delta must
            # stay 1.0, else div-by-zero) and vocab embeddings (proper resize init
            # — a zero embedding row is not meaningful). Zero-init projection
            # weights to avoid polluting existing hidden features with noise.
            keep_model_init = (
                "normalizer" in name or "embed_tokens" in name or "lm_head" in name
            )
            if keep_model_init:
                out[name] = model_sd[name].clone()
            else:
                out[name] = torch.zeros_like(model_sd[name])
            slices = [
                slice(0, min(old_dim, new_dim))
                for old_dim, new_dim in zip(size_0, size_1)
            ]
            out[name][slices] = param[slices]
            clipped = any(old_dim > new_dim for old_dim, new_dim in zip(size_0, size_1))
            init_desc = "model init" if keep_model_init else "zero-initialized"
            if clipped:
                log_fn(
                    f"Not match key: {name}, checkpoint {tuple(size_0)} -> model "
                    f"{tuple(size_1)}. Clipped checkpoint to first "
                    f"{[s.stop for s in slices]} dims (rows beyond dropped)."
                )
            else:
                log_fn(
                    f"Not match key: {name}, checkpoint {tuple(size_0)} -> model "
                    f"{tuple(size_1)}. Filled first {[s.stop for s in slices]} dims, "
                    f"remaining dims {init_desc}."
                )
        else:
            # Always pass through, even on shape mismatch.
            # Modules with a custom _load_from_state_dict hook (e.g.
            # Qwen2_5_VLMLP pads ViT MLP 3420->3456 for cuBLAS alignment)
            # must receive the original checkpoint tensor to do their own
            # adaptation.  Skipping here would bypass that hook entirely.
            out[name] = param
            if param.size() != model_sd[name].size():
                log_fn(
                    f"Shape mismatch '{name}': checkpoint {tuple(param.size())} "
                    f"vs model {tuple(model_sd[name].size())}. "
                    f"Passing through to _load_from_state_dict hook."
                )
    if passed_through_unknown:
        log_fn(
            f"Passed through {passed_through_unknown} key(s) not in model "
            f"state_dict (for _load_from_state_dict hooks / strict=False)"
        )
    return out


def resume_from_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    lr_scheduler,
    resume_config: dict,
    rank: int,
    grad_scaler=None,
    ema_shadow: Optional[dict] = None,
    model_class=None,
    log_fn: Optional[Callable] = None,
) -> None:
    """Restore model / optimizer / scheduler / RNG / grad_scaler from ckpt."""
    log_fn = log_fn or _noop_log
    checkpoint_path = resume_config["ckpt"]

    is_fsdp2 = _is_fsdp2_model(model)
    is_dmuon = is_dmuon_model(model)
    require_optimizer_state = resume_config.get("require_optimizer_state", False)
    require_scheduler_state = resume_config.get("require_scheduler_state", False)

    # --- world_size diagnostic ---------------------------------------
    ckpt_world_size = _read_ckpt_world_size(checkpoint_path, log_fn)
    ws_mismatch = (
        ckpt_world_size is not None and ckpt_world_size != _world_size_for_metadata()
    )
    if ws_mismatch:
        log_fn(
            f"Cross-world-size resume: ckpt_world_size={ckpt_world_size}, "
            f"current={_world_size_for_metadata()}."
        )

    # --- single-file path (.safetensors / .pth) ----------------------
    if checkpoint_path.endswith(".safetensors") or checkpoint_path.endswith(".pth"):
        if require_optimizer_state or require_scheduler_state:
            raise ValueError("Required training state needs a checkpoint directory, not a weights-only file")
        _load_weights_into_model(
            model=model,
            resume_config=resume_config,
            is_fsdp2=is_fsdp2,
            is_dmuon=is_dmuon,
            model_class=model_class,
            log_fn=log_fn,
        )
        log_fn(f"Resumed weights from single-file checkpoint: {checkpoint_path}")
        return

    # --- directory path ----------------------------------------------
    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

    safetensors_path = os.path.join(checkpoint_path, "model.safetensors")
    rank_shard_path = os.path.join(checkpoint_path, f"model_rank{rank}.pt")

    if os.path.exists(safetensors_path):
        if _detect_legacy_fsdp1_format(checkpoint_path):
            if require_optimizer_state or require_scheduler_state:
                raise RuntimeError(
                    "Learning-rate rebase requires optimizer and scheduler "
                    "state, but legacy FSDP1 checkpoints only support model "
                    "weight restore."
                )
            # Pre-migration FSDP1 ckpt: per-rank optimizer files cannot be
            # resharded into the new DTensor layout. Load model only and
            # cold-start the optimizer.
            _load_legacy_fsdp1_full(
                checkpoint_path=checkpoint_path,
                model=model,
                is_fsdp2=is_fsdp2,
                is_dmuon=is_dmuon,
                model_class=model_class,
                try_harder=resume_config.get("try_harder", False),
                log_fn=log_fn,
            )
        elif is_fsdp2 or is_dmuon:
            # New-format path: model + optimizer via state_dict helpers,
            # with automatic reshard on load via broadcast_from_rank0.
            _load_fsdp2_or_dmuon_full(
                checkpoint_path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                is_dmuon=is_dmuon,
                ws_mismatch=ws_mismatch,
                ema_shadow=ema_shadow,
                require_optimizer_state=resume_config.get(
                    "require_optimizer_state", False
                ),
                require_scheduler_state=require_scheduler_state,
                require_ema_state=resume_config.get("require_ema_state", False),
                log_fn=log_fn,
            )
        else:
            # DDP / unwrapped: single-file model + single-file optimizer.
            inner_resume = {
                "ckpt": safetensors_path,
                "try_harder": resume_config.get("try_harder", False),
                "require_trainable_complete": True,
            }
            _load_weights_into_model(
                model=model,
                resume_config=inner_resume,
                is_fsdp2=False,
                is_dmuon=False,
                model_class=model_class,
                log_fn=log_fn,
            )
            _resume_ddp_optimizer_scheduler(
                checkpoint_path=checkpoint_path,
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
                require_optimizer_state=require_optimizer_state,
                require_scheduler_state=require_scheduler_state,
                log_fn=log_fn,
            )
    elif os.path.exists(rank_shard_path):
        # FSDP1 sharded checkpoints are rank-layout-bound; dropping support.
        raise RuntimeError(
            f"Legacy FSDP1 sharded checkpoint at {checkpoint_path} is no "
            f"longer supported. Convert to a single model.safetensors first."
        )
    else:
        raise FileNotFoundError(
            f"No model.safetensors or model_rank*.pt found under {checkpoint_path}"
        )

    # --- auxiliary state (all paths) ---------------------------------
    _resume_rng(
        checkpoint_path,
        log_fn,
        seed_across_ranks=resume_config.get("seed_across_ranks", "same"),
    )
    if grad_scaler is not None:
        _resume_grad_scaler(checkpoint_path, grad_scaler, log_fn)
    log_fn(f"Resumed from checkpoint: {checkpoint_path}")


def _read_ckpt_world_size(checkpoint_path: str, log_fn: Callable):
    if not os.path.isdir(checkpoint_path):
        return None
    ws_path = os.path.join(checkpoint_path, "world_size.pth")
    if not os.path.exists(ws_path):
        return None
    try:
        return int(torch.load(ws_path, map_location="cpu")["world_size"])
    except (KeyError, ValueError, RuntimeError, TypeError) as e:
        _log(
            log_fn,
            f"world_size.pth unreadable ({e}); assuming same ws.",
            level=logging.WARNING,
        )
        return None


def _strip_fused_flags(osd: dict) -> None:
    """In-place pop of fused / foreach flags from an optimizer state dict's
    param_groups. Old checkpoints may have fused=True which breaks dtype
    matching when the optimizer is reconstructed under a different precision."""
    for pg in osd.get("param_groups", []) or []:
        pg.pop("fused", None)
        pg.pop("foreach", None)


def _distributed_int_sum_batch(*values: int) -> list:
    """Sum several ints across ranks in ONE all_reduce (fewer collective rounds)."""
    if not dist.is_initialized():
        return [int(v) for v in values]
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    tensor = torch.tensor([int(v) for v in values], dtype=torch.int64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def _format_name_preview(names, limit: int = 8) -> str:
    names = sorted(str(name) for name in names)
    if not names:
        return "[]"
    suffix = "" if len(names) <= limit else f", ... (+{len(names) - limit})"
    return "[" + ", ".join(names[:limit]) + suffix + "]"


def _log_dmuon_optimizer_resume_diagnostics(
    *,
    model,
    optimizer,
    optim_sd: dict,
    required: bool = False,
    log_fn: Callable,
) -> None:
    """Audit DMuon optimizer restore coverage without changing optimizer state."""
    try:
        from dmuon.checkpoint import (
            _compute_dedicated_fqns,
            _owns_dedicated_adamw_optimizer_state,
            _owns_dedicated_optimizer_state,
        )
    except Exception as exc:
        _log(
            log_fn,
            f"[Checkpoint][DMuon] Resume diagnostics unavailable: {exc!r}",
            level=logging.WARNING,
        )
        return

    rank = dist.get_rank() if dist.is_initialized() else 0
    is_main = rank == 0

    dp_fqns = _compute_dedicated_fqns(model)
    dedicated_fqn_set = set(dp_fqns.values())
    dp_to_muon_group = getattr(optimizer, "_dp_to_muon_group_idx", {}) or {}
    dp_to_adamw_group = getattr(optimizer, "_dp_to_adamw_group_idx", {}) or {}

    current_muon_fqns = {
        fqn for dp, fqn in dp_fqns.items() if id(dp) in dp_to_muon_group
    }
    current_dedicated_adamw_fqns = {
        fqn for dp, fqn in dp_fqns.items() if id(dp) in dp_to_adamw_group
    }
    current_fsdp_fqns = {
        name
        for name, _param in model.named_parameters()
        if name not in dedicated_fqn_set
    }

    saved_dedicated_fqns = set((optim_sd.get("dedicated") or {}).keys())
    saved_dedicated_adamw_fqns = set((optim_sd.get("dedicated_adamw") or {}).keys())
    saved_fsdp_fqns = set((optim_sd.get("fsdp") or {}).keys())

    fqn_to_dp = {fqn: dp for dp, fqn in dp_fqns.items()}
    local_muon_expected = 0
    local_muon_loaded = 0
    local_muon_missing = []
    for fqn in current_muon_fqns & saved_dedicated_fqns:
        dp = fqn_to_dp[fqn]
        if not _owns_dedicated_optimizer_state(dp):
            continue
        local_muon_expected += 1
        state = optimizer.state.get(id(dp), {})
        if "momentum_buffer" in state:
            local_muon_loaded += 1
        else:
            local_muon_missing.append(fqn)

    local_dedicated_adamw_expected = 0
    local_dedicated_adamw_loaded = 0
    local_dedicated_adamw_missing = []
    for fqn in current_dedicated_adamw_fqns & saved_dedicated_adamw_fqns:
        dp = fqn_to_dp[fqn]
        if not _owns_dedicated_adamw_optimizer_state(dp):
            continue
        local_dedicated_adamw_expected += 1
        state = optimizer.state.get(id(dp), {})
        if state:
            local_dedicated_adamw_loaded += 1
        else:
            local_dedicated_adamw_missing.append(fqn)

    fsdp_param_by_fqn = {
        name: param
        for name, param in model.named_parameters()
        if name not in dedicated_fqn_set
    }
    local_fsdp_expected = len(current_fsdp_fqns & saved_fsdp_fqns)
    local_fsdp_loaded = 0
    local_fsdp_missing = []
    for fqn in current_fsdp_fqns & saved_fsdp_fqns:
        param = fsdp_param_by_fqn[fqn]
        state = optimizer.state.get(param, {})
        if state:
            local_fsdp_loaded += 1
        else:
            local_fsdp_missing.append(fqn)

    # One batched all_reduce instead of six separate collectives.
    (
        global_muon_expected,
        global_muon_loaded,
        global_dedicated_adamw_expected,
        global_dedicated_adamw_loaded,
        global_fsdp_expected,
        global_fsdp_loaded,
    ) = _distributed_int_sum_batch(
        local_muon_expected,
        local_muon_loaded,
        local_dedicated_adamw_expected,
        local_dedicated_adamw_loaded,
        local_fsdp_expected,
        local_fsdp_loaded,
    )

    if is_main:
        log_fn(
            "[Checkpoint][DMuon] optimizer resume coverage: "
            f"muon_saved={len(saved_dedicated_fqns)} "
            f"muon_current={len(current_muon_fqns)} "
            f"muon_owner_loaded={global_muon_loaded}/{global_muon_expected}; "
            f"dedicated_adamw_saved={len(saved_dedicated_adamw_fqns)} "
            f"dedicated_adamw_current={len(current_dedicated_adamw_fqns)} "
            f"dedicated_adamw_owner_loaded={global_dedicated_adamw_loaded}/"
            f"{global_dedicated_adamw_expected}; "
            f"fsdp_saved={len(saved_fsdp_fqns)} "
            f"fsdp_current={len(current_fsdp_fqns)} "
            f"fsdp_local_loaded_sum={global_fsdp_loaded}/{global_fsdp_expected}"
        )
        log_fn(
            "[Checkpoint][DMuon] optimizer resume FQN diff: "
            f"muon_missing_current={_format_name_preview(current_muon_fqns - saved_dedicated_fqns)} "
            f"muon_unexpected_saved={_format_name_preview(saved_dedicated_fqns - current_muon_fqns)} "
            f"dedicated_adamw_missing_current="
            f"{_format_name_preview(current_dedicated_adamw_fqns - saved_dedicated_adamw_fqns)} "
            f"dedicated_adamw_unexpected_saved="
            f"{_format_name_preview(saved_dedicated_adamw_fqns - current_dedicated_adamw_fqns)} "
            f"fsdp_missing_current={_format_name_preview(current_fsdp_fqns - saved_fsdp_fqns)} "
            f"fsdp_unexpected_saved={_format_name_preview(saved_fsdp_fqns - current_fsdp_fqns)}"
        )

    if local_muon_missing or local_dedicated_adamw_missing or local_fsdp_missing:
        _log(
            log_fn,
            "[Checkpoint][DMuon] optimizer resume local missing state: "
            f"rank={rank} "
            f"muon={_format_name_preview(local_muon_missing)} "
            f"dedicated_adamw={_format_name_preview(local_dedicated_adamw_missing)} "
            f"fsdp={_format_name_preview(local_fsdp_missing)}",
            level=logging.WARNING,
        )

    if required:
        mismatches = {
            "muon_missing_current": current_muon_fqns - saved_dedicated_fqns,
            "muon_unexpected_saved": saved_dedicated_fqns - current_muon_fqns,
            "dedicated_adamw_missing_current": (
                current_dedicated_adamw_fqns - saved_dedicated_adamw_fqns
            ),
            "dedicated_adamw_unexpected_saved": (
                saved_dedicated_adamw_fqns - current_dedicated_adamw_fqns
            ),
        }
        mismatches = {name: values for name, values in mismatches.items() if values}
        incomplete = (
            global_muon_loaded != global_muon_expected
            or global_dedicated_adamw_loaded != global_dedicated_adamw_expected
        )
        if mismatches or incomplete:
            details = "; ".join(
                f"{name}={_format_name_preview(values)}"
                for name, values in mismatches.items()
            )
            raise RuntimeError(
                "Required DMuon optimizer resume is incomplete; refusing to "
                f"cold-start or mix optimizer states. {details}"
            )


def _drop_checkpoint_normalizer_state(state_dict: dict, log_fn: Callable) -> dict:
    """Drop saved normalizer buffers so current-run stats stay authoritative."""
    normalizer_state_prefixes = (
        "action_preprocessor.normalizer",
        "action_processor.normalizer",
    )
    filtered = {
        k: v
        for k, v in state_dict.items()
        if not k.startswith(normalizer_state_prefixes)
    }
    dropped = len(state_dict) - len(filtered)
    if dropped:
        log_fn(
            f"[Checkpoint] Dropped {dropped} checkpoint normalizer entries; "
            "keeping current-run normalizers."
        )
    return filtered


def _restore_shared_state_dict_aliases(
    model: torch.nn.Module, state_dict: dict, log_fn: Callable
) -> dict:
    """Add state-dict aliases for parameters registered through shared modules.

    FSDP2's broadcast loader enumerates every local state-dict key even with
    ``strict=False``. PI0's joint-layer boundary modules intentionally register
    the same VLM/expert layers under a second path, while the full checkpoint
    stores only one name for each shared tensor. Recreate the missing aliases
    before broadcast so the loader does not raise a KeyError.
    """
    if not state_dict:
        return state_dict

    paths_by_module: dict[int, list[tuple[str, torch.nn.Module]]] = {}
    for path, module in model.named_modules(remove_duplicate=False):
        paths_by_module.setdefault(id(module), []).append((path, module))

    added = 0
    for module_paths in paths_by_module.values():
        if len(module_paths) < 2:
            continue
        paths = [path for path, _module in module_paths]
        module = module_paths[0][1]
        local_names = list(module._parameters) + list(module._buffers)
        for local_name in local_names:
            names = [f"{path}.{local_name}" if path else local_name for path in paths]
            source_name = next((name for name in names if name in state_dict), None)
            if source_name is None:
                continue
            for name in names:
                if name not in state_dict:
                    state_dict[name] = state_dict[source_name]
                    added += 1

    # FSDP2 may replace the shared child modules themselves while wrapping,
    # so neither tensor nor module identity remains usable. PI0's joint-layer
    # wrapper has a stable structural alias contract; reconstruct it directly
    # from canonical checkpoint names as the final fallback.
    pi0_alias_patterns = (
        (
            re.compile(r"^(.*)gemma_expert\.model\.layers\.(\d+)\.(.+)$"),
            r"\1_dmuon_joint_layer_boundaries.\2.expert_layer.\3",
        ),
        (
            re.compile(r"^(.*)paligemma\.language_model\.layers\.(\d+)\.(.+)$"),
            r"\1_dmuon_joint_layer_boundaries.\2.vlm_layer.\3",
        ),
    )
    for source_name, value in list(state_dict.items()):
        for pattern, replacement in pi0_alias_patterns:
            if pattern.match(source_name):
                alias_name = pattern.sub(replacement, source_name)
                if alias_name not in state_dict:
                    state_dict[alias_name] = value
                    added += 1
                break
    if added:
        log_fn(f"[Checkpoint] Restored {added} shared state-dict alias key(s).")
    return state_dict


@contextmanager
def _without_pi0_joint_layer_alias_modules(model: torch.nn.Module):
    """Hide PI0's shared joint wrappers from Torch's FSDP2 state-dict walk.

    Torch 2.9 deduplicates shared parameters before broadcast but retains alias
    keys in its metadata, which makes ``broadcast_from_rank0=True`` raise a
    KeyError. The canonical Gemma layer paths contain the same tensors, so load
    through that view and restore the execution wrappers immediately after.
    """
    hidden = []
    for module in model.modules():
        if "_dmuon_joint_layer_boundaries" in module._modules:
            hidden.append(
                (module, module._modules.pop("_dmuon_joint_layer_boundaries"))
            )
    try:
        yield
    finally:
        for module, joint_layers in hidden:
            module._modules["_dmuon_joint_layer_boundaries"] = joint_layers


def _fill_missing_optimizer_states(optim_state_dict: dict, log_fn: Callable) -> int:
    """Represent checkpoint parameters that have not accumulated state yet.

    AdamW creates state lazily, so a parameter that has never received a
    gradient is present in ``param_groups[*].params`` but absent from
    ``state``. Torch 2.9's distributed checkpoint loader assumes every
    trainable parameter has an entry and raises ``KeyError`` while splitting a
    full optimizer state dict. An empty entry preserves AdamW's lazy-init
    semantics and lets the loader keep the parameter-group ordering intact.
    """
    state = optim_state_dict.get("state")
    param_groups = optim_state_dict.get("param_groups")
    if not isinstance(state, dict) or not isinstance(param_groups, list):
        return 0
    if state and all(isinstance(key, int) for key in state):
        return 0

    missing = []
    for group in param_groups:
        if not isinstance(group, dict):
            continue
        for fqn in group.get("params", []):
            if isinstance(fqn, str) and fqn not in state:
                state[fqn] = {}
                missing.append(fqn)
    if missing:
        log_fn(
            "[Checkpoint] Added empty optimizer state for "
            f"{len(missing)} parameter(s) that had not accumulated state."
        )
    return len(missing)


def _capture_ema_shadow_via_model(
    *,
    model: torch.nn.Module,
    ema_state_dict: dict,
    options: StateDictOptions,
    ema_shadow: dict,
) -> None:
    """Load full EMA weights temporarily, capture local shards, restore live weights."""
    live_params = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    try:
        with _without_pi0_joint_layer_alias_modules(model):
            set_model_state_dict(
                model,
                model_state_dict=ema_state_dict,
                options=options,
            )
        ema_shadow.clear()
        ema_shadow.update(
            {
                name: param.detach().clone()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
        )
    finally:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(live_params[name])


def _load_fsdp2_or_dmuon_full(
    *,
    checkpoint_path: str,
    model,
    optimizer,
    lr_scheduler,
    is_dmuon: bool,
    ws_mismatch: bool,
    ema_shadow: Optional[dict],
    require_optimizer_state: bool,
    require_scheduler_state: bool,
    require_ema_state: bool,
    log_fn: Callable,
) -> None:
    """Load FSDP2 (or DMuon) model + optimizer from a full-state-dict ckpt.

    FSDP2 model path: every rank deserializes the full model from shared
    storage and ``set_model_state_dict`` reshards it to the current mesh.
    The optimizer still deserializes on rank 0 and uses broadcast reshard.

    DMuon path: every rank MUST load the full state dict from disk.
    ``dmuon.set_model_state_dict`` / ``set_optimizer_state_dict`` iterate
    ``fqn_to_dp`` and skip any FQN not present in the provided dict — so
    if only rank 0 has the data, new owners on other ranks (after a
    cross-ws resume) silently miss their assigned params and
    ``_owned_data`` stays at fresh-init (random weights), producing a
    massive post-resume loss spike. The ckpt files live on CPFS and are
    shared, so per-rank reads are essentially free.
    """
    is_main = dist.get_rank() == 0 if dist.is_initialized() else True
    safetensors_path = os.path.join(checkpoint_path, "model.safetensors")
    optim_path = os.path.join(checkpoint_path, "optimizer.pt")
    ema_path = os.path.join(checkpoint_path, "model_ema.safetensors")

    # --- model ---
    if is_dmuon:
        if not os.path.exists(safetensors_path):
            raise FileNotFoundError(
                f"DMuon resume requires {safetensors_path} on every rank."
            )
        # Every rank loads the full state dict so new owners (after a
        # cross-ws reshard, which re-runs dedicate_params and may assign
        # FQNs to different ranks) each see their own FQN in the dict.
        # dmuon.set_model_state_dict is FQN-keyed and only the new owner
        # writes into _owned_data, so passing the full dict on every
        # rank is correct (and required) for the cross-ws case.
        model_sd = _drop_checkpoint_normalizer_state(
            load_file(safetensors_path), log_fn
        )
        model_sd = _strip_compiled_orig_mod_keys(model_sd)
        import dmuon

        dmuon.set_model_state_dict(
            model,
            _pack_live_model_state(
                model,
                _prepare_model_state(model, model_sd, require_all=True, log_fn=log_fn),
            ),
        )
        log_fn("[Checkpoint] DMuon model state loaded.")
    else:
        if not os.path.exists(safetensors_path):
            raise FileNotFoundError(
                f"FSDP2 full resume requires {safetensors_path} on every rank."
            )
        model_sd = _drop_checkpoint_normalizer_state(
            load_file(safetensors_path), log_fn
        )
        model_sd = {
            name: value
            for name, value in model_sd.items()
            if "._dmuon_joint_layer_boundaries." not in name
        }
        model_sd = _pack_live_model_state(
            model,
            _prepare_model_state(
                model, model_sd, require_all=True, log_fn=log_fn
            ),
        )
        options = StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
            # Some PyTorch builds cannot broadcast a rank-0 full state dict
            # through joint video/action FSDP blocks: non-main ranks with an
            # empty local dict raise KeyError for the first block parameter.
            # CPFS/shared storage lets every rank read the same full model.
            broadcast_from_rank0=False,
            strict=False,
        )
        with _without_pi0_joint_layer_alias_modules(model):
            set_model_state_dict(
                model,
                model_state_dict=model_sd,
                options=options,
            )
        log_fn("[Checkpoint] FSDP2 model state loaded (per-rank full read).")
    del model_sd
    gc.collect()

    # --- EMA ---
    if ema_shadow is not None:
        if is_dmuon:
            if require_ema_state:
                raise NotImplementedError(
                    "Required EMA resume is not implemented for DMuon checkpoints."
                )
        elif os.path.exists(ema_path):
            if is_main:
                ema_sd = _drop_checkpoint_normalizer_state(load_file(ema_path), log_fn)
                ema_sd = {
                    name: value
                    for name, value in ema_sd.items()
                    if "._dmuon_joint_layer_boundaries." not in name
                }
            else:
                ema_sd = {}
            if ema_sd:
                ema_sd = _pack_live_model_state(
                    model,
                    _prepare_model_state(
                        model, ema_sd, require_all=True, log_fn=log_fn
                    ),
                )
            ema_options = StateDictOptions(
                full_state_dict=True,
                cpu_offload=True,
                broadcast_from_rank0=True,
                strict=False,
            )
            _capture_ema_shadow_via_model(
                model=model,
                ema_state_dict=ema_sd,
                options=ema_options,
                ema_shadow=ema_shadow,
            )
            log_fn(
                f"[Checkpoint] EMA state loaded into {len(ema_shadow)} local "
                "shadow tensor(s); live model restored."
            )
            del ema_sd
            gc.collect()
        elif require_ema_state:
            raise FileNotFoundError(f"Required EMA checkpoint not found: {ema_path}")

    # --- optimizer ---
    if os.path.exists(optim_path):
        if is_dmuon:
            # Same rationale as model_sd: every rank needs full optim state.
            optim_sd = torch.load(optim_path, map_location="cpu", weights_only=False)
            _strip_fused_flags(optim_sd)
            optim_sd = _strip_compiled_orig_mod_optimizer(optim_sd)
        elif is_main:
            # FSDP2 optimizer restore reshards the full optimizer state via the
            # distributed backend. Loading rank-0 state on CUDA avoids a CPU
            # DTensor/backend path that fails under NCCL-only process groups.
            map_location = (
                torch.device("cuda", torch.cuda.current_device())
                if torch.cuda.is_available()
                else "cpu"
            )
            optim_sd = torch.load(
                optim_path, map_location=map_location, weights_only=False
            )
            _strip_fused_flags(optim_sd)
            _fill_missing_optimizer_states(optim_sd, log_fn)
        else:
            optim_sd = {}

        try:
            if is_dmuon:
                import dmuon

                dmuon.set_optimizer_state_dict(model, optimizer, optim_sd)
                log_fn("[Checkpoint] DMuon optimizer state loaded.")
                _log_dmuon_optimizer_resume_diagnostics(
                    model=model,
                    optimizer=optimizer,
                    optim_sd=optim_sd,
                    required=require_optimizer_state,
                    log_fn=log_fn,
                )
            else:
                options = StateDictOptions(
                    full_state_dict=True,
                    cpu_offload=False,
                    broadcast_from_rank0=True,
                )
                with _without_pi0_joint_layer_alias_modules(model):
                    set_optimizer_state_dict(
                        model,
                        optimizers=optimizer,
                        optim_state_dict=optim_sd,
                        options=options,
                    )
                log_fn(
                    "[Checkpoint] FSDP2 optimizer state loaded "
                    "(reshard via broadcast)."
                )
        except (ValueError, RuntimeError, TypeError, KeyError) as e:
            # CUDA OOM is not a layout incompatibility: rank 0 materializes the
            # full unsharded optimizer state on GPU here, and swallowing an OOM
            # would silently cold-start momentum mid-run. Fail loudly instead.
            if isinstance(e, RuntimeError) and "out of memory" in str(e).lower():
                raise
            if require_optimizer_state:
                raise RuntimeError(
                    "Required optimizer resume failed; refusing to cold-start "
                    "an intentional full-state continuation."
                ) from e
            # Most likely a legacy FSDP1 consolidated OSD (flat_param-specific).
            _log(
                log_fn,
                f"[Checkpoint] Optimizer state incompatible with current "
                f"layout ({e!r}); cold-starting optimizer. Model weights are "
                f"loaded; momentum resets to zero.",
                level=logging.WARNING,
            )
        del optim_sd
        gc.collect()
    else:
        if require_optimizer_state:
            raise FileNotFoundError(
                f"Required optimizer checkpoint not found: {optim_path}"
            )
        _log(
            log_fn,
            "[Checkpoint] optimizer.pt not found; cold-starting optimizer.",
            level=logging.WARNING,
        )

    _resume_scheduler_state(
        checkpoint_path=checkpoint_path,
        lr_scheduler=lr_scheduler,
        require_scheduler_state=require_scheduler_state,
        log_fn=log_fn,
    )


def _resume_ddp_optimizer_scheduler(
    *,
    checkpoint_path: str,
    optimizer,
    lr_scheduler,
    require_optimizer_state: bool,
    require_scheduler_state: bool,
    log_fn: Callable,
) -> None:
    """Restore optimizer / scheduler for DDP layouts (single-file)."""
    optimizer_path = os.path.join(checkpoint_path, "optimizer.pt")
    if os.path.exists(optimizer_path):
        try:
            optim_sd = torch.load(
                optimizer_path, map_location="cpu", weights_only=False
            )
            _strip_fused_flags(optim_sd)
            optimizer.load_state_dict(optim_sd)
            log_fn("[Checkpoint] Optimizer state loaded (single file).")
        except (ValueError, RuntimeError) as e:
            if require_optimizer_state:
                raise RuntimeError(
                    "Required optimizer resume failed; refusing to rebase "
                    "learning rate without optimizer progress."
                ) from e
            _log(
                log_fn,
                f"Failed to load optimizer state dict, "
                f"optimizer will be re-initialized. Error: {e}",
                level=logging.WARNING,
            )
    elif require_optimizer_state:
        raise FileNotFoundError(
            f"Required optimizer checkpoint not found: {optimizer_path}"
        )

    _resume_scheduler_state(
        checkpoint_path=checkpoint_path,
        lr_scheduler=lr_scheduler,
        require_scheduler_state=require_scheduler_state,
        log_fn=log_fn,
    )


def _resume_scheduler_state(
    *,
    checkpoint_path: str,
    lr_scheduler,
    require_scheduler_state: bool,
    log_fn: Callable,
) -> bool:
    """Restore scheduler progress and optionally make it a hard requirement."""
    sched_path = os.path.join(checkpoint_path, "scheduler.pt")
    if not os.path.exists(sched_path):
        if require_scheduler_state:
            raise FileNotFoundError(
                f"Required scheduler checkpoint not found: {sched_path}"
            )
        return False

    try:
        lr_scheduler.load_state_dict(
            torch.load(sched_path, map_location="cpu", weights_only=False)
        )
    except (ValueError, RuntimeError, KeyError, TypeError) as e:
        if require_scheduler_state:
            raise RuntimeError(
                "Required scheduler resume failed; refusing to rebase learning "
                "rate without scheduler progress."
            ) from e
        _log(
            log_fn,
            f"Scheduler load failed ({e}); keeping fresh state.",
            level=logging.WARNING,
        )
        return False

    log_fn(f"[Checkpoint] Scheduler state loaded ({sched_path}).")
    return True


def _load_legacy_fsdp1_full(
    *,
    checkpoint_path: str,
    model,
    is_fsdp2: bool,
    is_dmuon: bool,
    model_class,
    try_harder: bool,
    log_fn: Callable,
) -> None:
    """Load a pre-migration FSDP1 ckpt: weights only, optimizer cold-starts.

    The per-rank ``optimizer_rank{N}.pt`` files use FSDP1's flat_param
    layout, which cannot be resharded into FSDP2's DTensor layout. The
    only safe action is to load the rank-0 ``model.safetensors`` (which
    is layout-agnostic) and let the optimizer warm up from scratch.
    """
    inner_resume = {
        "ckpt": os.path.join(checkpoint_path, "model.safetensors"),
        "try_harder": try_harder,
    }
    _load_weights_into_model(
        model=model,
        resume_config=inner_resume,
        is_fsdp2=is_fsdp2,
        is_dmuon=is_dmuon,
        model_class=model_class,
        log_fn=log_fn,
    )
    _log(
        log_fn,
        f"Legacy FSDP1 ckpt detected at {checkpoint_path}: model weights "
        f"loaded, but per-rank optimizer files cannot reshard into FSDP2. "
        f"Optimizer state DROPPED — it will warm up from scratch. For long "
        f"resume runs prefer a fresh FSDP2 ckpt; for short runs the loss "
        f"bump is usually negligible.",
        level=logging.WARNING,
    )


def _validate_rng_checkpoint(checkpoint_path: str, *, rank: int,
                             seed_across_ranks: str) -> dict:
    """Read and validate rank-local RNG without touching process-global state."""
    path = os.path.join(checkpoint_path, f"rng_state_rank_{rank}.pt")
    legacy_path = os.path.join(checkpoint_path, "rng_state.pt")
    if not os.path.isfile(path):
        if seed_across_ranks == "different" or not os.path.isfile(legacy_path):
            raise FileNotFoundError("Required rank-local training RNG checkpoint is missing")
        path = legacy_path
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not {"torch", "numpy", "python"} <= set(state):
        raise ValueError("Training RNG checkpoint is incomplete")
    for key in ("torch", "cuda"):
        if key in state:
            value = state[key]
            if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 \
                    or value.device.type != "cpu" or value.ndim != 1:
                raise ValueError(f"Training RNG tensor {key} is invalid")
    # Validate complete generator states before committing any live training
    # state. Shape alone accepts malformed tensors rejected by set_rng_state.
    torch.Generator(device="cpu").set_state(state["torch"])
    if "cuda" in state:
        if not torch.cuda.is_available():
            raise RuntimeError("Cannot validate a CUDA training RNG checkpoint without CUDA")
        torch.Generator(device="cuda").set_state(state["cuda"])
    # These setters validate the complete saved tuple against a temporary RNG,
    # not the live Python, NumPy or torch streams.
    np.random.RandomState().set_state(state["numpy"])
    random.Random().setstate(state["python"])
    return state


def _resume_rng(
    checkpoint_path: str,
    log_fn: Callable,
    *,
    seed_across_ranks: str = "same",
) -> str:
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank_path = os.path.join(checkpoint_path, f"rng_state_rank_{rank}.pt")
    legacy_path = os.path.join(checkpoint_path, "rng_state.pt")
    rank_files = {
        int(match.group(1))
        for name in os.listdir(checkpoint_path)
        if (match := re.fullmatch(r"rng_state_rank_(\d+)\.pt", name))
    }

    if rank_files:
        missing_ranks = sorted(set(range(world_size)) - rank_files)
        if missing_ranks:
            raise FileNotFoundError(
                "Per-rank RNG checkpoint is incomplete for the current world "
                f"size: missing_ranks={missing_ranks}, available={sorted(rank_files)}"
            )
        path = rank_path
        source = "per_rank"
    else:
        if seed_across_ranks == "different":
            raise FileNotFoundError(
                "Rank-local training RNG resume requires rng_state_rank_<rank>.pt "
                "for every rank; refusing to fall back to shared rng_state.pt."
            )
        if not os.path.exists(legacy_path):
            raise FileNotFoundError(
                f"Training checkpoint has no RNG state under {checkpoint_path}"
            )
        path = legacy_path
        source = "legacy_shared"
        _log(
            log_fn,
            "Resuming legacy shared RNG state on every rank.",
            level=logging.WARNING,
        )

    restore_error = None
    try:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        missing_keys = {"torch", "numpy", "python"} - set(sd)
        if missing_keys:
            raise KeyError(f"missing RNG keys: {sorted(missing_keys)}")
        if "torch" in sd:
            torch.set_rng_state(sd["torch"])
        if "cuda" in sd and torch.cuda.is_available():
            torch.cuda.set_rng_state(sd["cuda"])
        if "numpy" in sd:
            np.random.set_state(sd["numpy"])
        if "python" in sd:
            random.setstate(sd["python"])
    except Exception as exc:
        restore_error = f"rank={rank}: {type(exc).__name__}: {exc}"

    if dist.is_initialized():
        restore_errors = [None] * world_size
        dist.all_gather_object(restore_errors, restore_error)
    else:
        restore_errors = [restore_error]
    restore_errors = [error for error in restore_errors if error is not None]
    if restore_errors:
        raise RuntimeError(
            f"Required per-rank RNG resume failed from {checkpoint_path}: "
            f"errors={restore_errors}"
        )
    log_fn(
        f"[Checkpoint] RNG state restored from {os.path.basename(path)} "
        f"(source={source})."
    )
    return source


def _resume_grad_scaler(checkpoint_path: str, grad_scaler, log_fn: Callable) -> None:
    path = os.path.join(checkpoint_path, "grad_scaler.pt")
    if not os.path.exists(path):
        _log(
            log_fn,
            "grad_scaler.pt not found; GradScaler stays fresh.",
            level=logging.WARNING,
        )
        return
    try:
        grad_scaler.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=False)
        )
        log_fn("[Checkpoint] GradScaler state restored.")
    except (RuntimeError, ValueError, TypeError, KeyError) as e:
        _log(
            log_fn,
            f"GradScaler load failed ({e}); keeping fresh state.",
            level=logging.WARNING,
        )


def _load_weights_into_model(
    *,
    model: torch.nn.Module,
    resume_config: dict,
    is_fsdp2: bool = False,
    is_dmuon: bool = False,
    model_class,
    log_fn: Callable,
) -> None:
    """Weights-only load for single .safetensors / .pth sources."""
    if is_dmuon or is_fsdp2:
        src = resume_config["ckpt"]
        is_main = dist.get_rank() == 0 if dist.is_initialized() else True
        # DMuon needs the full state dict on every rank (FQN-keyed lookup;
        # see _load_fsdp2_or_dmuon_full above). FSDP2 with
        # broadcast_from_rank0=True only needs rank 0 to read.
        if is_dmuon or is_main:
            if src.endswith(".safetensors"):
                state_dict = load_file(src)
            else:
                state_dict = torch.load(src, map_location="cpu", weights_only=False)
                if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
            state_dict = _drop_checkpoint_normalizer_state(state_dict, log_fn)
        else:
            state_dict = {}
        if is_dmuon:
            import dmuon

            dmuon.set_model_state_dict(
                model,
                _pack_live_model_state(
                    model,
                    _prepare_model_state(
                        model, state_dict, require_all=False, log_fn=log_fn
                    ),
                ),
            )
            log_fn(f"[DMuon] Loaded model weights from {src}")
        else:
            state_dict = _pack_live_model_state(
                model,
                _prepare_model_state(
                    model, state_dict, require_all=False, log_fn=log_fn
                ),
            )
            options = StateDictOptions(
                full_state_dict=True,
                cpu_offload=True,
                broadcast_from_rank0=True,
                strict=False,
            )
            set_model_state_dict(
                model,
                model_state_dict=state_dict,
                options=options,
            )
            log_fn(f"[FSDP2] Loaded model weights from {src}")
    else:
        # DDP / unwrapped.
        unwrapped_model = model.module if isinstance(model, DDP) else model
        load_weights(
            model=unwrapped_model,
            resume_config=resume_config,
            model_class=model_class,
            log_fn=log_fn,
        )


def finalize_save(log_fn: Optional[Callable] = None) -> None:
    """Barrier + GC hygiene after a checkpoint write. Trainer calls this."""
    if dist.is_initialized():
        dist.barrier()
    gc.collect()
    torch.cuda.empty_cache()
    if log_fn:
        pass  # trainer already logs the "Saved checkpoint to X" message


_STEP_CHECKPOINT_DIR = re.compile(r"^(\d+)_(\d+)$")


def stale_step_checkpoints(save_path: str, keep_last: int, keep_path: str) -> list:
    """The step checkpoints (``<save_path>/<epoch>_<step>`` directories) beyond the newest
    ``keep_last``, oldest first. ``keep_path`` (the checkpoint just written) always counts as
    kept, whatever its step; epoch-only directories, logs and every other entry are never
    listed. ``keep_last <= 0`` keeps everything."""
    if keep_last <= 0 or not os.path.isdir(save_path):
        return []
    keep_real = os.path.realpath(keep_path)
    others = []
    for name in os.listdir(save_path):
        match = _STEP_CHECKPOINT_DIR.match(name)
        path = os.path.join(save_path, name)
        if match is None or not os.path.isdir(path) or os.path.islink(path):
            continue
        if os.path.realpath(path) == keep_real:
            continue
        others.append((int(match.group(2)), int(match.group(1)), path))
    others.sort()
    return [path for _, _, path in others[: max(0, len(others) - (keep_last - 1))]]


def prune_step_checkpoints(
    save_path: str, keep_last: int, keep_path: str, log_fn: Optional[Callable] = None
) -> list:
    """Delete ``stale_step_checkpoints``; returns the removed paths. Main process only, after
    the save's barrier (``finalize_save``), so ``keep_path`` is complete on every rank."""
    removed = []
    for path in stale_step_checkpoints(save_path, keep_last, keep_path):
        try:
            shutil.rmtree(path)
            removed.append(path)
        except OSError as exc:
            if log_fn:
                log_fn(f"[checkpoint.keep_last] could not remove {path}: {exc}")
    if log_fn and removed:
        log_fn(f"[checkpoint.keep_last={keep_last}] removed {removed}")
    return removed
