"""x2robot_dataset v1 backend.

Registers the v1 backend module so :func:`wall_x.data.build_data` and
:func:`wall_x.data.backend_for` can dispatch to it. The module exposes
multiple operation verbs — wall-x consumer code calls
``backend_for("x2robot_v1").<verb>(...)`` so the closed-source
``x2robot_dataset`` import chain is confined to this directory.

Verbs (call as ``backend_for('x2robot_v1').<name>``):

Configuration / dispatch
- ``build(cfg, ctx) -> DataBundle``                — main trainer entry
- ``load_x2r_data_config(cfg)``                    — typed-cfg → X2RDataConfig
- ``load_x2r_data_config_from_yaml_dict(yaml_dict)`` — flat-yaml fallback
- ``get_dataset_config_cls(name)``                 — legacy HFTrainer dispatch
- ``get_dataset_cls(config_obj)``                  — legacy HFTrainer dispatch

Processors
- ``make_vg_processor(data_config, normalizer_action, normalizer_propri)``
- ``make_paligemma_tokenizer(max_len)``            — PI05 inference tokenizer
- ``tokenize_batch_pi0(...)``                      — PI05 instruction tokenizer
- ``resolve_distribute_caption(raw, weights)``     — VG caption mixer

Datasets (classes — instantiate as ``backend.OpenLoopDataset(...)``)
- ``OpenLoopDataset``                              — v1 trajectory eval dataset
- ``VideoLazyDataset``                             — lazy video reader for stats
- ``PaliGemmaProcessorAdapter``                    — image+text adapter (PI0)

Loader factories
- ``make_vg_dynamic_dataset(data_config, processor, rank, world_size)``
- ``make_openloop_dataset(model_config, ...)``     — VGA-style openloop dataset
- ``load_vg_dataset(data_config, rank, world_size, normalizer_*)``
- ``load_pi0_dataset(data_config, processor, normalizer_*, ...)``
- ``load_uwm_data(rank, world_size, ...)``         — legacy UWM/VGA training entry

Resume / checkpoint
- ``load_episode_indices(checkpoint_path, rank)``  — v1 episode pool offsets

If this whole directory is absent from the distribution the
``register_module`` call below never runs, and any
``backend_for('x2robot_v1').<verb>(...)`` call gets a friendly
"backend not installed" RuntimeError instead of an ImportError on a
private symbol name.
"""

from __future__ import annotations

import sys

from wall_x.data._registry import record_import_error, register_module


# --- verb implementations ------------------------------------------------
#
# All ``x2robot_dataset.*`` imports are kept inside the function body so
# importing this module does not pull in the closed-source dep until a
# verb is actually called.


def build(cfg, ctx):
    """Backend Protocol entry — returns a DataBundle."""
    from wall_x.data.backends.x2robot_v1.build import build as _build

    return _build(cfg, ctx)


def load_x2r_data_config(cfg):
    """Build an X2RDataConfig from a typed TrainConfig (auto-detects Path A vs C)."""
    from wall_x.trainer.adapters.base_adapter import (
        load_x2r_data_config as _load,
    )

    return _load(cfg)


def load_x2r_data_config_from_yaml_dict(yaml_dict):
    """Build an X2RDataConfig from a legacy flat yaml dict.

    Used by inference paths (``vga_wrapper`` / ``infer_config``) when the
    typed TrainConfig load failed and they need to fall back to the
    historical flat ``{"data": ..., "dof_config": ...}`` layout.
    """
    from x2robot_dataset.configs.config import X2RDataConfig

    return X2RDataConfig.from_yaml_dict(yaml_dict)


def make_vg_processor(data_config, normalizer_action=None, normalizer_propri=None):
    """Construct a VGDataProcessor configured with the given normalizers."""
    from x2robot_dataset.processors.vg_processor import VGDataProcessor

    return VGDataProcessor(
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        config=data_config,
    )


def make_vg_dynamic_dataset(data_config, processor, rank, world_size):
    """Construct a VGDynamicRobotDataset (VGA training dataset)."""
    from x2robot_dataset.datasets.vg_dynamic_robot_dataset import (
        VGDynamicRobotDataset,
    )

    return VGDynamicRobotDataset(
        data_config=data_config,
        processor=processor,
        rank=rank,
        world_size=world_size,
    )


def make_openloop_dataset(
    model_config,
    processor=None,
    action_tokenizer=None,
    normalizer_action=None,
    normalizer_propri=None,
    episodes_path=None,
    episode_index=0,
):
    """Construct an OpenLoopDataset for VGA / openloop evaluation.

    Lives in the v1 backend because the underlying ``VGDataProcessor`` +
    ``X2RDataConfig`` are v1-only concepts. The dataset class itself is
    still defined in :mod:`wall_x.model.vga.openloop_visualization` for
    historical reasons; this verb is the backend-agnostic entry point.
    """
    from wall_x.model.vga.openloop_visualization import OpenLoopDataset

    return OpenLoopDataset(
        model_config=model_config,
        processor=processor,
        action_tokenizer=action_tokenizer,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
        episodes_path=episodes_path,
        episode_index=episode_index,
    )


def make_paligemma_tokenizer(max_len: int = 48):
    """Construct a PaligemmaTokenizer for PI05 inference."""
    from x2robot_dataset.processors.pi_processor import PaligemmaTokenizer

    return PaligemmaTokenizer(max_len=max_len)


def tokenize_batch_pi0(*args, **kwargs):
    """PI05 tokenization helper used by ``model/pi0/data_converter.py`` at
    inference time. Routes to ``x2robot_dataset.utils.preprocessing.tokenize_batch``.
    """
    from x2robot_dataset.utils.preprocessing import tokenize_batch

    return tokenize_batch(*args, **kwargs)


def resolve_distribute_caption(raw, distribute_weights):
    """VG processor helper used by precompute_text_feature for caption mixing."""
    from x2robot_dataset.processors.vg_processor import _resolve_distribute_caption

    return _resolve_distribute_caption(raw, distribute_weights)


def load_uwm_data(
    rank=0,
    world_size=1,
    dataload_config=None,
    train_processor=None,
    val_processor=None,
    train_action_tokenizer=None,
    val_action_tokenizer=None,
    accelerator=None,
    batch_size=None,
    dataset_config_path=None,
    normalizer_action=None,
    normalizer_propri=None,
):
    """Legacy VGA/UWM data loader entry."""
    from wall_x.data.backends.x2robot_v1.legacy_registry import (
        load_uwm_data as _load_uwm,
    )

    return _load_uwm(
        rank=rank,
        world_size=world_size,
        dataload_config=dataload_config,
        train_processor=train_processor,
        val_processor=val_processor,
        train_action_tokenizer=train_action_tokenizer,
        val_action_tokenizer=val_action_tokenizer,
        accelerator=accelerator,
        batch_size=batch_size,
        dataset_config_path=dataset_config_path,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
    )


def load_vg_dataset(
    data_config, rank, world_size, normalizer_action=None, normalizer_propri=None
):
    """VGA training data loader (wraps ``processor.load_vg_dataset``)."""
    from wall_x.data.backends.x2robot_v1.processor import (
        load_vg_dataset as _load_vg,
    )

    return _load_vg(
        data_config=data_config,
        rank=rank,
        world_size=world_size,
        normalizer_action=normalizer_action,
        normalizer_propri=normalizer_propri,
    )


def load_pi0_dataset(*args, **kwargs):
    """PI0 training data loader (wraps ``pi0.load_pi0_dataset``)."""
    from wall_x.data.backends.x2robot_v1.pi0 import load_pi0_dataset as _load_pi0

    return _load_pi0(*args, **kwargs)


def load_episode_indices(checkpoint_path: str, rank: int):
    """Read v1 per-rank episode offsets at checkpoint time."""
    from wall_x.data.backends.x2robot_v1.resume import (
        load_episode_indices as _load_idx,
    )

    return _load_idx(checkpoint_path, rank)


def get_dataset_config_cls(name: str):
    """Legacy HFTrainer dispatch: dataset_type → DataConfig class."""
    from wall_x.data.backends.x2robot_v1.legacy_registry import (
        get_dataset_config_cls as _get_cfg_cls,
    )

    return _get_cfg_cls(name)


def get_dataset_cls(config):
    """Legacy HFTrainer dispatch: DataConfig instance → loader callable."""
    from wall_x.data.backends.x2robot_v1.legacy_registry import (
        get_dataset_cls as _get_cls,
    )

    return _get_cls(config)


# Class-shaped verbs — exposed via PEP 562 module ``__getattr__`` so the
# closed-source import only fires the first time a consumer accesses
# the class attribute. Once accessed, the value is cached on the
# module so repeated lookups are O(1) attribute reads.
_LAZY_CLASS_VERBS = {
    "OpenLoopDataset": ("wall_x.data.backends.x2robot_v1.openloop", "OpenLoopDataset"),
    "VideoLazyDataset": (
        "wall_x.data.backends.x2robot_v1.videolazy",
        "VideoLazyDataset",
    ),
    "PaliGemmaProcessorAdapter": (
        "wall_x.data.backends.x2robot_v1.pi0",
        "PaliGemmaProcessorAdapter",
    ),
}


def __getattr__(name):
    """Lazy attribute resolution for class-shaped verbs (PEP 562)."""
    if name in _LAZY_CLASS_VERBS:
        import importlib

        mod_path, attr = _LAZY_CLASS_VERBS[name]
        cls = getattr(importlib.import_module(mod_path), attr)
        # Cache so subsequent lookups skip __getattr__ entirely.
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Surface the lazy class verbs to ``dir(backend)`` / IDE introspection."""
    return sorted(set(globals()).union(_LAZY_CLASS_VERBS))


# --- registration -------------------------------------------------------

try:
    register_module("x2robot_v1", sys.modules[__name__])
except ImportError as _e:
    record_import_error("x2robot_v1", _e)


__all__ = [
    # config / dispatch
    "build",
    "load_x2r_data_config",
    "load_x2r_data_config_from_yaml_dict",
    "get_dataset_config_cls",
    "get_dataset_cls",
    # processors / tokenizers
    "make_vg_processor",
    "make_paligemma_tokenizer",
    "tokenize_batch_pi0",
    "resolve_distribute_caption",
    # loader factories
    "make_vg_dynamic_dataset",
    "make_openloop_dataset",
    "load_vg_dataset",
    "load_pi0_dataset",
    "load_uwm_data",
    # resume
    "load_episode_indices",
    # class verbs (resolved lazily by PEP 562 __getattr__)
    "OpenLoopDataset",
    "VideoLazyDataset",
    "PaliGemmaProcessorAdapter",
]
