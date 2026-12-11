"""ActionProcessor base class, registry, and registration decorator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.base import Processor


# ======================================================================
# Registry
# ======================================================================

ACTION_PROCESSOR_REGISTRY: Dict[str, type] = {}


def register_action_processor(name: str) -> Callable:
    """Decorator to register an ActionProcessor implementation."""
    def decorator(cls: type) -> type:
        ACTION_PROCESSOR_REGISTRY[name] = cls
        return cls
    return decorator


# ======================================================================
# Abstract base
# ======================================================================

class BaseActionProcessor(Processor):
    """Abstract base for action processing strategies."""

    @abstractmethod
    def process(
        self,
        episode: Episode,
        frame_idx: int,
        local_idx: int,
        is_train: bool = True,
        rng: Optional[np.random.RandomState] = None,
    ) -> Dict[str, Any]:
        """Extract action windows and proprioception for the given frame.

        Valid frames are read directly from ``episode.no_static_frames``
        (set by the filter chain), falling back to the full frame range.
        """
        ...

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "BaseActionProcessor":
        """Build an ActionProcessor from a config dict.

        Supports both ``{"type": "default", "params": {...}}`` and
        flat format ``{"predict_action_keys": [...], ...}`` (treated as
        default type with the entire dict as params).

        Globals: if ``cfg`` contains ``"_globals"`` (injected by
        ``X2RobotDataset.from_config``), ``params.use_globals`` entries are
        resolved into constructor params via ``resolve_params_with_globals``.
        Explicit global references must not conflict with local params for
        the same constructor argument.
        """
        proc_type = cfg.get("type", "default")
        proc_cls = ACTION_PROCESSOR_REGISTRY.get(proc_type)
        if proc_cls is None:
            raise ValueError(
                f"Unknown action processor type {proc_type!r}. "
                f"Available: {list(ACTION_PROCESSOR_REGISTRY.keys())}"
            )
        from x2robot_dataset_v2.common.globals_config import resolve_params_with_globals
        params = resolve_params_with_globals(cfg, proc_cls)
        return proc_cls(**params)


__all__ = [
    "ACTION_PROCESSOR_REGISTRY",
    "BaseActionProcessor",
    "register_action_processor",
]
