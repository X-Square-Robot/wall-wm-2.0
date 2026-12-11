"""GroundingProcessor base class, registry, and registration decorator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict

from x2robot_dataset_v2.processors.base import Processor


# ======================================================================
# Registry
# ======================================================================

GROUNDING_PROCESSOR_REGISTRY: Dict[str, type] = {}


def register_grounding_processor(name: str) -> Callable:
    """Decorator to register a GroundingProcessor implementation."""
    def decorator(cls: type) -> type:
        GROUNDING_PROCESSOR_REGISTRY[name] = cls
        return cls
    return decorator


# ======================================================================
# Abstract base
# ======================================================================

class BaseGroundingProcessor(Processor):
    """Abstract base for grounding processing strategies."""

    @abstractmethod
    def process(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process a sample dict, injecting grounding information."""
        ...

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "BaseGroundingProcessor":
        """Build a GroundingProcessor from a config dict.

        Supports both ``{"type": "default", "params": {...}}`` and
        legacy flat format ``{"point_format": "normalized", ...}``
        (treated as default type with the entire dict as params).
        """
        proc_type = cfg.get("type", "default")
        proc_cls = GROUNDING_PROCESSOR_REGISTRY.get(proc_type)
        if proc_cls is None:
            raise ValueError(
                f"Unknown grounding processor type {proc_type!r}. "
                f"Available: {list(GROUNDING_PROCESSOR_REGISTRY.keys())}"
            )
        from x2robot_dataset_v2.common.globals_config import resolve_params_with_globals
        params = resolve_params_with_globals(cfg, proc_cls)
        return proc_cls(**params)


__all__ = [
    "GROUNDING_PROCESSOR_REGISTRY",
    "BaseGroundingProcessor",
    "register_grounding_processor",
]
