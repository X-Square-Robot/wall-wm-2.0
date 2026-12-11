"""Deprecated compatibility shim for the unified training-adapter registry.

New code must use ``wall_x.trainer.adapters.ADAPTER_REGISTRY``. Config/weight IO
utilities are not ModelAdapter implementations and must not be registered here.
"""
from __future__ import annotations

import warnings

from wall_x.trainer.adapters import (
    ADAPTER_IMPORT_ERRORS,
    ADAPTER_REGISTRY,
    _register_adapter,
    _ensure_adapter_registered,
)
from wall_x.trainer.adapters.base_adapter import ModelAdapter


def _deprecated(name: str) -> None:
    warnings.warn(
        f"wall_x.model.registry.{name} is deprecated; use the unified training "
        "adapter registry in wall_x.trainer.adapters",
        DeprecationWarning,
        stacklevel=3,
    )


def register_model(model_type: str):
    """Deprecated decorator forwarding to the training registry."""
    def decorator(cls):
        _deprecated("register_model")
        if not issubclass(cls, ModelAdapter):
            raise TypeError(
                f"{cls.__name__} is not a ModelAdapter; config/weight IO "
                "utilities must be used directly, not registered"
            )
        _register_adapter(model_type, cls)
        return cls

    return decorator


def get_adapter(model_type: str, **kwargs):
    """Deprecated alias for instantiating a training adapter."""
    _deprecated("get_adapter")
    _ensure_adapter_registered(model_type)
    if model_type not in ADAPTER_REGISTRY:
        available = ", ".join(sorted(ADAPTER_REGISTRY)) or "(none)"
        detail = ADAPTER_IMPORT_ERRORS.get(model_type)
        raise KeyError(
            f"Unknown model_type '{model_type}'. Available: {available}. "
            f"Did you forget to import the adapter module?"
            + (f" Import error: {detail}" if detail else "")
        )
    return ADAPTER_REGISTRY[model_type](**kwargs)


def list_registered_models() -> list:
    """Deprecated alias for listing training adapter model types."""
    _deprecated("list_registered_models")
    return sorted(ADAPTER_REGISTRY)


def clear_registry():
    """Clear training registrations for isolated tests only."""
    _deprecated("clear_registry")
    ADAPTER_REGISTRY.clear()
    ADAPTER_IMPORT_ERRORS.clear()
