"""Inference adapter registry and factory."""

from __future__ import annotations

from typing import Type

from harrix.e2e_infer.adapters.base import BaseInferAdapter
from harrix.e2e_infer.config import EvalConfig


ADAPTER_REGISTRY: dict[str, Type[BaseInferAdapter]] = {}


def register_adapter(name: str):
    def deco(cls: Type[BaseInferAdapter]):
        if name in ADAPTER_REGISTRY:
            raise ValueError(
                f"adapter {name!r} is already registered "
                f"(cls={ADAPTER_REGISTRY[name].__name__})"
            )
        ADAPTER_REGISTRY[name] = cls
        return cls

    return deco


def build_adapter(cfg: EvalConfig) -> BaseInferAdapter:
    arch = cfg.model.architecture
    cls = ADAPTER_REGISTRY.get(arch)
    if cls is None:
        raise ValueError(_unknown_architecture_message(arch))
    return cls(cfg)


def _unknown_architecture_message(arch: str) -> str:
    """Explain an unresolved architecture, including swallowed import errors.

    A variant that fails to import is only a warning, so the registry can be
    empty or incomplete for a reason recorded minutes earlier in the log. Carry
    that reason into the exception: otherwise the sole symptom is an empty
    registry, which points at the config rather than at the broken import.
    """

    from harrix.e2e_infer.adapters.variants import IMPORT_ERRORS

    message = (
        f"unknown architecture={arch!r}, registered={sorted(ADAPTER_REGISTRY)}"
    )
    if arch in IMPORT_ERRORS:
        return (
            f"{message}. Variant {arch!r} exists but failed to import: "
            f"{IMPORT_ERRORS[arch]}"
        )
    if IMPORT_ERRORS:
        failed = ", ".join(
            f"{name} ({error})" for name, error in sorted(IMPORT_ERRORS.items())
        )
        return f"{message}. Variants that failed to import: {failed}"
    if not ADAPTER_REGISTRY:
        return (
            f"{message}. No variant registered at all and none reported an "
            "import error, so adapters/variants/ was never imported -- build "
            "the adapter through harrix.e2e_infer.adapters.build_adapter "
            "rather than touching ADAPTER_REGISTRY directly."
        )
    return message


def registered_architectures() -> list[str]:
    """Return registered architecture names for diagnostics."""
    return sorted(ADAPTER_REGISTRY)
