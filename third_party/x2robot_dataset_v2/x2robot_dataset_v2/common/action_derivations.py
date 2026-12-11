"""Shared action derivation configuration helpers."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple, Union


def _json_safe(value: Any) -> Any:
    """Return a deterministic JSON-compatible copy for comparison/cache keys."""
    return json.loads(json.dumps(value, sort_keys=True, default=list))


@dataclass(frozen=True)
class VelocityDecomposedSpec:
    """Config for deriving ``velocity_decomposed`` from raw action JSON."""

    enabled: bool = True
    source_keys: Tuple[str, ...] = (
        "velocity_decomposed_odom",
        "velocity_decomposed",
    )
    compute_from: Optional[str] = "car_pose"
    target_key: str = "velocity_decomposed"
    compute_config: Optional[Mapping[str, Any]] = None

    @classmethod
    def from_config(
        cls,
        value: Optional[Union[bool, Mapping[str, Any]]],
    ) -> Optional["VelocityDecomposedSpec"]:
        """Normalize bool/dict YAML values into a typed spec.

        ``None``, ``False``, and ``{}`` mean disabled for compatibility with
        the previous ``if compute_velocity_decomposed:`` behavior.
        """
        if value is None or value is False:
            return None
        if value is True:
            cfg: Dict[str, Any] = {}
        elif isinstance(value, Mapping):
            if not value:
                return None
            cfg = dict(value)
        else:
            raise TypeError(
                "compute_velocity_decomposed must be a bool or mapping, "
                f"got {type(value).__name__}"
            )

        enabled = bool(cfg.get("enabled", True))
        source_keys = tuple(
            cfg.get("source_keys", ("velocity_decomposed_odom", "velocity_decomposed"))
        )
        return cls(
            enabled=enabled,
            source_keys=source_keys,
            compute_from=cfg.get("compute_from", "car_pose"),
            target_key=cfg.get("target_key", "velocity_decomposed"),
            compute_config=copy.deepcopy(cfg.get("compute_config")),
        )

    def canonical(self) -> Dict[str, Any]:
        """Return a stable dict suitable for equality checks and logs."""
        return {
            "enabled": self.enabled,
            "source_keys": list(self.source_keys),
            "compute_from": self.compute_from,
            "target_key": self.target_key,
            "compute_config": _json_safe(self.compute_config),
        }


def resolve_velocity_decomposed_config(
    value: Optional[Union[bool, Mapping[str, Any]]],
) -> Optional[VelocityDecomposedSpec]:
    """Convenience wrapper for call sites that should read like a resolver."""
    return VelocityDecomposedSpec.from_config(value)


__all__ = [
    "VelocityDecomposedSpec",
    "resolve_velocity_decomposed_config",
]
