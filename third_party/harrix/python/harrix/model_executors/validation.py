"""Two ways to validate a configuration value, written once each.

These existed in 24 copies across the vga package alone, in two shapes that
are genuinely different and were each duplicated several times:

    Checks(...).<check>(mapping, key, name)   pull a value out of a parsed
                                              document; a bad file raises
                                              ValueError naming the path
    <check>(value, name)                      check a value already in hand

The mapping shape had a trap worth naming. vga/config.py spelled it
``(section, name, key)`` and vga/deployment.py spelled it
``(value, key, name)`` -- same helper names, same concept, opposite order,
and both of the trailing parameters are strings. Moving a line of validation
between the two files transposed the field path into the error message and
nothing could catch it: the result is still two strings in two slots.

One order now exists. ``Checks`` also binds the document kind ("VGA inference
config" / "VGA deployment manifest") once at construction, so the wording each
caller had is preserved without every call site repeating it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class Checks:
    """Validators for one kind of configuration document.

    ``what`` appears only in the "requires" message, which is why it is bound
    here rather than passed: it is a property of the document being read, not
    of the field being read out of it.
    """

    def __init__(self, what: str):
        self.what = what

    def mapping(self, value: Mapping[str, Any], key: str, name: str) -> dict[str, Any]:
        result = value.get(key)
        if not isinstance(result, Mapping):
            raise ValueError(f"{self.what} requires '{name}.{key}'")
        return dict(result)

    def section(self, raw: Mapping[str, Any], name: str) -> dict[str, Any]:
        """A top-level block, named by itself rather than by parent.key."""

        value = raw.get(name)
        if not isinstance(value, Mapping):
            raise ValueError(f"{self.what} requires '{name}'")
        return dict(value)

    def keys(self, value: Mapping[str, Any], allowed: set[str], name: str) -> None:
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown {self.what} fields in {name}: {unknown}")

    def required(self, value: Mapping[str, Any], key: str, name: str):
        if key not in value:
            raise ValueError(f"{self.what} requires '{name}.{key}'")
        return value[key]

    def text(self, value: Mapping[str, Any], key: str, name: str) -> str:
        result = self.required(value, key, name)
        if not isinstance(result, str) or not result:
            raise ValueError(f"{name}.{key} must be a non-empty string")
        return result

    def integer(
        self, value: Mapping[str, Any], key: str, name: str, *, minimum: int = 1
    ) -> int:
        result = self.required(value, key, name)
        if isinstance(result, bool) or not isinstance(result, int) or result < minimum:
            raise ValueError(f"{name}.{key} must be an integer >= {minimum}")
        return result

    def boolean(self, value: Mapping[str, Any], key: str, name: str) -> bool:
        result = self.required(value, key, name)
        if not isinstance(result, bool):
            raise ValueError(f"{name}.{key} must be a boolean")
        return result

    def number(self, value: Mapping[str, Any], key: str, name: str) -> float:
        result = self.required(value, key, name)
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            raise ValueError(f"{name}.{key} must be a number")
        result = float(result)
        if not math.isfinite(result):
            raise ValueError(f"{name}.{key} must be finite")
        return result

    def integer_map(
        self, value: Mapping[str, Any], key: str, name: str, *, minimum: int = 1
    ) -> dict[str, int]:
        raw = self.mapping(value, key, name)
        if not raw:
            raise ValueError(f"{name}.{key} must not be empty")
        result = {}
        for item, dimension in raw.items():
            if not isinstance(item, str) or not item:
                raise ValueError(f"{name}.{key} keys must be non-empty strings")
            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension < minimum
            ):
                raise ValueError(f"{name}.{key}.{item} must be a positive integer")
            result[item] = dimension
        return result

    def integer_mapping(
        self, section: Mapping[str, Any], name: str, *, minimum: int = 1
    ) -> dict[str, int]:
        """``integer_map`` for a top-level block, named like ``section``."""

        dimensions = self.section(section, name)
        if not dimensions:
            raise ValueError(f"{name} must not be empty")
        result = {}
        for key, value in dimensions.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{name} keys must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name}.{key} must be an integer >= {minimum}")
            result[key] = value
        return result

    def integer_list(
        self, value: Mapping[str, Any], key: str, name: str, *, minimum: int = 1
    ) -> tuple[int, ...]:
        raw = self.required(value, key, name)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{name}.{key} must be a non-empty list")
        result = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int) or item < minimum:
                raise ValueError(f"{name}.{key} values must be integers >= {minimum}")
            result.append(item)
        if len(set(result)) != len(result):
            raise ValueError(f"{name}.{key} contains duplicate values")
        return tuple(result)

    def number_list(
        self, value: Mapping[str, Any], key: str, name: str
    ) -> tuple[float, ...]:
        raw = self.required(value, key, name)
        if not isinstance(raw, list):
            raise ValueError(f"{name}.{key} must be a list")
        result = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{name}.{key} values must be numbers")
            item = float(item)
            if not math.isfinite(item):
                raise ValueError(f"{name}.{key} values must be finite")
            result.append(item)
        return tuple(result)


def resolve_path(base: Path, value) -> Path:
    """Expand a configured path against the directory that declared it."""

    resolved = Path(os.path.expandvars(str(value)))
    return resolved.resolve() if resolved.is_absolute() else (base / resolved).resolve()


# ---- the value shape: something already in hand ----


def positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def non_negative_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def boolean(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value


def finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


__all__ = [
    "Checks",
    "boolean",
    "finite_number",
    "non_negative_integer",
    "positive_integer",
    "resolve_path",
]
