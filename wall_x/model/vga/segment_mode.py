"""Shared validation + resolution for VGA segment-packing modes."""

from __future__ import annotations

from typing import Any, Dict, Optional


VALID_SEGMENT_MODES = frozenset({"none", "segment_isolated"})


def normalize_segment_mode(
    value: Any,
    *,
    field: str,
    default: str = "none",
) -> str:
    """Return a validated segment mode with one stable string representation."""
    mode = default if value is None else value
    if not isinstance(mode, str) or mode not in VALID_SEGMENT_MODES:
        expected = ", ".join(sorted(VALID_SEGMENT_MODES))
        raise ValueError(f"{field} must be one of {{{expected}}}, got {mode!r}")
    return mode


def _read_model_segment_mode(cfg: Any) -> Optional[str]:
    """Raw model.segment_mode from a typed config or a plain dict (else None)."""
    model = getattr(cfg, "model", None)
    if model is not None:
        return getattr(model, "segment_mode", None)
    if isinstance(cfg, dict):
        model_dict = cfg.get("model", {})
        if isinstance(model_dict, dict):
            return model_dict.get("segment_mode")
    return None


def _read_data_segment_mode(cfg: Any) -> Optional[str]:
    """Raw deprecated data.segment_mode from typed config, _raw_data, or dict.

    Reads the same places the generic v2 ``_read_data_option`` reader does so
    the deprecated ``data.segment_mode`` is picked up identically: typed
    ``cfg.data``, then ``cfg._raw_data``, then a flat dict cfg (rejecting a
    nested-vs-flat conflict).
    """
    data = getattr(cfg, "data", None)
    if data is not None:
        value = getattr(data, "segment_mode", None)
        if value is not None:
            return value
    raw_data = getattr(cfg, "_raw_data", None)
    if isinstance(raw_data, dict) and raw_data.get("segment_mode") is not None:
        return raw_data["segment_mode"]
    if isinstance(cfg, dict):
        data_dict = cfg.get("data", {})
        nested = (
            data_dict.get("segment_mode")
            if isinstance(data_dict, dict) and data_dict.get("segment_mode") is not None
            else None
        )
        flat = cfg.get("segment_mode") if cfg.get("segment_mode") is not None else None
        if nested is not None and flat is not None and nested != flat:
            raise ValueError(
                "Conflicting data option 'segment_mode': "
                f"data.segment_mode={nested!r}, top-level segment_mode={flat!r}"
            )
        if nested is not None:
            return nested
        if flat is not None:
            return flat
    return None


def resolve_segment_mode(
    cfg: Any,
    *,
    packing_default: str = "none",
    extra_sources: Optional[Dict[str, Any]] = None,
) -> str:
    """Single resolution authority for the VGA seg-pack ``segment_mode``.

    ``model.segment_mode`` is canonical. The deprecated ``data.segment_mode``
    and any ``extra_sources`` (e.g. the vga_packing epilogue params) must equal
    it, else a ``ValueError`` is raised. When NO source sets a value the result
    is ``packing_default``: the model/adapter layer keeps the "none" default;
    the vga_packing path passes "segment_isolated" because an active packing
    epilogue implies segment isolation.
    """
    sources: Dict[str, Any] = {
        "model.segment_mode": _read_model_segment_mode(cfg),
        "data.segment_mode": _read_data_segment_mode(cfg),
    }
    if extra_sources:
        sources.update(extra_sources)

    normalized = {
        field: normalize_segment_mode(value, field=field)
        for field, value in sources.items()
        if value is not None
    }

    if "model.segment_mode" in normalized:
        canonical_field = "model.segment_mode"
        segment_mode = normalized[canonical_field]
    elif normalized:
        canonical_field, segment_mode = next(iter(normalized.items()))
    else:
        canonical_field = "segment_mode default"
        segment_mode = normalize_segment_mode(packing_default, field="packing_default")

    mismatches = {
        field: mode for field, mode in normalized.items() if mode != segment_mode
    }
    if mismatches:
        details = ", ".join(
            f"{field}={mode!r}"
            for field, mode in {canonical_field: segment_mode, **mismatches}.items()
        )
        raise ValueError(f"segment_mode mismatch: {details}")
    return segment_mode


__all__ = [
    "VALID_SEGMENT_MODES",
    "normalize_segment_mode",
    "resolve_segment_mode",
]
