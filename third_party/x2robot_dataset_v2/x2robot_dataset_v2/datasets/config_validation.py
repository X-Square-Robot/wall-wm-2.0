"""Dataset YAML validation helpers."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional

from x2robot_dataset_v2.common.action_derivations import (
    VelocityDecomposedSpec,
)
from x2robot_dataset_v2.common.globals_config import merge_globals_into_params


def _params_from_config(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    if "type" in cfg:
        return dict(cfg.get("params", {}))
    return {k: v for k, v in cfg.items() if k != "_globals"}


def _resolve_params(
    cfg: Mapping[str, Any],
    globals_dict: Dict[str, Any],
    constructor: Any,
) -> Dict[str, Any]:
    return merge_globals_into_params(
        globals_dict,
        _params_from_config(cfg),
        constructor=constructor,
        warn_legacy=False,
    )


def _velocity_spec(params: Mapping[str, Any]) -> Optional[VelocityDecomposedSpec]:
    spec = VelocityDecomposedSpec.from_config(
        params.get("compute_velocity_decomposed")
    )
    if spec is not None and not spec.enabled:
        return None
    return spec


def _contains_velocity_key(value: Any, target_key: str = "velocity_decomposed") -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value == target_key
    if isinstance(value, Mapping):
        return target_key in value or any(
            _contains_velocity_key(v, target_key) for v in value.values()
        )
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        return any(_contains_velocity_key(v, target_key) for v in value)
    return False


def validate_action_filter_consistency(cfg: Dict[str, Any]) -> None:
    """Validate cross-component action/filter config semantics.

    This function only validates configuration. It does not infer or mutate
    params, so runtime behavior remains visible in the YAML.
    """
    globals_dict = dict(cfg.get("globals", {}))
    processors_cfg = cfg.get("processors", {})

    action_spec = None
    action_cfg = processors_cfg.get("action")
    if isinstance(action_cfg, Mapping):
        from x2robot_dataset_v2.processors.action.base import (
            ACTION_PROCESSOR_REGISTRY,
        )

        action_type = action_cfg.get("type", "default")
        action_cls = ACTION_PROCESSOR_REGISTRY.get(action_type)
        if action_cls is not None:
            action_params = _resolve_params(action_cfg, globals_dict, action_cls)
            action_spec = _velocity_spec(action_params)

    from x2robot_dataset_v2.filters.static_frame_filter import StaticFrameFilter

    for idx, filter_cfg in enumerate(cfg.get("filters", [])):
        if not isinstance(filter_cfg, Mapping):
            continue
        ftype = filter_cfg.get("type")
        if ftype not in {"static_frame", "static_removal"}:
            continue
        filter_params = _resolve_params(filter_cfg, globals_dict, StaticFrameFilter)
        filter_spec = _velocity_spec(filter_params)
        if action_spec is not None and filter_spec is not None:
            if action_spec.canonical() != filter_spec.canonical():
                raise ValueError(
                    "ActionProcessor and StaticFrameFilter use different "
                    "compute_velocity_decomposed configs. Put the shared config "
                    "under dataset.globals.action_derivations.velocity_decomposed "
                    "and reference it from both params.use_globals entries."
                )
        if _contains_velocity_key(filter_params.get("action_keys")) and filter_spec is None:
            raise ValueError(
                f"filters[{idx}] static_frame action_keys includes "
                "'velocity_decomposed' but compute_velocity_decomposed is not "
                "configured. Add params.use_globals.compute_velocity_decomposed: "
                "action_derivations.velocity_decomposed or provide an explicit "
                "local compute_velocity_decomposed config."
            )

    for src_idx, source_cfg in enumerate(cfg.get("sources", [])):
        if not isinstance(source_cfg, Mapping):
            continue
        src_action_cfg = source_cfg.get("processors", {}).get("action")
        if not isinstance(src_action_cfg, Mapping) or action_spec is None:
            continue
        from x2robot_dataset_v2.processors.action.base import (
            ACTION_PROCESSOR_REGISTRY,
        )

        action_type = src_action_cfg.get("type", "default")
        action_cls = ACTION_PROCESSOR_REGISTRY.get(action_type)
        if action_cls is None:
            continue
        src_action_params = _resolve_params(src_action_cfg, globals_dict, action_cls)
        src_action_spec = _velocity_spec(src_action_params)
        if src_action_spec is not None:
            if src_action_spec.canonical() != action_spec.canonical():
                raise ValueError(
                    f"sources[{src_idx}].processors.action uses a different "
                    "compute_velocity_decomposed config from the global action "
                    "processor while filters are global. Use the same global "
                    "velocity config or avoid a global velocity-dependent filter."
                )


def validate_source_processor_scope(cfg: Dict[str, Any]) -> None:
    """Validate processor keys that are not meaningful as source overrides."""

    for src_idx, source_cfg in enumerate(cfg.get("sources", [])):
        if not isinstance(source_cfg, Mapping):
            continue
        processors_cfg = source_cfg.get("processors", {})
        if not isinstance(processors_cfg, Mapping):
            continue
        if "epilogue" not in processors_cfg:
            continue

        source_name = source_cfg.get("name", f"#{src_idx}")
        raise ValueError(
            f"sources[{src_idx}] ({source_name!r}) sets processors.epilogue, "
            "but epilogue processors are batch-level and run after collation on "
            "the mixed batch. Configure dataset.processors.epilogue globally "
            "instead. For mixed-source behavior, use a global mixed epilogue "
            "that routes by source_type or batch metadata."
        )


__all__ = ["validate_action_filter_consistency", "validate_source_processor_scope"]
