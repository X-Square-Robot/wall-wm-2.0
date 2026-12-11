"""Global configuration helpers for x2robot_dataset_v2.

The ``globals`` section in a dataset YAML defines shared parameters
(e.g. ``action_key_mapping``, ``rotation_repr``).  Processor/filter configs
can explicitly consume them with ``params.use_globals`` so the YAML records
which component uses which shared value.

Processor/filter-local ``params`` take precedence over legacy automatic
injection.  Explicit ``use_globals`` references must not conflict with local
params for the same constructor argument.  The legacy automatic injection path
is kept for compatibility, but new configs should prefer explicit
``use_globals`` references.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from collections.abc import Mapping
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Documented shared keys. Explicit consumer wiring is declared by use_globals.
GLOBAL_KEYS = frozenset({
    "action_key_mapping",
    "rotation_repr",
    "rotation_source_repr",
    "rotation_keys",
    "normalizer_config",
    "action_derivations",
})

GLOBAL_REF_KEY = "use_globals"


def extract_globals(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the ``globals`` section from a dataset config dict.

    Returns an empty dict if no ``globals`` key is present.
    """
    return dict(cfg.get("globals", {}))


def get_global_by_path(globals_dict: Dict[str, Any], path: str) -> Any:
    """Resolve ``path`` like ``"action_derivations.velocity_decomposed"``.

    Raises ``KeyError`` with the unresolved path when any component is missing.
    """
    if not isinstance(path, str) or not path:
        raise ValueError(f"global path must be a non-empty string, got {path!r}")

    cur: Any = globals_dict
    traversed = []
    for part in path.split("."):
        traversed.append(part)
        if not isinstance(cur, Mapping) or part not in cur:
            prefix = ".".join(traversed)
            raise KeyError(f"globals path {path!r} not found at {prefix!r}")
        cur = cur[part]
    return cur


def normalize_use_globals(value: Any) -> Dict[str, str]:
    """Validate and normalize a ``use_globals`` mapping."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{GLOBAL_REF_KEY!r} must be a mapping of local_param -> global.path, "
            f"got {type(value).__name__}"
        )
    out: Dict[str, str] = {}
    for param_name, global_path in value.items():
        if not isinstance(param_name, str) or not param_name:
            raise ValueError(f"{GLOBAL_REF_KEY!r} parameter names must be strings")
        if not isinstance(global_path, str) or not global_path:
            raise ValueError(
                f"{GLOBAL_REF_KEY!r}.{param_name} must be a non-empty globals path"
            )
        out[param_name] = global_path
    return out


def _accepted_constructor_params(constructor: Optional[Any]) -> Optional[set[str]]:
    if constructor is None:
        return None
    try:
        sig = inspect.signature(constructor)
    except (ValueError, TypeError):
        return None
    return {
        name
        for name, param in sig.parameters.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }


def _accepts_var_keyword(constructor: Optional[Any]) -> bool:
    if constructor is None:
        return False
    try:
        sig = inspect.signature(constructor)
    except (ValueError, TypeError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _constructor_name(constructor: Optional[Any]) -> str:
    if constructor is None:
        return "<unknown>"
    return getattr(constructor, "__name__", constructor.__class__.__name__)


def merge_globals_into_params(
    globals_dict: Dict[str, Any],
    local_params: Dict[str, Any],
    *,
    constructor: Optional[Any] = None,
    legacy_auto: bool = True,
    warn_legacy: bool = True,
) -> Dict[str, Any]:
    """Merge explicit global references into local params.

    Parameters
    ----------
    globals_dict :
        The dataset-level ``globals`` dict.
    local_params :
        The processor/filter-local ``params`` dict.
    constructor :
        Optional callable (class or function). When provided, only globals
        references targeting keys in the constructor's signature are accepted.
        This prevents passing unexpected kwargs.
    legacy_auto :
        Compatibility flag. When true and ``local_params`` has no
        ``use_globals`` key, globals with names accepted by ``constructor`` are
        auto-injected as before.

    Returns
    -------
    Merged dict ready for constructor kwargs.  Legacy automatic injection
    preserves local-param precedence; explicit references raise on conflict.
    """
    params = dict(local_params)
    refs = normalize_use_globals(params.pop(GLOBAL_REF_KEY, None))
    accepted = _accepted_constructor_params(constructor)
    ctor_name = _constructor_name(constructor)

    merged = {}
    if refs:
        for param_name, global_path in refs.items():
            if (
                accepted is not None
                and param_name not in accepted
                # Explicit refs may target params a **kwargs constructor
                # forwards to super().__init__ (auto-injection stays
                # named-params-only above).
                and not _accepts_var_keyword(constructor)
            ):
                raise ValueError(
                    f"{GLOBAL_REF_KEY}.{param_name!s} targets parameter "
                    f"{param_name!r}, but {_constructor_name(constructor)} does "
                    "not accept that constructor argument"
                )
            if param_name in params:
                raise ValueError(
                    f"{GLOBAL_REF_KEY}.{param_name!s} conflicts with local "
                    f"parameter {param_name!r}; remove one of them"
                )
            merged[param_name] = get_global_by_path(globals_dict, global_path)
        merged.update(params)
        return merged

    if globals_dict and legacy_auto:
        # Determine which globals keys to inject using the legacy automatic path.
        eligible = set(globals_dict.keys())
        if accepted is not None:
            eligible = eligible & accepted
        injected = [k for k in sorted(eligible) if k not in params]
        if injected:
            if warn_legacy:
                warnings.warn(
                    "Implicit globals injection is deprecated; add "
                    f"{GLOBAL_REF_KEY!r} to {ctor_name} params for: {injected}",
                    DeprecationWarning,
                    stacklevel=2,
                )
            for k in injected:
                merged[k] = globals_dict[k]
    merged.update(params)
    return merged


def resolve_params_with_globals(
    cfg: Dict[str, Any],
    proc_cls: type,
) -> Dict[str, Any]:
    """Extract params from a processor config dict and resolve globals.

    Standard helper for ``from_config`` methods.  Handles both
    ``{"type": "...", "params": {...}}`` and flat dict formats.
    ``params.use_globals`` entries are resolved from ``cfg["_globals"]`` and
    filtered by the constructor's signature so only accepted keys are allowed.

    Parameters
    ----------
    cfg :
        The processor config dict, optionally containing ``_globals``.
    proc_cls :
        The concrete processor class whose constructor will receive params.

    Returns
    -------
    Params dict ready to be passed as ``proc_cls(**params)``.
    """
    if "type" in cfg:
        params = dict(cfg.get("params", {}))
    else:
        params = {k: v for k, v in cfg.items() if k != "_globals"}

    globals_dict = cfg.get("_globals", {})
    if globals_dict or GLOBAL_REF_KEY in params:
        params = merge_globals_into_params(globals_dict, params, constructor=proc_cls)
    return params
