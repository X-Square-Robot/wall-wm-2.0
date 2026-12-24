"""Unified training-adapter registry and declarative optional imports.

Training adapters implement the FSDPTrainer lifecycle. Model config/weight IO
utilities deliberately live outside this registry.
"""
from dataclasses import dataclass
from importlib import import_module

from wall_x.trainer.adapters.base_adapter import ModelAdapter


TrainingAdapter = ModelAdapter
ADAPTER_REGISTRY: dict[str, type[ModelAdapter]] = {}
TRAINING_ADAPTER_REGISTRY = ADAPTER_REGISTRY
ADAPTER_IMPORT_ERRORS: dict[str, str] = {}


def resolve_adapter_for_model(model_type: str) -> type[ModelAdapter]:
    """Resolve an explicitly selected model, importing its adapter if needed."""
    _ensure_adapter_registered(model_type)
    if model_type not in ADAPTER_REGISTRY:
        raise ValueError(format_adapter_error(model_type))
    return ADAPTER_REGISTRY[model_type]


def resolve_adapter_class(cfg):
    if cfg.hyperparams.algorithm == "rcm":
        if cfg.model_type != "wan":
            raise ValueError("algorithm=rcm currently requires model_type=wan")
        from .vga_rcm_adapter import VGARCMAdapter

        return VGARCMAdapter
    return resolve_adapter_for_model(cfg.model_type)


def _register_adapter(
    model_type: str,
    adapter_cls: type[ModelAdapter],
    *,
    allow_model_type_alias: bool = False,
) -> None:
    if not isinstance(adapter_cls, type) or not issubclass(adapter_cls, ModelAdapter):
        raise TypeError(
            f"{adapter_cls!r} is not a ModelAdapter; config/weight IO utilities "
            "must not be registered as training adapters"
        )
    existing = ADAPTER_REGISTRY.get(model_type)
    if existing is not None and existing is not adapter_cls:
        raise ValueError(
            f"model_type '{model_type}' already registered to "
            f"{existing.__name__}, cannot re-register to {adapter_cls.__name__}"
        )
    declared_model_type = getattr(adapter_cls, "MODEL_TYPE", model_type)
    if (
        declared_model_type
        and declared_model_type != model_type
        and not allow_model_type_alias
    ):
        raise ValueError(
            f"adapter {adapter_cls.__name__} declares MODEL_TYPE="
            f"{declared_model_type!r}, but is registered as {model_type!r}"
        )
    ADAPTER_REGISTRY[model_type] = adapter_cls


def _load_optional_adapter(
    module_name: str,
    class_name: str,
    *model_types: str,
    allow_model_type_alias: bool = False,
) -> type[ModelAdapter] | None:
    try:
        module = import_module(module_name)
    except (ModuleNotFoundError, ImportError) as exc:
        for model_type in model_types:
            ADAPTER_IMPORT_ERRORS[model_type] = f"{type(exc).__name__}: {exc}"
        return None

    try:
        adapter_cls = getattr(module, class_name)
    except AttributeError as exc:
        for model_type in model_types:
            ADAPTER_IMPORT_ERRORS[model_type] = f"{type(exc).__name__}: {exc}"
        return None

    for i, model_type in enumerate(model_types):
        _register_adapter(
            model_type,
            adapter_cls,
            allow_model_type_alias=allow_model_type_alias or i > 0,
        )
    return adapter_cls


@dataclass(frozen=True)
class AdapterSpec:
    module: str
    class_name: str
    model_types: tuple[str, ...]
    allow_model_type_alias: bool = False
    eager: bool = False


ADAPTER_SPECS = (
    AdapterSpec("wall_x.trainer.adapters.qact.qwen2_5_adapter", "Qwen2_5Adapter", ("qwen2_5",)),
    AdapterSpec("wall_x.trainer.adapters.qact.qwen3_adapter", "Qwen3Adapter", ("qwen3",)),
    AdapterSpec("wall_x.trainer.adapters.qact.qwen3_5_adapter", "Qwen3_5Adapter", ("qwen3_5",)),
    AdapterSpec("wall_x.trainer.adapters.vga_model_adapter", "VGAAdapter", ("wan",), eager=True),
    AdapterSpec("wall_x.trainer.adapters.vap_model_adapter", "VAPAdapter", ("vap",), eager=True),
    AdapterSpec("wall_x.trainer.adapters.uni_model_adapter", "UniAdapter", ("uni",), eager=True),
    AdapterSpec("wall_x.trainer.adapters.vga_35b_model_adapter", "VGA35BAdapter", ("vga_35b",), eager=True),
    AdapterSpec("wall_x.trainer.adapters.pi0_model_adapter", "PI0Adapter", ("pi0", "pi05"), True),
)
_ADAPTER_SPECS_BY_CLASS_NAME = {spec.class_name: spec for spec in ADAPTER_SPECS}


def _register_adapter_spec(spec: AdapterSpec) -> type[ModelAdapter] | None:
    adapter_cls = _load_optional_adapter(
        spec.module,
        spec.class_name,
        *spec.model_types,
        allow_model_type_alias=spec.allow_model_type_alias,
    )
    if adapter_cls is None:
        # Do not cache a failed class export as None; historical imports must
        # retain the actual dependency error and allow a later corrected install.
        globals().pop(spec.class_name, None)
        if spec.eager:
            raise ImportError(format_adapter_error(spec.model_types[0]))
    else:
        globals()[spec.class_name] = adapter_cls
        for model_type in spec.model_types:
            ADAPTER_IMPORT_ERRORS.pop(model_type, None)
    return adapter_cls


def _ensure_adapter_registered(model_type: str) -> type[ModelAdapter] | None:
    """Import a non-default adapter only when its model is explicitly selected."""
    if model_type in ADAPTER_REGISTRY:
        return ADAPTER_REGISTRY[model_type]
    for spec in ADAPTER_SPECS:
        if model_type in spec.model_types:
            return _register_adapter_spec(spec)
    return None


def format_adapter_error(model_type: str) -> str:
    msg = (
        f"Unsupported model type: {model_type}. "
        f"Registered: {sorted(ADAPTER_REGISTRY)}"
    )
    if model_type in ADAPTER_IMPORT_ERRORS:
        msg += f". Import failed: {ADAPTER_IMPORT_ERRORS[model_type]}"
    return msg


def __getattr__(name: str):
    # Preserve historical package-level class imports without making optional
    # model dependencies a requirement for importing the three default models.
    spec = _ADAPTER_SPECS_BY_CLASS_NAME.get(name)
    if spec is not None:
        adapter_cls = _register_adapter_spec(spec)
        if adapter_cls is None:
            raise ImportError(format_adapter_error(spec.model_types[0]))
        return adapter_cls
    elif name == "VLAdapter":
        from wall_x.trainer.adapters.vla_model_adapter import VLAdapter

        return VLAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_ADAPTER_SPECS_BY_CLASS_NAME))


# Default VAP, uni, VGA and VGA-35B imports fail visibly here. Other model integrations
# are selected explicitly through the registry or their historical class export.
for _spec in ADAPTER_SPECS:
    if _spec.eager:
        _register_adapter_spec(_spec)


__all__ = [
    "ModelAdapter",
    "TrainingAdapter",
    "VGAAdapter",
    "VAPAdapter",
    "UniAdapter",
    "VGA35BAdapter",
    "VLAdapter",
    "PI0Adapter",
    "Qwen2_5Adapter",
    "Qwen3Adapter",
    "Qwen3_5Adapter",
    "AdapterSpec",
    "ADAPTER_SPECS",
    "ADAPTER_REGISTRY",
    "TRAINING_ADAPTER_REGISTRY",
    "ADAPTER_IMPORT_ERRORS",
    "resolve_adapter_for_model",
    "format_adapter_error",
]
