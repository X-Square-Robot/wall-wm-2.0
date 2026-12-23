"""Unified training-adapter registration and legacy compatibility tests."""
import importlib
import warnings
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


from wall_x.model.registry import get_adapter, list_registered_models, register_model
from wall_x.model.vga.config_weight_io import VGAConfigWeightIO, VGAModelAdapter
from wall_x.trainer.adapters import (
    ADAPTER_IMPORT_ERRORS,
    ADAPTER_REGISTRY,
    ADAPTER_SPECS,
    _load_optional_adapter,
    _register_adapter,
)
from wall_x.trainer.adapters.base_adapter import ModelAdapter


def test_core_training_adapters_resolve_from_central_registry():
    expected = {
        "wan": "VGAAdapter",
        "vap": "VAPAdapter",
        "uni": "UniAdapter",
        "vga_35b": "VGA35BAdapter",
    }
    for model_type, class_name in expected.items():
        adapter_cls = ADAPTER_REGISTRY[model_type]
        assert adapter_cls.__name__ == class_name
        assert issubclass(adapter_cls, ModelAdapter)
        assert adapter_cls.__module__.startswith("wall_x.trainer.adapters.")


def test_legacy_vap_model_type_is_not_registered():
    from wall_x.config.loader import _ensure_config_plugins_loaded
    from wall_x.config.registry import registered_model_configs

    _ensure_config_plugins_loaded()
    assert "vapv2" not in registered_model_configs()
    assert "vapv2" not in ADAPTER_REGISTRY
    assert "vap" in registered_model_configs()
    assert ADAPTER_REGISTRY["vap"].__name__ == "VAPAdapter"


def test_rcm_algorithm_resolves_only_the_vga_rcm_adapter():
    from types import SimpleNamespace
    from wall_x.trainer.adapters import resolve_adapter_class

    cfg = SimpleNamespace(
        model_type="wan", hyperparams=SimpleNamespace(algorithm="rcm")
    )
    assert resolve_adapter_class(cfg).__name__ == "VGARCMAdapter"
    cfg.model_type = "vap"
    with pytest.raises(ValueError, match="requires model_type=wan"):
        resolve_adapter_class(cfg)


def test_legacy_training_adapter_paths_reexport_same_classes():
    cases = [
        ("wall_x.model.uni.adapter", "UniAdapter", "uni"),
        ("wall_x.model.vap.adapter", "VAPAdapter", "vap"),
    ]
    for module_name, class_name, model_type in cases:
        module = importlib.import_module(module_name)
        assert getattr(module, class_name) is ADAPTER_REGISTRY[model_type]
        assert getattr(module, class_name).__module__.startswith("wall_x.trainer.adapters.")


def test_declarative_specs_cover_public_adapter_exports():
    for spec in ADAPTER_SPECS:
        assert importlib.util.find_spec(spec.module) is not None
        if spec.eager:
            for model_type in spec.model_types:
                assert ADAPTER_REGISTRY[model_type].__name__ == spec.class_name


def test_non_core_adapter_imports_are_deferred_until_selection(monkeypatch):
    import wall_x.trainer.adapters as adapters
    from types import SimpleNamespace

    spec = next(spec for spec in ADAPTER_SPECS if "qwen3_5" in spec.model_types)
    assert not spec.eager
    assert spec.module not in __import__("sys").modules
    assert not ADAPTER_IMPORT_ERRORS

    class LazyAdapter(ModelAdapter):
        MODEL_TYPE = "qwen3_5"

    calls = []

    def load(module, class_name, *model_types, **kwargs):
        calls.append((module, class_name, model_types, kwargs))
        for model_type in model_types:
            ADAPTER_REGISTRY[model_type] = LazyAdapter
        return LazyAdapter

    monkeypatch.setattr(adapters, "_load_optional_adapter", load)
    monkeypatch.delitem(ADAPTER_REGISTRY, "qwen3_5", raising=False)
    # Module-dict operations must not invoke the lazy hook being tested.
    monkeypatch.delitem(vars(adapters), spec.class_name, raising=False)
    assert "qwen3_5" not in ADAPTER_REGISTRY
    assert getattr(adapters, spec.class_name) is LazyAdapter
    assert len(calls) == 1
    assert getattr(adapters, spec.class_name) is LazyAdapter
    assert len(calls) == 1

    monkeypatch.delitem(ADAPTER_REGISTRY, "qwen3_5", raising=False)
    cfg = SimpleNamespace(
        model_type="qwen3_5", hyperparams=SimpleNamespace(algorithm="default")
    )
    from wall_x.trainer.adapters import resolve_adapter_class, resolve_adapter_for_model

    assert resolve_adapter_class(cfg) is LazyAdapter
    assert len(calls) == 2
    assert resolve_adapter_for_model("qwen3_5") is LazyAdapter
    assert len(calls) == 2


def test_selected_adapter_reports_its_actual_missing_dependency(monkeypatch):
    import wall_x.trainer.adapters as adapters
    from types import SimpleNamespace
    from wall_x.trainer.adapters import resolve_adapter_class

    spec = next(spec for spec in ADAPTER_SPECS if "qwen3_5" in spec.model_types)
    original_import = adapters.import_module

    def missing_dependency(module_name):
        if module_name == spec.module:
            raise ModuleNotFoundError(
                "No module named 'example_public_dependency'",
                name="example_public_dependency",
            )
        return original_import(module_name)

    monkeypatch.setattr(adapters, "import_module", missing_dependency)
    monkeypatch.delitem(ADAPTER_REGISTRY, "qwen3_5", raising=False)
    monkeypatch.delitem(ADAPTER_IMPORT_ERRORS, "qwen3_5", raising=False)
    monkeypatch.delitem(vars(adapters), spec.class_name, raising=False)
    cfg = SimpleNamespace(
        model_type="qwen3_5", hyperparams=SimpleNamespace(algorithm="default")
    )
    with pytest.raises(ValueError, match="example_public_dependency"):
        resolve_adapter_class(cfg)
    assert ADAPTER_IMPORT_ERRORS["qwen3_5"].startswith("ModuleNotFoundError:")
    for _ in range(2):
        with pytest.raises(ImportError, match="example_public_dependency"):
            from wall_x.trainer.adapters import Qwen3_5Adapter  # noqa: F401
    assert spec.class_name not in vars(adapters)


def test_explicit_model_consumers_use_the_lazy_resolution_entrypoint():
    import ast

    consumers = (
        "wall_x/eval/openloop.py",
        "third_party/harrix/python/harrix/model_executors/config.py",
        "third_party/harrix/python/harrix/model_executors/qwen2_5/engines/wallx.py",
        "third_party/harrix/python/harrix/model_executors/qwen2_5/engines/overlay/engine.py",
        "third_party/harrix/python/harrix/model_executors/qwen3_5/engines/wallx.py",
    )
    for relative in consumers:
        source = (ROOT / relative).read_text()
        assert "resolve_adapter_for_model" in source, relative
        assert "ADAPTER_REGISTRY.get(model_type)" not in source, relative
        ast.parse(source, filename=relative)


def test_qact_legacy_files_only_reexport_training_adapters():
    for path in (
        "wall_x/model/qact/qwen2_5/adapter.py",
        "wall_x/model/qact/qwen3/adapter.py",
        "wall_x/model/qact/qwen3_5/adapter.py",
    ):
        text = (ROOT / path).read_text()
        assert "wall_x.trainer.adapters.qact" in text
        assert "register_model" not in text


def test_duplicate_model_type_registration_is_rejected():
    class OtherAdapter(ModelAdapter):
        MODEL_TYPE = "wan"

    with pytest.raises(ValueError, match="already registered"):
        _register_adapter("wan", OtherAdapter)


def test_non_training_io_cannot_be_registered_as_training_adapter():
    assert not issubclass(VGAConfigWeightIO, ModelAdapter)
    assert VGAModelAdapter is VGAConfigWeightIO
    with pytest.raises(TypeError, match="not a ModelAdapter"):
        _register_adapter("not-a-training-model", VGAConfigWeightIO)


def test_optional_import_failure_is_isolated():
    result = _load_optional_adapter(
        "wall_x.trainer.adapters.does_not_exist", "MissingAdapter", "missing_model"
    )
    assert result is None
    assert "missing_model" in ADAPTER_IMPORT_ERRORS
    assert ADAPTER_REGISTRY["uni"].__name__ == "UniAdapter"
    ADAPTER_IMPORT_ERRORS.pop("missing_model", None)


def test_legacy_registry_shim_delegates_to_training_registry():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        adapter = get_adapter("wan")
        assert type(adapter).__name__ == "VGAAdapter"
        assert "vap" in list_registered_models()

    class DummyAdapter(ModelAdapter):
        MODEL_TYPE = "registry-test-only"

        def load_processor(self, action_statistic_dof):
            return {}

        def build_model_config(self):
            return None

        def create_model(self, processor, tokenizer_mixin, model_config):
            return None

        def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
            return model

        def get_transformer_layer_cls(self):
            return ()

        def load_dataset(self, data_config, processor, rank, world_size, **kwargs):
            return None, None, 0

        def forward(self, model, batch, **kwargs):
            return batch

        def extract_loss(self, outputs):
            return outputs

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            register_model("registry-test-only")(DummyAdapter)
            assert isinstance(get_adapter("registry-test-only"), DummyAdapter)
    finally:
        ADAPTER_REGISTRY.pop("registry-test-only", None)
        ADAPTER_IMPORT_ERRORS.pop("registry-test-only", None)
