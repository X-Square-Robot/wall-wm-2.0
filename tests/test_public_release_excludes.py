"""Public source and wheel exclusions for non-default experimental branches."""
import importlib.util
import json
from pathlib import Path

from unittest.mock import patch

import runpy

from wall_x.model.fp8_core import fp8_switch
from wall_x.rl.base_policy.factory import make_base_policy_extractor


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "docs/release_excludes.json").read_text())


def test_unsupported_mxfp8_fails_before_model_conversion(monkeypatch):
    if importlib.util.find_spec("wall_x.model.fp8_core.vap_integration") is not None:
        monkeypatch.setattr(
            fp8_switch.importlib.util, "find_spec", lambda name: None)
    try:
        fp8_switch.require_mxfp8_support()
    except RuntimeError as exc:
        assert "not included in this public source distribution" in str(exc)
        assert "VAP_PRECISION_PATH=bf16" in str(exc)
    else:
        raise AssertionError("Excluded MXFP8 implementation did not fail clearly")
    assert fp8_switch.resolve_precision_path({}) == "bf16"


def test_public_exclusions_have_only_the_intended_fp8_exception():
    assert "wall_x/model/fp8_core/fp8_switch.py" in CONFIG["included_paths"]
    assert all(
        any(path == prefix or path.startswith(prefix + "/")
            for prefix in CONFIG["excluded_prefixes"])
        for path in CONFIG["included_paths"]
    )
    assert all(
        not Path(path).is_absolute() and ".." not in Path(path).parts
        for path in CONFIG["excluded_prefixes"]
    )


def test_jax_base_policy_exclusion_is_explicit(monkeypatch):
    import builtins
    original_import = builtins.__import__
    name = "wall_x.rl.base_policy.jax_pi0"

    def public_import(module, *args, **kwargs):
        if module == name:
            raise ModuleNotFoundError("public exclusion", name=name)
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", public_import)
    try:
        make_base_policy_extractor(type("Config", (), {
            "model": type("Model", (), {"base_policy_backend": "jax"})(),
        })())
    except RuntimeError as exc:
        assert "not included in this public source distribution" in str(exc)
    else:
        raise AssertionError("Excluded JAX backend did not fail clearly")


def test_setup_uses_shared_release_exclusion_config():
    with patch("setuptools.setup") as setup:
        runpy.run_path(str(ROOT / "setup.py"), run_name="__main__")
    kwargs = setup.call_args.kwargs
    assert "py_modules" not in kwargs
    assert "wall_x.model.fp8_core" in kwargs["packages"]
    assert "wall_x.jax_openpi" not in kwargs["packages"]
    assert not any(name.startswith("wall_x.model.fp8_core.") for name in kwargs["packages"])
    assert "wall_x.model.fp8_core" in kwargs["package_data"]
    assert "wall_x.model.fp8_core" in kwargs["packages"]
    assert kwargs["package_data"]["wall_x.model.fp8_core"] == ["fp8_switch.py"]
    assert "jax.py" in kwargs["package_data"]["harrix.model_executors.pi05.engines"]


def test_public_exclusion_config_does_not_expose_internal_resource_paths():
    joined = "\n".join(CONFIG["excluded_prefixes"])
    assert "tests/data/v2_configs" not in joined
    assert "x2robot_dataset_v2/examples" not in joined
    assert "datalist" not in joined


def test_placeholder_dataset_examples_remain_in_the_public_export():
    retained = {
        "third_party/x2robot_dataset_v2/tests/data/v2_configs/arrange_flowers.yml",
        "third_party/x2robot_dataset_v2/tests/data/v2_configs/pick_up_cup.yml",
    }
    assert retained.isdisjoint(CONFIG["excluded_prefixes"])
    assert all((ROOT / relative).is_file() for relative in retained)
