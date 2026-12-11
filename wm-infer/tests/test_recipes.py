import json
import subprocess
import sys

import pytest

from wm_infer import create_pipeline
from wm_infer.config import read_config
from wm_infer.models.vga.checkpoint import verify_ema_recipe


def test_recipes_validate_without_model_imports():
    code = """import sys
from wm_infer.config import read_config
for name in ("uni/v03_h5_650k", "vap/single_frame", "vap/ar", "vga/teacher", "vga/rcm"):
    assert read_config(name).model_type == name.split("/")[0]
assert "torch" not in sys.modules
assert not any(x.startswith("wm_infer.models.") for x in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(("old", "new"), [
    ("mllm/v03_h5_650k", "uni/v03_h5_650k"), ("native_flow/v03_h5_650k", "uni/v03_h5_650k"),
    ("vapv2/ar", "vap/ar"), ("wan/teacher", "vga/teacher"),
])
def test_old_recipe_names_select_the_same_model(old, new):
    assert read_config(old) == read_config(new)
    assert read_config(dict(config_version=1, model_type=old.split("/")[0])).model_type == new.split("/")[0]


def test_override_paths_use_the_callers_directory(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    path = cfg / "model.yaml"
    path.write_text("config_version: 1\nmodel_type: mllm\nweights: saved\n")
    monkeypatch.chdir(tmp_path)
    assert read_config(path).weights == str(cfg / "saved")
    assert read_config(path, weights="fresh").weights == str(tmp_path / "fresh")
    with pytest.raises(ValueError, match="unknown field"):
        read_config(path, weigths="typo")


def test_six_step_defaults_and_identity(tmp_path):
    cfg = read_config("vga/rcm", ema_dir=str(tmp_path), dataset_type="domain_a")
    assert (cfg.ema_step, cfg.video_steps, cfg.steps, cfg.kv_reads) == (3000, 6, 20, [3, 3, 4, 3, 3, 4])
    sampling = {"steps": 6}
    (tmp_path / "COMPLETED").touch()
    weights = tmp_path / "student_ema.safetensors"
    weights.write_bytes(b"fixture")
    (tmp_path / "sampling.json").write_text(json.dumps(sampling))
    manifest = {"sampling": sampling, "files": {weights.name: weights.stat().st_size},
                "counters": {"student": 3000}, "state": {"ema": {"updates": 3000}}}
    target = tmp_path / "components.json"
    target.write_text(json.dumps(manifest))
    assert verify_ema_recipe(cfg) == weights
    manifest["counters"]["student"] = 2500
    target.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expected rCM"):
        verify_ema_recipe(cfg)
    with pytest.raises(ValueError, match="six nonnegative"):
        read_config("vga/rcm", kv_reads=[3, 3, 3, 3, 3, 3], dataset_type="domain_a")


def test_invalid_checkpoints_are_model_specific():
    with pytest.raises(ValueError, match="prefix cache"):
        read_config("vap/ar", use_kv_cache=False)
    with pytest.raises(ValueError, match="teacher"):
        read_config("vga/teacher", ema_dir=".", dataset_type="domain_a")


@pytest.mark.parametrize("device", ["auto", "cpu"])
@pytest.mark.parametrize(("recipe", "overrides"), [
    ("vap/ar", {}),
    ("vap/single_frame", {"engine": "graph"}),
    ("vga/rcm", {"dataset_type": "domain_a"}),
])
def test_cuda_required_before_loading(recipe, overrides, device, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        create_pipeline(recipe, weights=tmp_path / "missing.safetensors", asset_dir=tmp_path,
                        device=device, **overrides)


def test_nested_optimizations_match_legacy_fields():
    nested = dict(optimizations=dict(use_kv_cache=False, tiled=True))
    assert read_config("vap/ar", engine="off", model=nested) == read_config(
        "vap/ar", engine="off", use_kv_cache=False, tiled=True
    )


@pytest.mark.parametrize(("recipe", "key"), [("vap/ar", "typo"), ("uni/v03_h5_650k", "use_kv_cache"),
                                          ("vga/teacher", "tiled"), ("vap/ar", "cpu_offload")])
def test_optimization_keys_are_model_specific(recipe, key):
    with pytest.raises(ValueError, match=rf"config\.model\.optimizations\.{key}: unknown field"):
        read_config(recipe, model={"optimizations": {key: False}})
