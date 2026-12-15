import json
from pathlib import Path

import numpy as np
import pytest
import torch

from wm_infer import create_pipeline
from wm_infer.config import UniConfig


@pytest.fixture
def tiny_uni(tmp_path):
    from wm_infer.models.uni.config import build_model
    from wm_infer.models.uni.weights import save_weights

    config = {
        "model": {"architecture": "tiny_test_only", "action_dim": 7, "dtype": "fp32"},
        "data": {"image_size": [32, 32], "action_normalization": "identity"},
        "train": {"seed": 42},
    }
    torch.manual_seed(42)
    weights = str(tmp_path / "tiny")
    save_weights(build_model(config).state_dict(), weights, config, {})
    recipe = dict(config=UniConfig(), weights=weights, steps=2)
    request = dict(image=np.zeros((32, 32, 3), dtype=np.uint8), instruction="pick up the cup", seed=42)
    return recipe, request


def test_create_pipeline_in_inference_mode(tiny_uni):
    recipe, request = tiny_uni
    with create_pipeline(**recipe, device="cpu") as pipe:
        expected = pipe.predict(request)["action"]
    with torch.inference_mode(), create_pipeline(**recipe, device="cpu") as pipe:
        assert torch.is_inference_mode_enabled()
        actual = pipe.predict(request)["action"]
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected)


def test_checkpoint_directory_matches_export(tiny_uni, tmp_path):
    recipe, request = tiny_uni
    exported = Path(recipe["weights"])
    checkpoint = tmp_path / "uni"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").symlink_to(exported / "model.safetensors")
    (checkpoint / "config.yml").write_bytes((exported / "config.json").read_bytes())

    with create_pipeline(**recipe, device="cpu") as pipe:
        expected = pipe.predict(request)["action"]
    recipe["weights"] = checkpoint
    with create_pipeline(**recipe, device="cpu") as pipe:
        assert pipe.model_config_path == checkpoint / "config.yml"
        np.testing.assert_array_equal(pipe.predict(request)["action"], expected)


def test_run_report_records_relative_file_paths(tiny_uni, tmp_path, monkeypatch):
    recipe, request = tiny_uni
    monkeypatch.chdir(tmp_path)
    with create_pipeline(**recipe, device="cpu") as pipe:
        pipe.model_config["data"].update(manifest=str(tmp_path / "demo.jsonl"), instruction="/pick")
        request["instruction"] = "/pick"
        pipe.write_result("output", request, {"stage_timings": {}})
    report = json.loads((tmp_path / "output/run.json").read_text())
    assert "ordered_kernels" not in report
    assert (report["weights"], report["config"], report["instruction"]) == ("tiny", "tiny/config.json", "/pick")
    assert report["resolved_config"]["data"]["manifest"] == "../demo.jsonl"
    assert report["resolved_config"]["data"]["instruction"] == "/pick"


@pytest.mark.parametrize("model_fields", [{}, {"architecture": "wan22_5b"}])
def test_5b_rejects_tiled_before_loading(tmp_path, monkeypatch, model_fields):
    from wm_infer.models.uni import pipeline

    def unexpected_build(*args, **kwargs):
        pytest.fail("Unsupported tiling must be rejected before building the model")

    monkeypatch.setattr(pipeline, "build_model", unexpected_build)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": {"action_dim": 7, **model_fields}, "data": {}}))
    with pytest.raises(ValueError, match="Uni 5B requires untiled VAE encoding"):
        create_pipeline(UniConfig(), weights=tmp_path / "model.safetensors",
                        model_config=config, tiled=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("device", ["cuda:1", "cuda", "auto"])
def test_graph_fused_on_non_current_device(tiny_uni, device):
    pytest.importorskip("triton")
    recipe, request = tiny_uni
    with torch.cuda.device(1), create_pipeline(**recipe, device="cuda:1", engine="eager") as eager:
        expected = eager.predict(request)["action"]
    with torch.cuda.device(0 if device == "cuda:1" else 1):
        fused = create_pipeline(**recipe, device=device, engine="graph_fused")

    def check_prompt_device(module, inputs):
        assert torch.cuda.current_device() == inputs[0].device.index == 1

    with fused, torch.cuda.device(0):
        fused.model.text_encoder.register_forward_pre_hook(check_prompt_device)
        for _ in range(2):
            action = fused.predict(request)["action"]
            assert torch.cuda.current_device() == 0
            assert np.isfinite(action).all()
            np.testing.assert_array_equal(action, expected)


def test_assets_follow_the_model_config(tmp_path, monkeypatch):
    from wm_infer.models.uni import config

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    weights = checkpoint / "model.safetensors"
    model_config = checkpoint / "model.yaml"
    model_config.write_text("model: {action_dim: 7, asset_dir: wan, action_dit_pretrained_path: action.pt}\ndata: {}\n")
    monkeypatch.chdir(tmp_path)

    def check_assets(assets, *args, **kwargs):
        assert Path(assets["vae_path"]) == checkpoint / "wan/Wan2.2_VAE.pth"
        assert Path(assets["action_dit_pretrained_path"]) == checkpoint / "action.pt"
        raise FileNotFoundError(weights)

    monkeypatch.setattr(config.UniModel, "from_pretrained", check_assets)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        create_pipeline(UniConfig(), weights=weights, model_config=model_config, device="cpu")
