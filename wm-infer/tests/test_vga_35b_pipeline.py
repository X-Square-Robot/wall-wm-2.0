from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("torchvision")
pytest.importorskip("wm_infer.models.vga_35b")

from wm_infer import cli, create_pipeline
from wm_infer.models.vga_35b import packing
from wm_infer.models.vga_35b.model import H3Spec, VGA35BModel
from wm_infer.models.vga_35b.processing import ActionStats, clean_instruction, mosaic

# Left arm turned 90 degrees about z, right arm at the identity, both lifted by 1.
STATE = np.array([0, 0, 1, 0, -1, 0, 1, 0, 0, 2.0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 2.0])


def _write_stats(path):
    lo, delta = np.zeros((314, 20)), np.ones((314, 20))
    lo[:, [9, 19]], delta[:, [9, 19]] = -1.0, 4.0
    groups = {name: {"id": i, "min": lo.tolist(), "delta": delta.tolist()}
              for i, name in enumerate(("embodiment_0", "embodiment_1", "embodiment_2", "embodiment_3"))}
    path.write_text(json.dumps({"slots": 314, "embodiments": groups}))


def test_mosaic_tiles_views_without_resizing_matching_sizes():
    face = np.full((384, 512, 3), 10, np.uint8)
    left = np.full((192, 256, 3), 20, np.uint8)
    right = np.full((192, 256, 3), 30, np.uint8)
    frame = mosaic([face, left, right])
    assert frame.shape == (576, 512, 3) and frame.dtype == np.uint8
    assert (frame[:384] == 10).all() and (frame[384:, :256] == 20).all() and (frame[384:, 256:] == 30).all()
    assert mosaic(np.zeros((3, 480, 640, 3), np.uint8)).shape == (576, 512, 3)
    with pytest.raises(ValueError, match="expected 3 images"):
        mosaic([face, left])


def test_clean_instruction():
    assert clean_instruction("Frames 10-40: pick_up  the <b>cup</b>.") == "Pick up the cup"
    assert clean_instruction("Place block <A> on block <B>;") == "Place block A on block B"
    for text in ("", "N/A", "...", "pick up frame 12", "pick up the \uff43\uff55\uff50"):
        with pytest.raises(ValueError):
            clean_instruction(text)


def test_action_stats_decode(tmp_path):
    _write_stats(tmp_path / "action_stats.json")
    with pytest.raises(ValueError, match="dataset_type"):
        ActionStats.load(tmp_path / "action_stats.json", "embodiment_3")
    stats = ActionStats.load(tmp_path / "action_stats.json", "embodiment_2")
    assert stats.embodiment == 2
    y = np.zeros((6, 20), np.float32)
    y[:, 3:9] = y[:, 13:19] = [1, -1, -1, -1, 1, -1]      # identity rotation
    y[0, 0], y[1, 9] = 3.0, -1.0
    out = stats.decode(y, STATE)
    assert all(v.shape == (6, 20) and v.dtype == np.float32 for v in out.values())
    assert out["normalized_action"][0, 0] == 1.0 and out["local_action"][0, 0] == 1.0
    np.testing.assert_allclose(out["action"][0, :3], [-0.5, 1, 1.5], atol=1e-6)
    np.testing.assert_allclose(out["action"][0, 3:9], STATE[3:9], atol=1e-6)
    np.testing.assert_allclose(out["action"][:, 10:13], np.tile([0.5, 0.5, 1.5], (6, 1)), atol=1e-6)
    np.testing.assert_allclose(out["action"][:2, 9], [1.0, -1.0], atol=1e-6)
    np.testing.assert_array_equal(out["action"][:, [9, 19]], out["local_action"][:, [9, 19]])


@pytest.fixture
def deterministic_state():
    saved = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
             torch.backends.cuda.matmul.allow_tf32)
    yield
    torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
    (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32,
     torch.backends.cuda.matmul.allow_tf32) = saved[2:]


class _Text:
    def encode(self, image, text):
        assert image.shape == (576, 512, 3) and text == "Pick up the cup"
        return torch.randn(6, 40, generator=torch.Generator().manual_seed(0)), torch.tensor([1, 0, 0, 0, 1, 1])


class _VAE:
    def encode(self, frames):
        return torch.zeros(1, 24, 1, 36, 32, dtype=torch.bfloat16)

    def decode(self, latents):
        return torch.zeros(17, 576, 512, 3, dtype=torch.uint8)


def test_pipeline_runs_one_event(tmp_path, monkeypatch, deterministic_state):
    from wm_infer.models.vga_35b import pipeline

    torch.manual_seed(0)
    model = VGA35BModel(H3Spec(layers=2, dim=64, heads=4, head_dim=16, ffn=96, text_dim=40, action_hidden=32,
                              action_ffn=48))
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    calls = []
    monkeypatch.setattr(pipeline, "load_base", lambda *a, **k: (model, _Text(), _VAE()))
    monkeypatch.setattr(pipeline, "load_lora", lambda m, path, scale: calls.append((path.name, scale)))
    monkeypatch.setattr(pipeline, "load_action_expert", lambda m, path: calls.append((path.name,)))
    monkeypatch.setattr(pipeline, "read_silence", lambda path: {28: torch.zeros(2, 32, 28, dtype=torch.bfloat16)})
    sampling = dict(video_shift=12.0, audio_shift=3.0, action_shift=12.0, sigma_star=0.25, sigma_star_seed=3)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(dict(lora_strength=0.7, sampling=sampling)))
    _write_stats(tmp_path / "action_stats.json")
    with create_pipeline("vga_35b", weights=tmp_path, asset_dir=tmp_path, device="cpu", frames=14,
                         video_steps=2, steps=3, dataset_type="embodiment_2") as pipe:
        assert pipe.new_session() is None and torch.are_deterministic_algorithms_enabled()
        request = dict(views=np.zeros((3, 240, 320, 3), np.uint8), state=STATE, instruction="Pick up the cup.")
        first, second = pipe.predict(request), pipe.predict(request)
    assert calls == [("video_lora.safetensors", 0.7), ("action_expert.safetensors",)]
    assert packing.legal_frames(14) == 17 and first["latents"].shape == (1, 24, 5, 36, 32)
    assert first["video"].shape == (17, 576, 512, 3)
    assert {first[k].shape for k in ("normalized_action", "local_action", "action")} == {(32, 20)}
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_cli_writes_the_event_video(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "examples/generate_observations.py"
    subprocess.run([sys.executable, str(script), "vga_35b", str(tmp_path / "inputs"), "--windows", "1"], check=True)
    pipe = Mock()
    pipe.new_session.return_value = None
    pipe.predict.return_value = {name: np.zeros((24, 20), np.float32)
                                 for name in ("action", "normalized_action", "local_action")}
    pipe.predict.return_value["video"] = np.zeros((13, 576, 512, 3), np.uint8)
    recipes = []
    monkeypatch.setattr(cli, "create_pipeline", lambda recipe: recipes.append(recipe) or nullcontext(pipe))
    cli.main(["run", "--config", "vga_35b", "--frames", "13", "--action-seed", "5", "--instruction", "pick",
              "--input", str(tmp_path / "inputs/window-0.npz"), "--output", str(tmp_path / "out")])
    assert (recipes[0].frames, recipes[0].action_seed) == (13, 5)
    assert pipe.predict.call_args.args[0]["views"].shape == (3, 240, 320, 3)
    assert np.load(tmp_path / "out/video.npy").shape == (13, 576, 512, 3)
    # Inputs are separate events, whatever their window_index.
    cli.main(["run", "--config", "vga_35b", "--instruction", "pick", "--output", str(tmp_path / "many"),
              *(f"--input={tmp_path / 'inputs/window-0.npz'}" for _ in range(2))])
    assert np.load(tmp_path / "many/window-0001/video.npy").shape == (13, 576, 512, 3)


def test_vga_35b_options_belong_to_vga_35b_recipes(capsys):
    with pytest.raises(SystemExit):
        cli.main(["config", "validate", "--config", "vga", "--frames", "13"])
    assert "unrecognized arguments: --frames 13" in capsys.readouterr().err
    cli.main(["config", "validate", "--config", "vga_35b", "--frames", "13", "--action-seed", "5", "--dump-effective"])
    assert json.loads(capsys.readouterr().out)["action_seed"] == 5
