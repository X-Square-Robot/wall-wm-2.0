from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from wm_infer import cli


def test_public_commands(capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["--help"])
    assert result.value.code == 0
    assert "{config,run,infer}" in capsys.readouterr().out


def test_uni_quickstart_supplies_the_initial_history(tmp_path, monkeypatch):
    from wm_infer.models.uni.data import load_history

    script = Path(__file__).resolve().parents[1] / "examples/generate_observations.py"
    inputs = tmp_path / "inputs"
    subprocess.run([sys.executable, str(script), "uni", str(inputs)], check=True)
    observation = inputs / "window-0.npz"
    pipe = Mock()
    pipe.write_result.side_effect = lambda out, *_: out.mkdir()
    monkeypatch.setattr(cli, "create_pipeline", lambda _: nullcontext(pipe))
    command = ["run", "--config", "uni", "--instruction", "place", "--input", str(observation)]
    cli.main([*command, "--output", str(tmp_path / "result")])
    request = pipe.predict.call_args.args[0]
    pixels = request["image"]
    assert pixels.shape == (384, 320, 3) and pixels.dtype == np.float32
    assert request["history"] == observation
    history = load_history(observation, dict(num_history_frames=5, history_sampling="sparse"),
                           pixels.shape[:2], normalized=True)
    assert not history["video_history_valid_mask"].any()
    with np.load(observation, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["history_frames"], np.stack([pixels] * 5))
    with pytest.raises(ValueError, match="one --input"):
        cli.main([*command, "--history-npz", str(observation), "--output", str(tmp_path / "mixed")])


def test_dump_effective_uses_paths_relative_to_working_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    recipe = tmp_path / "recipes" / "model.yml"
    recipe.parent.mkdir()
    recipe.write_text("model_type: vap\nweights: ../checkpoints/vap\n")
    cli.main(["config", "validate", "--config", str(recipe), "--qwen-dir", "assets/qwen", "--dump-effective"])
    values = json.loads(capsys.readouterr().out)
    assert values["config_version"] == 1
    assert (values["weights"], values["qwen_dir"]) == ("checkpoints/vap", "assets/qwen")


def test_cli_optimization_override(tmp_path, capsys):
    recipe = tmp_path / "uni.yaml"
    recipe.write_text("config_version: 1\nmodel_type: uni\nmodel:\n  optimizations:\n    tiled: true\n")
    cli.main(["config", "validate", "--config", str(recipe), "--dump-effective", "--tiled", "0"])
    values = json.loads(capsys.readouterr().out)
    assert values["model"]["optimizations"] == {"tiled": False}
    assert cli.read_config(values) == cli.read_config(recipe, tiled=False)


def test_vga_cpu_offload_config(capsys):
    recipe = "vga/teacher"
    assert not cli.read_config(recipe).cpu_offload
    cli.main(["config", "validate", "--config", recipe, "--cpu-offload", "--dump-effective"])
    values = json.loads(capsys.readouterr().out)
    assert values["model"]["optimizations"] == {"cpu_offload": True}
    assert cli.read_config(values) == cli.read_config(recipe, cpu_offload=True)
    with pytest.raises(ValueError, match="model.optimizations.cpu_offload"):
        cli.read_config({"model_type": "vga", "cpu_offload": True})
    with pytest.raises(ValueError, match="requires the VGA teacher"):
        cli.read_config("vga/rcm", cpu_offload=True)


def test_uni_debug_switch_is_hidden_by_default(capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["infer", "--help"])
    assert result.value.code == 0
    assert "ordered-kernels" not in capsys.readouterr().out

    args = ["config", "validate", "--config", "uni/v03_h5_650k", "--dump-effective"]
    cli.main(args)
    assert "ordered_kernels" not in capsys.readouterr().out
    cli.main([*args, "--no-ordered-kernels"])
    values = json.loads(capsys.readouterr().out)
    assert cli.read_config(values).ordered_kernels is False


@pytest.mark.parametrize("recipe", ["vap/ar", "vga/teacher"])
def test_observation_window_order(tmp_path, monkeypatch, recipe):
    pipe = Mock()
    pipe.predict.return_value = dict.fromkeys(("action", "local_action", "normalized_action"), np.zeros((32, 20)))
    monkeypatch.setattr(cli, "create_pipeline", lambda _: nullcontext(pipe))
    first, second, unnumbered = (tmp_path / name for name in ("first.npz", "second.npz", "unnumbered.npz"))
    np.savez(first, window_index=0)
    np.savez(second, window_index=2)
    args = ["run", "--config", recipe, "--instruction", "place", "--output", str(tmp_path / "out"),
            "--input", str(first), "--input", str(second)]

    with pytest.raises(ValueError, match="expected window_index=1, received 2"):
        cli.main(args)
    assert pipe.predict.call_count == 1

    pipe.predict.reset_mock()
    np.savez(second, window_index=1)
    np.savez(unnumbered)
    cli.main([*args, "--input", str(unnumbered)])
    assert [call.args[0]["window_index"] for call in pipe.predict.call_args_list] == [0, 1, 2]
