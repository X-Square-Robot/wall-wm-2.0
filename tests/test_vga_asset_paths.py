"""VGA deployment assets remain explicit and reach their existing consumers."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from wall_x.model.vga.config import VGAModelConfig
from wall_x.model.vga.modeling.wan_video import WanVideoPipeline


def _conditioner_pipeline(calibration=None):
    pipe = WanVideoPipeline.__new__(WanVideoPipeline)
    pipe.action_as_condition = True
    pipe.action_calib_json_path = calibration
    pipe.device = "cpu"
    pipe.torch_dtype = None
    return pipe


def test_conditioner_calibration_is_a_model_config_field():
    assert VGAModelConfig().action_calib_json_path is None
    assert (
        VGAModelConfig(action_calib_json_path="/path/to/calibration.json")
        .action_calib_json_path == "/path/to/calibration.json"
    )


def test_conditioner_calibration_reaches_pipeline_kwargs():
    model_config = SimpleNamespace(
        action_calib_json_path="/path/to/calibration.json",
    )
    module_path = Path(__file__).parents[1] / "wall_x/model/vga/modeling/modeling_wan_act.py"
    tree = ast.parse(module_path.read_text())
    pipeline_defaults = next(
        node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "WanTrainingModule"
        for node in cls.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_PIPE_PARAMS"
            for target in node.targets
        )
    )
    default = next(
        ast.literal_eval(pair.elts[1])
        for pair in pipeline_defaults.value.elts
        if pair.elts[0].value == "action_calib_json_path"
    )
    assert default is None
    value = getattr(model_config, "action_calib_json_path", default)
    assert value == model_config.action_calib_json_path


def test_conditioner_calibration_reaches_actual_pipeline_factory(monkeypatch):
    from wall_x.model.vga.modeling import modeling_wan_act

    captured = {}

    class Pipe:
        prompter = None
        dit = None

    monkeypatch.setattr(
        modeling_wan_act.WanVideoPipeline,
        "from_pretrained",
        lambda **kwargs: captured.update(kwargs) or Pipe(),
    )
    monkeypatch.setattr(
        modeling_wan_act.WanTrainingModule,
        "switch_pipe_to_training_mode",
        lambda self, pipe, *args, **kwargs: None,
    )
    monkeypatch.setattr(
        modeling_wan_act.WanTrainingModule,
        "apply_custom_training_rules",
        lambda self: None,
    )
    calibration = "/path/to/calibration.json"
    model_config = SimpleNamespace(
        model_id_with_origin_paths=None,
        action_calib_json_path=calibration,
    )
    module = modeling_wan_act.WanTrainingModule(model_config)
    assert captured["action_calib_json_path"] == calibration
    assert module.pipe.__class__ is Pipe


def test_conditioner_requires_and_receives_explicit_calibration(monkeypatch):
    with pytest.raises(ValueError, match="model.action_calib_json_path"):
        _conditioner_pipeline()._build_action_conditioner(
            1536, "/path/to/tokenizer"
        )

    captured = {}

    class Identity:
        def to(self, **kwargs):
            return self

    monkeypatch.setattr(
        "wall_x.model.vga.modeling.wan_video.ActionConditioner",
        lambda **kwargs: captured.update(kwargs) or Identity(),
    )
    calibration = "/path/to/calibration.json"
    _conditioner_pipeline(calibration)._build_action_conditioner(
        1536, "/path/to/tokenizer"
    )
    assert captured["calib_json_path"] == calibration
