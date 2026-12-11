"""Adapter compatibility; no real weights, dataset or distributed job loaded."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

pytest.importorskip("imageio")

from wall_x.model.vap import adapter as module
from wall_x.model.vap.config import VAPModelConfig


def make_adapter():
    result = object.__new__(module.VAPAdapter)
    model = VAPModelConfig(qwen35_model_path="/fake/qwen", qwen35_model_id="identity",
                            text_feature_hidden_dim=6, text_feature_seq_len=8,
                            video_frames_per_chunk=16, action_steps_per_chunk=32,
                            action_dim=20)
    result.cfg = SimpleNamespace(
        model=model, checkpoint=SimpleNamespace(resume_from=None, model_init_allowed_missing_keys=[]),
        data=SimpleNamespace(dataset_type="x2robot_v2", future_length=32, future_interval=2),
        task=SimpleNamespace(action_horizon=64), _raw_data={}, action_dim=20, propri_dim=0,
    )
    return result


@pytest.mark.parametrize("legacy_parent", [True, False])
def test_create_model_supports_both_parent_signatures(monkeypatch, legacy_parent):
    calls = []
    if legacy_parent:
        def validate(self):
            calls.append(True)
    else:
        def validate(self, *, validate_checkpoint_initialization=True):
            calls.append(validate_checkpoint_initialization)
    monkeypatch.setattr(module.VAPBaseAdapter, "_validate_config_contract", validate)
    loader = Mock(return_value=object())
    factory = Mock(return_value=object())
    monkeypatch.setattr("wall_x.trainer.adapters.vap_model_adapter.load_wan22_5b_video_base", loader)
    monkeypatch.setattr(module.VAPTrainingModel, "from_wan_pipeline", factory)
    adapter = make_adapter()
    assert adapter.create_model(None, None, adapter.cfg.model) is factory.return_value
    assert calls == [True]
    assert loader.call_args.args[0].text_projector_output_dim == 3072
    assert loader.call_args.kwargs["device"] == "cpu"
    assert factory.call_args.kwargs == {"action_dim": 20, "state_dim": 0}


def test_actual_installed_parent_contract_and_create_entry(monkeypatch):
    # Unlike a config-only preflight, this invokes the real installed adapter.
    adapter = make_adapter()
    loader = Mock(return_value=object())
    factory = Mock(return_value=object())
    monkeypatch.setattr("wall_x.trainer.adapters.vap_model_adapter.load_wan22_5b_video_base", loader)
    monkeypatch.setattr(module.VAPTrainingModel, "from_wan_pipeline", factory)
    assert adapter.create_model(None, None, adapter.cfg.model) is factory.return_value


def test_parent_validation_typeerror_is_not_swallowed(monkeypatch):
    def validate(self):
        raise TypeError("parent contract error")
    monkeypatch.setattr(module.VAPBaseAdapter, "_validate_config_contract", validate)
    with pytest.raises(TypeError, match="parent contract error"):
        make_adapter()._validate_config_contract()


def test_legacy_parent_cannot_silently_skip_checkpoint_validation(monkeypatch):
    def validate(self):
        pytest.fail("must fail before legacy validation")
    monkeypatch.setattr(module.VAPBaseAdapter, "_validate_config_contract", validate)
    with pytest.raises(NotImplementedError, match="cannot skip"):
        make_adapter()._validate_config_contract(validate_checkpoint_initialization=False)


def test_online_checkpoint_identity_checked_even_with_legacy_parent(monkeypatch, tmp_path):
    adapter = make_adapter()
    source = dict(vars(adapter.cfg.model), qwen35_model_id="other-model")
    (tmp_path / "config.yml").write_text(yaml.safe_dump({"model": source}))
    adapter.cfg.checkpoint.resume_from = str(tmp_path)
    def validate(self):
        pytest.fail("text identity must fail before parent")
    monkeypatch.setattr(module.VAPBaseAdapter, "_validate_config_contract", validate)
    with pytest.raises(ValueError, match="qwen35_model_id"):
        adapter._validate_config_contract()
