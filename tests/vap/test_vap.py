import torch
import pytest
from torch import nn
import yaml

from wall_x.config.internal_plugins import register_internal_config_plugins
from wall_x.config.registry import registered_model_configs
from wall_x.model.vap.runtime.config import VAPModelConfig
from wall_x.model.vap.runtime.model import VAPTokenModel
from wall_x.model.vap.joint import JointTextIVAVAAttention
from wall_x.model.vap.model import VAPTokenModel
from wall_x.model.vap.text import JointTextProjector
from wall_x.model.vap.configure import validate_checkpoint_architecture
from types import SimpleNamespace
from wall_x.model.vap.runtime.text_conditioning import validate_text_config


def _config():
    return {
        "qwen35_model_path": "/fake/qwen35",
        "qwen35_model_id": "test-identity",
        "text_feature_hidden_dim": 6,
        "text_feature_seq_len": 8,
    }


def _tiny_core():
    return VAPTokenModel(
        video_dim=8,
        action_dim=6,
        action_input_dim=4,
        video_output_dim=8,
        num_layers=1,
        num_heads=1,
        head_dim=8,
        video_ffn_dim=16,
        action_ffn_dim=12,
        num_chunks=2,
        rope_axes_dim=(2, 2, 2, 2),
        frequency_dim=8,
        attention_backend="sdpa",
    )


def test_vap_is_opt_in_and_keeps_legacy_defaults():
    register_internal_config_plugins()
    assert "vap" in registered_model_configs()
    assert VAPModelConfig().text_encoder_backend == "t5"
    assert VAPModelConfig().action_expert_dim == 1536
    config = __import__("wall_x.model.vap.config", fromlist=["VAPModelConfig"]).VAPModelConfig(
        **_config()
    )
    assert config.architecture_version == "vap.qwen_joint_ivava.v2"
    assert config.text_projector_output_dim == 3072
    assert config.action_expert_dim == 1024


def test_vap_rejects_legacy_action_expert_width():
    register_internal_config_plugins()
    VAPModelConfig = __import__(
        "wall_x.model.vap.config", fromlist=["VAPModelConfig"]
    ).VAPModelConfig
    with pytest.raises(ValueError, match="fixed at 1024"):
        VAPModelConfig(**_config(), action_expert_dim=1536)


def test_projector_masks_padding_and_has_gradient():
    torch.manual_seed(0)
    valid = torch.tensor([[True, True, False, False], [True, True, True, True]])

    projector = JointTextProjector(6, 8)
    raw = torch.randn(2, 4, 6, requires_grad=False)
    projected = projector(raw, valid)
    assert projected[0, 2:].abs().sum() == 0
    projected.square().mean().backward()
    assert projector.proj[0].weight.grad is not None


def test_vap_wraps_old_core_without_duplicate_shared_parameters():
    core = VAPTokenModel.from_existing(_tiny_core())
    core.text_input_projector = JointTextProjector(6, 8)
    names = [name for name, _ in core.named_parameters()]
    assert not any("base_block" in name or "text_attention" in name for name in names)
    assert any(name.startswith("blocks.0.attention.text_q.") for name in names)
    assert len(list(core.named_parameters(remove_duplicate=False))) == len(names)


def test_vap_rejects_legacy_t5_model_only_warm_start(tmp_path):
    source = tmp_path / "config.yml"
    source.write_text(yaml.safe_dump({"model": {"text_encoder_backend": "t5"}}))
    target = {
        "model": {
            "architecture_version": "vap.qwen_joint_ivava.v2",
            "text_encoder_backend": "qwen35_cache",
            "text_feature_cache_path": "cache.pt",
            "text_feature_cache_id": "cache-id",
            "text_feature_hidden_dim": 6,
            "text_feature_seq_len": 8,
            "text_projector_output_dim": 3072,
        },
        "checkpoint": {"resume_from": str(tmp_path), "strict_model_load": True},
    }
    with pytest.raises(ValueError, match="fresh Wan"):
        validate_checkpoint_architecture(target)


def test_vap_forward_uses_joint_text_geometry():
    core = VAPTokenModel.from_existing(_tiny_core())
    core.text_input_projector = JointTextProjector(6, 8)
    core._v2_text_valid_mask = torch.tensor([[True, True, False]])
    output = core(
        torch.randn(1, 3, 8),
        torch.randn(1, 2, 4),
        video_timestep=torch.ones(1),
        action_timestep=torch.ones(1),
        video_position_ids=torch.zeros(1, 3, 4, dtype=torch.long),
        action_position_ids=torch.zeros(1, 2, 4, dtype=torch.long),
        condition_video_tokens=1,
        text_context=torch.randn(1, 3, 6),
        video_camera_ids=torch.zeros(1, 3, dtype=torch.long),
    )
    assert output.video_velocity.shape == (1, 3, 8)
    assert output.action_velocity.shape == (1, 2, 4)
    assert torch.isfinite(output.action_velocity).all()


@pytest.mark.parametrize("backend", ["qwen35_online", "qwen35_cache"])
def test_materializer_and_typed_config_agree_on_joint_width(monkeypatch, backend):
    from wall_x.model.vap import configure
    from wall_x.model.vap.config import VAPModelConfig
    monkeypatch.setattr(configure, "model_identity", lambda path: ("test-identity", 6))
    from wall_x.model.vap.runtime.text_conditioning import QWEN35_RECIPE_BASE
    monkeypatch.setattr(configure, "Qwen35TextCache", lambda path: SimpleNamespace(
        cache_id="test-cache", hidden_dim=6, seq_len=8,
        metadata={"recipe": QWEN35_RECIPE_BASE}))
    cfg = {"model_type": "vap", "model": {}, "checkpoint": {"resume_from": None}}
    if backend == "qwen35_online":
        configure.configure_qwen_v2_online(cfg, "/fake/qwen", seq_len=8)
    else:
        configure.configure_qwen_v2_cache(cfg, "/fake/cache.pt")
    assert cfg["model"]["text_projector_output_dim"] == 3072
    typed = VAPModelConfig(**cfg["model"])
    validate_text_config(typed)  # same validator used by backbone/training facade
    for field, value, pattern in [
        ("text_projector_output_dim", 4096, "3072"),
        ("text_injection_mode", "cross_attention", "joint_ivava_prefix"),
        ("architecture_version", "vap.unknown", "Unsupported"),
    ]:
        bad = SimpleNamespace(**{**vars(typed), field: value})
        with pytest.raises(ValueError, match=pattern):
            validate_text_config(bad)


def test_legacy_qwen_still_requires_4096():
    config = VAPModelConfig(text_encoder_backend="qwen35_online", **_config())
    assert config.text_projector_output_dim == 4096
    validate_text_config(config)
    with pytest.raises(ValueError, match="4096"):
        validate_text_config(SimpleNamespace(**{**vars(config), "text_projector_output_dim": 3072}))


def test_joint_v2_wan_loader_validates_3072_and_skips_t5():
    pytest.importorskip("imageio")
    from unittest.mock import patch
    from wall_x.model.vap.config import VAPModelConfig
    from wall_x.model.vap.runtime.backbone import load_wan22_5b_video_base
    from wall_x.model.vga.modeling.wan_video import WanVideoPipeline
    from wall_x.model.vap.runtime.qwen35_online import Qwen35OnlinePrompter
    cfg = VAPModelConfig(**_config())
    pipe = SimpleNamespace(dit=SimpleNamespace(dim=3072, blocks=[None] * 30),
                           text_encoder=None, action_transformer=None, prompter=None)
    with patch.object(WanVideoPipeline, "from_pretrained", return_value=pipe) as loader:
        result = load_wan22_5b_video_base(cfg, device="cpu")
    assert loader.call_args.kwargs["skip_text_encoder"] is True
    assert loader.call_args.kwargs["tokenizer_config"] is None
    assert isinstance(result.prompter, Qwen35OnlinePrompter)
    assert result.prompter.text_encoder is None


def test_joint_v2_training_facade_accepts_projector_width():
    from wall_x.model.vap.config import VAPModelConfig
    from wall_x.model.vap.runtime.training import VAPTrainingModel
    cfg = VAPModelConfig(**_config())
    # Exercise the shared construction path before VAP replaces its bridge.
    facade = VAPTrainingModel(vae=nn.Identity(), core=_tiny_core(), config=cfg,
                             torch_dtype=torch.float32)
    assert facade.core.text_input_projector.proj.out_features == 3072
