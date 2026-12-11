import pytest
import torch
import yaml

from wm_infer.models.vap.acceleration.exact_input import ExactUint8Preprocessor
from wm_infer.models.vap.contract import FOLLOW_OBS, MASTER_DOF
from wm_infer.models.vap.loading import checkpoint_config


def test_mixed_local_checkpoint_format(tmp_path):
    action = dict(type="mixed_local_v16a32", params=dict(
        prediction_start_offset=0, relative_action_chunk_size=32,
        relative_action_chunk_anchor_mode="observation_aligned",
        predict_action_keys=dict(MASTER_DOF), obs_action_keys=dict(FOLLOW_OBS),
    ))
    clip = dict(skip_interval=2, min_clip_length=33, max_clip_length=33)
    dataset = dict(processors=dict(action=action), window=dict(future_length=32, action_horizon=64, params=clip))
    data = dict(dataset_type="mixed_local_v16a32", dataset_config_effective={"dataset": dataset},
                action_chunks_already_local=True, future_interval=2, future_length=32)
    model = dict(architecture_version="vapv2.qwen_joint_ivava.v2", first_frame_memory_enabled=False,
                 state_film_enabled=False, num_interleave_chunks=2, video_frames_per_chunk=16,
                 action_steps_per_chunk=32, text_encoder_backend="qwen35_online", qwen35_truncation="head",
                 history_offsets=[])
    task = dict(agent_pos_config=dict(FOLLOW_OBS), dof_config=dict(MASTER_DOF), action_horizon=64)

    def load_config():
        (tmp_path / "config.yml").write_text(yaml.safe_dump(
            dict(model_type="vap", model=model, data=data, task=task), sort_keys=False))
        return checkpoint_config(tmp_path / "model.safetensors")

    assert load_config().action_format == "mixed_local_v16a32"
    data["dataset_type"] = "x2robot_v2"
    assert load_config().action_format == "mixed_local_v16a32"
    data["dataset_type"] = "follow_local"
    with pytest.raises(ValueError, match="different action or text conditioning recipe"):
        load_config()
    data["dataset_type"] = "mixed_local_v16a32"
    clip["skip_interval"] = 4
    with pytest.raises(ValueError, match="stride-2"):
        load_config()
    action["type"] = "unknown"
    with pytest.raises(ValueError, match="processor"):
        load_config()


@pytest.mark.parametrize("direct", [False, True])
def test_rgb_rounding_and_lookup(direct):
    rgb = torch.arange(256, dtype=torch.uint8)
    preprocessor = ExactUint8Preprocessor(direct_uint8=direct)
    normalized = rgb.float() * (2 / 255) if direct else rgb.float() / 255 * 2
    expected = (normalized - 1).bfloat16()
    assert torch.equal(preprocessor.normalize(rgb, "cpu", torch.bfloat16), expected)
    floats = torch.tensor([0.0, 0.5, 1.0])
    assert torch.equal(preprocessor.normalize(floats, "cpu", torch.float32), floats * 2 - 1)
    if torch.cuda.is_available():
        frames = rgb.view(1, 1, 1, 256, 1).expand(3, 1, 1, 256, 3).contiguous()
        result = preprocessor(frames, device="cuda", dtype=torch.bfloat16)
        assert torch.equal(result.cpu(), expected.view(1, 1, 1, 1, 256).expand_as(result))


def test_vae_norm_preserves_single_frame_row_layout():
    pytest.importorskip("triton")
    from wm_infer.models.vap.vae import RMS_norm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.arange(320, device=device, dtype=torch.float32).view(2, 4, 5, 1, 8).permute(0, 4, 3, 1, 2)
    with torch.no_grad():
        out = RMS_norm(8, images=False).to(device)(x)
    assert out.stride() == (160, 1, 160, 40, 8)
