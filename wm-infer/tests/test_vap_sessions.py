from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wm_infer.config import read_config
from wm_infer.models.vap import pipeline
from wm_infer.models.vap.processing import absolute20_to_relative20, relative20_to_absolute20


def test_checkpoint_relative_qwen_and_stats(tmp_path, monkeypatch):
    from wm_infer.models.vap import loading

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").touch()
    cfg = SimpleNamespace(
        model=SimpleNamespace(qwen35_model_path="qwen", qwen35_model_id="id", text_feature_hidden_dim=8, action_flow={}),
        data=SimpleNamespace(normalizer_config={"customized_action_statistic_dof": "stats.json"}),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loading, "checkpoint_config", lambda _: cfg)

    def identity(path):
        assert path == checkpoint / "qwen"
        return "id", 8

    monkeypatch.setattr(loading, "model_identity", identity)
    with pytest.raises(FileNotFoundError) as error:
        loading.load_runtime(read_config("vap/ar", weights="checkpoint", device="cpu", engine="off"))
    assert Path(cfg.data.normalizer_config["customized_action_statistic_dof"]) == checkpoint / "stats.json"
    assert "stats.json" in str(error.value)


def poses():
    state = np.zeros(20, dtype=np.float32)
    state[[3, 7, 13, 17]] = 1
    return state


class Runtime:
    def __init__(self):
        self.cfg = SimpleNamespace(model=SimpleNamespace(height=2, width=2))
        self.video_frames_per_chunk, self.action_steps_per_chunk = 16, 32
        self.calls = []

    def encode_text(self, text):
        return text

    def sample_first_action(self, observation, **kwargs):
        self.calls.append(observation.copy())
        return np.tile(poses(), (32, 1))

    def sample_next_action(self, video, prefix, **kwargs):
        self.calls.append(video.copy())
        return np.tile(poses(), (32, 1))

    def normalize_action_prefix(self, x):
        return x

    def prepare_action_for_execution(self, x):
        return x, x


def test_ar_isolation_retries_and_measured_history(monkeypatch):
    runtime = Runtime()
    monkeypatch.setattr(pipeline, "load_runtime", lambda _: runtime)
    with pipeline.Pipeline(read_config("vap/ar", engine="off")) as pipe:
        a, b = pipe.new_session("a"), pipe.new_session("b")
        views = np.zeros((3, 2, 2, 3), np.uint8)
        req = dict(instruction="place", views=views.copy(), state=poses())
        first = pipe.predict(req, session=a)
        first["action"][:] = 99
        later = dict(req, views=views+1, history_views=np.tile((views+1)[:, None], (1,16,1,1,1)),
                     history_states=np.tile(poses(), (32,1)))
        with pytest.raises(ValueError, match="window_index is required"):
            pipe.predict(later, session=a)
        assert pipe.predict(dict(req, window_index=0), session=a)["action"][0, 3] == 1
        assert len(runtime.calls) == 1
        pipe.predict(dict(req, views=views + 7), session=b)
        later["window_index"] = 1
        with pytest.raises(ValueError, match="window_index"):
            pipe.predict(dict(later, window_index=3), session=a)
        with pytest.raises(ValueError, match="16 observations"):
            pipe.predict(dict(later, history_views=later["history_views"][:, :-1]), session=a)
        with pytest.raises(ValueError, match="changing"):
            pipe.predict(dict(later, instruction="changed"), session=a)
        original = runtime.prepare_action_for_execution
        def fail(_):
            raise RuntimeError("postprocess")
        monkeypatch.setattr(runtime, "prepare_action_for_execution", fail)
        with pytest.raises(RuntimeError, match="postprocess"):
            pipe.predict(later, session=a)
        monkeypatch.setattr(runtime, "prepare_action_for_execution", original)
        pipe.predict(later, session=a)
        assert a.previous.index == 1
        assert np.array_equal(runtime.calls[-1][:, 0], views)
        pipe.predict(later, session=b)
        assert np.array_equal(runtime.calls[-1][:, 0], views+7)
        pipe.reset(a)
        assert np.array_equal(pipe.predict(req, session=a)["action"], np.tile(poses(), (32,1)))


def test_world_action_rotation_and_gripper():
    anchor = poses()
    anchor[:3] = [.2, .4, .6]
    world = np.tile(anchor,(3,1))
    world[:, 0] += .1
    world[:, 3:9] = [0,1,0,-1,0,0]
    world[:, 9] = 2.1
    local = absolute20_to_relative20(anchor, world)
    assert np.array_equal(relative20_to_absolute20(anchor, local), world)


def test_prefill_rope_recomputes_for_inference_positions():
    pytest.importorskip("triton")
    from wm_infer.models.vap.acceleration.exact_prefill import PrefillRoPE

    cache = SimpleNamespace(_graph_phases=None, _phases={}, stats=Counter())
    q = torch.empty(1, 2, 1, 8)

    def phase(positions):
        return PrefillRoPE.phase(cache, "action", positions, q, (2, 2, 2, 2))

    tracked = torch.ones(1, 2, 4, dtype=torch.long)
    expected = phase(tracked)
    with torch.inference_mode():
        positions = torch.zeros_like(tracked)
        phase(positions)
        positions.copy_(tracked)
        actual = phase(positions)
        assert phase(tracked) is expected
    assert torch.equal(actual.cos, expected.cos)
    assert torch.equal(actual.sin, expected.sin)


def test_wan_norm_matches_reference_reduction():
    import hashlib

    if not torch.cuda.is_available():
        pytest.skip("CUDA RMSNorm inference")
    from wm_infer.ops.norm import rmsnorm as vga_rmsnorm
    from wm_infer.wan.norm import rmsnorm

    width = 160
    x = ((torch.arange(8 * width) * 37 % 271) - 130).float().reshape(8, width) / 64
    weight = ((torch.arange(width) * 19 % 97) + 1).float() / 32
    with torch.no_grad():
        x, weight = x.cuda(), weight.cuda()
        result = rmsnorm(x, weight, 1e-5)
        torch.testing.assert_close(vga_rmsnorm(x, weight, 1e-5), result, rtol=0, atol=0)
    # Digest recorded from the original reference Wan kernel.
    assert hashlib.sha256(result.cpu().numpy().tobytes()).hexdigest() == (
        "ecb9d1280d1d7b11fdbb8c47094c0b1333bdc4ca2f5e9c3ad6054b3d497dd2a1"
    )
