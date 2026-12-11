from copy import deepcopy
from unittest.mock import MagicMock

import pytest
import torch
import yaml

from wm_infer.config import read_config
from wm_infer.models.vga import loading
from wm_infer.models.vga.mot.inference_runtime import CudaGraphs, MotInferenceRuntime, _weights_signature
from wm_infer.wan.scheduler import WanContinuousFlowMatchScheduler
from wm_infer.runtime.graphs import GraphCache
from wm_infer.wan.umt5 import WanTextEncoder


@pytest.mark.parametrize("shared_pos", [False, True])
@torch.no_grad()
def test_text_offload_preserves_outputs_and_prompt_cache_key(shared_pos):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    offloaded = WanTextEncoder(vocab=32, dim=16, dim_attn=16, dim_ffn=32, num_heads=4,
                               num_layers=2, shared_pos=shared_pos, cpu_offload=True).eval()
    resident = deepcopy(offloaded).to(device)
    resident.cpu_offload = False
    signature = _weights_signature([offloaded])
    for tokens in ([1, 2, 3], [3, 1]):
        ids = torch.tensor([tokens], device=device)
        torch.testing.assert_close(offloaded(ids), resident(ids), rtol=0, atol=0)
        assert _weights_signature([offloaded]) == signature


@pytest.mark.parametrize("stride,frames,first_position", [(2, 17, 21), (4, 9, 11)])
@pytest.mark.parametrize("overrides,shifts", [
    ({}, (3, 1)),
    (dict(mot_video_inference_shift=None, mot_action_inference_shift=None), (3, 1)),
    (dict(mot_video_inference_shift=5), (5, 1)),
    (dict(mot_action_inference_shift=2), (3, 2)),
    (dict(mot_video_inference_shift=5, mot_action_inference_shift=2), (5, 2)),
])
def test_checkpoint_policy(tmp_path, monkeypatch, stride, frames, first_position, overrides, shifts):
    policy = _load_policy(tmp_path, monkeypatch, stride=stride, frames=frames, **overrides)
    assert (policy.video_scheduler.shift, policy.action_scheduler.shift) == shifts
    assert policy.num_video_frames == frames
    assert policy.window_temporal_position_ids.tolist() == list(range(first_position, first_position + frames))


def test_two_chunks_fit_64_step_horizon(tmp_path, monkeypatch):
    policy = _load_policy(tmp_path, monkeypatch, horizon=64, frames=9, chunks_per_plan=2)
    assert policy.chunks_per_prefill == 2


def test_four_chunks_exceed_96_step_horizon(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"128 exceeds action_horizon \(96\)"):
        _load_policy(tmp_path, monkeypatch, horizon=96, frames=13, chunks_per_plan=4)


@pytest.mark.parametrize("mode", ["teacher", "rcm"])
def test_caption_checkpoint_is_rejected_before_loading(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    config = {"model": {"mot_text_tower_enabled": True}, "data": {"mot_video_stride": 2}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
    recipe = read_config(f"vga/{mode}", weights=tmp_path, asset_dir=tmp_path, device="cuda:0",
                         dataset_type="domain_a")
    with pytest.raises(ValueError, match="requires a checkpoint with the event-caption tower disabled"):
        loading.load_models(recipe)


def test_schedule_cache_uses_effective_parameters():
    model = torch.nn.Linear(1, 1)
    runtime = MotInferenceRuntime(model, model, compile_pointwise=False, fuse_attention_inputs=False)
    device = torch.device("cpu")
    base = WanContinuousFlowMatchScheduler(shift=3)
    args = (20, device, torch.float32)
    schedule = runtime.schedule(base, *args)
    assert runtime.schedule(WanContinuousFlowMatchScheduler(shift=3), *args) is schedule
    assert runtime.schedule(WanContinuousFlowMatchScheduler(), *args, shift_override=3) is schedule

    cases = (
        (WanContinuousFlowMatchScheduler(shift=1), 20, torch.float32),
        (WanContinuousFlowMatchScheduler(num_train_timesteps=500, shift=3), 20, torch.float32),
        (base, 6, torch.float32),
        (base, 20, torch.bfloat16),
    )
    for scheduler, steps, dtype in cases:
        actual = runtime.schedule(scheduler, steps, device, dtype)
        expected = scheduler.build_inference_schedule(steps, device, dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(runtime.schedules) == 1 + len(cases)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_vga_cuda_graph_with_existing_inference_mode_capture():
    other, vga = GraphCache(), CudaGraphs()
    x = torch.arange(4, device="cuda")
    try:
        with torch.inference_mode():
            other.run("other", lambda static: lambda: static + 1, x)
        with torch.no_grad():
            result = vga.run("vga", lambda value: value + 2, (x,))
        torch.testing.assert_close(result, x + 2, rtol=0, atol=0)
    finally:
        vga.clear()
        other.clear()


def _load_policy(tmp_path, monkeypatch, *, frames, stride=2, horizon=128, chunks_per_plan=3, **overrides):
    model = dict(
        mot_action_horizon=horizon, mot_action_chunk_size=32, mot_action_hidden_dim=1536,
        mot_action_ffn_dim=7168, mot_action_rope="content_memory",
        mot_proprio_route="token_add", mot_action_chunk_causal=True, mot_event_zero_rope=True,
        mot_history_clip=True, mot_rolling_context=True, mot_context_actions=False,
        mot_num_history_frames=frames, mot_history_stride=stride, mot_video_rope_stride=4 * stride,
        mot_action_context_chunks=1, mot_video_attention_mask_mode="first_frame_causal",
        mot_video_train_shift=3, mot_action_train_shift=1, **overrides,
    )
    config = {"model": model, "data": {"mot_video_stride": stride}}
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))

    # The policy builds position IDs on the device of the DiT's first parameter.
    monkeypatch.setattr(loading, "WanModel", lambda **_: torch.nn.Linear(1, 1, device="cpu"))
    for name in ("assign_safetensors", "read_weights", "WanTextEncoder", "WanVideoVAE38", "WanPrompter"):
        monkeypatch.setattr(loading, name, MagicMock())
    recipe = read_config("vga/teacher", weights=tmp_path, asset_dir=tmp_path, device="cpu", engine="eager",
                         chunks_per_plan=chunks_per_plan, dataset_type="domain_a")
    return loading.make_policy(loading.load_models(recipe), recipe)
