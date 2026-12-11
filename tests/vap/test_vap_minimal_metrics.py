"""Forward/backward/RNG parity with real training losses; no external weights."""

from copy import deepcopy
import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from wall_x.model.vap.runtime import training as base
from wall_x.model.vap.runtime.wan_bridge import EncodedVideoSequence, EncodedFirstFrameMemory
from wall_x.model.vap.training import VAPTrainingModel
from wall_x.model.vap.metrics import output_metric_keys
from tests.vap.test_model import _ToyPackedCore
from tests.vap.test_vap_joint import core as joint_core


def config(**overrides):
    result = dict(
        num_interleave_chunks=2, video_frames_per_chunk=2, action_steps_per_chunk=2,
        vae_temporal_stride=1, video_flow={"shift": 1., "train_timesteps": 1000},
        action_flow={"shift": 1., "train_timesteps": 1000, "inference_steps": 8},
        action_loss_weight=1., video_loss_weight=1., ar_loss_scale=2.,
        action_xm_best_of_k=1, action_soar_mode="off", robust_a0=True,
        action_loss_dimension_weights=[2., 2., 1., 1.],
        action_loss_dimension_weight_normalization="weighted_mean",
        action_prefix_noise_enabled=True, action_prefix_noise_probability=.5,
        action_prefix_noise_std=.02, action_prefix_noise_warmup_steps=0,
        action_prefix_noise_exclude_dims=(), video_only_loss_scale=2.,
    )
    result.update(overrides)
    return SimpleNamespace(**result)


def inputs(device, dtype):
    action = torch.randn(2, 4, 4, device=device, dtype=dtype)
    mask = torch.ones_like(action, dtype=torch.bool)
    mask[0, 1:3, 3] = False
    return dict(
        encoded=EncodedVideoSequence(torch.randn(2, 1, 8, 5, 1, 1, device=device, dtype=dtype),
                                     ("view1",), 5, 2, 2),
        clean_actions=action, dof_mask=mask,
        view_ids=torch.zeros(2, 1, device=device, dtype=torch.long), text_context=None,
    )


def compare_modes(model, kwargs, monkeypatch, *, expect_selection=False):
    device = kwargs["clean_actions"].device
    models = [deepcopy(model), deepcopy(model)]
    generators = [torch.Generator(device=device).manual_seed(129) for _ in range(2)]
    outputs, grads = [], []
    for index, level in enumerate(("full", "minimal")):
        monkeypatch.setenv("VAP_OUTPUT_METRICS", level)
        with patch.object(base, "_select_action_xm_winners", wraps=base._select_action_xm_winners) as select:
            out = models[index]._forward_parallel_teacher_forcing(
                **kwargs, generator=generators[index], global_step=5000
            )
        assert select.call_count == int(level == "full" or expect_selection)
        out["total_loss"].backward()
        outputs.append(out)
        grads.append({n: None if p.grad is None else p.grad.clone()
                      for n, p in models[index].named_parameters()})
    assert set(outputs[1]) == {*output_metric_keys(2, level="minimal"), "total_loss"}
    # The loss used for backward must be bitwise equal, not just approximately.
    assert torch.equal(outputs[0]["total_loss"], outputs[1]["total_loss"])
    for key in outputs[1]:
        torch.testing.assert_close(outputs[0][key], outputs[1][key], rtol=1e-6, atol=1e-7)
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        assert (grads[0][name] is None) == (grads[1][name] is None), name
        if grads[0][name] is not None:
            assert torch.equal(grads[0][name], grads[1][name]), name
    assert torch.equal(generators[0].get_state(), generators[1].get_state())
    return outputs


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float32), ("cuda", torch.float32),
                                        ("cuda", torch.bfloat16)])
@pytest.mark.parametrize("case", ["k1", "k3", "soar", "dropout", "video_only", "eval"])
def test_loss_grad_rng_and_candidate_fastpath(device, dtype, case, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.set_num_threads(1)
    overrides = {}
    if case == "k3":
        overrides["action_xm_best_of_k"] = 3
    elif case == "soar":
        overrides.update(action_soar_mode="full", action_soar_warmup_steps=0,
                         action_soar_correction_weight=.2, action_soar_ramp_steps=0,
                         action_soar_min_aux_sigma=.05, action_soar_apply_stages=("a0", "a1"))
    elif case == "dropout":
        overrides.update(action_prefix_embedding_dropout_sample_probability=.5,
                         action_prefix_embedding_dropout_rate=.25, action_expert_dim=4)
    elif case == "video_only":
        overrides.update(training_mode="video_only", robust_a0=False)
    model = VAPTrainingModel(vae=nn.Identity(), core=_ToyPackedCore().to(device=device, dtype=dtype),
                              config=config(**overrides), torch_dtype=dtype)
    if case == "eval":
        model.eval()
    compare_modes(model, inputs(device, dtype), monkeypatch, expect_selection=case == "k3")


def test_real_joint_text_history_mask_all_parameter_gradients(monkeypatch):
    torch.set_num_threads(1)
    net = joint_core()
    net.video_patch_embedding = nn.Conv3d(8, 8, 1)
    net.video_patch_size = (1, 1, 1)
    net._v2_text_valid_mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool)
    cfg = config(first_frame_memory_enabled=True, first_frame_memory_grid=(1, 1),
                 first_frame_memory_position_mode="relative_age",
                 first_frame_memory_injection_mode="prefix_self_attention")
    model = VAPTrainingModel(vae=nn.Identity(), core=net, config=cfg, torch_dtype=torch.float32)
    kwargs = inputs("cpu", torch.float32)
    kwargs["text_context"] = torch.randn(2, 3, 6)
    kwargs["first_frame_memory"] = EncodedFirstFrameMemory(
        torch.randn(2, 1, 8, 4, 1, 1), ("view1",),
        torch.tensor([[0, 0, 0, 0], [100, 0, 64, 32]]),
        torch.tensor([[1, 0, 0, 0], [1, 0, 1, 1]], dtype=torch.bool),
    )
    compare_modes(model, kwargs, monkeypatch)


def test_default_full_and_legacy_vap_ignore_switch(monkeypatch):
    model = VAPTrainingModel(vae=nn.Identity(), core=_ToyPackedCore(), config=config())
    kwargs = inputs("cpu", torch.float32)
    monkeypatch.delenv("VAP_OUTPUT_METRICS", raising=False)
    default = model._forward_parallel_teacher_forcing(**kwargs, generator=torch.Generator().manual_seed(5))
    assert set(default) == {*output_metric_keys(2), "total_loss"}
    model.__class__ = base.VAPTrainingModel
    monkeypatch.setenv("VAP_OUTPUT_METRICS", "minimal")
    legacy = model._forward_parallel_teacher_forcing(**kwargs, generator=torch.Generator().manual_seed(5))
    assert default.keys() == legacy.keys()
    assert all(torch.equal(default[key], legacy[key]) for key in default)


def test_invalid_level_rejected_before_forward(monkeypatch):
    model = VAPTrainingModel(vae=nn.Identity(), core=_ToyPackedCore(), config=config())
    monkeypatch.setenv("VAP_OUTPUT_METRICS", "auto")
    with pytest.raises(ValueError, match="full or minimal"):
        model._forward_parallel_teacher_forcing(**inputs("cpu", torch.float32), generator=None)


@pytest.mark.parametrize("case", ["k1", "k3", "soar", "dropout", "video_only"])
def test_full_mode_matches_predeployment_source(case, monkeypatch):
    """Deployment audit against the saved unmodified source, not a rewritten oracle."""
    path = os.environ.get("VAP_TEST_BASELINE_TRAINING_PATH")
    if not path:
        pytest.skip("Provide the saved predeployment training.py for this audit")
    name = "wall_x.model.vap.runtime._predeployment_metrics_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    reference = importlib.util.module_from_spec(spec)
    sys.modules[name] = reference
    spec.loader.exec_module(reference)
    cfg = config()
    if case == "k3":
        cfg.action_xm_best_of_k = 3
    elif case == "soar":
        cfg.action_soar_mode = "full"
        cfg.action_soar_warmup_steps = 0
        cfg.action_soar_correction_weight = .2
        cfg.action_soar_ramp_steps = 0
        cfg.action_soar_min_aux_sigma = .05
        cfg.action_soar_apply_stages = ("a0", "a1")
    elif case == "dropout":
        cfg.action_prefix_embedding_dropout_sample_probability = .5
        cfg.action_prefix_embedding_dropout_rate = .25
        cfg.action_expert_dim = 4
    elif case == "video_only":
        cfg.training_mode = "video_only"
        cfg.robust_a0 = False
    kwargs = inputs("cpu", torch.float32)
    old = reference.VAPTrainingModel(vae=nn.Identity(), core=_ToyPackedCore(), config=cfg)
    new = VAPTrainingModel(vae=nn.Identity(), core=deepcopy(old.core), config=cfg)
    monkeypatch.setenv("VAP_OUTPUT_METRICS", "full")
    outputs, states = [], []
    for model in (old, new):
        generator = torch.Generator().manual_seed(129)
        out = model._forward_parallel_teacher_forcing(**kwargs, generator=generator, global_step=5000)
        out["total_loss"].backward()
        outputs.append(out)
        states.append(generator.get_state())
    assert outputs[0].keys() == outputs[1].keys()
    assert all(torch.equal(outputs[0][key], outputs[1][key]) for key in outputs[0])
    assert torch.equal(old.core.weight.grad, new.core.weight.grad)
    assert torch.equal(states[0], states[1])
