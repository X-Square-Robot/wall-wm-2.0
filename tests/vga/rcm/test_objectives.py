"""rCM math, gradient ownership and the real MoT forward-mode AD path."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from wall_x.model.vga.mot.distillation.rcm import (
    RCMConfig, VideoBatch, denoise, expand_time, fake_loss, rollout, scm_loss, dmd_loss,
)


class ToyVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.2, dtype=torch.float64))

    def forward(self, x, time, inputs):
        return (self.weight * x + expand_time(time / 1000)).sin()


def toy_batch():
    torch.manual_seed(7)
    clean = torch.randn(2, 2, 4, 2, 2, dtype=torch.float64)
    fixed = torch.zeros(2, 1, 4, 1, 1, dtype=torch.bool)
    fixed[:, :, 0] = True
    valid = ~fixed
    valid[0, :, -1] = False
    return VideoBatch(clean, {}, fixed, valid)


def test_trigflow_wrapper_recovers_oracle_clean_and_field():
    batch, config = toy_batch(), RCMConfig()
    noise = torch.randn_like(batch.clean)
    theta = torch.tensor([0.4, 1.2], dtype=torch.float64)
    c, s = expand_time(theta.cos()), expand_time(theta.sin())
    x = batch.pin(c * batch.clean + s * noise)
    clean, field = denoise(lambda *_: noise - batch.clean, x, theta, batch, config)
    torch.testing.assert_close(clean, batch.clean, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(field, batch.tangent(c * noise - s * batch.clean), atol=1e-12, rtol=1e-12)


def test_jvp_matches_finite_difference_including_continuous_time():
    batch, config, net = toy_batch(), RCMConfig(), ToyVelocity()
    x, dx = torch.randn_like(batch.clean), torch.randn_like(batch.clean)
    theta = torch.tensor([0.6, 1.3], dtype=torch.float64)
    dt = torch.tensor([0.1, -0.3], dtype=torch.float64)
    fn = lambda x, t: denoise(net, x, t, batch, config)[1]
    with torch.no_grad():
        _, tangent = torch.func.jvp(fn, (x, theta), (dx, dt))
        eps = 1e-5
        difference = (fn(x + eps * dx, theta + eps * dt) - fn(x - eps * dx, theta - eps * dt)) / (2 * eps)
    torch.testing.assert_close(tangent, difference, atol=1e-9, rtol=1e-8)
    assert not tangent[:, :, 0].any()


def test_scm_is_stationary_for_an_exact_consistent_clean_predictor():
    batch = toy_batch()
    def oracle(x_rf, time, inputs):
        return (x_rf - batch.clean) / expand_time(time / 1000)
    # An exact fixed clean solution has dF/dtheta=-x along its own flow.
    # This checks the time conversion and both JVP tangents together.
    loss = scm_loss(oracle, oracle, batch, RCMConfig(tangent_warmup=0), 0)
    assert loss < 1e-18


@pytest.mark.parametrize("objective", ["scm", "dmd", "fake"])
def test_only_the_intended_network_receives_gradients(objective):
    batch, config = toy_batch(), RCMConfig(tangent_warmup=0)
    student, fake, teacher = ToyVelocity(), ToyVelocity(), ToyVelocity().requires_grad_(False)
    with torch.no_grad():
        fake.weight.add_(0.1)
    if objective == "scm":
        loss = scm_loss(student, teacher, batch, config, 0)
    elif objective == "dmd":
        loss = dmd_loss(student, teacher, fake, batch, config, 3)
    else:
        loss = fake_loss(fake, student, batch, config, 3)
    assert torch.isfinite(loss)
    loss.backward()
    target, untouched = (fake, student) if objective == "fake" else (student, fake)
    assert target.weight.grad is not None and torch.isfinite(target.weight.grad)
    assert target.weight.grad.abs() > 0
    assert untouched.weight.grad is None
    assert teacher.weight.grad is None


def test_sampler_always_pins_observation_and_only_differentiates_last_call():
    batch, net, calls = toy_batch(), ToyVelocity(), []
    def record(x, time, inputs):
        torch.testing.assert_close(x[:, :, :1], batch.clean[:, :, :1], atol=0, rtol=0)
        calls.append(torch.is_grad_enabled())
        return net(x, time, inputs)
    output = rollout(record, batch, RCMConfig(), training=True, last_step_grad=True)
    assert calls == [False, False, False, True]
    torch.testing.assert_close(output[:, :, :1], batch.clean[:, :, :1], atol=0, rtol=0)
    output.sum().backward()
    assert net.weight.grad is not None




def tiny_inputs(device="cpu"):
    torch.manual_seed(11)
    latent = torch.randn(1, 8, 5, 4, 4, device=device)
    return dict(
        input_latents=latent, context=torch.randn(1, 6, 32, device=device),
        main_video_temporal_position_ids=torch.arange(2, 7, device=device)[None],
        image_is_pad=torch.tensor([[False] * 13 + [True] * 4], device=device),
        rolling_context_inputs=dict(
            planner_latents=torch.randn(1, 8, 3, 4, 4, device=device),
            planner_valid=torch.tensor([[False, True, True]], device=device),
            planner_position_ids=torch.tensor([[0, 1, 2]], device=device),
            chunk_size=32, steps_per_latent=8, action_rope_anchor=2,
        ),
    )


def tiny_video(device="cpu", checkpointing=True):
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.distillation.module import MoTVideo
    torch.manual_seed(13)
    dit = WanModel(
        dim=64, in_dim=8, ffn_dim=128, out_dim=8, text_dim=32, freq_dim=32,
        eps=1e-6, patch_size=(1, 2, 2), num_heads=2, num_layers=2,
        has_image_input=False, enable_sp=False, seperated_timestep=True,
        require_vae_embedding=False, require_clip_embedding=False,
        fuse_vae_embedding_in_latents=True,
    ).to(device).train()
    return MoTVideo(dit, gradient_checkpointing=checkpointing)


def test_mot_jvp_checkpoint_backward_and_padding():
    from wall_x.model.vga.mot.distillation.module import prepare_batch
    batch, net, config = prepare_batch(tiny_inputs()), tiny_video(), RCMConfig()
    x = batch.pin(torch.randn_like(batch.clean))
    dx = batch.tangent(torch.randn_like(x))
    theta, dt = torch.tensor([0.8], dtype=torch.float64), torch.tensor([0.2], dtype=torch.float64)
    fn = lambda x, t: denoise(net, x, t, batch, config)[1]
    with torch.no_grad():
        _, tangent = torch.func.jvp(fn, (x, theta), (dx, dt))
        # Network time is scaled by 1000: a 1e-2 angle displacement is
        # already a nonlinear finite step through the sinusoidal embedding.
        eps = 2e-4
        difference = (fn(x + eps * dx, theta + eps * dt) - fn(x - eps * dx, theta - eps * dt)) / (2 * eps)
        torch.testing.assert_close(tangent, difference, atol=3e-3, rtol=5e-2)
        output = net(x, theta * 1000, batch.inputs)
        history = net.encode_history(batch.inputs)
        torch.testing.assert_close(net(x, theta * 1000, batch.inputs, history=history), output, atol=0, rtol=0)
        padded = x.clone()
        padded[:, :, -1] += 100
        changed = net(padded, theta * 1000, batch.inputs)
        torch.testing.assert_close(output[:, :, :-1], changed[:, :, :-1], atol=0, rtol=0)
    # Checkpoint recomputation must retain the native backend even after
    # MoTVideo.forward's scoped context has exited.
    reference = copy.deepcopy(net)
    reference.gradient_checkpointing = False
    loss = (net(x, theta * 1000, batch.inputs) * batch.loss_mask).square().sum()
    loss.backward()
    expected = (reference(x, theta * 1000, batch.inputs) * batch.loss_mask).square().sum()
    expected.backward()
    for p, q in zip(net.parameters(), reference.parameters()):
        assert p.grad is not None
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)


def test_recovery_prefix_and_mosaic_missing_view_are_excluded():
    from wall_x.model.vga.mot.distillation.module import prepare_batch
    inputs = tiny_inputs()
    inputs["video_clean_prefix_mask"] = torch.tensor([[True, True, False, False, False]])
    inputs["video_spatial_valid"] = torch.ones(1, 4, 4, dtype=torch.bool)
    inputs["video_spatial_valid"][:, :2] = False
    batch = prepare_batch(inputs)
    assert not batch.loss_mask[:, :, :2].any()
    assert not batch.loss_mask[..., :2, :].any()
    assert not batch.loss_mask[:, :, -1].any()
    assert batch.loss_mask[:, :, 2:4, 2:].all()
