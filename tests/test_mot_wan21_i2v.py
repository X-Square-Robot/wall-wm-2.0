"""Wan2.1 I2V contracts through real MoT math, including candidate split."""
from types import SimpleNamespace

import pytest
import torch

from wall_x.model.vga.modeling.wan_dit import WanModel
from wall_x.model.vga.mot.action_tower import ActionTower
from wall_x.model.vga.mot.forward import mot_wan_forward, _build_mot_video_context
from wall_x.model.vga.mot.inference import mot_synchronous_denoising_step
from wall_x.model.vga.mot.i2v_conditioning import build_i2v_condition, clean_history_condition
from wall_x.model.vga.mot.loss import mot_training_loss
from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler
from wall_x.model.vga.mot.rolling_context import encode_contexts


class ImageEncoder:
    def encode_image(self, images):
        basis = torch.linspace(-3, 3, 1280, device=images[0].device)
        return torch.stack([torch.sin(basis * (x.mean() + 2)).expand(257, -1) for x in images])


class VAE:
    def encode(self, pixels, device=None):
        self.pixels = pixels.clone()
        return pixels.mean(1, keepdim=True)[:, :, ::4, ::8, ::8].expand(-1, 16, -1, -1, -1).clone()


def towers():
    torch.manual_seed(7)
    dit = WanModel(dim=64, in_dim=36, ffn_dim=128, out_dim=16, text_dim=32,
                   freq_dim=32, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
                   num_layers=2, has_image_input=True, enable_sp=False)
    action = ActionTower(hidden_dim=64, action_dim=20, ffn_dim=128, text_dim=32,
                         freq_dim=32, eps=1e-6, num_heads=2, attn_head_dim=32,
                         num_layers=2, obs_patch_dim=64, action_chunk_size=4,
                         has_cross_attn=False)
    return dit, action


def condition(batch=1, frames=3):
    return build_i2v_condition(VAE(), ImageEncoder(), torch.randn(batch, 3, 32, 32), frames,
                               device=torch.get_default_device(), dtype=torch.float32)


def test_native_condition_uses_only_observation_and_correct_mask():
    vae = VAE()
    image = torch.randn(2, 3, 32, 32)
    result = build_i2v_condition(vae, ImageEncoder(), image, 17, device=image.device, dtype=torch.float32)
    assert vae.pixels.shape == (2, 3, 65, 32, 32)
    torch.testing.assert_close(vae.pixels[:, :, 0], image)
    assert torch.count_nonzero(vae.pixels[:, :, 1:]) == 0
    assert result["y"].shape == (2, 20, 17, 4, 4)
    assert result["clip_feature"].shape == (2, 257, 1280)
    assert result["y"][:, :4, 0].eq(1).all()
    assert result["y"][:, :4, 1:].eq(0).all()
    assert not result["y"].requires_grad


@pytest.mark.parametrize("bad", [None, {"y": torch.zeros(1, 20, 3, 4, 4)},
                                   {"y": torch.zeros(1, 20, 2, 4, 4), "clip_feature": torch.zeros(1, 257, 1280)}])
def test_missing_or_invalid_condition_fails_before_attention(bad):
    dit, _ = towers()
    with pytest.raises(ValueError, match="I2V"):
        _build_mot_video_context(dit, latents=torch.randn(1, 16, 3, 4, 4), timestep=torch.ones(1),
                                 context=torch.randn(1, 5, 32), i2v_condition=bad)


def test_image_prefix_and_patch_input_match_native_wan21_operations():
    dit, _ = towers()
    latent, text, cond = torch.randn(1, 16, 3, 4, 4), torch.randn(1, 5, 32), condition()
    ctx, x, *_ = _build_mot_video_context(dit, latents=latent, timestep=torch.ones(1), context=text,
                                          i2v_condition=cond)
    expected_x = dit.patchify(torch.cat((latent, cond["y"]), 1)).flatten(2).transpose(1, 2)
    expected_context = torch.cat((dit.img_emb(cond["clip_feature"]), dit.text_embedding(text)), 1)
    torch.testing.assert_close(x, expected_x)
    torch.testing.assert_close(ctx.context, expected_context)
    assert ctx.img_seq_len == 257


def test_i2v_anchor_timestep_matches_recovery_and_ordinary_serving():
    dit, _ = towers()
    args = dict(latents=torch.randn(1, 16, 3, 4, 4), timestep=torch.tensor([600.]),
                context=torch.randn(1, 5, 32), i2v_condition=condition(),
                video_attention_mask_mode="first_frame_causal")
    ordinary, _, t, *_ = _build_mot_video_context(dit, **args)
    recovery, _, recovery_t, *_ = _build_mot_video_context(
        dit, video_clean_prefix_mask=torch.tensor([[True, False, False]]), **args)
    torch.testing.assert_close(ordinary.t_mod, recovery.t_mod)
    torch.testing.assert_close(t, recovery_t)
    assert not torch.allclose(t[:, :4], t[:, 4:8])


def test_joint_and_split_inference_are_identical_and_image_changes_output():
    dit, action = towers()
    dit.eval(); action.eval()
    kwargs = dict(latents=torch.randn(1, 16, 3, 4, 4), timestep=torch.tensor([600.]),
                  context=torch.randn(1, 5, 32), action_tokens=torch.randn(1, 8, 20),
                  action_timestep=torch.tensor([400.]), action_text_context=torch.randn(1, 5, 32),
                  i2v_condition=condition())
    joint = mot_wan_forward(dit, action, action_video_kv_window="full_window", **kwargs)
    split = mot_synchronous_denoising_step(dit, action, **kwargs)
    for key in ("video_output", "action_output"):
        torch.testing.assert_close(joint[key], split[key])
    kwargs["i2v_condition"] = {**kwargs["i2v_condition"], "clip_feature": -kwargs["i2v_condition"]["clip_feature"]}
    changed = mot_wan_forward(dit, action, action_video_kv_window="full_window", **kwargs)
    assert not torch.allclose(changed["video_output"], joint["video_output"])


@pytest.mark.parametrize("candidates", [0, 2])
def test_i2v_training_backward_including_noise_candidate_split(candidates):
    dit, action = towers()
    loss, metrics = mot_training_loss(
        dit, action, video_scheduler=WanContinuousFlowMatchScheduler(),
        action_scheduler=WanContinuousFlowMatchScheduler(), input_latents=torch.randn(1, 16, 3, 4, 4),
        context=torch.randn(1, 5, 32), action=torch.randn(1, 8, 20), action_chunk_size=4,
        synchronous_denoising=True, action_loss_noise_candidates=candidates,
        action_chunk_causal=True,
        action_loss_noise_select="chunk", action_loss_time_weight="constant",
        video_loss_time_weight="constant", i2v_condition=condition())
    assert torch.isfinite(loss)
    loss.backward()
    for module in (dit, action):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
    assert dit.img_emb.proj[0].weight.grad is not None


def test_clean_rolling_history_uses_all_observed_latents_and_image_prefix():
    dit, action = towers()
    latent = torch.randn(1, 16, 3, 4, 4)
    clip = condition()["clip_feature"]
    cond = clean_history_condition(latent, clip)
    assert cond["y"][:, :4].eq(1).all()
    torch.testing.assert_close(cond["y"][:, 4:], latent)
    memory = encode_contexts(dit, action, latents=latent, valid=torch.tensor([[False, True, True]]),
                             position_ids=torch.arange(3)[None], context=torch.randn(1, 5, 32),
                             chunk_size=4, action_rope_anchor=0, i2v_clip_feature=clip)
    assert len(memory.layers) == 2
    for k, v in memory.layers:
        assert torch.isfinite(k).all() and torch.isfinite(v).all()


def test_policy_reuses_video_cache_then_replans_with_i2v():
    from wall_x.model.vga.mot.policy import MotChunkARPolicy
    dit, _ = towers()
    dit.eval()
    action = ActionTower(hidden_dim=64, action_dim=20, ffn_dim=128, text_dim=32,
                         freq_dim=32, eps=1e-6, num_heads=2, attn_head_dim=32,
                         num_layers=2, obs_patch_dim=64, action_chunk_size=32,
                         has_cross_attn=False, rope_mode="content_memory", rope_unit_steps=8).eval()
    prompter = SimpleNamespace(encode_prompt=lambda prompts, **kw: torch.zeros(len(prompts), 5, 32))
    policy = MotChunkARPolicy(
        dit, action, VAE(), prompter, WanContinuousFlowMatchScheduler(),
        WanContinuousFlowMatchScheduler(), torch.zeros(2, 64),
        chunks_per_prefill=2, action_chunk_size=32, action_horizon=64, video_stride=2,
        num_history_frames=9, num_inference_steps=2,
        event_zero_rope=True, history_stride=2, video_rope_frame_stride=8,
        history_clip=True, rolling_context=True, action_context_chunks=1,
        action_chunk_causal=True, image_encoder=ImageEncoder(),
    )
    image = torch.randn(1, 3, 32, 32)
    for index in range(3):
        result = policy.step(image, torch.zeros(1, 20), "move the object",
                             recent_frames=[] if index == 0 else [image] * 15)
        assert result["action"].shape == (1, 32, 20)
        assert torch.isfinite(result["action"]).all()
    policy.reset()
    assert torch.isfinite(policy.step(image, torch.zeros(1, 20), "move the object", recent_frames=[])["action"]).all()
