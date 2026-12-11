"""Wan2.2 TI2V 5B contracts through the real MoT video/action math.

The Wan2.1 image/mask/CLIP compatibility cases live in test_mot_wan21_i2v.py;
these tests deliberately construct the image-free, 48-channel VAE38 boundary.
"""
from types import SimpleNamespace

import pytest
import torch

from wall_x.model.vga.modeling.wan_dit import WanModel, sinusoidal_embedding_1d
from wall_x.model.vga.modeling.wan_vae import VideoVAE38_
from wall_x.model.vga.mot.action_tower import ActionTower, compute_obs_patch_dim
from wall_x.model.vga.mot.forward import mot_wan_forward, _build_mot_video_context
from wall_x.model.vga.mot.i2v_conditioning import video_inputs
from wall_x.model.vga.mot.inference import mot_synchronous_denoising_step
from wall_x.model.vga.mot.loss import mot_training_loss
from wall_x.model.vga.mot.rolling_context import (
    encode_contexts, read_contexts, sparse_image_context_inputs,
)
from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler


def towers(*, chunk_size=4, rope_mode="own"):
    torch.manual_seed(72)
    dit = WanModel(
        dim=64, in_dim=48, out_dim=48, ffn_dim=128, text_dim=32,
        freq_dim=32, eps=1e-6, patch_size=(1, 2, 2), num_heads=2,
        num_layers=2, has_image_input=False, seperated_timestep=True,
        require_clip_embedding=False, require_vae_embedding=False,
        fuse_vae_embedding_in_latents=True, enable_sp=False,
    )
    action = ActionTower(
        hidden_dim=64, action_dim=20, ffn_dim=128, text_dim=32,
        freq_dim=32, eps=1e-6, num_heads=2, attn_head_dim=32,
        num_layers=2, obs_patch_dim=compute_obs_patch_dim(48, 2, 2),
        action_chunk_size=chunk_size, has_cross_attn=False,
        rope_mode=rope_mode,
        rope_unit_steps=8 if rope_mode == "content_memory" else None,
    )
    return dit, action


def inputs(batch=1):
    return dict(
        latents=torch.randn(batch, 48, 3, 4, 4),
        timestep=torch.full((batch,), 600.),
        context=torch.randn(batch, 5, 32),
        action_tokens=torch.randn(batch, 8, 20),
        action_timestep=torch.full((batch,), 400.),
        action_text_context=torch.randn(batch, 5, 32),
    )


def test_ti2v_inputs_reject_clip_and_match_the_48_channel_patch_width():
    dit, action = towers()
    assert dit.in_dim == dit.out_dim == 48
    assert action.visual_obs_proj[0].normalized_shape == (192,)
    latent, context = torch.randn(2, 48, 3, 4, 4), torch.randn(2, 5, 32)
    patch_input, embedded, image_tokens = video_inputs(dit, latent, context)
    assert patch_input is latent
    assert embedded.shape == (2, 5, 64)
    assert image_tokens == 257  # Ignored when no image cross-attention exists.
    with pytest.raises(ValueError, match="image-free"):
        video_inputs(dit, latent, context, {"y": latent})
    with pytest.raises(ValueError, match="channels"):
        video_inputs(dit, latent[:, :16], context)


def test_first_frame_uses_zero_time_modulation_and_explicit_rope_positions():
    dit, _ = towers()
    video, x, t, frames, height, width = _build_mot_video_context(
        dit, **{key: inputs()[key] for key in ("latents", "timestep", "context")},
        main_video_temporal_position_ids=torch.tensor([[8, 10, 12]]),
    )
    tokens_per_frame = height * width
    assert (frames, height, width, x.shape[1]) == (3, 2, 2, 12)
    assert video.t_mod.shape == (1, 12, 6, 64)
    zero = dit.time_projection(dit.time_embedding(
        sinusoidal_embedding_1d(32, torch.zeros(1), output_dtype=torch.float32)
    )).unflatten(1, (6, 64))
    noisy = dit.time_projection(dit.time_embedding(
        sinusoidal_embedding_1d(32, torch.tensor([600.]), output_dtype=torch.float32)
    )).unflatten(1, (6, 64))
    torch.testing.assert_close(video.t_mod[:, :tokens_per_frame], zero[:, None].expand(-1, tokens_per_frame, -1, -1))
    torch.testing.assert_close(video.t_mod[:, tokens_per_frame:], noisy[:, None].expand(-1, 8, -1, -1))
    torch.testing.assert_close(t[:, :tokens_per_frame], dit.time_embedding(
        sinusoidal_embedding_1d(32, torch.zeros(1), output_dtype=torch.float32)
    )[:, None].expand(-1, tokens_per_frame, -1))
    with pytest.raises(ValueError, match="match patchified"):
        _build_mot_video_context(dit, **{key: inputs()[key] for key in ("latents", "timestep", "context")},
                                video_clean_prefix_mask=torch.ones(1, 2, dtype=torch.bool))


def test_packed_qkv_legacy_checkpoint_roundtrip_preserves_ti2v_forward():
    dit, action = towers()
    other, other_action = towers()
    with torch.no_grad():
        for parameter in other.parameters():
            parameter.add_(0.1)
    args = inputs()
    joint = mot_wan_forward(dit, action, action_video_kv_window="full_window", **args)
    state = dit.state_dict()
    assert "blocks.0.self_attn.q.weight" in state
    assert "blocks.0.self_attn.qkv.weight" not in state
    other.load_state_dict(state)
    other_action.load_state_dict(action.state_dict())
    restored = mot_wan_forward(other, other_action, action_video_kv_window="full_window", **args)
    for key in ("video_output", "action_output"):
        torch.testing.assert_close(restored[key], joint[key], rtol=0, atol=0)
    for block in dit.blocks:
        packed = torch.cat([block.self_attn.q.weight, block.self_attn.k.weight, block.self_attn.v.weight])
        torch.testing.assert_close(packed, block.self_attn.qkv.weight)


@pytest.mark.parametrize("candidates", [0, 2])
def test_ti2v_video_action_training_backward_and_candidate_split(candidates):
    dit, action = towers(chunk_size=4, rope_mode="own")
    loss, metrics = mot_training_loss(
        dit, action, video_scheduler=WanContinuousFlowMatchScheduler(),
        action_scheduler=WanContinuousFlowMatchScheduler(),
        input_latents=torch.randn(1, 48, 3, 4, 4),
        context=torch.randn(1, 5, 32), action=torch.randn(1, 8, 20),
        i2v_condition=None, action_chunk_size=4,
        synchronous_denoising=True, action_chunk_causal=True,
        video_attention_mask_mode="first_frame_causal",
        action_loss_noise_candidates=candidates, action_loss_noise_select="chunk",
        action_loss_time_weight="constant", video_loss_time_weight="constant",
        main_video_temporal_position_ids=torch.tensor([[12, 14, 16]]),
    )
    assert torch.isfinite(loss) and torch.isfinite(metrics["loss_video"])
    assert torch.isfinite(metrics["loss_action"])
    loss.backward()
    for name, module in (("video", dit), ("action", action)):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads, name
        assert all(torch.isfinite(grad).all() for grad in grads), name
        assert any(grad.abs().sum() > 0 for grad in grads), name
    assert not hasattr(dit, "img_emb")


def test_ti2v_loss_restores_clean_first_frame_and_excludes_it(monkeypatch):
    import wall_x.model.vga.mot.loss as loss_module

    dit, action = towers()
    captured = {}

    def forward(_dit, _action, **kwargs):
        captured["latents"] = kwargs["latents"].detach().clone()
        prediction = kwargs["latents"] * 0
        prediction[:, :, 0] = 12345
        return {
            "video_output": prediction,
            "action_output": kwargs["action_tokens"] * 0,
        }

    monkeypatch.setattr(loss_module, "mot_wan_forward", forward)
    clean = torch.randn(1, 48, 3, 4, 4)
    _, metrics = mot_training_loss(
        dit, action, video_scheduler=WanContinuousFlowMatchScheduler(),
        action_scheduler=WanContinuousFlowMatchScheduler(), input_latents=clean,
        context=torch.randn(1, 5, 32), action=torch.randn(1, 8, 20),
        action_chunk_size=4, synchronous_denoising=True,
        video_loss_time_weight="constant", action_loss_time_weight="constant",
    )
    torch.testing.assert_close(captured["latents"][:, :, 0], clean[:, :, 0])
    assert not torch.allclose(captured["latents"][:, :, 1:], clean[:, :, 1:])
    # If the sentinel first-frame error entered the reduction, this loss would
    # exceed 1e8. A typical future-frame flow target has order-one magnitude.
    assert 0 < metrics["loss_video"] < 1000
    assert torch.isfinite(metrics["loss_action"])


def test_ti2v_content_memory_history_and_joint_split_serving_agree():
    dit, action = towers(rope_mode="content_memory")
    dit.eval()
    action.eval()
    memory = encode_contexts(
        dit, action, latents=torch.randn(2, 48, 3, 4, 4),
        valid=torch.tensor([[False, True, True], [True, True, True]]),
        position_ids=torch.tensor([[8, 10, 12], [8, 10, 12]]),
        context=torch.randn(1, 5, 32).expand(2, -1, -1), chunk_size=4,
        action_rope_anchor=12, export_content_keys=True,
    )
    assert len(memory.layers) == 2
    assert all(torch.isfinite(value).all() for pair in memory.layers for value in pair)
    args = dict(inputs(), action_memory=read_contexts(memory, batch=1, plan_tokens=12),
                action_chunk_causal=True, video_attention_mask_mode="first_frame_causal")
    joint = mot_wan_forward(dit, action, action_video_kv_window="full_window", **args,
                            main_video_temporal_position_ids=torch.tensor([[12, 14, 16]]))
    split = mot_synchronous_denoising_step(dit, action, **args,
                                           main_video_temporal_position_ids=torch.tensor([[12, 14, 16]]))
    for key in ("video_output", "action_output"):
        torch.testing.assert_close(joint[key], split[key])
    changed = dict(args, latents=args["latents"].clone())
    changed["latents"][:, :, 0] += 1
    updated = mot_wan_forward(dit, action, action_video_kv_window="full_window", **changed,
                              main_video_temporal_position_ids=torch.tensor([[12, 14, 16]]))
    assert not torch.allclose(joint["video_output"], updated["video_output"])
    assert not torch.allclose(joint["action_output"], updated["action_output"])


def test_ti2v_content_memory_rolling_loss_backward():
    dit, action = towers(rope_mode="content_memory")
    history = sparse_image_context_inputs(
        history_latents=torch.randn(1, 48, 3, 4, 4),
        history_valid_len=torch.tensor([2]),
        chunk_observations=torch.randn(1, 48, 2, 4, 4),
        chunk_position_ids=torch.tensor([[12, 14]]), chunk_size=4,
        video_rope_stride=8,
    )
    loss, metrics = mot_training_loss(
        dit, action, video_scheduler=WanContinuousFlowMatchScheduler(),
        action_scheduler=WanContinuousFlowMatchScheduler(),
        input_latents=torch.randn(1, 48, 3, 4, 4),
        context=torch.randn(1, 5, 32), action=torch.randn(1, 8, 20),
        action_chunk_size=4, synchronous_denoising=True,
        action_chunk_causal=True, video_attention_mask_mode="first_frame_causal",
        main_video_temporal_position_ids=torch.tensor([[12, 13, 14]]),
        rolling_context_inputs=history, action_loss_noise_candidates=2,
        action_loss_noise_select="chunk", action_loss_time_weight="constant",
        video_loss_time_weight="constant",
    )
    assert metrics["history_len"] == 2
    loss.backward()
    for module in (dit, action):
        assert any(p.grad is not None and torch.isfinite(p.grad).all()
                   and p.grad.abs().sum() > 0 for p in module.parameters())


class TinyVAE38:
    """Shape-level serving stand-in, not a numerical VAE equivalence test."""
    def encode(self, pixels, device=None):
        frames = pixels.shape[2]
        latents = (frames - 1) // 4 + 1
        value = pixels.mean(1, keepdim=True)
        indices = torch.linspace(0, frames - 1, latents, device=pixels.device).long()
        return value[:, :, indices].expand(-1, 48, -1, -1, -1).clone()


def test_ti2v_policy_rolling_history_restores_clean_anchor_without_clip():
    from wall_x.model.vga.mot.policy import MotChunkARPolicy

    dit, action = towers(chunk_size=16, rope_mode="content_memory")
    dit.eval()
    action.eval()
    prompter = SimpleNamespace(
        encode_prompt=lambda prompts, **kw: torch.zeros(len(prompts), 5, 32)
    )
    policy = MotChunkARPolicy(
        dit, action, TinyVAE38(), prompter,
        WanContinuousFlowMatchScheduler(), WanContinuousFlowMatchScheduler(),
        torch.zeros(2, 64), chunks_per_prefill=2, action_chunk_size=16,
        action_horizon=32, video_stride=2, num_history_frames=3,
        num_inference_steps=2, video_attention_mask_mode="first_frame_causal",
        event_zero_rope=True, history_stride=4, video_rope_frame_stride=8,
        history_clip=True, rolling_context=True, action_context_chunks=1,
        action_chunk_causal=True,
    )
    assert policy.dit.out_dim == 48 and policy.image_encoder is None
    plans = []
    policy.video_plan_callback = lambda _policy, plan: plans.append(plan.clone())
    image = torch.randn(1, 3, 32, 32)
    for index in range(3):
        result = policy.step(image, torch.zeros(1, 20), "move the object",
                             recent_frames=[] if index == 0 else [image] * 3)
        assert result["action"].shape == (1, 16, 20)
        assert torch.isfinite(result["action"]).all()
    assert len(plans) == 2
    for plan in plans:
        expected = TinyVAE38().encode(image.unsqueeze(2))
        torch.testing.assert_close(plan[:, :, 0], expected[:, :, 0])
    policy.reset()
    assert policy.step(image, torch.zeros(1, 20), "move", recent_frames=[])["action"].shape == (1, 16, 20)


def test_vae38_rejects_the_wan21_full_sequence_execution_path():
    vae = VideoVAE38_.__new__(VideoVAE38_)
    with pytest.raises(ValueError, match="Wan2.2 VAE38"):
        vae.encode(torch.randn(1, 3, 5, 32, 32), [None, None], full_sequence=True)
