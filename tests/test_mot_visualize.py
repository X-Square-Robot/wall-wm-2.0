"""In-training open-loop visualization (wall_x/model/vga/mot/visualize.py):
the rollout runs the joint forward along the inference schedules and the
rendering helpers produce what wandb takes.

    PYTHONPATH=.:../x2robot_dataset_v2 pytest tests/test_mot_visualize.py -q
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from wall_x.model.vga.mot import visualize as vis
from wall_x.model.vga.mot.rolling_context import build_rolling_context_inputs
from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler

Z, HID, HEADS, HEAD_DIM = 8, 64, 2, 32
CHUNK, N, STRIDE = 16, 4, 4        # one latent per chunk


class _StubVAE:
    def encode(self, pixels, device=None):
        return pixels[:, :, ::4]


@pytest.fixture(scope="module")
def towers():
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.action_tower import ActionTower

    torch.manual_seed(0)
    dit = WanModel(
        dim=HID, in_dim=Z, ffn_dim=128, out_dim=Z, text_dim=32, freq_dim=32, eps=1e-6,
        patch_size=(1, 2, 2), num_heads=HEADS, num_layers=2, has_image_input=False,
        enable_sp=False,
    ).eval()
    tower = ActionTower(
        hidden_dim=HID, action_dim=20, ffn_dim=128, text_dim=32, freq_dim=32, eps=1e-6,
        num_heads=HEADS, attn_head_dim=HEAD_DIM, num_layers=2, obs_patch_dim=16,
        action_chunk_size=CHUNK, has_cross_attn=False, rope_mode="video_lattice",
        rope_unit_steps=CHUNK,
    ).eval()
    return dit, tower


def _rolling_inputs(batch=2):
    torch.manual_seed(3)
    raw = N * 4                                          # 16 history frames = 4 latents
    history = torch.randn(batch, Z, raw, 4, 4)
    window = torch.randn(batch, Z, 1 + N * 4, 4, 4)      # 17 sampled frames -> 5 latents
    ids = torch.arange(N + 1) + 40
    return build_rolling_context_inputs(
        _StubVAE(), history_raw=history, raw_valid_len=torch.tensor([raw, 4]),
        window_raw=window, history_position_ids=ids, action_rope_anchor=44,
        num_chunks=N, chunk_size=CHUNK, device="cpu", torch_dtype=torch.float32,
        latents_per_chunk=1,
    ), window[:, :, ::4]


def test_rollout_denoises_video_and_actions(towers):
    dit, tower = towers
    rc, input_latents = _rolling_inputs()
    batch = input_latents.shape[0]
    context = torch.randn(batch, 6, 32)
    image_is_pad = torch.zeros(batch, 1 + N * 4, dtype=torch.bool)
    image_is_pad[1, 9:] = True                           # sample 1: 2 real chunks
    g = torch.Generator().manual_seed(0)
    out = vis.mot_open_loop_rollout(
        dit, tower, input_latents=input_latents, context=context,
        action_shape=(batch, N * CHUNK, 20), rolling_context_inputs=rc,
        main_video_temporal_position_ids=torch.arange(N + 1) + 44,
        video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
        action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0),
        num_steps=3, video_attention_mask_mode="first_frame_causal",
        synchronous_denoising=True, action_chunk_causal=True,
        vae_temporal_downsample_factor=4, image_is_pad=image_is_pad, generator=g,
    )
    assert out.video_latents.shape == input_latents.shape
    assert out.actions.shape == (batch, N * CHUNK, 20)
    assert torch.isfinite(out.video_latents).all() and torch.isfinite(out.actions).all()
    # frame 0 is the clean observation, never denoised
    assert torch.equal(out.video_latents[:, :, 0], input_latents[:, :, 0])
    assert out.latent_is_pad.tolist()[1] == [False, False, False, True, True]
    # deterministic in the generator
    g2 = torch.Generator().manual_seed(0)
    again = vis.mot_open_loop_rollout(
        dit, tower, input_latents=input_latents, context=context,
        action_shape=(batch, N * CHUNK, 20), rolling_context_inputs=rc,
        main_video_temporal_position_ids=torch.arange(N + 1) + 44,
        video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
        action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0),
        num_steps=3, video_attention_mask_mode="first_frame_causal",
        synchronous_denoising=True, action_chunk_causal=True,
        vae_temporal_downsample_factor=4, image_is_pad=image_is_pad, generator=g2,
    )
    assert torch.allclose(out.actions, again.actions)


def test_action_metrics_respect_pad_and_dof_masks():
    pred = torch.zeros(1, 2 * CHUNK, 20)
    target = torch.ones(1, 2 * CHUNK, 20)
    pad = torch.zeros(1, 2 * CHUNK, dtype=torch.bool)
    pad[0, CHUNK:] = True                                # chunk 1 is padding
    dof = torch.ones(1, 2 * CHUNK, 20)
    dof[..., 10:] = 0                                    # right arm absent
    m = vis.action_open_loop_metrics(pred, target, action_is_pad=pad, action_dof_mask=dof, chunk_size=CHUNK)
    assert m["action_mse_valid"] == pytest.approx(1.0)
    assert m["action_mse_chunk0"] == pytest.approx(1.0)
    assert m["action_mse_chunk1"] == pytest.approx(0.0)  # nothing valid there
    assert m["action_valid_fraction"] == pytest.approx(0.25)


def test_rendering_helpers(tmp_path):
    frames = np.random.randint(0, 255, (9, 32, 40, 3), dtype=np.uint8)
    pad = vis.latent_pad_to_frame_pad(np.array([False, False, True]), 9, 4)
    assert pad.tolist() == [False] * 5 + [True] * 4
    side = vis.compose_side_by_side(frames, frames, pad)
    assert side.shape == (9, 32, 88, 3)
    assert (side[5:, :, 48:] <= frames[5:] // 3).all()   # dimmed pad frames
    path = vis.write_mp4(side, str(tmp_path / "v.mp4"), fps=10)
    assert os.path.getsize(path) > 0
    img = vis.render_action_panels(
        np.random.randn(64, 20), np.random.randn(64, 20), chunk_size=16,
        action_is_pad=np.array([False] * 40 + [True] * 24),
        action_dof_mask=np.ones((64, 20)), dim_names=vis.ACTION_DIM_NAMES_EE20, title="t",
    )
    assert img.ndim == 3 and img.shape[-1] == 3 and img.shape[0] > 100
    assert vis.video_psnr(frames, frames) == 99.0
    assert 0 < vis.video_psnr(frames, np.zeros_like(frames)) < 20


def test_slice_batch_keeps_per_batch_constants():
    batch = {
        "action": torch.zeros(4, 8, 20), "caption": ["a", "b", "c", "d"],
        "camera_names": ["face", "left", "right"], "views": {"x": torch.zeros(4, 3)},
        "scalar": 5,
    }
    sub = vis.slice_batch(batch, 2, 4)
    assert sub["action"].shape[0] == 2 and sub["caption"] == ["a", "b"]
    assert sub["camera_names"] == ["face", "left", "right"] and sub["views"]["x"].shape[0] == 2
    assert sub["scalar"] == 5


@pytest.mark.parametrize("batch_size", [3, 4])
def test_preview_slices_collated_camera_validity(batch_size):
    from wall_x.model.vga.mot.build_training_inputs import camera_valid_mask_tensor
    original = torch.tensor([[True, False, True]] * batch_size)
    batch = {"camera_valid_mask": list(original.unbind(1)),
             "action_valid_mask": torch.ones(batch_size, 128, dtype=torch.bool)}
    sub = vis.slice_batch(batch, 2, batch_size)
    cameras = camera_valid_mask_tensor(sub["camera_valid_mask"], "cpu")
    assert cameras.shape == (2, 3)
    valid = torch.ones(2, 3, 64, dtype=torch.bool)
    valid &= cameras[:, :, None]  # The exact geometry teacher operation.
    assert not valid[:, 1].any()
    assert all(x.shape == (batch_size,) for x in batch["camera_valid_mask"])
