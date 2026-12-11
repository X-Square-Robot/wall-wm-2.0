"""min-over-K selection unit (``model.mot_action_loss_noise_select``).

* ``compute_weighted_action_loss_per_chunk`` is the per-chunk pad-masked mean
  of the same per-token loss the per-sample ranking uses;
* ``chunk`` selection on chunk-causal towers picks every chunk's own best
  candidate, so for the same candidate draws its loss is <= the ``sample``
  winner's (equal only when one candidate wins every chunk);
* ``chunk`` without ``action_chunk_causal`` is refused.
"""

from __future__ import annotations

import pytest
import torch

from wall_x.model.vga.mot.video_loss_pad_mask import (
    compute_weighted_action_loss_per_chunk,
    compute_weighted_action_loss_per_sample,
)

Z, HID, HEADS, HEAD_DIM = 8, 64, 2, 32
CHUNK, CHUNKS, D = 4, 3, 20


def test_per_chunk_loss_is_the_masked_mean_inside_each_chunk():
    torch.manual_seed(0)
    pred, target = torch.randn(2, CHUNK * CHUNKS, D), torch.randn(2, CHUNK * CHUNKS, D)
    weight = torch.rand(2, CHUNK * CHUNKS)
    is_pad = torch.zeros(2, CHUNK * CHUNKS, dtype=torch.bool)
    is_pad[1, -CHUNK - 1 :] = True  # last chunk all pad, one pad step in chunk 1
    per_chunk = compute_weighted_action_loss_per_chunk(
        pred, target, weight, is_pad, chunk_size=CHUNK
    )
    token = (pred - target).square().mean(-1) * weight
    for b in range(2):
        for c in range(CHUNKS):
            sl = slice(c * CHUNK, (c + 1) * CHUNK)
            valid = ~is_pad[b, sl]
            expect = token[b, sl][valid].mean() if valid.any() else torch.tensor(0.0)
            assert torch.allclose(per_chunk[b, c], expect, atol=1e-6)
    # no padding: the per-sample loss is the mean of the per-chunk losses
    full = compute_weighted_action_loss_per_chunk(pred, target, weight, None, chunk_size=CHUNK)
    per_sample = compute_weighted_action_loss_per_sample(pred, target, weight, None)
    assert torch.allclose(full.mean(1), per_sample, atol=1e-6)


def test_per_chunk_loss_rejects_a_ragged_horizon():
    x = torch.zeros(1, 10, D)
    with pytest.raises(ValueError, match="multiple of chunk_size"):
        compute_weighted_action_loss_per_chunk(x, x, torch.ones(1), None, chunk_size=4)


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
        hidden_dim=HID, action_dim=D, ffn_dim=128, text_dim=32, freq_dim=32, eps=1e-6,
        num_heads=HEADS, attn_head_dim=HEAD_DIM, num_layers=2, obs_patch_dim=Z * 4,
        action_chunk_size=CHUNK, has_cross_attn=False,
    ).eval()
    # a non-zero head, so the candidates actually differ in loss
    torch.nn.init.normal_(tower.head.weight, std=0.5)
    return dit, tower


def _loss(towers, select, *, chunk_causal=True, seed=3):
    from wall_x.model.vga.mot.loss import mot_training_loss
    from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler

    dit, tower = towers
    torch.manual_seed(1)
    batch = 2
    inputs = dict(
        input_latents=torch.randn(batch, Z, 3, 4, 4),
        context=torch.randn(batch, 6, 32),
        action=torch.randn(batch, CHUNK * CHUNKS, D),
    )
    torch.manual_seed(seed)
    with torch.no_grad():
        _, metrics = mot_training_loss(
            dit, tower,
            video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
            action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0),
            action_chunk_size=CHUNK,
            action_loss_noise_candidates=6,
            action_loss_noise_select=select,
            action_loss_time_weight="constant",
            action_chunk_causal=chunk_causal,
            **inputs,
        )
    return metrics


def test_chunk_selection_is_never_worse_than_sample_selection(towers):
    gains = []
    for seed in range(4):
        by_sample = _loss(towers, "sample", seed=seed)
        by_chunk = _loss(towers, "chunk", seed=seed)
        # same candidate draws (same RNG), so the same candidate stack
        assert torch.allclose(
            by_sample["action_loss_mean_over_k"], by_chunk["action_loss_mean_over_k"]
        )
        assert by_chunk["loss_action"] <= by_sample["loss_action"] + 1e-5
        gains.append(float(by_sample["loss_action"] - by_chunk["loss_action"]))
    # and it is a different selection: some draw has a chunk won by another candidate
    assert max(gains) > 1e-4, gains


def test_chunk_selection_needs_chunk_causal_attention(towers):
    with pytest.raises(ValueError, match="action_chunk_causal"):
        _loss(towers, "chunk", chunk_causal=False)


def test_unknown_selection_is_refused(towers):
    with pytest.raises(ValueError, match="'sample' or 'chunk'"):
        _loss(towers, "window")
