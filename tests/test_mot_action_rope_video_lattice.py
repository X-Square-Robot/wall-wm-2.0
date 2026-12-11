"""mot_action_rope: video_lattice -- action tokens on the video tower's time axis."""
import dataclasses

import pytest
import torch
import yaml

from wall_x.model.vga.config import VGAModelConfig
from wall_x.model.vga.modeling.wan_dit import precompute_freqs_cis_3d
from wall_x.model.vga.mot.action_rope import (
    action_step_positions,
    video_lattice_dims,
    video_lattice_rope_freqs,
)
from wall_x.model.vga.mot.action_tower import ActionTower
from wall_x.model.vga.mot.build_training_inputs import mot_history_and_window_position_ids
from wall_x.model.vga.mot.forward import build_video_window_rope_freqs

HEAD_DIM, CHUNK, HORIZON, HIST_CHUNKS = 32, 16, 64, 3


def _tower(rope_mode):
    return ActionTower(
        hidden_dim=64, action_dim=20, ffn_dim=128, text_dim=32, freq_dim=32, eps=1e-6,
        num_heads=2, attn_head_dim=HEAD_DIM, num_layers=1, obs_patch_dim=16,
        action_chunk_size=CHUNK, has_cross_attn=False, rope_mode=rope_mode,
        rope_unit_steps=CHUNK if rope_mode == "video_lattice" else None,
    )


def test_integer_positions_equal_the_dit_table_temporal_rows():
    dit_freqs = precompute_freqs_cis_3d(HEAD_DIM)
    ids = torch.tensor([0, 5, 9, 10, 13, 14])
    ref_cos, ref_sin = build_video_window_rope_freqs(dit_freqs, ids, h=1, w=1)  # spatial pos 0
    cos, sin = video_lattice_rope_freqs(HEAD_DIM, ids.float())
    assert cos.shape == (len(ids), HEAD_DIM // 2) and cos.dtype == torch.float32
    assert torch.allclose(cos, ref_cos[0], atol=1e-6) and torch.allclose(sin, ref_sin[0], atol=1e-6)
    t_dim, h_dim, w_dim = video_lattice_dims(HEAD_DIM)
    assert t_dim // 2 + h_dim // 2 + w_dim // 2 == HEAD_DIM // 2


def test_chunk_starts_coincide_with_the_frames_observed_at_those_steps():
    # recipe geometry: 6 history slots at stride 16, rope unit 16, horizon 64
    hist = torch.tensor([[0, (400 - 80) // 16, (400 - 64) // 16, (400 - 48) // 16, (400 - 32) // 16, (400 - 16) // 16]])
    history_ids, window_ids = mot_history_and_window_position_ids(
        num_history_frames=6, num_video_frames=5, device="cpu", event_zero_rope=True,
        history_stride=16, video_rope_frame_stride=16, action_horizon=HORIZON,
        current_frame_index=torch.tensor([400 // 16]), history_frame_indices=hist,
        video_history_valid_len=torch.tensor([6]),
    )
    anchor = int(window_ids[0])
    assert anchor == 10 and window_ids.tolist() == [10, 11, 12, 13, 14]
    assert history_ids[0].tolist() == [0, 5, 6, 7, 8, 9]  # pinned first frame, then -80..-16
    steps = torch.arange(-HIST_CHUNKS * CHUNK, HORIZON)
    pos = action_step_positions(steps, anchor=anchor, rope_unit_steps=CHUNK)
    # chunk [-32,-16) starts where the frame at -32 sits, and ends at the frame at -16
    assert pos[steps == -32].item() == history_ids[0][4].item() == 8
    assert pos[steps == -16].item() == history_ids[0][5].item() == 9
    # window chunk c starts at window latent c
    for c in range(HORIZON // CHUNK):
        assert pos[steps == c * CHUNK].item() == window_ids[c].item()
    assert pos.min() >= 0


def test_tower_window_history_and_serving_chunks_share_one_axis():
    tower = _tower("video_lattice")
    anchor = 10
    ctx = torch.zeros(1, 4, 32)
    tokens = torch.zeros(1, HORIZON, 20)
    window = tower.pre_forward(action_tokens=tokens, timestep=torch.tensor([500.0]), context=ctx,
                               noisy_position_offset=0, rope_time_anchor=anchor)["freqs"]
    ref = video_lattice_rope_freqs(HEAD_DIM, action_step_positions(torch.arange(HORIZON), anchor=anchor, rope_unit_steps=CHUNK))
    assert torch.equal(window[0][0], ref[0]) and torch.equal(window[1][0], ref[1])
    # serving decodes chunk c alone with the window STEP offset: same rows as the training window
    chunk = tower.pre_forward(action_tokens=tokens[:, :CHUNK], timestep=torch.tensor([500.0]), context=ctx,
                              noisy_position_offset=2 * CHUNK, rope_time_anchor=anchor)["freqs"]
    assert torch.equal(chunk[0][0], window[0][0, 2 * CHUNK : 3 * CHUNK])
    # joint-history prefill (training: ids = arange(history+horizon) - origin; serving: indices - size)
    hist_steps = torch.arange(HIST_CHUNKS * CHUNK + HORIZON) - HIST_CHUNKS * CHUNK
    joint = tower.video_lattice_rope_freqs(hist_steps, anchor=anchor, device=torch.device("cpu"))
    assert joint[0].shape == (1, HIST_CHUNKS * CHUNK + HORIZON, HEAD_DIM // 2)
    assert torch.equal(joint[0][0, HIST_CHUNKS * CHUNK :], window[0][0])  # the window rows are identical
    # a clean (teacher-forced) prefix of the same window gets the window's own rows
    both = tower.pre_forward(action_tokens=tokens, timestep=torch.tensor([500.0]), context=ctx,
                             noisy_position_offset=0, rope_time_anchor=anchor,
                             clean_action_tokens=tokens, clean_timestep=torch.tensor([0.0]))["freqs"]
    assert torch.equal(both[0][0, :HORIZON], window[0][0]) and torch.equal(both[0][0, HORIZON:], window[0][0])


def test_video_lattice_requires_an_anchor_and_own_mode_is_unchanged():
    tower = _tower("video_lattice")
    with pytest.raises(ValueError, match="rope_time_anchor"):
        tower.pre_forward(action_tokens=torch.zeros(1, CHUNK, 20), timestep=torch.tensor([1.0]), context=torch.zeros(1, 2, 32))
    own = _tower("own")
    out = own.pre_forward(action_tokens=torch.zeros(1, CHUNK, 20), timestep=torch.tensor([1.0]), context=torch.zeros(1, 2, 32),
                          noisy_position_offset=CHUNK)["freqs"]
    assert torch.equal(out[0][0], own.freqs[0][CHUNK : 2 * CHUNK])
    with pytest.raises(RuntimeError):
        own.video_lattice_rope_freqs(torch.arange(4), anchor=10, device=torch.device("cpu"))






def test_training_recipe_resolves_content_memory():
    import glob
    for f in ["configs/models/vga/optimized_infra.yaml"]:
        m = yaml.safe_load(open(f))["model"]
        fields = {x.name for x in dataclasses.fields(VGAModelConfig)}
        cfg = VGAModelConfig(**{k: v for k, v in m.items() if k in fields})
        assert cfg.mot_action_rope == "content_memory"
