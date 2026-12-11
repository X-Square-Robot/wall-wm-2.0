"""An event window shorter than the horizon (``event_chunk_window``): the pad
latents at the tail of the plan are keys for nobody.

* ``RollingContextRead.attention_mask`` drops the pad plan columns per row
  when ``plan_key_valid`` is given and is unchanged without it;
* ``mot_training_loss``'s rolling branch derives that validity from
  ``image_is_pad`` (raw sampled frames -> latent steps) and masks the pad
  columns out of the planner's own self-attention too; a window with no
  padding is byte-identical to before.

    PYTHONPATH=.:../x2robot_dataset_v2 pytest tests/test_mot_event_window_pad.py -q
"""
from __future__ import annotations

import pytest
import torch

from wall_x.model.vga.mot.rolling_context import (
    RollingContextRead,
    encode_contexts,
    read_contexts,
)
from wall_x.model.vga.mot.video_loss_pad_mask import image_pad_to_video_latent_pad

Z, HID, HEADS, HEAD_DIM, LATENTS = 8, 64, 2, 32, 5
CHUNK, N = 16, 4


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


def _memory(towers, batch=2):
    dit, tower = towers
    torch.manual_seed(1)
    anchor = 10
    planner_ids = torch.arange(anchor - 4, anchor + 1)[None].expand(batch, -1)
    text = torch.randn(batch, 6, 32)
    with torch.no_grad():
        return encode_contexts(
            dit, tower, context=text.repeat_interleave(N, 0),
            chunk_size=CHUNK, action_rope_anchor=anchor,
            latents=torch.randn(batch * N, Z, LATENTS, 4, 4),
            valid=torch.ones(batch * N, LATENTS, dtype=torch.bool),
            position_ids=(planner_ids[:, None] + torch.arange(N)[None, :, None]).flatten(0, 1),
            chunk_offsets=torch.arange(N).repeat(batch),
            actions=None, action_valid=None,
        )


def test_pad_plan_columns_are_masked_per_row(towers):
    memory = _memory(towers)
    tokens = memory.tokens_per_frame
    frames = 1 + N                          # one window latent per chunk
    plan = frames * tokens
    # sample 0: 2 real chunks (latents 0..2 valid), sample 1: full window
    frame_valid = torch.ones(2, frames, dtype=torch.bool)
    frame_valid[0, 3:] = False
    key_valid = frame_valid.repeat_interleave(tokens, 1)

    plain = read_contexts(memory, batch=2, plan_tokens=plan)
    masked = read_contexts(memory, batch=2, plan_tokens=plan, plan_key_valid=key_valid)
    for candidates in (1, 3):
        m0 = plain.attention_mask(candidates)
        m1 = masked.attention_mask(candidates)
        assert m0.shape == m1.shape
        # only the plan block of sample 0 changed
        assert torch.equal(m0[1], m1[1])
        assert torch.equal(m0[0, :, :, plan:], m1[0, :, :, plan:])
        seen = m1[0, 0, :, :plan].view(-1, frames, tokens).all(-1)   # [Q, frames]
        assert seen[:, :3].all() and not seen[:, 3:].any()
        assert m0[0, 0, :, :plan].all()


def test_plan_key_valid_shape_is_checked(towers):
    memory = _memory(towers)
    plan = (1 + N) * memory.tokens_per_frame
    bad = read_contexts(
        memory, batch=2, plan_tokens=plan, plan_key_valid=torch.ones(2, plan - 1, dtype=torch.bool)
    )
    with pytest.raises(ValueError, match="plan_key_valid"):
        bad.attention_mask(1)


def test_raw_frame_padding_folds_to_latent_steps():
    """17 sampled frames (stride 4 over a 64-step window) -> 5 latents; a
    window of 2 real chunks (32 steps) pads sampled frames 9..16 -> latents
    3 and 4 are pad, 0..2 are not (a latent is pad only when every frame it
    folds is pad)."""
    image_is_pad = torch.zeros(1, 17, dtype=torch.bool)
    image_is_pad[0, 9:] = True
    latent = image_pad_to_video_latent_pad(
        image_is_pad, vae_temporal_downsample_factor=4, include_initial_video_step=True
    )
    assert latent.tolist() == [[False, False, False, True, True]]
    # a partial chunk (36 real steps -> frames 1..9 real) keeps latent 3 real
    image_is_pad = torch.zeros(1, 17, dtype=torch.bool)
    image_is_pad[0, 10:] = True
    latent = image_pad_to_video_latent_pad(
        image_is_pad, vae_temporal_downsample_factor=4, include_initial_video_step=True
    )
    assert latent.tolist() == [[False, False, False, False, True]]


def test_read_without_padding_is_the_old_reader(towers):
    memory = _memory(towers)
    plan = (1 + N) * memory.tokens_per_frame
    read = read_contexts(memory, batch=2, plan_tokens=plan)
    assert isinstance(read, RollingContextRead) and read.plan_key_valid is None


# ---------------------------------------------------------------------------
# Several clip latents per chunk (chunk 32 at video stride 2: G = 4)
# ---------------------------------------------------------------------------
from wall_x.model.vga.mot.rolling_context import rolling_clips  # noqa: E402


def test_rolling_clips_shift_by_a_whole_chunk_of_frames():
    """At G latents per chunk, chunk n's clip starts G * 4 sampled frames
    later than chunk 0's (one chunk), not 4."""
    torch.manual_seed(0)
    batch, raw, G = 1, 64, 4                 # 64 history frames = 16 latents = 4 chunks
    frames_per_chunk = G * 4
    history = torch.arange(raw, dtype=torch.float32).view(1, 1, raw, 1, 1)
    window = (raw + torch.arange(1 + 3 * frames_per_chunk, dtype=torch.float32)).view(
        1, 1, -1, 1, 1
    )
    clips, lens = rolling_clips(
        history, torch.tensor([raw]), window, num_chunks=4, frames_per_chunk=frames_per_chunk
    )
    assert clips.shape == (batch, 4, 1, raw + 1, 1, 1)
    for n in range(4):
        first = float(clips[0, n, 0, 0, 0, 0])
        last = float(clips[0, n, 0, -1, 0, 0])
        assert first == n * frames_per_chunk            # shifted by one chunk of frames
        assert last == raw + n * frames_per_chunk       # ends on chunk n's start frame
    assert lens.tolist() == [[raw] * 4]
    with pytest.raises(ValueError, match="multiple of 4"):
        rolling_clips(history, torch.tensor([raw]), window, num_chunks=1, frames_per_chunk=6)


def test_encode_contexts_places_latents_every_steps_per_latent(towers):
    """With steps_per_latent = 8 and chunk 32, the 17 latents of a context sit
    at -128 .. 0 in steps of 8; the action interleave (when given) spans the
    same 128 steps as 4 chunks of 32."""
    from wall_x.model.vga.mot import rolling_context as rc

    captured = {}
    real = rc.prefill_joint_history

    def spy(dit, tower, **kw):
        captured["layout"] = kw["layout"]
        captured["origin"] = kw["action_position_origin"]
        return real(dit, tower, **kw)

    dit, tower = towers
    rc.prefill_joint_history = spy
    try:
        count, chunk, per_latent = 17, 32, 8
        with torch.no_grad():
            encode_contexts(
                dit, tower, latents=torch.randn(1, Z, count, 4, 4),
                valid=torch.ones(1, count, dtype=torch.bool),
                position_ids=torch.arange(count)[None], context=torch.randn(1, 6, 32),
                chunk_size=chunk, steps_per_latent=per_latent, action_rope_anchor=10,
                actions=torch.randn(1, 4 * chunk, 20),
                action_valid=torch.ones(1, 4 * chunk, dtype=torch.bool),
            )
    finally:
        rc.prefill_joint_history = real
    layout = captured["layout"]
    assert layout.observation_steps[0].tolist() == list(range(-16 * per_latent, 1, per_latent))
    assert layout.action_steps[0].tolist() == list(range(-4 * chunk, 0))
    assert layout.chunk_size == chunk and captured["origin"] == 4 * chunk
    with pytest.raises(ValueError, match="steps_per_latent"):
        encode_contexts(
            dit, tower, latents=torch.randn(1, Z, count, 4, 4),
            valid=torch.ones(1, count, dtype=torch.bool),
            position_ids=torch.arange(count)[None], context=torch.randn(1, 6, 32),
            chunk_size=chunk, steps_per_latent=12, action_rope_anchor=10,
        )


# ---------------------------------------------------------------------------
# A shorter action context (model.mot_action_context_chunks)
# ---------------------------------------------------------------------------
from wall_x.model.vga.mot.rolling_context import build_rolling_context_inputs  # noqa: E402


class _StubVAE:
    """Frame-picking stand-in for the causal VAE: latent k = sampled frame 4k
    (frame 0 alone, then one per group of 4), same channels."""

    def encode(self, pixels, device=None):
        return pixels[:, :, ::4]


@pytest.mark.parametrize("act_chunks", [None, 4, 1, 2])
def test_action_context_can_be_shorter_than_the_planner_context(act_chunks):
    batch, chunk, stride = 2, 32, 2
    G = chunk // (4 * stride)                 # 4 latents per chunk
    fpc = G * 4                               # 16 sampled frames per chunk
    raw = 4 * fpc                             # a window of history: 64 frames
    history = torch.arange(raw, dtype=torch.float32).view(1, 1, raw, 1, 1).expand(batch, 1, raw, 1, 1)
    window = (raw + torch.arange(1 + 4 * fpc, dtype=torch.float32)).view(1, 1, -1, 1, 1).expand(batch, 1, -1, 1, 1)
    valid_len = torch.tensor([raw, 8])        # sample 1 is 8 frames into its episode
    ids = torch.arange(17) + 100              # the planner clip's 17 positions
    out = build_rolling_context_inputs(
        _StubVAE(), history_raw=history, raw_valid_len=valid_len, window_raw=window,
        history_position_ids=ids, action_rope_anchor=116, num_chunks=4, chunk_size=chunk,
        device="cpu", torch_dtype=torch.float32, latents_per_chunk=G,
        action_context_chunks=act_chunks,
    )
    H = 4 if act_chunks is None else act_chunks
    n_lat = 1 + H * G
    assert out["planner_latents"].shape[2] == 17
    assert out["context_latents"].shape == (batch * 4, 1, n_lat, 1, 1)
    assert out["action_context_chunks"] == H and out["steps_per_latent"] == 8
    ctx = out["context_latents"].view(batch, 4, 1, n_lat, 1, 1)
    for n in range(4):
        # chunk n's clip ends on chunk n's start frame (window frame n * fpc)
        assert float(ctx[0, n, 0, -1, 0, 0]) == raw + n * fpc
        # and starts H chunks earlier
        assert float(ctx[0, n, 0, 0, 0, 0]) == raw + n * fpc - H * fpc
    pos = out["context_position_ids"].view(batch, 4, n_lat)
    for n in range(4):
        assert pos[0, n].tolist() == (ids[17 - n_lat:] + n * G).tolist()
    # validity: sample 0 all real; sample 1 has 8 real frames = 2 latents + the
    # current one for chunk 0 (the window's own frames are real for chunk n > 0)
    cv = out["context_valid"].view(batch, 4, n_lat)
    assert cv[0].all()
    assert cv[1, 0].tolist() == [False] * (n_lat - 3) + [True] * 3
    assert cv[1, 3].sum() == min(n_lat, 3 + 3 * G)
    assert out["planner_valid"][1].tolist() == [False] * 14 + [True] * 3


def test_action_context_chunks_is_bounded():
    history = torch.zeros(1, 1, 64, 1, 1); window = torch.zeros(1, 1, 65, 1, 1)
    for bad in (0, 5):
        with pytest.raises(ValueError, match="action_context_chunks"):
            build_rolling_context_inputs(
                _StubVAE(), history_raw=history, raw_valid_len=torch.tensor([64]),
                window_raw=window, history_position_ids=torch.arange(17),
                action_rope_anchor=0, num_chunks=4, chunk_size=32, device="cpu",
                torch_dtype=torch.float32, latents_per_chunk=4, action_context_chunks=bad,
            )
