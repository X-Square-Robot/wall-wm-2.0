"""The rolling past context (``wall_x/model/vga/mot/rolling_context.py``).

The design claim under test: the past of a query is the clip of the last window's
worth of chunks ending AT the query, the planner asks once per window and the action
expert once per chunk, and nothing about a chunk's context depends on which side of a
window boundary the chunk fell. Concretely:

* chunk ``n``'s clip is the 17 raw frames ending on the frame chunk ``n`` starts from;
* a dropped context is bit-for-bit the state an episode's first step is in;
* chunk ``n`` reads context ``n`` and nothing of the others, the whole plan, its own chunk;
* what serving encodes for one chunk equals that chunk's row of the training batch.

    PYTHONPATH=.:../x2robot_dataset_v2 pytest tests/test_mot_rolling_context.py -q
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
import yaml

from wall_x.model.vga.mot.history_clip import clip_valid_latents
from wall_x.model.vga.mot.rolling_context import (
    encode_contexts,
    read_contexts,
    rolling_clips,
)

REPO = Path(__file__).resolve().parents[1]
RAW, CHUNK, N = 16, 16, 4


def _frames():
    """Frame value == its env step, so a clip's content reads off directly."""
    hist = torch.arange(-64, 0, 4).float().view(1, 1, RAW, 1, 1).expand(2, 1, RAW, 1, 1)
    win = torch.arange(0, 68, 4).float().view(1, 1, 17, 1, 1).expand(2, 1, 17, 1, 1)
    return hist.clone(), win.clone()


# --------------------------------------------------------------------------- clips
def test_chunk_n_reads_the_17_frames_ending_where_it_starts():
    hist, win = _frames()
    clips, lens = rolling_clips(hist, torch.tensor([16, 16]), win, num_chunks=N)
    assert clips.shape == (2, N, 1, RAW + 1, 1, 1)
    for n in range(N):
        steps = clips[0, n, 0, :, 0, 0].tolist()
        assert steps == list(range(16 * n - 64, 16 * n + 1, 4)), (n, steps)
        assert int(lens[0, n]) == RAW
    # chunk 0's clip is the planner's own history clip: previous window + current frame
    assert clips[0, 0, 0, :, 0, 0].tolist() == list(range(-64, 1, 4))


def test_near_an_episode_start_the_window_fills_the_history_in():
    hist, win = _frames()
    _, lens = rolling_clips(hist, torch.tensor([6, 0]), win, num_chunks=N)
    # the window's own frames are real: 4 more of them per chunk
    assert lens[0].tolist() == [6, 10, 14, 16]
    assert lens[1].tolist() == [0, 4, 8, 12]
    assert [int(clip_valid_latents(v[None], RAW)) for v in lens[1]] == [1, 2, 3, 4]


def test_a_dropped_context_is_exactly_an_episode_start():
    hist, win = _frames()
    drop = torch.tensor([[False, False, True, False], [False] * 4])
    dropped, lens = rolling_clips(hist, torch.tensor([16, 16]), win, num_chunks=N, drop=drop)
    # ... what a real episode start looks like at the same frame
    fresh, fresh_lens = rolling_clips(
        torch.zeros_like(hist), torch.tensor([0, 0]), win[:, :, 8:], num_chunks=1
    )
    assert int(lens[0, 2]) == 0 == int(fresh_lens[0, 0])
    assert torch.equal(dropped[0, 2], fresh[0, 0])
    assert dropped[0, 2, 0, :, 0, 0].tolist() == [32.0] * (RAW + 1)
    assert int(clip_valid_latents(lens[0, 2][None], RAW)) == 1     # the current frame only
    # its neighbours are untouched
    assert dropped[0, 1, 0, :, 0, 0].tolist() == list(range(-48, 17, 4))


# --------------------------------------------------------------------------- towers
Z, HID, HEADS, HEAD_DIM, LATENTS, PLAN = 8, 64, 2, 32, 5, 7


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


def _batch(with_actions, batch=2):
    torch.manual_seed(1)
    anchor = 10
    planner_ids = torch.arange(anchor - 4, anchor + 1)[None].expand(batch, -1)
    args = dict(
        latents=torch.randn(batch * N, Z, LATENTS, 4, 4),
        valid=torch.ones(batch * N, LATENTS, dtype=torch.bool),
        position_ids=(planner_ids[:, None] + torch.arange(N)[None, :, None]).flatten(0, 1),
        chunk_offsets=torch.arange(N).repeat(batch),
        actions=None,
        action_valid=None,
    )
    args["valid"][2, :4] = False                     # sample 0 / chunk 2: a dropped context
    if with_actions:
        args["actions"] = torch.randn(batch * N, 4 * CHUNK, 20)
        args["action_valid"] = torch.ones(batch * N, 4 * CHUNK, dtype=torch.bool)
        args["action_valid"][2] = False
    text = torch.randn(batch, 6, 32)
    return args, text, anchor


def _encode(towers, args, text, anchor, rows=None):
    dit, tower = towers
    pick = (lambda t: t) if rows is None else (lambda t: None if t is None else t[rows])
    count = args["latents"].shape[0] if rows is None else len(rows)
    with torch.no_grad():
        return encode_contexts(
            dit, tower, context=text.repeat_interleave(count // text.shape[0], 0),
            chunk_size=CHUNK, action_rope_anchor=anchor,
            **{k: pick(v) for k, v in args.items()},
        )


@pytest.mark.parametrize("with_actions", [False, True], ids=["vision", "vision_action"])
def test_chunk_n_reads_context_n_the_whole_plan_and_its_own_chunk(towers, with_actions):
    args, text, anchor = _batch(with_actions)
    memory = _encode(towers, args, text, anchor)
    read = read_contexts(memory, batch=2, plan_tokens=PLAN)
    tokens = memory.tokens_per_frame
    per_context = LATENTS * tokens + (4 * CHUNK if with_actions else 0)
    keys, _ = read.layers[0]
    assert keys.shape == (2, N * per_context, HID)
    assert torch.isfinite(keys).all(), "a dropped context must not produce NaN rows"

    candidates = 3
    mask = read.attention_mask(candidates)[0, 0]      # sample 0
    assert mask.shape == (candidates * N * CHUNK, PLAN + N * per_context + candidates * N * CHUNK)
    for candidate in range(candidates):
        for n in range(N):
            first = (candidate * N + n) * CHUNK
            row = mask[first]
            assert row[:PLAN].all(), "the plan stays visible to every chunk, past part included"
            seen = row[PLAN : PLAN + N * per_context].view(N, per_context).sum(1).tolist()
            # the dropped context shows its last latent and nothing else
            expected = tokens if n == 2 else per_context
            assert seen == [expected if i == n else 0 for i in range(N)], (n, seen)
            own = row[PLAN + N * per_context :].view(candidates * N, CHUNK).sum(1).tolist()
            assert own == [CHUNK if g == candidate * N + n else 0 for g in range(candidates * N)]


@pytest.mark.parametrize("with_actions", [False, True], ids=["vision", "vision_action"])
def test_serving_encodes_what_training_shows_for_the_same_chunk(towers, with_actions):
    """Serving builds ONE context per call; training builds the window's N at once."""
    args, text, anchor = _batch(with_actions)
    memory = _encode(towers, args, text, anchor)
    tokens = memory.tokens_per_frame
    for n in range(N):
        solo = _encode(towers, args, text[:1], anchor, rows=[n])     # sample 0, chunk n
        keep = args["valid"][n].repeat_interleave(tokens)
        if with_actions:
            keep = torch.cat((keep, args["action_valid"][n]))
        for (k_all, v_all), (k_one, v_one) in zip(memory.layers, solo.layers):
            assert (k_all[n] - k_one[0])[keep].abs().max() < 1e-5
            assert (v_all[n] - v_one[0])[keep].abs().max() < 1e-5


def test_a_context_does_not_depend_on_its_neighbours(towers):
    """Each context is its own sequence: changing chunk 1's clip leaves chunk 3's K/V alone."""
    args, text, anchor = _batch(False)
    before = _encode(towers, args, text, anchor)
    args["latents"][1] += 5.0
    after = _encode(towers, args, text, anchor)
    for (k0, _), (k1, _) in zip(before.layers, after.layers):
        assert torch.equal(k0[3], k1[3]) and not torch.equal(k0[1], k1[1])


# --------------------------------------------------------------------------- config






# --------------------------------------------------------------------------- spec layer




def test_the_rolling_knobs_belong_to_the_rolling_type_only():
    from wall_x.model.vga.mot.recipe_spec import History

    with pytest.raises(ValueError, match="need history.type=rolling"):
        History(type="joint", dropout=0.1)
    with pytest.raises(ValueError, match="chunk-causal by construction"):
        History(type="rolling", chunk_causal=False)


# --------------------------------------------------------------------------- autograd
@pytest.mark.parametrize("with_actions", [False, True], ids=["vision", "vision_action"])
def test_the_planner_context_trains_the_towers_under_checkpointing(towers, with_actions):
    """The planner's context is the one encode that carries gradient (the N action
    contexts are a no-grad batch), and in training it runs under activation
    checkpointing -- the vision-only branch has its own block loop, so pin that it
    back-propagates into the video tower and yields finite gradients."""
    dit, tower = towers
    args, text, anchor = _batch(with_actions, batch=1)
    rows = [0]                                        # chunk 0's clip == the planner's
    dit.train(); tower.train()
    try:
        for p in list(dit.parameters()) + list(tower.parameters()):
            p.grad = None
        memory = encode_contexts(
            dit, tower, context=text, chunk_size=CHUNK, action_rope_anchor=anchor,
            use_gradient_checkpointing=True,
            **{k: (None if v is None else v[rows]) for k, v in args.items()},
        )
        sum(k.float().square().mean() + v.float().square().mean() for k, v in memory.layers).backward()
        video_grads = [p.grad for p in dit.blocks[0].self_attn.parameters() if p.grad is not None]
        assert video_grads and all(torch.isfinite(g).all() for g in video_grads)
        assert any(float(g.abs().sum()) > 0 for g in video_grads)
        tower_grads = [p.grad for p in tower.blocks[0].self_attn.parameters() if p.grad is not None]
        # a vision-only context never touches the action tower
        assert bool(tower_grads) == with_actions
    finally:
        dit.eval(); tower.eval()
        for p in list(dit.parameters()) + list(tower.parameters()):
            p.grad = None


# ------------------------------------------------------------ empty history
class _TagVAE:
    """Frame-picking VAE stand-in that stamps each latent with the clip length it
    came from, so a one-frame (first-frame path) encode is told apart from the
    17-frame still clip: latent = frame + 1000 * frames_in_clip."""

    def encode(self, pixels, device=None):
        return pixels[:, :, ::4] + 1000.0 * pixels.shape[2]


def _rolling_inputs(**kw):
    from wall_x.model.vga.mot.rolling_context import build_rolling_context_inputs

    hist, win = _frames()
    args = dict(
        history_raw=hist, raw_valid_len=torch.tensor([RAW, 0]), window_raw=win,
        history_position_ids=torch.arange(5) + 100, action_rope_anchor=10,
        num_chunks=N, chunk_size=CHUNK, device="cpu", torch_dtype=torch.float32,
    )
    args.update(kw)
    return build_rolling_context_inputs(_TagVAE(), **args)


def test_an_empty_history_is_the_current_frame_through_the_first_frame_path():
    """A context with no real history (a dropped one, or a window at the
    episode's first frame) is encoded as the one-frame clip it is -- the current
    frame alone through the VAE's first-frame path in the last, only valid slot --
    not as the current frame edge-filled into a 17-frame still."""
    out = _rolling_inputs()
    ctx = out["context_latents"].view(2, N, 1, 5, 1, 1)
    # row 0 has a full history: every context is a 17-frame clip ending on chunk n's
    # start frame (window frames 0, 16, 32, 48)
    assert [float(ctx[0, n, 0, -1]) for n in range(N)] == [16 * n + 17000 for n in range(N)]
    # row 1 starts the episode: chunk 0 has no history -> the one-frame encode; chunk 1
    # already has 4 real frames (the window's own) -> a real clip again
    assert float(ctx[1, 0, 0, -1]) == 0 + 1000
    assert float(ctx[1, 1, 0, -1]) == 16 + 17000
    assert out["context_valid"].view(2, N, 5)[1, 0].tolist() == [False] * 4 + [True]
    # the planner's clip follows the same rule
    assert float(out["planner_latents"][1, 0, -1]) == 0 + 1000
    assert float(out["planner_latents"][0, 0, -1]) == 0 + 17000

    # context dropout empties a context the same way; the planner is never dropped
    out = _rolling_inputs(dropout=1.0)
    ctx = out["context_latents"].view(2, N, 1, 5, 1, 1)
    assert [float(ctx[0, n, 0, -1]) for n in range(N)] == [16 * n + 1000 for n in range(N)]
    assert out["context_valid"].view(2, N, 5)[0].sum(1).tolist() == [1] * N
    assert float(out["planner_latents"][0, 0, -1]) == 0 + 17000
    assert float(out["dropped_fraction"]) == 1.0


# --------------------------------------------------------------- serving memories
class _FakeLayout:
    def __init__(self, rows, latents):
        self.observation_valid = torch.ones(rows, latents, dtype=torch.bool)
        self.action_valid = torch.zeros(rows, 0, dtype=torch.bool)
        self.chunk_size = CHUNK


class _FakeMemory:
    """Enough of ``JointHistoryMemory`` for ``read_contexts``: ``latents`` keys per row."""

    tokens_per_frame = 3
    action_position_origin = 0

    def __init__(self, rows, latents):
        self.layout = _FakeLayout(rows, latents)
        self.layers = ((torch.zeros(rows, latents * 3, 8), torch.zeros(rows, latents * 3, 8)),)


@pytest.mark.parametrize("action_context_chunks", [None, 1])
@pytest.mark.parametrize("need_prefill", [False, True])
def test_serving_gives_the_planner_the_whole_window_clip(action_context_chunks, need_prefill):
    """A design review found the planner prefilled from the action
    expert's short clip when ``mot_action_context_chunks`` is set (5 latents where
    training shows it 17). The policy now builds the two memories the way
    ``loss.prepare_rolling_memory`` does: planner = whole window, always."""
    from wall_x.model.vga.mot.policy import MotChunkARPolicy

    policy = MotChunkARPolicy.__new__(MotChunkARPolicy)
    policy.action_context_chunks = action_context_chunks
    whole, short = 5, 2                                    # latents of the two clips
    calls = []

    def fake_rolling_memory(obs_pixels, chunk_index, text_context, chunks=policy.action_context_chunks):
        calls.append(chunks)
        return _FakeMemory(obs_pixels.shape[0], whole if chunks is None else short)

    policy._rolling_memory = fake_rolling_memory
    obs = torch.zeros(2, 3, 4, 4)
    action_memory, planner_memory = policy._rolling_memories(
        obs, 0, None, plan_tokens=PLAN, need_prefill=need_prefill
    )
    expect_short = whole if action_context_chunks is None else short
    assert action_memory.key_valid.shape == (2, expect_short * 3), "action expert: its own clip"
    if not need_prefill:
        assert planner_memory is None and calls == [action_context_chunks]
    else:
        assert planner_memory.layout.observation_valid.shape == (2, whole), "planner: whole window"
        # one shared encode when the clips coincide, a second whole-window one otherwise
        assert calls == ([None] if action_context_chunks is None else [1, None])


@pytest.mark.parametrize('probability', [0.15, 1.0])
def test_prepared_dropout_preserves_inputs_and_does_not_draw_worker_rng(probability):
    reference_generator = torch.Generator().manual_seed(81)
    expected = _rolling_inputs(dropout=probability, generator=reference_generator)
    prepare_generator = torch.Generator().manual_seed(81)
    mask = torch.rand(2, N, generator=prepare_generator) < probability
    worker_generator = torch.Generator().manual_seed(19)
    before = worker_generator.get_state().clone()
    actual = _rolling_inputs(dropout=probability, drop_mask=mask, generator=worker_generator)
    assert torch.equal(before, worker_generator.get_state())
    assert torch.equal(reference_generator.get_state(), prepare_generator.get_state())
    assert actual.keys() == expected.keys()
    for key in expected:
        if isinstance(expected[key], torch.Tensor):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        else:
            assert actual[key] == expected[key]
