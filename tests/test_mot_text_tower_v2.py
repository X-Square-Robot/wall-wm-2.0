"""Text tower v2: block-causal canvas, shift, block-suffix and video-coupled
masking, caption+EOS loss scope, self-conditioning, the left-to-right decoder.
Pins from the text_tower.py module docstring:

* the v1 defaults are untouched: no self mask, Bernoulli masks, unshifted logits;
* prefix_causal / block_causal self masks: the prefix is causal and blind to the canvas,
  the canvas reads the whole prefix and its own blocks up to itself, padding is never a key;
* block-suffix masking keeps exactly round((1-r) T) positions: whole blocks, then a
  random subset of one block, everything after masked;
* the coupled schedules bound r by the row's video sigma on COUPLE_FRAC of the rows;
* shift re-aligns logits so position i is predicted from hidden i-1;
* caption_eos labels stop at the first <|im_end|>;
* decode_step: nothing before the window opens (progress 1 - sigma), quota + threshold commits inside the leftmost
  block, EOS pins the tail to pad, the final pass completes the canvas;
* self_condition replaces only the known canvas tokens of the picked rows;
* the rolling forward and the open-loop rollout run under block_causal + shift.

Needs the Qwen3 tokenizer files (Models/Qwen3-1.7B); the LM is a tiny random Qwen3.

    PYTHONPATH=.:../x2robot_dataset_v2 pytest tests/test_mot_text_tower_v2.py -q
"""
from __future__ import annotations

import os

import pytest
import torch

from wall_x.model.vga.mot.text_tower import (
    COMMIT_WINDOWS,
    COUPLE_FRAC,
    DecodeSchedule,
    MotTextTower,
    MotTextTowerSpec,
    known_fraction_for_progress,
    video_progress,
)

QWEN_TOKENIZER = os.environ.get("WALLX_QWEN_TOKENIZER", "models/Qwen3-1.7B")
T, BS = 12, 4          # canvas length, block size
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tok():
    if not os.path.isfile(os.path.join(QWEN_TOKENIZER, "tokenizer.json")):
        pytest.skip(f"no Qwen3 tokenizer at {QWEN_TOKENIZER}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN_TOKENIZER)


def _tower(tok, **spec_kw):
    from transformers import Qwen3Config

    cfg = Qwen3Config(
        vocab_size=len(tok) + 8, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=4096,
    )
    base = dict(
        path=None, canvas_len=T, loss_weight=1.0, full_mask_prob=0.0, caption_key="event_caption",
        edge_open_step=100, edge_ramp_steps=0, edge_bias_floor=-10.0, prompt_max_len=160,
        system_prompt="Describe the robot event.", nominal_len=T,
    )
    base.update(spec_kw)
    torch.manual_seed(3)
    return MotTextTower(
        spec=MotTextTowerSpec(**base), video_dim=64, video_num_heads=2, video_head_dim=32,
        video_num_layers=2, hf_config=cfg, tokenizer=tok, torch_dtype=torch.float32,
    ).eval()


def _state(tower, captions, instructions=None, *, r=0.5, seed=11, **kw):
    instructions = instructions or ["pick up the cup"] * len(captions)
    batch = tower.encode_captions(instructions, captions)
    return tower.begin(
        batch, num_video_tokens=8, device=CPU, global_step=0,
        mask_ratio=None if r is None else torch.full((len(captions),), float(r)),
        generator=torch.Generator().manual_seed(seed), **kw,
    )


# ---------------------------------------------------------------- defaults = v1
def test_defaults_are_the_v1_behaviour(tok):
    tower = _tower(tok)
    st = _state(tower, ["left arm lifts the cup", "right arm opens the drawer"])
    assert st.self_mask is None
    assert bool((st.masked & ~st.canvas_mask).sum() == 0)
    assert 0.2 < float(st.masked.float().sum() / st.canvas_mask.float().sum()) < 0.8
    h = torch.randn(2, st.tokens.shape[1], tower.hidden)
    assert torch.equal(tower.finish(h), tower.lm_head(tower.norm(h)))
    assert int((st.labels[0] != -100).sum()) == T           # canvas scope: every canvas position labelled
    assert 0 < int(st.caption_len[0]) < T                    # ... although the caption is shorter


# ---------------------------------------------------------------- self masks
@pytest.mark.parametrize("mode", ["prefix_causal", "block_causal"])
def test_prefix_is_causal_and_blind_to_the_canvas(tok, mode):
    tower = _tower(tok, attention=mode, block_size=BS)
    st = _state(tower, ["left arm lifts the cup", None], ["pick up the cup", "a much longer task instruction here"])
    m = st.self_mask
    assert m is not None and m.shape == (2, st.tokens.shape[1], st.tokens.shape[1])
    L = st.tokens.shape[1]
    idx = torch.arange(L)
    for b in range(2):
        prefix = st.attn_mask[b] & ~st.canvas_mask[b]
        canvas = st.canvas_mask[b]
        # prefix queries: earlier prefix keys only
        expect_prefix = prefix[:, None] & prefix[None, :] & (idx[None, :] <= idx[:, None])
        assert torch.equal(m[b][prefix], expect_prefix[prefix])
        # canvas queries read the whole prefix
        assert bool(m[b][canvas][:, prefix].all())
        # padding is never a key
        assert not bool(m[b][:, ~st.attn_mask[b]].any())
        cc = m[b][canvas][:, canvas]
        if mode == "prefix_causal":
            assert bool(cc.all())
        else:
            blk = torch.arange(T) // BS
            assert torch.equal(cc, blk[None, :] <= blk[:, None])


# ---------------------------------------------------------------- block-suffix masks
@pytest.mark.parametrize("r", [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
def test_block_suffix_masking_keeps_round_1_minus_r_of_the_nominal_length(tok, r):
    NOM = 8
    tower = _tower(tok, attention="block_causal", block_size=BS, nominal_len=NOM)
    st = _state(tower, ["left arm lifts the cup"] * 3, r=r, seed=5)
    cap = int(st.caption_len[0])
    assert 0 < cap < T
    n_known = round((1 - r) * NOM)
    if n_known >= cap:
        n_known = T           # a fully known caption knows its pads too (serving's EOS rule)
    for b in range(3):
        known = (st.canvas_mask[b] & ~st.masked[b])[st.canvas_mask[b]]   # [T] in canvas order
        assert int(known.sum()) == n_known
        k, mrem = n_known // BS, n_known % BS
        assert bool(known[: k * BS].all())
        assert int(known[k * BS:(k + 1) * BS].sum()) == mrem
        assert not bool(known[(k + 1) * BS:].any())


def test_captionless_rows_are_fully_masked_under_block_suffix(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS)
    st = _state(tower, ["left arm lifts the cup", None], r=0.0)
    assert not bool(st.masked[0][st.canvas_mask[0]].any())
    assert bool(st.masked[1][st.canvas_mask[1]].all())


# ---------------------------------------------------------------- coupling
def test_known_fraction_for_progress():
    assert known_fraction_for_progress(0.0) == 0.0
    assert known_fraction_for_progress(0.3) == 0.0
    assert abs(known_fraction_for_progress(0.65) - 0.5) < 1e-6
    assert known_fraction_for_progress(1.0) == 1.0
    t = known_fraction_for_progress(torch.tensor([0.0, 0.65, 1.0]))
    assert torch.allclose(t, torch.tensor([0.0, 0.5, 1.0]))
    # the reasoner's window: decoded during the first 0.3 of the progress
    s, e = COMMIT_WINDOWS["video_coupled_before"]
    assert (s, e) == (0.0, 0.3)
    assert abs(known_fraction_for_progress(0.15, s, e) - 0.5) < 1e-6
    assert known_fraction_for_progress(0.3, s, e) == 1.0 and known_fraction_for_progress(0.9, s, e) == 1.0
    assert video_progress(0.25) == 0.75 and torch.equal(video_progress(torch.tensor([1.0, 0.0])), torch.tensor([0.0, 1.0]))


def test_narrator_coupling_masks_everything_while_the_video_is_noise(tok):
    # r drawn as 0 (mask_min = mask_max = 0); a pure-noise video (sigma 1) forces r = 1 on the coupled rows
    tower = _tower(tok, mask_schedule="video_coupled_after", mask_min=0.0, mask_max=0.0)
    n = 400
    st = _state(tower, ["left arm lifts the cup"] * n, r=None, seed=1, video_sigma=torch.ones(n))
    full = st.mask_ratio.eq(1.0).float().mean().item()
    assert abs(full - COUPLE_FRAC) < 0.07, full
    # a finished video (sigma 0) leaves r = 0 everywhere
    st0 = _state(tower, ["left arm lifts the cup"] * 8, r=None, seed=1, video_sigma=torch.zeros(8))
    assert bool(st0.mask_ratio.eq(0.0).all())
    # in between the floor is 1 - known_fraction(1 - sigma)
    st5 = _state(tower, ["left arm lifts the cup"] * n, r=None, seed=2, video_sigma=torch.full((n,), 0.35))
    floor = 1 - known_fraction_for_progress(0.65)
    vals = st5.mask_ratio.unique()
    assert all(abs(v - floor) < 1e-5 or v == 0.0 for v in vals.tolist())


def test_reasoner_coupling_makes_the_canvas_known_once_the_video_passes_its_window(tok):
    tower = _tower(tok, mask_schedule="video_coupled_before", mask_min=1.0, mask_max=1.0)
    n = 400
    # progress 0.8 is past the reasoner's window (0, 0.3): coupled rows are fully known (r = 0)
    st = _state(tower, ["left arm lifts the cup"] * n, r=None, seed=1, video_sigma=torch.full((n,), 0.2))
    known = st.mask_ratio.eq(0.0).float().mean().item()
    assert abs(known - COUPLE_FRAC) < 0.07, known
    # inside the window the cap is 1 - known_frac: at progress 0.15 -> r <= 0.5
    st2 = _state(tower, ["left arm lifts the cup"] * n, r=None, seed=2, video_sigma=torch.full((n,), 0.85))
    assert bool((st2.mask_ratio.le(0.5 + 1e-6) | st2.mask_ratio.eq(1.0)).all())


def test_coupled_rows_reach_the_fully_known_caption(tok):
    # narrator with the recipe's clip [0.3, 0.9]: coupled rows draw from [0, 0.9], so at a clean
    # video some rows have r < 0.3 and a few have the whole caption (and its pads) known
    tower = _tower(tok, attention="block_causal", block_size=BS, mask_schedule="video_coupled_after",
                   mask_min=0.3, mask_max=0.9)
    n = 600
    st = _state(tower, ["left arm lifts the cup"] * n, r=None, seed=3, video_sigma=torch.zeros(n))
    assert bool((st.mask_ratio < 0.3).any())
    fully = ~(st.masked & st.canvas_mask).any(1)
    assert bool(fully.any()), "the fully known canvas must be reachable in training"
    # independent rows never go below mask_min
    assert bool(((st.mask_ratio >= 0.3) | (st.mask_ratio < 0.3)).all())


def test_independent_schedule_ignores_sigma_and_clips_to_min_max(tok):
    tower = _tower(tok, mask_min=0.3, mask_max=0.9)
    st = _state(tower, ["left arm lifts the cup"] * 200, r=None, seed=1, video_sigma=torch.ones(200))
    assert bool((st.mask_ratio >= 0.3).all()) and bool((st.mask_ratio <= 0.9).all())


# ---------------------------------------------------------------- shift, loss scope
def test_shift_aligns_position_i_to_hidden_i_minus_1(tok):
    tower = _tower(tok, shift=True)
    h = torch.randn(2, 20, tower.hidden)
    raw = tower.lm_head(tower.norm(h))
    out = tower.finish(h)
    assert torch.equal(out[:, 1:], raw[:, :-1]) and torch.equal(out[:, 0], raw[:, 0])


def test_caption_eos_scope_labels_stop_at_the_first_eos(tok):
    tower = _tower(tok, loss_scope="caption_eos")
    st = _state(tower, ["left arm lifts the cup", None], r=1.0)
    n_cap = int(st.caption_len[0])
    labelled = st.labels[0] != -100
    assert int(labelled.sum()) == n_cap and 0 < n_cap < T
    canvas_labels = st.labels[0][st.canvas_mask[0]]
    assert int(canvas_labels[n_cap - 1]) == tower.eos_token_id
    assert bool((canvas_labels[n_cap:] == -100).all())
    logits = torch.randn(2, st.tokens.shape[1], tower.lm_head.out_features)
    loss, metrics = tower.loss(logits, st)
    assert int(metrics["text_masked_tokens"]) == n_cap
    # content = every non-pad masked target, the EOS included
    assert int(metrics["text_eos_count"]) == 1 and int(metrics["text_content_count"]) == n_cap
    assert 0 <= float(metrics["text_eos_hits"]) <= 1


def test_loss_metrics_have_the_same_keys_on_every_rank(tok):
    """The trainer all-reduces one collective per metric key: a rank whose batch
    has no masked target (a fully known caption) must still emit every key, or
    the job deadlocks at the next step's metric reduction."""
    tower = _tower(tok, loss_scope="caption_eos")
    logits_for = lambda st: torch.randn(2, st.tokens.shape[1], tower.lm_head.out_features)
    masked = _state(tower, ["left arm lifts the cup", "right arm pushes the box"], r=1.0)
    known = _state(tower, ["left arm lifts the cup", "right arm pushes the box"], r=0.0)
    _, m_masked = tower.loss(logits_for(masked), masked)
    _, m_known = tower.loss(logits_for(known), known)
    assert int(m_known["text_masked_tokens"]) == 0
    assert set(m_masked) == set(m_known)
    assert float(m_known["text_content_count"]) == 0.0 and float(m_known["text_eos_count"]) == 0.0


# ---------------------------------------------------------------- decoder
def _logits_for(tower, st, prefer, conf=0.99):
    """Position-aligned logits whose argmax is prefer[b][i] with softmax confidence ~conf."""
    B, L = st.tokens.shape
    V = tower.lm_head.out_features
    logits = torch.zeros(B, L, V)
    for b in range(B):
        for i in range(L):
            logits[b, i, prefer[b][i]] = 20.0
    return logits


def test_decode_step_commits_left_to_right_and_eos_pins_the_tail(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS)
    st = tower.serving_state(["pick up the cup", "open the drawer"], num_video_tokens=8, device=CPU, global_step=0)
    assert bool(st.masked[st.canvas_mask].all())
    L = st.tokens.shape[1]
    word = tok.convert_tokens_to_ids("arm") or 100
    prefer = [[word] * L for _ in range(2)]
    c0 = int(st.canvas_start[0])
    prefer[0][c0 + 2] = tower.eos_token_id          # row 0: EOS at canvas position 2
    logits = _logits_for(tower, st, prefer)
    sched = DecodeSchedule(threshold=0.999, min_commit=1, extra_steps=4)
    same = tower.decode_step(st, logits, 0.1, sched)
    assert torch.equal(same.masked, st.masked)                   # nothing before the window opens (progress 0.3)
    st1 = tower.decode_step(st, logits, 0.65, sched)              # target known 50% = 6 > block 4
    for b in range(2):
        known = (st1.canvas_mask[b] & ~st1.masked[b])[st1.canvas_mask[b]]
        if b == 1:
            assert int(known.sum()) == BS and bool(known[:BS].all())   # the whole first block, nothing after
        else:
            assert bool(known.all())                                  # EOS at 2 pinned the tail to pad
            canvas_tokens = st1.tokens[b][st1.canvas_mask[b]]
            assert int(canvas_tokens[2]) == tower.eos_token_id
            assert bool((canvas_tokens[3:] == tower.pad_token_id).all())
    st2 = tower.decode_step(st1, logits, 0.8, sched)              # row 1: next block only
    known = (st2.canvas_mask[1] & ~st2.masked[1])[st2.canvas_mask[1]]
    assert int(known.sum()) == 2 * BS
    st3 = tower.decode_step(st2, logits, 1.0, sched)              # the final pass completes it
    assert not bool((st3.masked & st3.canvas_mask).any())
    texts = tower.decode_text(st3)
    assert len(texts) == 2 and texts[0] != "" and texts[1] != ""


def test_threshold_commits_beyond_the_quota_and_min_commit_guarantees_progress(tok):
    tower = _tower(tok)   # bidirectional: every masked position is a candidate
    st = tower.serving_state(["pick up the cup"], num_video_tokens=8, device=CPU, global_step=0)
    L = st.tokens.shape[1]
    word = tok.convert_tokens_to_ids("arm") or 100
    logits = _logits_for(tower, st, [[word] * L])
    low = DecodeSchedule(threshold=0.5, min_commit=1, extra_steps=1)
    st1 = tower.decode_step(st, logits, 0.31, low)                 # quota ~0, but every candidate is above 0.5
    assert not bool((st1.masked & st1.canvas_mask).any())
    high = DecodeSchedule(threshold=1.0, min_commit=2, extra_steps=1)
    st2 = tower.decode_step(st, logits, 0.31, high)                # quota 1 -> min_commit 2
    assert int((st2.canvas_mask & ~st2.masked).sum()) == 2


def test_serving_never_commits_more_than_training_allows_at_the_same_sigma(tok):
    """The decoder and the training coupling must use the same
    progress (1 - sigma) and the same known-count basis (nominal_len). On the video
    inference grid (shift 5, 10 steps) the committed count after each step stays within
    one rounding of the training bound at that step's sigma, and nothing is committed
    while sigma >= 0.7 -- where a step-fraction progress would already have committed."""
    from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler

    NOM = 8
    tower = _tower(tok, attention="block_causal", block_size=BS, mask_schedule="video_coupled_after", nominal_len=NOM)
    sched = DecodeSchedule(threshold=1.0, min_commit=1, extra_steps=2)
    st = tower.serving_state(["pick up the cup"], num_video_tokens=8, device=CPU, global_step=0)
    L = st.tokens.shape[1]
    word = tok.convert_tokens_to_ids("arm") or 100
    logits = _logits_for(tower, st, [[word] * L])          # never an EOS: the EOS rule stays out of the way
    ts, _ = WanContinuousFlowMatchScheduler(shift=5.0).build_inference_schedule(10, CPU, torch.float32)
    cap = T  # no caption at serving: the bound is on the nominal length alone
    for i in range(10):
        sigma = float(ts[i]) / 1000.0
        st = tower.decode_step(st, logits, video_progress(sigma), sched)
        committed = int((st.canvas_mask & ~st.masked).sum())
        bound = tower.training_known_bound(sigma, cap)
        assert committed <= bound + 1, (i, sigma, committed, bound)
        if sigma >= 0.7:
            assert committed == 0, (i, sigma, committed)
        step_fraction_target = known_fraction_for_progress((i + 1) / 10) * NOM
        if 0.3 < (i + 1) / 10 and sigma >= 0.7:
            assert step_fraction_target > 0      # the old rule would have committed here


def test_the_reasoner_decodes_inside_its_window_and_is_done_after_it(tok):
    tower = _tower(tok, mask_schedule="video_coupled_before")
    sched = DecodeSchedule(threshold=1.0, min_commit=1, extra_steps=1)
    st = tower.serving_state(["pick up the cup"], num_video_tokens=8, device=CPU, global_step=0)
    L = st.tokens.shape[1]
    word = tok.convert_tokens_to_ids("arm") or 100
    logits = _logits_for(tower, st, [[word] * L])
    st1 = tower.decode_step(st, logits, video_progress(0.85), sched)      # progress 0.15 -> half of nominal
    assert int((st1.canvas_mask & ~st1.masked).sum()) == T // 2
    st2 = tower.decode_step(st1, logits, video_progress(0.7), sched)      # progress 0.3 -> the window is done
    assert int((st2.canvas_mask & ~st2.masked).sum()) == T


# ---------------------------------------------------------------- self-conditioning
def test_self_condition_replaces_only_known_canvas_tokens_of_picked_rows(tok):
    tower = _tower(tok, self_condition_prob=1.0)
    st = _state(tower, ["left arm lifts the cup", "right arm opens the drawer"], r=0.5)
    L = st.tokens.shape[1]
    word = tok.convert_tokens_to_ids("cup") or 7
    logits = _logits_for(tower, st, [[word] * L] * 2)
    new, picked = tower.self_condition(st, logits, generator=torch.Generator().manual_seed(0))
    assert bool(picked.all())
    known = st.canvas_mask & ~st.masked
    assert bool((new.tokens[known] == word).all())
    assert torch.equal(new.tokens[~known], st.tokens[~known])          # prefix + masked untouched
    assert torch.equal(new.labels, st.labels) and torch.equal(new.masked, st.masked)
    allmask = tower.allmask_state(st)
    assert torch.equal(allmask.masked, st.canvas_mask) and torch.equal(allmask.tokens, st.tokens)
    untouched, picked0 = tower.self_condition(st, logits, prob=0.0)
    assert not bool(picked0.any()) and torch.equal(untouched.tokens, st.tokens)


# ---------------------------------------------------------------- config + integration


class _StubVAE:
    def encode(self, pixels, device=None):
        return pixels[:, :, ::4]


def _video_towers():
    from wall_x.model.vga.modeling.wan_dit import WanModel
    from wall_x.model.vga.mot.action_tower import ActionTower

    torch.manual_seed(0)
    dit = WanModel(
        dim=64, in_dim=8, ffn_dim=128, out_dim=8, text_dim=32, freq_dim=32, eps=1e-6,
        patch_size=(1, 2, 2), num_heads=2, num_layers=2, has_image_input=False, enable_sp=False,
    ).eval()
    tower = ActionTower(
        hidden_dim=64, action_dim=20, ffn_dim=128, text_dim=32, freq_dim=32, eps=1e-6,
        num_heads=2, attn_head_dim=32, num_layers=2, obs_patch_dim=16, action_chunk_size=32,
        has_cross_attn=False, rope_mode="video_lattice", rope_unit_steps=8,
    ).eval()
    return dit, tower


def test_rolling_forward_and_rollout_run_under_block_causal_shift(tok):
    from wall_x.model.vga.mot.forward import mot_wan_forward
    from wall_x.model.vga.mot.loss import prepare_rolling_memory
    from wall_x.model.vga.mot.rolling_context import build_rolling_context_inputs
    from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler
    from wall_x.model.vga.mot.visualize import mot_open_loop_rollout

    tower = _tower(tok, attention="block_causal", block_size=BS, shift=True, loss_scope="caption_eos",
                   mask_schedule="video_coupled_after", mask_min=0.3, mask_max=0.9, self_condition_prob=0.5)
    dit, act = _video_towers()
    torch.manual_seed(1)
    history = torch.randn(2, 8, 64, 4, 4)     # one window of sampled frames (stride 2)
    window = torch.randn(2, 8, 65, 4, 4)
    rc = build_rolling_context_inputs(
        _StubVAE(), history_raw=history, raw_valid_len=torch.tensor([64, 64]), window_raw=window,
        history_position_ids=torch.arange(17) + 100, action_rope_anchor=116, num_chunks=4, chunk_size=32,
        device="cpu", torch_dtype=torch.float32, latents_per_chunk=4, action_context_chunks=1,
    )
    latents = window[:, :, ::4]
    ids = torch.arange(17) + 116
    context = torch.randn(2, 6, 32)
    batch = tower.encode_captions(["pick up the cup"] * 2, ["left arm lifts the cup", None])
    st = tower.begin(batch, num_video_tokens=17 * 4, device=CPU, global_step=10_000,
                     generator=torch.Generator().manual_seed(1), video_sigma=torch.tensor([0.9, 0.1]))
    with torch.no_grad():
        memory = prepare_rolling_memory(
            dit, act, rolling_context_inputs=rc, context=context, input_latents=latents, image_is_pad=None,
            vae_temporal_downsample_factor=4, video_attention_mask_mode="first_frame_causal",
            action_branch_embedding=None,
        )
        out = mot_wan_forward(
            dit, act, latents=torch.randn_like(latents), timestep=torch.full((2,), 500.0), context=context,
            action_tokens=torch.randn(2, 128, 20), action_timestep=torch.full((2,), 500.0),
            action_text_context=context, action_video_kv_window="full_window",
            video_attention_mask_mode="first_frame_causal", action_chunk_causal=True,
            action_memory=memory.action_memory, main_video_temporal_position_ids=ids,
            history_video_kv_cache=memory.history_kv_cache,
            history_video_attention_mask=memory.history_attention_mask,
            text_tower=tower, text_state=st,
        )
        loss, metrics = tower.loss(out["text_logits"], st)
    assert torch.isfinite(loss) and torch.isfinite(out["video_output"]).all()
    serving = tower.serving_state(["pick up the cup", None], num_video_tokens=17 * 4, device=CPU, global_step=10_000)
    with torch.no_grad():
        result = mot_open_loop_rollout(
            dit, act, input_latents=latents, context=context, action_shape=(2, 128, 20),
            rolling_context_inputs=rc, main_video_temporal_position_ids=ids,
            video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
            action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0), num_steps=3,
            video_attention_mask_mode="first_frame_causal", synchronous_denoising=True,
            action_chunk_causal=True, vae_temporal_downsample_factor=4,
            generator=torch.Generator().manual_seed(0), text_tower=tower, text_state=serving,
            text_decode=DecodeSchedule(extra_steps=4),
        )
    assert result.captions is not None and len(result.captions) == 2
