"""Text tower v3: draft -> revise. Known-token perturbation graded as
corrections, clean positions graded at a small weight, the text layers reading the
rolling context, and the decoder's remasking of doubted tokens.

Pins from the text_tower.py module docstring:
* every default keeps the v2 loss and state byte-for-byte;
* perturb corrupts round(rho * n) KNOWN caption tokens only (never the prefix, the
  masks, the EOS or the pads), with the model's wrong guess or a random token;
* rho is coupled to the video sigma on captioned rows, 0 on caption-less rows;
* loss weights: masked 1, known-but-wrong 1 (only with perturb_max > 0), known-and-
  right clean_loss_weight; metric keys are the same on every rank;
* remask_count decays linearly to 0 at remask_end; decode_step re-masks up to that
  many doubted committed tokens, never re-commits them from the same logits, never
  the EOS / pads, and re-decodes them at the next step;
* attach_history lays the RoPE positions as [history | video | text]; an all-False
  history key mask reproduces the no-history output; the rolling forward, the loss
  and the rollout run with history_read + perturbation + remasking.
Needs the Qwen3 tokenizer files (Models/Qwen3-1.7B); the LM is a tiny random Qwen3.
    PYTHONPATH=.:../x2robot_dataset_v2 pytest tests/test_mot_text_tower_v3.py -q
"""
from __future__ import annotations

from importlib import util
from pathlib import Path

import pytest
import torch

from wall_x.model.vga.mot.text_tower import (
    COUPLE_FRAC,
    DecodeSchedule,
    MotTextTowerSpec,
    _qwen_rope_tables,
)


def _sibling(name):
    spec = util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


V2 = _sibling("test_mot_text_tower_v2")
_tower, _state, _logits_for, _video_towers, _StubVAE = V2._tower, V2._state, V2._logits_for, V2._video_towers, V2._StubVAE
T, BS, CPU = V2.T, V2.BS, V2.CPU


@pytest.fixture(scope="module")
def tok():
    return _load_tok()


def _load_tok():
    import os

    if not os.path.isfile(os.path.join(V2.QWEN_TOKENIZER, "tokenizer.json")):
        pytest.skip(f"no Qwen3 tokenizer at {V2.QWEN_TOKENIZER}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(V2.QWEN_TOKENIZER)


CAPS = ["left arm lifts the cup", "right arm opens the drawer"]


def _content(st):
    """known caption CONTENT positions (not the EOS, not the pads, not the prefix)"""
    L = st.tokens.shape[1]
    ci = torch.arange(L)[None, :] - st.canvas_start[:, None]
    return st.canvas_mask & ~st.masked & (ci < (st.caption_len - 1)[:, None]) & (st.labels != -100)


# ---------------------------------------------------------------- defaults
def test_defaults_keep_the_v2_state_and_loss(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS, loss_scope="caption_eos")
    st = _state(tower, CAPS, r=0.8)          # 2 of the nominal 12 known, the rest masked
    assert bool((st.perturb_ratio == 0).all()) and st.history_kv is None
    assert tower.perturb(st, None) is st
    L = st.tokens.shape[1]
    word = tok.convert_tokens_to_ids("cup") or 7
    logits = _logits_for(tower, st, [[word] * L] * 2)
    logits = logits + 0.3 * torch.randn(logits.shape, generator=torch.Generator().manual_seed(1))
    loss, metrics = tower.loss(logits, st)
    target = st.labels.masked_fill(~st.masked, -100)
    valid = target != -100
    expected = torch.nn.functional.cross_entropy(logits[valid], target[valid])
    assert torch.allclose(loss, expected)
    assert float(metrics["text_perturbed_tokens"]) == 0 and float(metrics["text_correct_count"]) == 0
    assert float(metrics["text_keep_count"]) == int((st.labels != -100).sum() - valid.sum())


# ---------------------------------------------------------------- perturbation
def test_perturb_corrupts_exactly_rho_of_the_known_content_tokens(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS, perturb_max=0.5, perturb_random_frac=1.0)
    st = _state(tower, CAPS, r=0.4, perturb_ratio=torch.tensor([0.5, 0.5]))
    content = _content(st)
    new = tower.perturb(st, None, generator=torch.Generator().manual_seed(0))
    changed = new.tokens != st.tokens
    for b in range(2):
        assert int(changed[b].sum()) == int(round(0.5 * int(content[b].sum()))), b
    assert bool((changed & ~content).sum() == 0), "only known content tokens change"
    assert torch.equal(new.masked, st.masked) and torch.equal(new.labels, st.labels)
    assert bool((new.tokens[changed] != new.labels[changed]).all()), "a corrupted token is wrong"
    for special in (tower.eos_token_id, tower.pad_token_id):
        assert not bool((new.tokens[changed] == special).any())
    # the embeddings follow the tokens; masks keep the mask embedding
    assert not torch.equal(new.initial_hidden, st.initial_hidden)
    assert torch.equal(new.initial_hidden[st.masked], st.initial_hidden[st.masked])


def test_perturb_uses_the_models_wrong_guess_and_random_when_the_model_was_right(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS, perturb_max=1.0, perturb_random_frac=0.0)
    st = _state(tower, CAPS, r=0.4, perturb_ratio=torch.tensor([1.0, 1.0]))
    content = _content(st)
    L = st.tokens.shape[1]
    wrong_word = tok.convert_tokens_to_ids("drawer") or 9
    # every position predicted as one wrong word -> every pick gets that word
    guess = tower.perturb(st, _logits_for(tower, st, [[wrong_word] * L] * 2), generator=torch.Generator().manual_seed(0))
    picked = content & (st.labels != wrong_word)
    assert bool((guess.tokens[picked] == wrong_word).all())
    # the model was right everywhere -> the pick falls back to a random token (never the truth)
    right = tower.perturb(st, _logits_for(tower, st, st.labels.clamp_min(0).tolist()), generator=torch.Generator().manual_seed(0))
    assert bool((right.tokens[content] != st.labels[content]).all())


def test_rho_is_coupled_to_sigma_and_zero_without_a_caption(tok):
    tower = _tower(tok, perturb_max=0.4)
    zeros = 0
    for seed in range(40):
        st = _state(tower, ["left arm lifts the cup", None], r=None, seed=seed, video_sigma=torch.tensor([0.0, 0.0]))
        assert float(st.perturb_ratio[1]) == 0.0
        assert 0.0 <= float(st.perturb_ratio[0]) <= 0.4
        zeros += float(st.perturb_ratio[0]) == 0.0
    assert abs(zeros / 40 - COUPLE_FRAC) < 0.2, "coupled rows at sigma 0 carry no errors"
    noisy = _state(tower, ["left arm lifts the cup"], r=None, seed=3, video_sigma=torch.tensor([1.0]))
    assert float(noisy.perturb_ratio[0]) > 0.0


# ---------------------------------------------------------------- loss
def test_loss_grades_masked_wrong_and_clean_positions_at_their_weights(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS, loss_scope="caption_eos",
                   perturb_max=0.5, perturb_random_frac=1.0, clean_loss_weight=0.2)
    st = tower.perturb(_state(tower, CAPS, r=0.7, perturb_ratio=torch.tensor([0.5, 0.5])), None,
                       generator=torch.Generator().manual_seed(0))
    L = st.tokens.shape[1]
    logits = torch.randn(2, L, tower.lm_head.out_features, generator=torch.Generator().manual_seed(2))
    loss, metrics = tower.loss(logits, st)
    labels = st.labels
    valid = labels != -100
    masked = valid & st.masked
    wrong = valid & ~st.masked & (st.tokens != labels)
    right = valid & ~st.masked & ~wrong
    assert int(wrong.sum()) > 0 and int(right.sum()) > 0
    w = masked.float() + wrong.float() + 0.2 * right.float()
    ce = torch.nn.functional.cross_entropy(logits[w > 0], labels[w > 0], reduction="none")
    assert torch.allclose(loss, (ce * w[w > 0]).sum() / w[w > 0].sum())
    assert float(metrics["text_perturbed_tokens"]) == int(wrong.sum()) == float(metrics["text_correct_count"])
    assert float(metrics["text_keep_count"]) == int(right.sum())
    assert float(metrics["text_masked_tokens"]) == int(masked.sum())


def test_loss_metric_keys_are_the_same_on_every_rank(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS, perturb_max=0.5, clean_loss_weight=0.2)
    full = _state(tower, CAPS, r=0.0)
    none = _state(tower, [None, None], r=None)
    L = full.tokens.shape[1]
    V = tower.lm_head.out_features
    _, m1 = tower.loss(torch.randn(2, L, V), full)
    _, m2 = tower.loss(torch.randn(2, L, V), none)
    assert set(m1) == set(m2)
    for key in ("text_correct_hits", "text_correct_count", "text_keep_hits", "text_keep_count", "text_perturbed_tokens"):
        assert key in m1 and torch.isfinite(m2[key])


# ---------------------------------------------------------------- the revise decoder
def test_remask_count_decays_to_zero_at_remask_end():
    s = DecodeSchedule(remask_budget=4, remask_end=0.8)
    assert [s.remask_count(p) for p in (0.0, 0.4, 0.8, 1.0)] == [4, 2, 0, 0]
    assert DecodeSchedule().remask_count(0.0) == 0
    with pytest.raises(ValueError, match="remask_budget"):
        DecodeSchedule(remask_budget=-1)
    with pytest.raises(ValueError, match="remask_end"):
        DecodeSchedule(remask_end=0.0)


def test_decode_step_remasks_doubted_tokens_and_recommits_them_next_step(tok):
    tower = _tower(tok, attention="block_causal", block_size=BS)
    st = tower.serving_state(["pick up the cup", "open the drawer"], num_video_tokens=8, device=CPU, global_step=0)
    L = st.tokens.shape[1]
    a = tok.convert_tokens_to_ids("arm") or 100
    b = tok.convert_tokens_to_ids("cup") or 101
    c0 = int(st.canvas_start[0])
    prefer_a = [[a] * L for _ in range(2)]
    prefer_a[0][c0 + 5] = tower.eos_token_id                     # row 0: EOS at canvas 5, pads after
    drafted = tower.decode_step(st, _logits_for(tower, st, prefer_a), 1.0, DecodeSchedule())
    assert not bool((drafted.masked & drafted.canvas_mask).any())
    # the model changes its mind on canvas positions 1 and 2 (first block), and on the pad tail of row 0
    prefer_b = [list(row) for row in prefer_a]
    for row in range(2):
        c = int(st.canvas_start[row])                             # each row's prefix has its own length
        prefer_b[row][c + 1] = b
        prefer_b[row][c + 2] = b
    prefer_b[0][c0 + 7] = b                                       # a pad of row 0: never re-masked
    logits_b = _logits_for(tower, st, prefer_b)
    sched = DecodeSchedule(remask_budget=4, remask_threshold=0.5, remask_end=0.9)
    revised = tower.decode_step(drafted, logits_b, 0.5, sched)
    for row in range(2):
        canvas_masked = revised.masked[row][revised.canvas_mask[row]]
        assert canvas_masked.tolist() == [i in (1, 2) for i in range(T)], row
    assert torch.equal(revised.tokens, drafted.tokens), "re-masked tokens are not re-committed from the same logits"
    # the next move re-decodes them from the (cleaner) video: they become b
    redone = tower.decode_step(revised, logits_b, 0.6, sched)
    for row in range(2):
        canvas_tokens = redone.tokens[row][redone.canvas_mask[row]]
        assert int(canvas_tokens[1]) == b and int(canvas_tokens[2]) == b
        assert not bool((redone.masked[row] & redone.canvas_mask[row]).any())
    # no budget = v2; past remask_end and on the final pass nothing is re-masked
    assert torch.equal(tower.decode_step(drafted, logits_b, 0.5, DecodeSchedule()).masked, drafted.masked)
    assert torch.equal(tower.decode_step(drafted, logits_b, 0.95, sched).masked, drafted.masked)
    assert torch.equal(tower.decode_step(drafted, logits_b, 1.0, sched).masked, drafted.masked)


def test_remasking_takes_the_least_confident_doubts_first(tok):
    tower = _tower(tok, attention="prefix_causal")
    st = tower.serving_state(["pick up the cup"], num_video_tokens=8, device=CPU, global_step=0)
    L = st.tokens.shape[1]
    a = tok.convert_tokens_to_ids("arm") or 100
    drafted = tower.decode_step(st, _logits_for(tower, st, [[a] * L]), 1.0, DecodeSchedule())
    c0 = int(st.canvas_start[0])
    V = tower.lm_head.out_features
    logits = torch.zeros(1, L, V)
    logits[0, :, a] = 20.0                                       # confident agreement everywhere ...
    logits[0, c0 + 3, a] = 0.2                                   # ... except two positions the model doubts
    logits[0, c0 + 6, a] = 0.1
    out = tower.decode_step(drafted, logits, 0.4, DecodeSchedule(remask_budget=1, remask_threshold=0.5))
    canvas_masked = out.masked[0][out.canvas_mask[0]]
    assert canvas_masked.tolist() == [i == 6 for i in range(T)], "budget 1 takes the least confident"


# ---------------------------------------------------------------- history read
def test_attach_history_lays_positions_as_history_video_text_and_a_blank_history_is_a_no_op(tok):
    tower = _tower(tok, history_read=True)
    st = _state(tower, CAPS, r=0.5)
    B, L = st.tokens.shape
    Sv, Sh = int(st.cos_video.shape[1]), 5
    g = torch.Generator().manual_seed(4)
    layers = tuple(
        (torch.randn(B, Sh, tower.num_kv_heads, tower.head_dim, generator=g),
         torch.randn(B, Sh, tower.num_kv_heads, tower.head_dim, generator=g))
        for _ in tower.layers
    )
    with_hist = tower.attach_history(st, layers, torch.ones(B, Sh, dtype=torch.bool))
    assert with_hist.cos_history.shape == (1, Sh, tower.head_dim)
    cos_v, _ = _qwen_rope_tables(torch.arange(Sv) + Sh, tower.rope_inv_freq, tower.rope_attention_scaling, CPU)
    assert torch.allclose(with_hist.cos_video, cos_v)
    video = torch.randn(B, Sv, 64, generator=g)
    text = st.initial_hidden
    layer = next(i for i, j in enumerate(tower.layer_map) if j is not None)
    with torch.no_grad():
        plain = tower.layer_step(layer, text, video, st)
        read = tower.layer_step(layer, text, video, with_hist)
        blank = tower.layer_step(layer, text, video, tower.attach_history(st, layers, torch.zeros(B, Sh, dtype=torch.bool)))
    assert not torch.allclose(plain, read), "the history columns change the text layer's output"
    assert torch.allclose(plain, blank, atol=1e-5), "a history no query may read leaves it unchanged"
    with pytest.raises(ValueError, match="history entries"):
        tower.attach_history(st, layers[:1], torch.ones(B, Sh, dtype=torch.bool))
    assert tower.attach_history(st, None, None) is st


def test_rolling_forward_loss_and_rollout_run_with_history_read_perturbation_and_remasking(tok):
    from wall_x.model.vga.mot.forward import mot_wan_forward
    from wall_x.model.vga.mot.loss import prepare_rolling_memory
    from wall_x.model.vga.mot.rolling_context import build_rolling_context_inputs
    from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler
    from wall_x.model.vga.mot.visualize import mot_open_loop_rollout

    tower = _tower(tok, attention="block_causal", block_size=BS, shift=True, loss_scope="caption_eos",
                   mask_schedule="video_coupled_before", mask_min=0.0, mask_max=0.9, self_condition_prob=0.5,
                   perturb_max=0.3, perturb_random_frac=0.2, clean_loss_weight=0.2, history_read=True)
    dit, act = _video_towers()
    torch.manual_seed(1)
    history = torch.randn(2, 8, 64, 4, 4)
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
            action_branch_embedding=None, text_tower=tower,
        )
        assert memory.history_text_kv is not None and len(memory.history_text_kv) == len(tower.layers)
        assert all(kv is not None for kv in memory.history_text_kv)
        assert memory.history_text_key_mask.shape == (2, memory.history_text_kv[0][0].shape[1])
        st = tower.attach_history(st, memory.history_text_kv, memory.history_text_key_mask)

        def forward(state):
            return mot_wan_forward(
                dit, act, latents=torch.randn_like(latents), timestep=torch.full((2,), 500.0), context=context,
                action_tokens=torch.randn(2, 128, 20), action_timestep=torch.full((2,), 500.0),
                action_text_context=context, action_video_kv_window="full_window",
                video_attention_mask_mode="first_frame_causal", action_chunk_causal=True,
                action_memory=memory.action_memory, main_video_temporal_position_ids=ids,
                history_video_kv_cache=memory.history_kv_cache,
                history_video_attention_mask=memory.history_attention_mask,
                text_tower=tower, text_state=state,
            )

        pass1 = forward(tower.allmask_state(st))
        st, _ = tower.self_condition(st, pass1["text_logits"])
        st = tower.perturb(st, pass1["text_logits"], generator=torch.Generator().manual_seed(2))
        out = forward(st)
        loss, metrics = tower.loss(out["text_logits"], st)
    assert torch.isfinite(loss) and torch.isfinite(out["video_output"]).all()
    assert float(metrics["text_perturbed_tokens"]) >= 0
    serving = tower.serving_state(["pick up the cup", None], num_video_tokens=17 * 4, device=CPU, global_step=10_000)
    with torch.no_grad():
        result = mot_open_loop_rollout(
            dit, act, input_latents=latents, context=context, action_shape=(2, 128, 20),
            rolling_context_inputs=rc, main_video_temporal_position_ids=ids,
            video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
            action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0), num_steps=4,
            video_attention_mask_mode="first_frame_causal", synchronous_denoising=True,
            action_chunk_causal=True, vae_temporal_downsample_factor=4,
            text_tower=tower, text_state=serving, text_decode_mode="lockstep",
            text_decode=DecodeSchedule(remask_budget=2, extra_steps=2),
        )
    assert result.captions is not None and len(result.captions) == 2


# ---------------------------------------------------------------- config
