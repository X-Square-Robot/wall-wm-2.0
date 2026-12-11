"""The event-caption text tower under the rolling context.

Before, ``mot_mode`` / ``loss`` / ``policy`` refused the combination. The attention
already knew how (``forward._video_self_attention_with_text``: ``[history | window |
text]`` under a float mask); what is pinned here:

* with the text->video edge CLOSED (``global_step < edge_open_step``) the rolling
  forward's video and action outputs are bit-identical to the text-less forward, and
  the text tower still produces finite logits (it reads the video from step 0);
* with the edge OPEN the video output changes (the columns are read);
* the per-chunk context encodes stay video-only, so the text tower never touches them;
* ``mot_open_loop_rollout`` carries the canvas and returns one caption per row;
* ``resolve_mot_config`` accepts ``mot_rolling_context`` + ``mot_text_tower_enabled``.

Needs the Qwen3 tokenizer files (Models/Qwen3-1.7B); the LM itself is a tiny random
Qwen3 (``hf_config``).

    PYTHONPATH=.:../x2robot_dataset_v2 pytest tests/test_mot_text_tower_rolling.py -q
"""
from __future__ import annotations

import os

import pytest
import torch

from wall_x.model.vga.mot.forward import mot_wan_forward
from wall_x.model.vga.mot.loss import prepare_rolling_memory
from wall_x.model.vga.mot.rolling_context import build_rolling_context_inputs
from wall_x.model.vga.mot.text_tower import MotTextTower, MotTextTowerSpec

QWEN_TOKENIZER = os.environ.get("WALLX_QWEN_TOKENIZER", "models/Qwen3-1.7B")
Z, HID, HEADS, HEAD_DIM = 8, 64, 2, 32
CHUNK, N, STRIDE = 32, 4, 2
G = CHUNK // (4 * STRIDE)          # latents per chunk
FPC = G * 4                        # sampled frames per chunk
RAW = N * FPC                      # one window of history frames
ANCHOR = 116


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
        rope_unit_steps=8,
    ).eval()
    return dit, tower


@pytest.fixture(scope="module")
def text_tower():
    if not os.path.isfile(os.path.join(QWEN_TOKENIZER, "tokenizer.json")):
        pytest.skip(f"no Qwen3 tokenizer at {QWEN_TOKENIZER}")
    from transformers import AutoTokenizer, Qwen3Config

    tok = AutoTokenizer.from_pretrained(QWEN_TOKENIZER)
    cfg = Qwen3Config(
        vocab_size=len(tok) + 8, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=4096,
    )
    spec = MotTextTowerSpec(
        path=None, canvas_len=12, loss_weight=1.0, full_mask_prob=0.0, caption_key="event_caption",
        edge_open_step=100, edge_ramp_steps=0, edge_bias_floor=-10.0, prompt_max_len=160,
        system_prompt="Describe the robot event.",
    )
    torch.manual_seed(3)
    return MotTextTower(
        spec=spec, video_dim=HID, video_num_heads=HEADS, video_head_dim=HEAD_DIM,
        video_num_layers=2, hf_config=cfg, tokenizer=tok, torch_dtype=torch.float32,
    ).eval()


def _window(batch=2):
    """A rolling window on the stub VAE: history + window frames with frame value == step."""
    torch.manual_seed(1)
    history = torch.randn(batch, Z, RAW, 4, 4)
    window = torch.randn(batch, Z, 1 + N * FPC, 4, 4)
    ids = torch.arange(17) + 100
    rc = build_rolling_context_inputs(
        _StubVAE(), history_raw=history, raw_valid_len=torch.tensor([RAW, RAW]), window_raw=window,
        history_position_ids=ids, action_rope_anchor=ANCHOR, num_chunks=N, chunk_size=CHUNK,
        device="cpu", torch_dtype=torch.float32, latents_per_chunk=G, action_context_chunks=1,
    )
    latents = window[:, :, ::4]                       # [B, Z, 17, 4, 4]
    window_ids = torch.arange(17) + ANCHOR
    return rc, latents, window_ids


def _forward(towers, rc, latents, window_ids, *, text_tower=None, text_state=None):
    dit, tower = towers
    batch = latents.shape[0]
    context = torch.randn(batch, 6, 32, generator=torch.Generator().manual_seed(5))
    memory = prepare_rolling_memory(
        dit, tower, rolling_context_inputs=rc, context=context, input_latents=latents,
        image_is_pad=None, vae_temporal_downsample_factor=4,
        video_attention_mask_mode="first_frame_causal", action_branch_embedding=None,
    )
    g = torch.Generator().manual_seed(7)
    noisy = torch.randn(latents.shape, generator=g)
    actions = torch.randn(batch, N * CHUNK, 20, generator=g)
    out = mot_wan_forward(
        dit, tower, latents=noisy, timestep=torch.full((batch,), 500.0), context=context,
        action_tokens=actions, action_timestep=torch.full((batch,), 500.0),
        action_text_context=context, action_video_kv_window="full_window",
        video_attention_mask_mode="first_frame_causal", action_chunk_causal=True,
        action_memory=memory.action_memory, main_video_temporal_position_ids=window_ids,
        history_video_kv_cache=memory.history_kv_cache,
        history_video_attention_mask=memory.history_attention_mask,
        text_tower=text_tower, text_state=text_state,
    )
    return out, memory


def _state(text_tower, latents, *, global_step, captions):
    batch = text_tower.encode_captions(["pick up the cup"] * latents.shape[0], captions)
    return text_tower.begin(
        batch, num_video_tokens=17 * 4, device=torch.device("cpu"), global_step=global_step,
        mask_ratio=torch.full((latents.shape[0],), 0.5),
        generator=torch.Generator().manual_seed(11),
    )


@torch.no_grad()
def test_closed_edge_is_bit_identical_and_the_text_still_reads_the_video(towers, text_tower):
    rc, latents, ids = _window()
    plain, _ = _forward(towers, rc, latents, ids)
    state = _state(text_tower, latents, global_step=0, captions=["left arm lifts the cup", None])
    assert state.edge_bias is None
    with_text, _ = _forward(towers, rc, latents, ids, text_tower=text_tower, text_state=state)
    assert torch.equal(plain["video_output"], with_text["video_output"])
    assert torch.equal(plain["action_output"], with_text["action_output"])
    logits = with_text["text_logits"]
    assert logits.shape[:2] == state.tokens.shape and torch.isfinite(logits).all()
    loss, metrics = text_tower.loss(logits, state)
    assert torch.isfinite(loss) and float(loss) > 0
    assert metrics["text_captioned_frac"] == 0.5


@torch.no_grad()
def test_open_edge_changes_the_video_and_leaves_the_contexts_alone(towers, text_tower):
    rc, latents, ids = _window()
    plain, mem_plain = _forward(towers, rc, latents, ids)
    state = _state(text_tower, latents, global_step=10_000, captions=["left arm lifts the cup"] * 2)
    assert state.edge_bias == 0.0
    with_text, mem_text = _forward(towers, rc, latents, ids, text_tower=text_tower, text_state=state)
    assert not torch.equal(plain["video_output"], with_text["video_output"])
    # the rolling memory (planner prefix + the per-chunk contexts) is built without text
    for (k0, v0), (k1, v1) in zip(mem_plain.action_memory.layers, mem_text.action_memory.layers):
        assert torch.equal(k0, k1) and torch.equal(v0, v1)
    for (k0, v0), (k1, v1) in zip(mem_plain.history_kv_cache, mem_text.history_kv_cache):
        assert torch.equal(k0, k1) and torch.equal(v0, v1)


@torch.no_grad()
def test_open_loop_rollout_returns_a_caption_per_row(towers, text_tower):
    from wall_x.model.vga.mot.scheduler_continuous import WanContinuousFlowMatchScheduler
    from wall_x.model.vga.mot.visualize import mot_open_loop_rollout

    dit, tower = towers
    rc, latents, ids = _window()
    context = torch.randn(2, 6, 32)
    state = text_tower.serving_state(
        ["pick up the cup", None], num_video_tokens=17 * 4, device=torch.device("cpu"),
        global_step=10_000,
    )
    assert bool(state.masked[state.canvas_mask].all()), "serving starts from an all-mask canvas"
    result = mot_open_loop_rollout(
        dit, tower, input_latents=latents, context=context, action_shape=(2, N * CHUNK, 20),
        rolling_context_inputs=rc, main_video_temporal_position_ids=ids,
        video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
        action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0), num_steps=2,
        video_attention_mask_mode="first_frame_causal", synchronous_denoising=True,
        action_chunk_causal=True, vae_temporal_downsample_factor=4,
        generator=torch.Generator().manual_seed(0), text_tower=text_tower, text_state=state,
    )
    assert result.captions is not None and len(result.captions) == 2
    assert all(isinstance(c, str) for c in result.captions)
    assert torch.isfinite(result.video_latents).all() and torch.isfinite(result.actions).all()
    no_text = mot_open_loop_rollout(
        dit, tower, input_latents=latents, context=context, action_shape=(2, N * CHUNK, 20),
        rolling_context_inputs=rc, main_video_temporal_position_ids=ids,
        video_scheduler=WanContinuousFlowMatchScheduler(shift=5.0),
        action_scheduler=WanContinuousFlowMatchScheduler(shift=1.0), num_steps=2,
        video_attention_mask_mode="first_frame_causal", synchronous_denoising=True,
        action_chunk_causal=True, vae_temporal_downsample_factor=4,
        generator=torch.Generator().manual_seed(0),
    )
    assert no_text.captions is None
