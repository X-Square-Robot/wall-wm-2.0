from dataclasses import replace

import pytest
import torch

from wall_x.model.vga.mot.forward import (
    MotVideoContext,
    _history_prefix_fast_metadata,
    _video_self_attention,
)
from wall_x.model.vga.mot.attention import frame_causal_block_sparse_attention


def _context(mode, history, mask, frames=3, tokens_per_frame=2):
    return MotVideoContext(
        freqs=(),
        context=torch.empty(0),
        t_mod=torch.empty(0),
        tokens_per_frame=tokens_per_frame,
        num_frames=frames,
        video_attention_mask_mode=mode,
        history_kv=[history],
        history_attention_mask=mask,
        history_prefix_all_valid=True,
    )


def _reference(q, k, v, ctx, num_heads=2):
    hist_k, hist_v = ctx.history_kv[0]

    def heads(x):
        return x.reshape(1, x.shape[1], num_heads, -1).transpose(1, 2)

    out = torch.nn.functional.scaled_dot_product_attention(
        heads(q), heads(torch.cat((hist_k, k), 1)),
        heads(torch.cat((hist_v, v), 1)),
        attn_mask=ctx.history_attention_mask[:, None],
    )
    return out.transpose(1, 2).reshape_as(q)


def test_full_history_first_frame_fast_path_matches_masked_attention(monkeypatch):
    monkeypatch.setenv("WALLX_MOT_HISTORY_FAST_ATTENTION", "1")
    torch.manual_seed(7)
    q = torch.randn(1, 6, 4, dtype=torch.float32, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    hist = (torch.randn(1, 4, 4), torch.randn(1, 4, 4))
    own = torch.tensor([
        [1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
    ], dtype=torch.bool)
    mask = torch.cat((torch.ones(1, 6, 4, dtype=torch.bool), own[None]), -1)
    ctx = _context("first_frame_causal", hist, mask)
    expected = _reference(q, k, v, ctx)
    actual = _video_self_attention(q, k, v, num_heads=2, video_ctx=ctx, layer_idx=0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(expected, (q, k, v), grad, retain_graph=True)
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_full_history_fast_path_can_be_disabled(monkeypatch):
    monkeypatch.setenv("WALLX_MOT_HISTORY_FAST_ATTENTION", "0")
    q = torch.randn(1, 6, 4)
    k, v = torch.randn_like(q), torch.randn_like(q)
    hist = (torch.randn(1, 4, 4), torch.randn(1, 4, 4))
    own = torch.ones(6, 6, dtype=torch.bool)
    own[:2, 2:] = False
    mask = torch.cat((torch.ones(1, 6, 4, dtype=torch.bool), own[None]), -1)
    ctx = _context("first_frame_causal", hist, mask)
    expected = _reference(q, k, v, ctx)
    actual = _video_self_attention(q, k, v, num_heads=2, video_ctx=ctx, layer_idx=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_partial_history_compaction_matches_masked_attention(monkeypatch):
    monkeypatch.setenv("WALLX_MOT_HISTORY_FAST_ATTENTION", "1")
    torch.manual_seed(17)
    q = torch.randn(1, 6, 4, dtype=torch.float32, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    hist_k = torch.randn(1, 4, 4, requires_grad=True)
    hist_v = torch.randn(1, 4, 4, requires_grad=True)
    prefix = torch.tensor([0, 0, 1, 1], dtype=torch.bool)
    frame = torch.ones(3, 3, dtype=torch.bool)
    own = frame.repeat_interleave(2, 0).repeat_interleave(2, 1)
    own[:2, 2:] = False
    mask = torch.cat((prefix[None, None].expand(1, 6, 4), own[None]), -1)
    ctx = _context("first_frame_causal", (hist_k, hist_v), mask)
    ctx = replace(
        ctx, history_prefix_all_valid=False,
        history_valid_indices=prefix.nonzero(as_tuple=False).flatten(),
    )
    expected = _reference(q, k, v, ctx)
    actual = _video_self_attention(q, k, v, num_heads=2, video_ctx=ctx, layer_idx=0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(
        expected, (q, k, v, hist_k, hist_v), grad, retain_graph=True,
    )
    actual_grads = torch.autograd.grad(actual, (q, k, v, hist_k, hist_v), grad)
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    # Invalid history columns receive exactly zero gradient through compaction.
    torch.testing.assert_close(actual_grads[3][:, :2], torch.zeros_like(actual_grads[3][:, :2]))
    torch.testing.assert_close(actual_grads[4][:, :2], torch.zeros_like(actual_grads[4][:, :2]))


def test_history_fast_metadata_handles_4d_masks_and_rejects_query_dependence():
    history = [(torch.empty(1, 4, 4), torch.empty(1, 4, 4))]
    prefix = torch.tensor([0, 1, 1, 1], dtype=torch.bool)
    mask = prefix[None, None, None].expand(1, 1, 6, 4)
    all_valid, indices = _history_prefix_fast_metadata(mask, history)
    assert not all_valid
    torch.testing.assert_close(indices, torch.tensor([1, 2, 3]))

    # Different queries seeing different history columns must not be compacted.
    mask = mask.clone()
    mask[0, 0, 0, 1] = False
    all_valid, indices = _history_prefix_fast_metadata(mask, history)
    assert not all_valid
    assert indices is None


def test_frame_causal_block_sparse_has_safe_cpu_fallback():
    q = torch.randn(1, 6, 4)
    assert frame_causal_block_sparse_attention(
        q, q, q, num_heads=2, tokens_per_frame=2,
    ) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_frame_causal_block_sparse_matches_dense_forward_and_backward():
    """The FA4 sparse path must only elide masked-out attention blocks."""
    torch.manual_seed(23)
    device = torch.device("cuda")
    frames, tokens_per_frame, num_heads, head_dim = 4, 128, 2, 128
    seq_len = frames * tokens_per_frame
    q = torch.randn(
        1, seq_len, num_heads * head_dim,
        device=device, dtype=torch.bfloat16, requires_grad=True,
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    ref_q = q.detach().float().requires_grad_(True)
    ref_k = k.detach().float().requires_grad_(True)
    ref_v = v.detach().float().requires_grad_(True)

    positions = torch.arange(seq_len, device=device) // tokens_per_frame
    mask = positions[:, None] >= positions[None, :]

    def heads(value):
        return value.reshape(1, seq_len, num_heads, head_dim).transpose(1, 2)

    expected = torch.nn.functional.scaled_dot_product_attention(
        heads(ref_q), heads(ref_k), heads(ref_v),
        attn_mask=mask[None, None],
    ).transpose(1, 2).reshape_as(ref_q)
    actual = frame_causal_block_sparse_attention(
        q, k, v, num_heads=num_heads, tokens_per_frame=tokens_per_frame,
    )
    if actual is None:
        pytest.skip("FA4 block-sparse attention is unavailable on this device")
    torch.testing.assert_close(actual.float(), expected, rtol=0.03, atol=0.03)

    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (ref_q, ref_k, ref_v), grad)
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad.to(torch.bfloat16))
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got.float(), want, rtol=0.05, atol=0.05)
