import torch

from wall_x.model.core.ops import rope
from wall_x.model.vga.modeling.wan_dit import (
    SelfAttention,
    precompute_freqs_cis,
)


def setup_function():
    # Keep this numerical check on the CPU reference path; the native RoPE
    # kernel is CUDA-only and has independent state outside QKV packing.
    rope._resolved_fn = rope._pytorch_fallback
    rope._backend = "pytorch"


def test_qkv_projection_matches_legacy_checkpoint_roundtrip():
    torch.manual_seed(7)
    attention = SelfAttention(dim=32, num_heads=2, enable_sp=False).eval()
    x = torch.randn(1, 4, 32)
    freqs = precompute_freqs_cis(16, end=x.shape[1])
    with torch.no_grad():
        expected = attention(x, freqs)
        legacy = attention.state_dict()
    assert "qkv.weight" not in legacy
    assert "qkv.bias" not in legacy
    assert legacy["q.weight"].shape == (32, 32)
    assert legacy["k.weight"].shape == (32, 32)
    assert legacy["v.weight"].shape == (32, 32)

    restored = SelfAttention(dim=32, num_heads=2, enable_sp=False).eval()
    restored.load_state_dict(legacy)
    with torch.no_grad():
        actual = restored(x, freqs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qkv_nested_state_dict_respects_parent_prefix():
    parent = torch.nn.Sequential(SelfAttention(dim=32, num_heads=2, enable_sp=False))
    state = parent.state_dict()
    assert "0.q.weight" in state
    assert "0.k.weight" in state
    assert "0.v.weight" in state
    assert "0.qkv.weight" not in state
    restored = torch.nn.Sequential(SelfAttention(dim=32, num_heads=2, enable_sp=False))
    restored.load_state_dict(state, strict=True)


def test_qkv_legacy_views_support_distributed_fqn_traversal():
    from torch.distributed.checkpoint.state_dict import _get_fqns

    model = torch.nn.Sequential(SelfAttention(dim=32, num_heads=2, enable_sp=False))
    for key in ("0.q.weight", "0.k.weight", "0.v.weight"):
        assert _get_fqns(model, key)
