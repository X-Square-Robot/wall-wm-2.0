import torch

from wall_x.model.vga.modeling.wan_dit import CrossAttention


def _module():
    return CrossAttention(
        dim=32, num_heads=2, has_image_input=True, enable_sp=False,
    ).eval()


def test_cross_attention_packed_kv_matches_legacy_and_checkpoint_roundtrip(monkeypatch):
    torch.manual_seed(19)
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "0")
    legacy = _module()
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    packed = _module()
    packed.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.randn(1, 4, 32)
    y = torch.randn(1, 8, 32)
    with torch.no_grad():
        expected = legacy(x, y, img_seq_len=3)
        actual = packed(x, y, img_seq_len=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    state = packed.state_dict()
    for name in ("k.weight", "v.weight", "k_img.weight", "v_img.weight"):
        assert name in state
    assert "kv.weight" not in state
    assert "kv_img.weight" not in state
    restored = _module()
    restored.load_state_dict(state, strict=True)
    with torch.no_grad():
        roundtrip = restored(x, y, img_seq_len=3)
    torch.testing.assert_close(roundtrip, expected, rtol=0, atol=0)


def test_cross_attention_packed_kv_nested_prefix(monkeypatch):
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    parent = torch.nn.Sequential(_module())
    state = parent.state_dict()
    assert "0.k.weight" in state
    assert "0.kv.weight" not in state
    restored = torch.nn.Sequential(_module())
    restored.load_state_dict(state, strict=True)


def test_cross_attention_packed_kv_backward_matches_legacy(monkeypatch):
    torch.manual_seed(29)
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "0")
    legacy = _module().train()
    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    packed = _module().train()
    packed.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.randn(1, 4, 32, requires_grad=True)
    y = torch.randn(1, 8, 32, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)
    ref_y = y.detach().clone().requires_grad_(True)

    expected = legacy(ref_x, ref_y, img_seq_len=3)
    actual = packed(x, y, img_seq_len=3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(
        expected, (ref_x, ref_y), grad, retain_graph=True
    )
    actual_grads = torch.autograd.grad(
        actual, (x, y), grad, retain_graph=True
    )
    for got, want in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)

    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(
        packed.kv.weight.grad,
        torch.cat((legacy.k.weight.grad, legacy.v.weight.grad), dim=0),
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(
        packed.kv_img.weight.grad,
        torch.cat((legacy.k_img.weight.grad, legacy.v_img.weight.grad), dim=0),
        rtol=1e-6,
        atol=1e-6,
    )


def test_cross_attention_legacy_views_support_distributed_fqn_traversal(monkeypatch):
    from torch.distributed.checkpoint.state_dict import _get_fqns

    monkeypatch.setenv("WALLX_CROSS_KV_PACKED", "1")
    model = torch.nn.Sequential(_module())
    for key in ("0.k.weight", "0.v.weight", "0.k_img.weight", "0.v_img.weight"):
        assert _get_fqns(model, key)
