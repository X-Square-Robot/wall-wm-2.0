import os

import pytest
import torch

from wall_x.model.vga.modeling import wan_vae


@pytest.mark.parametrize("cache_t", [None, 1, 2, 3])
@pytest.mark.parametrize("stride,groups", [(1, 1), (2, 2)])
def test_causal_padding_outputs_and_gradients(cache_t, stride, groups, monkeypatch):
    torch.manual_seed(123)
    conv = wan_vae.CausalConv3d(4, 8, 3, padding=(1, 2, 1),
                              stride=stride, groups=groups).double()
    x = torch.randn(2, 4, 4, 7, 10, dtype=torch.double)[..., ::2].requires_grad_()
    cache = torch.randn(2, 4, cache_t, 7, 5, dtype=torch.double).requires_grad_() if cache_t else None
    inputs = [x, *([] if cache is None else [cache]), conv.weight, conv.bias]
    monkeypatch.setattr(wan_vae, "NATIVE_SPATIAL_PADDING", False)
    expected = conv(x, cache)
    upstream = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    monkeypatch.setattr(wan_vae, "NATIVE_SPATIAL_PADDING", True)
    actual = conv(x, cache)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(os.environ.get("WALLX_TEST_CUDA") != "1", reason="explicit idle GPU test")
@pytest.mark.parametrize("cache_t", [None, 1, 2])
def test_bf16_cuda_padding(cache_t, monkeypatch):
    torch.manual_seed(11)
    conv = wan_vae.CausalConv3d(32, 32, 3, padding=1).cuda().to(torch.bfloat16)
    x = torch.randn(2, 32, 4, 24, 20, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(2, 32, cache_t, 24, 20, device="cuda", dtype=torch.bfloat16) if cache_t else None
    monkeypatch.setattr(wan_vae, "NATIVE_SPATIAL_PADDING", False)
    expected = conv(x, cache)
    monkeypatch.setattr(wan_vae, "NATIVE_SPATIAL_PADDING", True)
    actual = conv(x, cache)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)
