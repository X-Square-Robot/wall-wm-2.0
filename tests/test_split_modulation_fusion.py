import os
import pytest
import torch

from wall_x.model.core.ops import compiled
from wall_x.model.vga.modeling.wan_dit import split_modulation


@pytest.mark.parametrize("device,dtype", [("cpu", torch.float32), pytest.param("cuda", torch.bfloat16, marks=pytest.mark.skipif(os.environ.get("WALLX_TEST_CUDA") != "1", reason="explicit idle GPU test"))])
def test_split_modulation_fusion_forward_and_backward(device, dtype, monkeypatch):
    torch.manual_seed(31)
    modulation = torch.randn(1, 6, 32, device=device, dtype=dtype)
    t_mod = torch.randn(3, 6, 32, device=device, dtype=dtype)
    upstream = [torch.randn(3, 1, 32, device=device, dtype=dtype) for _ in range(6)]
    def run(enabled):
        monkeypatch.setattr(compiled, "ENABLED", enabled)
        m = modulation.detach().clone().requires_grad_(True)
        t = t_mod.detach().clone().requires_grad_(True)
        outputs = split_modulation(m, t)
        grads = torch.autograd.grad(outputs, (m, t), upstream)
        return [o.detach() for o in outputs], grads
    expected, eg = run(False)
    actual, ag = run(True)
    tol = dict(rtol=0.02, atol=0.02) if dtype == torch.bfloat16 else dict(rtol=3e-5, atol=3e-5)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, **tol)
    for a, e in zip(ag, eg):
        torch.testing.assert_close(a, e, **tol)
