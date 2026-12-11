"""Public PyTorch operator contracts, independent of optional private packages.

These CPU checks establish the bundled math, autograd and alias behavior. They
are not evidence of parity with a historical GPU implementation or performance.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from wall_x.model.core.ops.attention_mask import (
    update_joint_attention_flash_mask,
    update_joint_attention_mask_2d,
    update_position_ids,
)
from wall_x.model.core.ops.gated_delta import (
    gated_delta_pack_available,
    gated_delta_preprocess_available,
    pack_gated_delta_qkv,
    preprocess_gated_delta_inputs,
)
from wall_x.model.core.ops.norm import add_rmsnorm, layernorm, rmsnorm
from wall_x.model.core.ops.qkv_norm_replace import (
    qkv_norm_replace,
    qkv_norm_replace_available,
)
from wall_x.model.core.ops.rope import m_rope, rope
from wall_x.model.vap.runtime.rope import apply_rope_4d, build_rope_4d_cache


ROOT = Path(__file__).resolve().parents[1]


def _assert_exact(actual, expected):
    if isinstance(actual, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_exact(a, b)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_public_import_and_execution_never_import_private_module():
    script = r'''
import importlib.abc
import json
import sys
import torch

sys.path.insert(0, __WALLX_SOURCE_ROOT__)
sys.path.insert(0, __BUNDLED_UTILS_ROOT__)

class RejectPrivateModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "xcompute" or fullname.startswith("xcompute."):
            raise AssertionError("public operators attempted a private import")
        return None

sys.meta_path.insert(0, RejectPrivateModules())
sys.modules.pop("xcompute", None)
from wall_x.model.core.ops import rmsnorm, rope
from wall_x.model.vap.runtime.rope import apply_rope_4d

x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_(True)
w = torch.ones(4, requires_grad=True)
rmsnorm(x, w).sum().backward()
q = torch.randn(1, 3, 2, 8, requires_grad=True)
k = torch.randn_like(q, requires_grad=True)
positions = torch.zeros(1, 3, 4)
q_out, k_out = apply_rope_4d(q, k, positions, axes_dim=(2, 2, 2, 2))
(q_out.sum() + k_out.sum()).backward()
cos = torch.randn(1, 3, 4)
sin = torch.randn(1, 3, 4)
rope(q, k, cos, sin)
assert rmsnorm.backend == "pytorch"
assert rmsnorm.available_backends() == ["pytorch"]
assert q.grad is not None and k.grad is not None
print(json.dumps({"status": "PASS", "private_module_imported": False}))
'''
    script = script.replace("__WALLX_SOURCE_ROOT__", repr(str(ROOT))).replace(
        "__BUNDLED_UTILS_ROOT__", repr(str(ROOT / "third_party/x2robot_utils/python"))
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": ""},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["private_module_imported"] is False


@pytest.mark.parametrize("interleave", [False, True])
def test_rope_forward_backward_and_partial_rotation(interleave):
    torch.manual_seed(4)
    q = torch.randn(2, 3, 2, 8, dtype=torch.float32, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    cos = torch.randn(2, 3, 2, dtype=torch.float32)
    sin = torch.randn_like(cos)

    def reference(x):
        rotated, passthrough = x[..., :4].float(), x[..., 4:]
        if interleave:
            even, odd = rotated[..., ::2], rotated[..., 1::2]
            rotation = torch.stack((-odd, even), dim=-1).flatten(-2)
            c = cos.float().repeat_interleave(2, dim=-1)[:, :, None, :]
            s = sin.float().repeat_interleave(2, dim=-1)[:, :, None, :]
        else:
            rotation = torch.cat((-rotated[..., 2:], rotated[..., :2]), dim=-1)
            c = torch.cat((cos, cos), dim=-1).float()[:, :, None, :]
            s = torch.cat((sin, sin), dim=-1).float()[:, :, None, :]
        return torch.cat(((rotated * c + rotation * s).to(x.dtype), passthrough), dim=-1)

    expected_q, expected_k = reference(q), reference(k)
    before_q, before_k = q.detach().clone(), k.detach().clone()
    actual_q, actual_k = rope(q, k, cos, sin, interleave=interleave)
    _assert_exact(actual_q, expected_q)
    _assert_exact(actual_k, expected_k)
    _assert_exact(q, before_q)
    _assert_exact(k, before_k)
    grad_q, grad_k = torch.randn_like(actual_q), torch.randn_like(actual_k)
    actual_grads = torch.autograd.grad(
        (actual_q * grad_q + actual_k * grad_k).sum(), (q, k)
    )
    # Recompute the rotary linear transform independently in FP32, retaining
    # the original input/output dtype contract for partial rotation.
    def reference_grad(grad, source_dtype):
        rotary, passthrough = grad[..., :4], grad[..., 4:]
        rotary = rotary.float()
        if interleave:
            c = cos.float().repeat_interleave(2, dim=-1)[:, :, None, :]
            s = sin.float().repeat_interleave(2, dim=-1)[:, :, None, :]
            first = rotary * c
            second = passthrough.new_zeros(rotary.shape)
            second[..., ::2] = rotary[..., 1::2] * s[..., 1::2]
            second[..., 1::2] = -rotary[..., ::2] * s[..., ::2]
        else:
            c = torch.cat((cos, cos), dim=-1).float()[:, :, None, :]
            s = torch.cat((sin, sin), dim=-1).float()[:, :, None, :]
            first = rotary * c
            second = torch.cat((rotary[..., 2:] * s[..., 2:], -rotary[..., :2] * s[..., :2]), dim=-1)
        return torch.cat(((first + second).float().to(source_dtype), passthrough), dim=-1)
    expected_grads = (
        reference_grad(grad_q, q.dtype), reference_grad(grad_k, k.dtype)
    )
    _assert_exact(actual_grads, expected_grads)
    full_q, full_k = rope.full(q.detach(), k.detach(), cos, sin, interleave=interleave)
    _assert_exact(full_q, expected_q.detach())
    _assert_exact(full_k, expected_k.detach())
    assert rope.backend == "pytorch"
    assert rope.available_backends() == ["pytorch"]
    with pytest.raises(RuntimeError, match="not available"):
        rope.call_with_backend("cuda_inline", q, k, cos, sin)


def test_packed_rope_preserves_alias_value_and_inference_layout():
    torch.manual_seed(5)
    qkv = torch.randn(2, 16)
    original = qkv.clone()
    cos = torch.randn(2, 2)
    sin = torch.randn(2, 2)
    expected = original.clone()
    q = original[:, :8].reshape(2, 2, 4)
    k = original[:, 8:12].reshape(2, 1, 4)
    expected_q, expected_k = rope(q, k, cos, sin)
    expected[:, :8] = expected_q.reshape(2, 8)
    expected[:, 8:12] = expected_k.reshape(2, 4)
    actual = rope.pack(qkv, 2, 1, cos, sin)
    assert actual is qkv
    assert actual.data_ptr() == qkv.data_ptr()
    _assert_exact(actual, expected)
    _assert_exact(actual[:, 12:], original[:, 12:])
    # Packed Q/K writes are an inference primitive. Differentiable training
    # uses the ordinary RoPE/VAP paths, which do not mutate their inputs.
    grad_q = qkv.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="leaf Variable"):
        rope.pack(grad_q, 2, 1, cos, sin)


def test_mrope_reference_forward_backward():
    q = torch.randn(1, 2, 1, 8, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    cos = torch.randn(3, 1, 2, 4)
    sin = torch.randn_like(cos)
    q_out, k_out = m_rope(q, k, cos, sin, [2, 1, 1])
    sections = [2, 1, 1]
    def select_channels(values):
        split = torch.cat((values, values), dim=-1).split(sections + sections, dim=-1)
        return torch.cat([chunk[index % 3] for index, chunk in enumerate(split)], dim=-1)
    c = select_channels(cos)
    s = select_channels(sin)
    def reference(x):
        x = x.float()
        return (x * c[:, :, None, :] + torch.cat((-x[..., 4:], x[..., :4]), dim=-1) * s[:, :, None, :]).to(q.dtype)
    _assert_exact(q_out, reference(q))
    _assert_exact(k_out, reference(k))
    (q_out.square().mean() + k_out.square().mean()).backward()
    assert q.grad is not None and k.grad is not None


@pytest.mark.parametrize("zero_centered", [False, True])
def test_rmsnorm_reference_forward_backward_and_dtype(zero_centered):
    x = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(4, dtype=torch.float32, requires_grad=True)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    scale = weight + 1 if zero_centered else weight
    expected = scale * normalized
    actual = rmsnorm(x, weight, zero_centered=zero_centered)
    _assert_exact(actual, expected)
    actual.sum().backward()
    expected_grad_x, expected_grad_w = torch.autograd.grad(
        expected.sum(), (x, weight), retain_graph=True
    )
    _assert_exact(x.grad, expected_grad_x)
    _assert_exact(weight.grad, expected_grad_w)
    with torch.no_grad():
        bf16 = rmsnorm(x.bfloat16(), weight.bfloat16())
    assert bf16.dtype == torch.bfloat16
    residual = torch.randn_like(x, requires_grad=True)
    total, normed = add_rmsnorm(residual, x, weight)
    _assert_exact(total, residual + x)
    _assert_exact(normed, weight * (total.float() * torch.rsqrt(total.float().square().mean(-1, keepdim=True) + 1e-6)))
    (total.sum() + normed.sum()).backward()
    assert residual.grad is not None
    assert layernorm.backend == "pytorch"


def test_vap_rope_matches_explicit_axis_math_and_cache():
    axes = (2, 2, 2, 2)
    q = torch.randn(2, 3, 2, 8, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    positions = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 7
    cos, sin = [], []
    for axis, width in enumerate(axes):
        base = torch.arange(0, width, 2, dtype=torch.float32)
        phase = positions[..., axis:axis + 1] * (10000.0 ** (-base / width))
        cos.append(phase.cos())
        sin.append(phase.sin())
    cos, sin = torch.cat(cos, dim=-1), torch.cat(sin, dim=-1)

    def reference(x):
        output = []
        for axis, width in enumerate(axes):
            first, second = x[..., 2 * axis], x[..., 2 * axis + 1]
            c = cos[..., axis][:, :, None]
            s = sin[..., axis][:, :, None]
            output.extend((first * c - second * s, second * c + first * s))
        return torch.stack(output, dim=-1)

    expected_q, expected_k = reference(q), reference(k)
    original_q, original_k = q.detach().clone(), k.detach().clone()
    actual_q, actual_k = apply_rope_4d(q, k, positions, axes_dim=axes)
    _assert_exact(actual_q, expected_q)
    _assert_exact(actual_k, expected_k)
    _assert_exact(q, original_q)
    _assert_exact(k, original_k)
    cached_q, cached_k = apply_rope_4d(
        q, k, positions, axes_dim=axes,
        phase_cache=build_rope_4d_cache(
            positions, head_dim=8, axes_dim=axes, dtype=torch.float32
        ),
    )
    _assert_exact(cached_q, actual_q)
    _assert_exact(cached_k, actual_k)
    (actual_q.square().mean() + actual_k.square().mean()).backward()
    assert q.grad is not None and k.grad is not None
    assert not actual_q._base is q


def _qkv_inputs():
    torch.manual_seed(9)
    b, s, h, hkv, d = 2, 5, 2, 1, 3
    width = (2 * h + 2 * hkv) * d
    return (
        torch.randn(b, s, width, requires_grad=True),
        torch.randn(b, s, width, requires_grad=True),
        torch.tensor([1, 2]), torch.tensor([3, 4]), torch.tensor([0, 2, 4]),
        torch.randn(d, requires_grad=True), torch.randn(d, requires_grad=True),
        torch.randn(d, requires_grad=True), torch.randn(d, requires_grad=True),
        h, hkv, d, 1e-6,
    )


def test_qkv_norm_replace_reference_and_gradient():
    t, a, starts, ends, offsets, qw, kw, aqw, akw, h, hkv, d, eps = _qkv_inputs()
    t_before, a_before = t.detach().clone(), a.detach().clone()
    outputs = qkv_norm_replace(t, a, starts, ends, offsets, qw, kw, aqw, akw, h, hkv, d, eps)
    empty = qkv_norm_replace(
        t, a, starts, starts, torch.tensor([0, 0, 0]), qw, kw, aqw, akw, h, hkv, d, eps
    )
    for actual, base in zip(outputs, empty):
        _assert_exact(actual[0, :1], base[0, :1])
        assert not torch.equal(actual[0, 1:3], base[0, 1:3])
    _assert_exact(t, t_before)
    _assert_exact(a, a_before)
    assert outputs[0].shape == (2, 5, h, d)
    assert outputs[1].shape == (2, 5, hkv, d)
    assert outputs[3].shape == (2, 5, h * d)
    sum(output.sum() for output in outputs).backward()
    assert t.grad is not None and a.grad is not None
    assert not qkv_norm_replace_available(t)


def test_gated_delta_public_pack_and_gate_semantics():
    module = SimpleNamespace(
        key_dim=4, value_dim=6, head_k_dim=2, head_v_dim=3,
        num_k_heads=2, num_v_heads=2,
        A_log=torch.tensor([0.1, 0.2]), dt_bias=torch.tensor([0.3, 0.4]),
    )
    mixed = torch.randn(2, 14, 5, requires_grad=True)
    b, a = torch.randn(2, 5, 2), torch.randn(2, 5, 2)
    q, k, v = pack_gated_delta_qkv(module, mixed, 2, 5)
    _assert_exact(q, mixed.transpose(1, 2)[..., :4].reshape(2, 5, 2, 2))
    _assert_exact(k, mixed.transpose(1, 2)[..., 4:8].reshape(2, 5, 2, 2))
    _assert_exact(v, mixed.transpose(1, 2)[..., 8:].reshape(2, 5, 2, 3))
    q2, k2, v2, beta, g, normalize_downstream = preprocess_gated_delta_inputs(
        module, mixed, b, a, 2, 5
    )
    _assert_exact(q2, q)
    _assert_exact(k2, k)
    _assert_exact(v2, v)
    _assert_exact(beta, b.sigmoid())
    _assert_exact(g, -module.A_log.exp() * F.softplus(a + module.dt_bias))
    assert normalize_downstream is True
    assert not gated_delta_pack_available(mixed)
    assert not gated_delta_preprocess_available(mixed)
    (q.sum() + k.sum() + v.sum()).backward()
    assert mixed.grad is not None


def test_attention_mask_and_position_public_references():
    token_types = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])
    flash = update_joint_attention_flash_mask(None, token_types, None)
    expected = torch.tensor([[[4, 0], [4, 1], [4, 2], [4, 2]]], dtype=torch.int32)
    _assert_exact(flash, expected.unsqueeze(0).expand(2, -1, -1, -1))
    dense = update_joint_attention_mask_2d(
        torch.zeros(2, 4, dtype=torch.float32), token_types, None
    )
    expected_dense = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.bfloat16)
    _assert_exact(dense[0], expected_dense)
    original = torch.arange(4).view(1, 1, 4).expand(3, 2, 4).contiguous()
    positions = original.clone()
    updated = update_position_ids(
        positions, token_types, {"rtc_pinned": torch.tensor([[False, False, True, False]] * 2), "rtc_rope_gap": 7}
    )
    _assert_exact(positions, original)
    _assert_exact(updated[:, :, 3], original[:, :, 3] + 7)
    _assert_exact(updated[:, :, :3], original[:, :, :3])
