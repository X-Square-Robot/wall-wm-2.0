"""Manual Triton residual + LayerNorm + AdaLN fusion (no torch.compile)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward_kernel(
    x, gate, value, shift, scale, out_x, out_norm, normalized, rstd,
    n, seq, gs_b, gs_s, ss_b, ss_s, cs_b, cs_s,
    d: tl.constexpr, eps: tl.constexpr, MODE: tl.constexpr,
    SHARED: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < d
    batch, step = row // seq, row % seq
    g_off = (0 if SHARED else batch * gs_b + step * gs_s) + cols
    sh_off = (0 if SHARED else batch * ss_b + step * ss_s) + cols
    sc_off = (0 if SHARED else batch * cs_b + step * cs_s) + cols
    xv = tl.load(x + row * d + cols, mask=mask).to(tl.float32)
    gv = 1.0 if MODE == 1 else tl.load(gate + g_off, mask=mask).to(tl.float32)
    vv = tl.load(value + row * d + cols, mask=mask).to(tl.float32)
    x_new = xv + gv * vv
    x_new = x_new.to(out_x.dtype.element_ty).to(tl.float32)
    mean = tl.sum(x_new, axis=0) / d
    centered = tl.where(mask, x_new - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / d
    rs = tl.rsqrt(var + eps)
    y = centered * rs
    if MODE > 0:
        sv = tl.load(scale + sc_off, mask=mask).to(tl.float32)
        sh = tl.load(shift + sh_off, mask=mask).to(tl.float32)
        out = y * (1.0 + sv) + sh
    else:
        out = y
    tl.store(out_x + row * d + cols, x_new, mask=mask)
    tl.store(out_norm + row * d + cols, out, mask=mask)
    tl.store(normalized + row * d + cols, y, mask=mask)
    tl.store(rstd + row, rs)


@triton.jit
def _backward_kernel(
    grad_x, grad_norm, gate, value, shift, scale, normalized, rstd,
    dx, dgate, dvalue, dshift, dscale,
    n, seq, gs_b, gs_s, ss_b, ss_s, cs_b, cs_s,
    d: tl.constexpr, MODE: tl.constexpr, SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < d
    batch, step = row // seq, row % seq
    g_off = (0 if SHARED else batch * gs_b + step * gs_s) + cols
    sh_off = (0 if SHARED else batch * ss_b + step * ss_s) + cols
    sc_off = (0 if SHARED else batch * cs_b + step * cs_s) + cols
    gx = tl.load(grad_x + row * d + cols, mask=mask).to(tl.float32)
    gn = tl.load(grad_norm + row * d + cols, mask=mask).to(tl.float32)
    y = tl.load(normalized + row * d + cols, mask=mask).to(tl.float32)
    rs = tl.load(rstd + row)
    if MODE > 0:
        sv = tl.load(scale + sc_off, mask=mask).to(tl.float32)
        dn = gn * (1.0 + sv)
        if SHARED:
            tl.atomic_add(dshift + cols, gn, mask=mask)
            tl.atomic_add(dscale + cols, gn * y, mask=mask)
        else:
            tl.store(dshift + row * d + cols, gn, mask=mask)
            tl.store(dscale + row * d + cols, gn * y, mask=mask)
    else:
        dn = gn
    mean_dn = tl.sum(dn, axis=0) / d
    mean_dn_y = tl.sum(dn * y, axis=0) / d
    dx_new = gx + rs * (dn - mean_dn - y * mean_dn_y)
    tl.store(dx + row * d + cols, dx_new, mask=mask)
    gv = 1.0 if MODE == 1 else tl.load(gate + g_off, mask=mask).to(tl.float32)
    vv = tl.load(value + row * d + cols, mask=mask).to(tl.float32)
    tl.store(dvalue + row * d + cols, dx_new * gv, mask=mask)
    if MODE != 1:
        if SHARED:
            tl.atomic_add(dgate + cols, dx_new * vv, mask=mask)
        else:
            tl.store(dgate + row * d + cols, dx_new * vv, mask=mask)


def _broadcast_grad(grad, shared, dtype):
    if shared:
        return torch.zeros(grad.shape[0], 1, grad.shape[-1], device=grad.device, dtype=torch.float32)
    return torch.empty_like(grad, dtype=dtype)


def _batch_seq_strides(tensor):
    if tensor.ndim < 2:
        return 0, 0
    return tensor.stride(0), tensor.stride(1)


class _ResidualNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, value, shift, scale, eps, mode):
        d = x.shape[-1]
        shared = shift.shape[1] == 1 if mode == 1 else gate.shape[1] == 1
        out_x = torch.empty_like(x)
        out_norm = torch.empty_like(x)
        normalized = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        rstd = torch.empty(x.shape[:-1], device=x.device, dtype=torch.float32)
        _forward_kernel[(x.numel() // d,)](
            x, gate, value, shift, scale, out_x, out_norm, normalized, rstd,
            x.numel(), x.shape[1],
            *_batch_seq_strides(gate),
            *_batch_seq_strides(shift),
            *_batch_seq_strides(scale),
            d, eps=eps, MODE=mode, SHARED=shared,
            BLOCK=triton.next_power_of_2(d), num_warps=8,
        )
        ctx.save_for_backward(gate, value, shift, scale, normalized, rstd)
        ctx.mode, ctx.shared, ctx.eps = mode, shared, eps
        return out_x, out_norm

    @staticmethod
    def backward(ctx, grad_x, grad_norm):
        gate, value, shift, scale, normalized, rstd = ctx.saved_tensors
        mode, shared = ctx.mode, ctx.shared
        d = grad_x.shape[-1]
        dx = torch.empty_like(grad_x)
        dvalue = torch.empty_like(grad_x)
        dgate = _broadcast_grad(gate, shared, gate.dtype) if mode != 1 else gate
        dshift = _broadcast_grad(shift, shared, shift.dtype) if mode > 0 else shift
        dscale = _broadcast_grad(scale, shared, scale.dtype) if mode > 0 else scale
        _backward_kernel[(grad_x.numel() // d,)](
            grad_x, grad_norm, gate, value, shift, scale, normalized, rstd,
            dx, dgate, dvalue, dshift, dscale,
            grad_x.numel(), grad_x.shape[1],
            *_batch_seq_strides(gate),
            *_batch_seq_strides(shift),
            *_batch_seq_strides(scale),
            d, MODE=mode, SHARED=shared,
            BLOCK=triton.next_power_of_2(d), num_warps=8,
        )
        if mode == 0:
            return dx, dgate.to(gate.dtype), dvalue, None, None, None, None
        if mode == 1:
            return dx, None, dvalue, dshift.to(shift.dtype), dscale.to(scale.dtype), None, None
        return dx, dgate.to(gate.dtype), dvalue, dshift.to(shift.dtype), dscale.to(scale.dtype), None, None


def _cpu_impl(x, gate, value, norm, shift, scale, mode):
    x_new = (x.float() + (1.0 if mode == 1 else gate) * value.float()).to(x.dtype)
    normalized = torch.nn.functional.layer_norm(x_new.float(), norm.normalized_shape, eps=norm.eps)
    out = normalized if mode == 0 else normalized * (1 + scale) + shift
    return x_new.to(x.dtype), out.to(x.dtype)


def gated_residual_layer_norm(x, gate, value, norm):
    if not x.is_cuda:
        return _cpu_impl(x, gate, value, norm, None, None, 0)
    empty = torch.empty(0, device=x.device)
    return _ResidualNormFunction.apply(x, gate, value, empty, empty, norm.eps, 0)


def residual_modulated_norm(x, value, norm, shift, scale):
    if not x.is_cuda:
        return _cpu_impl(x, None, value, norm, shift, scale, 1)
    empty = torch.empty(0, device=x.device)
    return _ResidualNormFunction.apply(x, empty, value, shift, scale, norm.eps, 1)


def gated_residual_modulated_norm(x, gate, value, norm, shift, scale):
    if not x.is_cuda:
        return _cpu_impl(x, gate, value, norm, shift, scale, 2)
    return _ResidualNormFunction.apply(x, gate, value, shift, scale, norm.eps, 2)
