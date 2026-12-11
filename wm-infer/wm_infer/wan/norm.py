"""Wan RMSNorm with the row reduction and rounding used by VAP and VGA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_norm(X, W, Y, WIDTH: tl.constexpr, EPS: tl.constexpr,
              VECTOR: tl.constexpr, LANES: tl.constexpr):
    row = tl.program_id(0) * WIDTH
    lane = tl.arange(0, LANES)
    squares = tl.full((LANES,), 0., tl.float32)
    for tile in tl.static_range(triton.cdiv(WIDTH, LANES * VECTOR)):
        for component in tl.static_range(VECTOR):
            col = (tile * LANES + lane) * VECTOR + component
            x = tl.load(X + row + col, col < WIDTH, 0).to(tl.float32)
            squares = tl.fma(x, x, squares)

    # Sum inside each 32-lane warp first, then sum the warp totals.
    for offset in tl.static_range(5):
        squares += tl.gather(squares, lane ^ (16 >> offset), 0)
    for offset in tl.static_range(5):
        if (512 >> offset) < LANES:
            squares += tl.gather(squares, lane ^ (512 >> offset), 0)
    inv_width = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [WIDTH + 0.], tl.float32,
        is_pure=True, pack=1,
    )
    scale = tl.rsqrt(tl.fma(squares, inv_width, EPS))
    for tile in tl.static_range(triton.cdiv(WIDTH, LANES * VECTOR)):
        for component in tl.static_range(VECTOR):
            col = (tile * LANES + lane) * VECTOR + component
            x = tl.load(X + row + col, col < WIDTH, 0).to(tl.float32)
            w = tl.load(W + col, col < WIDTH, 0).to(tl.float32)
            tl.store(Y + row + col, (x * w) * scale, col < WIDTH)


def rmsnorm(x, weight, eps):
    width = x.shape[-1]
    if not x.is_cuda or torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        value = x.float()
        return ((value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)) * weight).to(x.dtype)
    x = x.contiguous()
    out = torch.empty_like(x)
    if x.numel():
        vector = 4 if x.dtype == torch.float32 else 2
        lanes = max(32, min(1024, triton.next_power_of_2(triton.cdiv(width, vector))))
        _row_norm[(x.numel() // width,)](
            x, weight.contiguous(), out, width, eps, vector, lanes, enable_fp_fusion=False,
        )
    return out
