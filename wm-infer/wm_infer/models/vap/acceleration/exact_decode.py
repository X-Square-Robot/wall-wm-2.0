"""Compact V2 action decode with cached/fused RoPE only.

Action [B,A,Da] BF16; positions [B,A,4]; post-RoPE prefix K/V plus
active scratch slots. One joint softmax sees valid prefix and active actions.
Norm fusion retains the native mean and cast order. GEMM and attention stay unchanged.
"""
import torch
from torch.nn import functional as F
from wm_infer.models.vap.base.block import VAPBlock, _modulate
from wm_infer.models.vap.base.attention import _compiled_flex_attention, _flex_kernel_options
from .exact_rope import exact_rope


def forward_block(block, action, *, time_mod, cache, key_valid, phase, kernel_options=None,
                  fuse_pointwise=False, fuse_rms=False):
    from .pointwise import modulate as fused_modulate, residual, normalize
    modulate = fused_modulate if fuse_pointwise else _modulate
    ass, ac, ag, afs, afc, afg = VAPBlock._resolve_modulation_parameters(
        block.action_modulation, time_mod, action.shape[1])
    x = modulate(block.action_norm1(action), ass, ac)
    module = block.attention
    q = module._heads(normalize(module.action_norm_q, module.action_q(x), fused=fuse_rms))
    k = module._heads(normalize(module.action_norm_k, module.action_k(x), fused=fuse_rms))
    v = module._heads(module.action_v(x))
    q, k = exact_rope(q, k, phase.cos, phase.sin)
    k, v = cache.update_active(k.transpose(1, 2), v.transpose(1, 2))
    q = q.transpose(1, 2)
    if module.attention_backend == 'flex_attention':
        def score_mod(score, b, h, qi, ki):
            return torch.where(key_valid[b, ki], score, float('-inf'))
        output = _compiled_flex_attention()(
            q, k, v, score_mod=score_mod,
            kernel_options=kernel_options if kernel_options is not None else _flex_kernel_options())
    else:
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_valid[:, None, None, :], dropout_p=0.0)
    attended = module.action_o(output.transpose(1, 2).flatten(2))
    action = residual(action, ag, attended) if fuse_pointwise else action + ag * attended
    branch = block.action_ffn(modulate(block.action_norm2(action), afs, afc))
    return residual(action, afg, branch) if fuse_pointwise else action + afg * branch
