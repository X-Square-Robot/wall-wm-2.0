"""Optional FA4 inference adapter preserving MoT's visibility and score scale.

FA4 computes exact softmax attention, but its floating-point reduction differs
from SDPA. The dependency is imported only when the runtime requests this backend.
"""
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

from packaging.version import Version

# Older FA4's dedicated D=256 kernel rejects score_mod, which the action path
# needs to retain the selected precision behavior. Check before loading CuTe.
for _package, _minimum in (("flash-attn-4", "4.0.0b38"),
                           ("nvidia-cutlass-dsl", "4.8.1"),
                           ("apache-tvm-ffi", "0.1.15.post2"),
                           ("quack-kernels", "0.6.5")):
    try:
        _installed = version(_package)
    except PackageNotFoundError as exc:
        raise ImportError(f"MoT FA4 requires {_package}>={_minimum}") from exc
    if Version(_installed) < Version(_minimum):
        raise ImportError(f"MoT FA4 requires {_package}>={_minimum}; found {_installed}. "
                          "Install the 'fa4' extra.")

import cutlass  # noqa: E402 - validate the optional dependency before loading it
import cutlass.cute as cute  # noqa: E402
import torch  # noqa: E402
from flash_attn.cute import flash_attn_func  # noqa: E402

from .inference_attention import SDPAAttention  # noqa: E402


@cute.jit
def _scaled_scores(score, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    # score_mod receives FP32 scores after softmax_scale multiplication. Keeping
    # that operation separate from log2 conversion reduced full-model SDPA drift.
    return score


@cute.jit
def _fully_visible_scores(score, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    return score


# Retain the masked kernel's scalar score transformation after removing the
# auxiliary mask loads. Scale multiplication remains separate from log2.
_fully_visible_scores.__vec_size__ = 1


@cute.jit
def _visibility(batch, head, query, key, seqlen, aux):
    mask = aux[0]
    result = cute.make_rmem_tensor(key.shape, dtype=cutlass.Boolean)
    for j in cutlass.range_constexpr(cute.size(key.shape)):
        # FA4 also visits padded tile positions; never read outside the mask.
        qi = cutlass.min(query[j], mask.shape[2] - 1)
        ki = cutlass.min(key[j], mask.shape[3] - 1)
        result[j] = mask[batch[j] % mask.shape[0], head[j] % mask.shape[1], qi, ki] != 0
    return result.load()


@lru_cache(maxsize=64)
def _video_visibility(rule):
    mode, first_valid, history_tokens, tokens_per_frame = rule

    @cute.jit
    def visibility(batch, head, query, key, seqlen, aux):
        if cutlass.const_expr(mode == "history"):
            valid = ((key >= first_valid)
                     & (query // tokens_per_frame >= key // tokens_per_frame))
            invalid_self = (query < first_valid) & (query == key)
            return valid | invalid_self
        else:
            history = (key >= first_valid) & (key < history_tokens)
            plan = ((key >= history_tokens)
                    & ((query >= tokens_per_frame) | (key < history_tokens + tokens_per_frame)))
            return history | plan

    return visibility


class FlashAttention4(SDPAAttention):
    name = "fa4"

    def __init__(self):
        self.calls = 0
        self.fallbacks = 0
        self.video_rule_calls = 0

    @staticmethod
    @lru_cache(maxsize=16)
    @torch.no_grad()
    def supported_on(device):
        """Check the video mask and action score modifiers on the current installation."""
        with torch.cuda.device(device):
            for dim in (128, 256):
                q = torch.zeros((1, 4, 32, dim), device=device, dtype=torch.bfloat16)
                mask = torch.ones((1, 1, 32, 32), device=device, dtype=torch.bool) if dim == 128 else None
                result = FlashAttention4().packed(q, q, torch.ones_like(q), mask=mask,
                                                  fully_visible=mask is None)
                if not torch.equal(result, torch.ones_like(q)):
                    return False
        return True

    def packed(self, q, k, v, *, mask=None, scale=None, mask_rule=None, fully_visible=False):
        """BHSD layout, including the action direct-sum D=256 representation."""
        supported = (
            q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.dtype == k.dtype == v.dtype
            and q.shape[-1] == k.shape[-1] == v.shape[-1]
            and (q.shape[-1] <= 128 or q.shape[-1] == 256)
            and q.shape[-1] % 8 == 0
            and (mask is None or mask.dtype == torch.bool)
        )
        if not supported:
            self.fallbacks += 1
            return super().packed(q, k, v, mask=mask, scale=scale)
        if mask is not None:
            while mask.ndim < 4:
                mask = mask.unsqueeze(0)
            if (mask.shape[-2:] != (q.shape[-2], k.shape[-2])
                    or mask.shape[0] not in (1, q.shape[0])
                    or mask.shape[1] not in (1, q.shape[1])):
                raise ValueError("FA4 mask must match query/key lengths and broadcast over batch/heads")
        self.calls += 1
        rule = mask_rule if mask is not None and not fully_visible else None
        if rule is not None:
            self.video_rule_calls += 1
        out = flash_attn_func(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            softmax_scale=scale, num_splits=1,
            score_mod=_fully_visible_scores if fully_visible else _scaled_scores,
            mask_mod=(_video_visibility(rule) if rule is not None else
                      _visibility if mask is not None and not fully_visible else None),
            aux_tensors=[mask.view(torch.uint8)]
                if mask is not None and rule is None and not fully_visible else None)
        if isinstance(out, tuple):
            out = out[0]
        return out.transpose(1, 2)
