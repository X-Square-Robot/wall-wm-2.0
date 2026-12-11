"""Explicit inference attention backends, independent of installed auto-dispatchers."""
import logging

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

logger = logging.getLogger(__name__)


def video_mask_rule(mask, *, tokens_per_frame, mode):
    """Recognize batch-one MoT visibility exactly; other masks keep dense attention.

    Only the short validity vector is read back. The complete tensor is checked
    on its device, so holes, custom visibility and nonstandard histories cannot
    silently enter the rule-based kernel.
    """
    if mask is None or mask.dtype != torch.bool or tokens_per_frame <= 0:
        return None
    while mask.ndim < 4:
        mask = mask.unsqueeze(0)
    if mask.ndim != 4 or mask.shape[:2] != (1, 1):
        return None
    queries, keys = mask.shape[-2:]
    if (not queries or not keys or queries % tokens_per_frame
            or keys % tokens_per_frame):
        return None
    if mode == "history":
        if queries != keys:
            return None
        # Invalid tokens also see their own diagonal; it cannot identify validity.
        valid = mask[0, 0, -1, ::tokens_per_frame].tolist()
        history_tokens = 0
    elif mode == "first_frame_causal":
        history_tokens = keys - queries
        if history_tokens < 0:
            return None
        valid = mask[0, 0, 0, :history_tokens:tokens_per_frame].tolist()
    else:
        return None
    first_valid = (valid.index(True) if any(valid) else len(valid)) * tokens_per_frame
    q = torch.arange(queries, device=mask.device)[:, None]
    k = torch.arange(keys, device=mask.device)[None, :]
    if mode == "history":
        expected = (((k >= first_valid) & (q // tokens_per_frame >= k // tokens_per_frame))
                    | ((q < first_valid) & (q == k)))
    else:
        expected = (((k >= first_valid) & (k < history_tokens))
                    | ((k >= history_tokens)
                       & ((q >= tokens_per_frame) | (k < history_tokens + tokens_per_frame))))
    if torch.equal(mask[0, 0], expected):
        return mode, first_valid, history_tokens, tokens_per_frame
    return None


class SDPAAttention:
    name = "sdpa"
    calls = 0
    fallbacks = 0

    def packed(self, q, k, v, *, mask=None, scale=None):
        if q.is_cuda:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                              SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    def __call__(self, q, k, v, num_heads, *, mask=None, **kwargs):
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], num_heads, -1).transpose(1, 2)
        out = self.packed(*map(heads, (q, k, v)), mask=mask, **kwargs)
        return out.transpose(1, 2).reshape(q.shape)


def make_attention(enabled, device):
    if enabled and device.type == "cuda":
        try:
            from .flash_attention4 import FlashAttention4

            if FlashAttention4.supported_on(device):
                return FlashAttention4()
        except torch.OutOfMemoryError:
            raise
        except (ImportError, AssertionError, ValueError, RuntimeError) as exc:
            logger.warning("FlashAttention 4 unavailable; using SDPA: %s", exc)
    return SDPAAttention()
