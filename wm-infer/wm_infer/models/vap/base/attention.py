"""Native joint attention for physically separate Video and Action experts."""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Sequence

import torch
import torch.nn as nn

from .initialization import copy_linear, copy_norm
from .kv_cache import VAPAttentionKVCache
from .layout import AttentionLayout
from .rope import RoPE4DPhaseCache, apply_rope_4d


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        normalized = x.float() * torch.rsqrt(
            x.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(dtype=dtype) * self.weight


@lru_cache(maxsize=1)
def _compiled_flex_attention():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(
        flex_attention,
        dynamic=False,
        mode="max-autotune-no-cudagraphs",
    )


def _flex_kernel_options() -> dict[str, int] | None:
    """Use a lower-resource forward kernel only for explicit serving runs.

    Prefix Memory slightly lengthens the joint sequence.  PyTorch 2.12's
    default autotune candidate can exceed the per-block hardware resource
    limit even though device memory is ample.  Smaller tiles and one pipeline
    stage preserve the same attention equation while avoiding that compile-time
    resource failure.  Training and ordinary inference remain unchanged.
    """

    enabled = os.environ.get("VAP_FLEX_ATTENTION_LOW_RESOURCE", "").strip().lower()
    if enabled in {"", "0", "false", "no", "off"}:
        return None
    if enabled not in {"1", "true", "yes", "on"}:
        raise ValueError(
            "VAP_FLEX_ATTENTION_LOW_RESOURCE must be a boolean, "
            f"got {enabled!r}"
        )
    return {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}


class VAPJointAttention(nn.Module):
    """Joint SDPA with expert-specific projections and an I-A-V-A-V mask.

    Inputs use physical expert storage: video ``[B,Sv,Dv]`` and action
    ``[B,Sa,Da]``. Q/K/V are packed into logical ``I,A0,V0,A1,V1`` order only
    for attention, then unpacked before the expert-specific output projections.
    """

    def __init__(
        self,
        *,
        video_dim: int,
        action_dim: int,
        num_heads: int,
        head_dim: int,
        rope_axes_dim: Sequence[int],
        dropout: float = 0.0,
        eps: float = 1e-6,
        attention_backend: str = "sdpa",
        wan_attention: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.video_dim = video_dim
        self.action_dim = action_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.joint_dim = num_heads * head_dim
        self.rope_axes_dim = tuple(rope_axes_dim)
        self.dropout = dropout
        if attention_backend not in {"sdpa", "flex_attention"}:
            raise ValueError(f"unsupported attention_backend={attention_backend!r}")
        if attention_backend == "flex_attention" and dropout:
            raise ValueError("flex_attention VAP path requires dropout=0")
        self.attention_backend = attention_backend

        if wan_attention is None:
            self.video_q = nn.Linear(video_dim, self.joint_dim)
            self.video_k = nn.Linear(video_dim, self.joint_dim)
            self.video_v = nn.Linear(video_dim, self.joint_dim)
            self.video_o = nn.Linear(self.joint_dim, video_dim)
            self.video_norm_q = RMSNorm(self.joint_dim, eps=eps)
            self.video_norm_k = RMSNorm(self.joint_dim, eps=eps)
        else:
            self.video_q = wan_attention.q
            self.video_k = wan_attention.k
            self.video_v = wan_attention.v
            self.video_o = wan_attention.o
            self.video_norm_q = wan_attention.norm_q
            self.video_norm_k = wan_attention.norm_k
        self.action_q = nn.Linear(action_dim, self.joint_dim)
        self.action_k = nn.Linear(action_dim, self.joint_dim)
        self.action_v = nn.Linear(action_dim, self.joint_dim)
        self.action_o = nn.Linear(self.joint_dim, action_dim)

        self.action_norm_q = RMSNorm(self.joint_dim, eps=eps)
        self.action_norm_k = RMSNorm(self.joint_dim, eps=eps)
        if wan_attention is not None:
            self.initialize_action_from_wan_attention(wan_attention)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim))

    def _check_inputs(
        self,
        video: torch.Tensor,
        action: torch.Tensor,
        video_position_ids: torch.Tensor,
        action_position_ids: torch.Tensor,
        layout: AttentionLayout,
    ) -> None:
        if video.ndim != 3 or video.shape[-1] != self.video_dim:
            raise ValueError(
                f"video must be [B,Sv,{self.video_dim}], got {video.shape}"
            )
        if action.ndim != 3 or action.shape[-1] != self.action_dim:
            raise ValueError(
                f"action must be [B,Sa,{self.action_dim}], got {action.shape}"
            )
        if video.shape[0] != action.shape[0]:
            raise ValueError("video and action batch sizes must match")
        if video.shape[1] != layout.num_video_tokens:
            raise ValueError("video sequence does not match InterleaveLayout")
        if action.shape[1] != layout.num_action_tokens:
            raise ValueError("action sequence does not match InterleaveLayout")
        expected_video_pos = (video.shape[0], video.shape[1], 4)
        expected_action_pos = (action.shape[0], action.shape[1], 4)
        if tuple(video_position_ids.shape) != expected_video_pos:
            raise ValueError(
                f"video_position_ids must be {expected_video_pos}, "
                f"got {tuple(video_position_ids.shape)}"
            )
        if tuple(action_position_ids.shape) != expected_action_pos:
            raise ValueError(
                f"action_position_ids must be {expected_action_pos}, "
                f"got {tuple(action_position_ids.shape)}"
            )

    @torch.no_grad()
    def initialize_from_wan_attention(self, wan_attention: nn.Module) -> None:
        """Copy video weights exactly and resize them into the action expert."""

        mapping = (("q", "q"), ("k", "k"), ("v", "v"), ("o", "o"))
        for ours, source in mapping:
            src = getattr(wan_attention, source)
            copy_linear(getattr(self, f"video_{ours}"), src, allow_resize=False)
            copy_linear(getattr(self, f"action_{ours}"), src, allow_resize=True)
        copy_norm(self.video_norm_q, wan_attention.norm_q, allow_resize=False)
        copy_norm(self.video_norm_k, wan_attention.norm_k, allow_resize=False)
        copy_norm(self.action_norm_q, wan_attention.norm_q, allow_resize=True)
        copy_norm(self.action_norm_k, wan_attention.norm_k, allow_resize=True)

    @torch.no_grad()
    def initialize_action_from_wan_attention(self, wan_attention: nn.Module) -> None:
        for ours, source in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "o")):
            copy_linear(
                getattr(self, f"action_{ours}"),
                getattr(wan_attention, source),
                allow_resize=True,
            )
        copy_norm(self.action_norm_q, wan_attention.norm_q, allow_resize=True)
        copy_norm(self.action_norm_k, wan_attention.norm_k, allow_resize=True)


class VAPTextCrossAttention(nn.Module):
    """Minimal T5-conditioning path shared by both native experts.

    This is not a VLM planner. It preserves Wan's existing text context as an
    always-visible condition, with separate query/output projections for Video
    and Action and shared context K/V projections.
    """

    def __init__(
        self,
        *,
        video_dim: int,
        action_dim: int,
        context_dim: int,
        num_heads: int,
        head_dim: int,
        rope_axes_dim: Sequence[int],
        eps: float = 1e-6,
        wan_attention: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.video_dim = video_dim
        self.action_dim = action_dim
        self.context_dim = context_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.joint_dim = num_heads * head_dim
        self.rope_axes_dim = tuple(rope_axes_dim)
        self.video_q = (
            nn.Linear(video_dim, self.joint_dim)
            if wan_attention is None
            else wan_attention.q
        )
        self.action_q = nn.Linear(action_dim, self.joint_dim)
        self.context_k = (
            nn.Linear(context_dim, self.joint_dim)
            if wan_attention is None
            else wan_attention.k
        )
        self.context_v = (
            nn.Linear(context_dim, self.joint_dim)
            if wan_attention is None
            else wan_attention.v
        )
        self.video_o = (
            nn.Linear(self.joint_dim, video_dim)
            if wan_attention is None
            else wan_attention.o
        )
        self.action_o = nn.Linear(self.joint_dim, action_dim)
        self.video_norm_q = (
            RMSNorm(self.joint_dim, eps=eps)
            if wan_attention is None
            else wan_attention.norm_q
        )
        self.action_norm_q = RMSNorm(self.joint_dim, eps=eps)
        self.context_norm_k = (
            RMSNorm(self.joint_dim, eps=eps)
            if wan_attention is None
            else wan_attention.norm_k
        )
        if wan_attention is not None:
            self.initialize_action_from_wan_cross_attention(wan_attention)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim))

    def project_context_kv(
        self,
        context: torch.Tensor,
        *,
        text_position_ids: torch.Tensor,
        text_rope_cache: RoPE4DPhaseCache | None = None,
    ) -> VAPAttentionKVCache:
        if context.ndim != 3 or context.shape[-1] != self.context_dim:
            raise ValueError(
                f"context must be [B,L,{self.context_dim}], got {context.shape}"
            )
        if tuple(text_position_ids.shape) != (*context.shape[:2], 4):
            raise ValueError("text_position_ids must be [B,L,4]")
        key = self._heads(self.context_norm_k(self.context_k(context)))
        value = self._heads(self.context_v(context))
        key = apply_rope_4d(
            key,
            key,
            text_position_ids,
            axes_dim=self.rope_axes_dim,
            phase_cache=text_rope_cache,
        )[0]
        return VAPAttentionKVCache(
            key=key.transpose(1, 2),
            value=value.transpose(1, 2),
        )

    @torch.no_grad()
    def initialize_from_wan_cross_attention(self, wan_attention: nn.Module) -> None:
        copy_linear(self.video_q, wan_attention.q, allow_resize=False)
        copy_linear(self.action_q, wan_attention.q, allow_resize=True)
        copy_linear(self.context_k, wan_attention.k, allow_resize=False)
        copy_linear(self.context_v, wan_attention.v, allow_resize=False)
        copy_linear(self.video_o, wan_attention.o, allow_resize=False)
        copy_linear(self.action_o, wan_attention.o, allow_resize=True)
        copy_norm(self.video_norm_q, wan_attention.norm_q, allow_resize=False)
        copy_norm(self.action_norm_q, wan_attention.norm_q, allow_resize=True)
        copy_norm(self.context_norm_k, wan_attention.norm_k, allow_resize=False)

    @torch.no_grad()
    def initialize_action_from_wan_cross_attention(
        self, wan_attention: nn.Module
    ) -> None:
        copy_linear(self.action_q, wan_attention.q, allow_resize=True)
        copy_linear(self.action_o, wan_attention.o, allow_resize=True)
        copy_norm(self.action_norm_q, wan_attention.norm_q, allow_resize=True)


__all__ = ["RMSNorm", "VAPJointAttention", "VAPTextCrossAttention"]
