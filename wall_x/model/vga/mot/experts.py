"""MoT (Mixture-of-Transformers) expert container.

Owns the per-modality towers ('video' / 'action' / optional 'text') and
enforces the geometry invariants joint attention depends on: identical
block count, `num_heads`, and per-head attention width across towers.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, cast

import torch.nn as nn

logger = logging.getLogger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError(
                "`mixtures` must include both 'video' and 'action' experts."
            )

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info(
                "Using gradient checkpointing for mixture attention. This "
                "will save memory but use more computation."
            )

        first_expert = cast(Any, self.mixtures[self.expert_order[0]])
        self.num_layers = len(first_expert.blocks)
        self.num_heads = int(first_expert.num_heads)
        self.attn_head_dim = self._tower_attn_head_dim(first_expert)

        for name in self.expert_order[1:]:
            expert = cast(Any, self.mixtures[name])
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    "All experts must have same number of layers; got "
                    f"{self.num_layers} and {len(expert.blocks)} ({name!r})"
                )
            if int(expert.num_heads) != self.num_heads:
                raise ValueError(
                    "All experts must have same num_heads; got "
                    f"{self.num_heads} and {expert.num_heads} ({name!r})"
                )
            expert_attn_head_dim = self._tower_attn_head_dim(expert)
            if expert_attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; got "
                    f"{self.attn_head_dim} and {expert_attn_head_dim} ({name!r})"
                )

        logger.info(
            f"Initialized MoT with experts: {self.expert_order}, "
            f"num_layers={self.num_layers}"
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(
                f"  Expert '{name}': num_params="
                f"{sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B"
            )

    @staticmethod
    def _tower_attn_head_dim(expert: Any) -> int:
        """Per-head attention width. Prefers a tower's own `attn_head_dim`
        attribute; falls back to its first block's `head_dim` -- the
        decoupled-from-hidden-width knob `wan_dit.DiTBlock` exposes so a
        narrower tower (action/text) can be built with the video tower's
        head_dim (see that class's docstring)."""
        attn_head_dim = getattr(expert, "attn_head_dim", None)
        if attn_head_dim is not None:
            return int(attn_head_dim)
        return int(expert.blocks[0].head_dim)

    @property
    def mot_towers(self) -> Dict[str, nn.Module]:
        """Non-video experts: the FSDP2 layer-group extras that must join
        `pipe.dit.blocks[i]`'s group (`modeling_wan_act.py::_mot_towers`
        reads `pipe.mot_towers`, which pipe wiring sets from this). 'video'
        is already `pipe.dit` itself and is never duplicated here."""
        return {
            name: self.mixtures[name] for name in self.expert_order if name != "video"
        }


__all__ = ["MoT"]
