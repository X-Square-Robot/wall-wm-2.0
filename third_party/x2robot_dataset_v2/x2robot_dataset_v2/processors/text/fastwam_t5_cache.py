"""FastWAM T5 cache text processor.

Resolves the per-episode instruction via the standard instruction-loading
mixin, formats it with FastWAM's prompt template, and looks up the cached
T5 embedding produced by ``scripts/precompute_text_embeds.py``.

Injects into the sample dict:

- ``instruction_text``: str
- ``context``: torch.Tensor [context_len, D]
- ``context_mask``: torch.Tensor [context_len] (bool)

This keeps FastWAM's ``load_text_encoder: false`` behavior — the T5 encoder
is never instantiated inside the dataloader.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any, Dict, List, Optional

import torch

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import (
    BaseTextProcessor,
    _InstructionLoaderMixin,
    register_text_processor,
)


DEFAULT_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view executing the following "
    "instruction: {task}"
)


@register_text_processor("fastwam_t5_cache")
class FastWAMT5CacheTextProcessor(BaseTextProcessor, _InstructionLoaderMixin):
    """Lookup FastWAM's precomputed T5 embedding by SHA256(prompt).

    Parameters
    ----------
    cache_dir :
        Directory containing ``{sha256}.t5_len{context_len}.{enc_id}.pt`` files.
    prompt_template :
        Python format string with a single ``{task}`` placeholder.
    context_len :
        Expected T5 sequence length; must match the cache filename suffix and
        ``context.shape[0]`` inside the .pt file.
    enc_id :
        Encoder identifier baked into the cache filename (default
        ``wan22ti2v5b``, matching ``scripts/precompute_text_embeds.py``).
    instruction_path :
        Optional list of instruction file path templates passed through to
        ``_InstructionLoaderMixin``. Supports ``{robot_id}``, ``{topic_id}``,
        ``{topic_path}`` substitutions.
    zero_non_mask_positions :
        If True (default), zero out ``context`` positions where ``mask`` is
        False and then set ``mask`` to all-ones, matching the behavior of
        ``RobotVideoDataset._get_cached_text_context``.
    """

    def __init__(
        self,
        cache_dir: str,
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        context_len: int = 128,
        enc_id: str = "wan22ti2v5b",
        instruction_path: Optional[List[str]] = None,
        zero_non_mask_positions: bool = True,
        **_ignored: Any,
    ) -> None:
        # ``X2RobotDataset.from_config`` injects kwargs such as
        # ``action_chunk_size`` into every text processor; we don't use them
        # here (the cache is already sized by ``context_len``), so swallow
        # them to stay forward-compatible with new injections.
        _InstructionLoaderMixin.__init__(self, instruction_path=instruction_path)
        if not cache_dir:
            raise ValueError("cache_dir is required for fastwam_t5_cache text processor.")
        if "{task}" not in prompt_template:
            raise ValueError(
                f"prompt_template must contain '{{task}}' placeholder, got: {prompt_template!r}"
            )
        if int(context_len) <= 0:
            raise ValueError(f"context_len must be positive, got {context_len}")

        self.cache_dir = str(cache_dir)
        self.prompt_template = str(prompt_template)
        self.context_len = int(context_len)
        self.enc_id = str(enc_id)
        self.zero_non_mask_positions = bool(zero_non_mask_positions)

        self._output_keys = frozenset(
            {"instruction_text", "context", "context_mask"}
        )

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        episode = data.get("_episode")
        if episode is None:
            return data

        text_result = self.process(
            episode,
            sample_name=os.path.basename(episode.path),
            frame_idx=data.get("frame_idx", 0),
            rng=data.get("_rng"),
            dataset_name=getattr(episode, "episode_type", None),
            is_train=data.get("_is_train", True),
        )
        data.update(text_result)
        return data

    # ------------------------------------------------------------------
    # Core processing
    # ------------------------------------------------------------------

    def process(
        self,
        episode: Episode,
        sample_name: Optional[str] = None,
        frame_idx: int = 0,
        rng: Optional[random.Random] = None,
        event_caption: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if event_caption:
            instruction = event_caption
        else:
            info = self._get_instruction_info(episode)
            if sample_name and isinstance(info.get(sample_name), dict):
                sample_info = info[sample_name]
                instruction = sample_info.get("instruction", info.get("instruction", ""))
            else:
                instruction = info.get("instruction", "")

        prompt = self.prompt_template.format(task=instruction)
        context, mask = self._load_cache(prompt)

        if self.zero_non_mask_positions:
            context = context.clone()
            context[~mask] = 0.0
            mask = torch.ones_like(mask)

        return {
            "instruction_text": instruction,
            "context": context,
            "context_mask": mask,
        }

    # ------------------------------------------------------------------
    # Cache I/O
    # ------------------------------------------------------------------

    def _cache_path(self, prompt: str) -> str:
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return os.path.join(
            self.cache_dir,
            f"{hashed}.t5_len{self.context_len}.{self.enc_id}.pt",
        )

    def _load_cache(self, prompt: str):
        cache_path = self._cache_path(prompt)
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing T5 embedding cache: {cache_path}. "
                "Run FastWAM's scripts/precompute_text_embeds.py first. "
                f"(prompt was: {prompt!r})"
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        mask = payload["mask"].bool()
        if context.ndim != 2 or context.shape[0] != self.context_len:
            raise ValueError(
                f"Bad cache shape in {cache_path}: context={tuple(context.shape)}, "
                f"expected ({self.context_len}, D)"
            )
        if mask.ndim != 1 or mask.shape[0] != self.context_len:
            raise ValueError(
                f"Bad mask shape in {cache_path}: {tuple(mask.shape)}, expected ({self.context_len},)"
            )
        # Guard against dummy/placeholder caches — a real T5 embedding is
        # never identically zero across all positions. Hitting one silently
        # trains the model against empty text conditioning; fail loudly.
        if not bool(context.any()):
            raise ValueError(
                f"Cached T5 embedding is all zeros: {cache_path}. "
                "This is a dummy/placeholder — rerun scripts/precompute_text_embeds.py. "
                f"(prompt was: {prompt!r})"
            )
        return context, mask


__all__ = ["FastWAMT5CacheTextProcessor", "DEFAULT_PROMPT_TEMPLATE"]
