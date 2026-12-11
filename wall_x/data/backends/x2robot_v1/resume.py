"""v1-specific episode-resume logic.

v1 datasets are a streaming "episode pool" that can only be resumed
by remembering where each rank left off. On resume, the checkpoint
directory holds two per-rank pickles (``episode_start_index_rank_{r}.pth``
and ``multimodal_episode_start_index_rank_{r}.pth``); this module
loads those and converts them into the (primary, secondary) pool
offsets that ``VLADynamicRobotDataset`` expects.

v2 and lerobot backends do resume inside their own Sampler, so none
of this logic applies to them — keeping it isolated here lets the
trainer stay backend-agnostic.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict

import torch

logger = logging.getLogger(__name__)


def load_episode_indices(checkpoint_path: str, rank: int) -> Dict[str, Any]:
    """Read the per-rank episode offsets written at checkpoint time.

    Returns a dict with:
    - episode_start_index: primary (action) pool offset for this rank
    - multimodal_episode_start_index: secondary (multimodal) pool offset
    - is_incomplete_epoch: True if either pickle was present (i.e. we
      resumed mid-epoch and should not reshuffle)
    """
    is_incomplete_epoch = False
    episode_start_index = 0
    multimodal_episode_start_index = 0

    episode_path = os.path.join(checkpoint_path, f"episode_start_index_rank_{rank}.pth")
    if os.path.exists(episode_path):
        episode_start_index = torch.load(episode_path)["episode_start_index"]
        is_incomplete_epoch = True

    multimodal_episode_path = os.path.join(
        checkpoint_path, f"multimodal_episode_start_index_rank_{rank}.pth"
    )
    if os.path.exists(multimodal_episode_path):
        multimodal_episode_start_index = torch.load(multimodal_episode_path)[
            "multimodal_episode_start_index"
        ]
        is_incomplete_epoch = True

    logger.info(
        "Resume v1 indices from %s: episode=%d, multimodal=%d",
        checkpoint_path,
        episode_start_index,
        multimodal_episode_start_index,
    )
    return {
        "episode_start_index": episode_start_index,
        "multimodal_episode_start_index": multimodal_episode_start_index,
        "is_incomplete_epoch": is_incomplete_epoch,
    }


def resolve_pool_start_indices(
    data_config, indices: Dict[str, Any] | None, resume_batches: int
) -> tuple[int, int]:
    """Pick (primary_pool_start_index, secondary_pool_start_index).

    ``multimodal_data_ratio == 1`` flips which pool is "primary"; this
    is the same dispatch the old adapter did, now private to v1.
    ``resume_batches > 0`` is the batch-resume fast path that zeroes
    both indices (the sampler will fast-forward itself by batches).
    """
    if resume_batches > 0:
        return 0, 0

    if indices is None:
        return 0, 0

    episode = indices["episode_start_index"]
    multimodal = indices["multimodal_episode_start_index"]
    if data_config["multimodal_data_ratio"] == 1:
        return multimodal, episode
    return episode, multimodal


__all__ = ["load_episode_indices", "resolve_pool_start_indices"]
