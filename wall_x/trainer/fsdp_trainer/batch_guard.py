"""Distributed guard for the one failure a dataset worker cannot skip locally.

The dataset filters individual bad samples while assembling a pack. If every
requested sample is bad, however, a worker cannot silently fetch a replacement:
doing so independently changes per-rank iterator lengths and can leave another
rank inside an FSDP collective. The dataset emits one sentinel for that case and
this module turns it into a synchronized all-rank skip.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Tuple

import torch

from wall_x.trainer.fsdp_trainer.base_trainer import all_reduce


# Kept as a plain mapping key to avoid coupling Wall-X to a particular
# x2robot_dataset_v2 checkout or importing dataset internals in trainer ranks.
ALL_BAD_BATCH_KEY = "_x2robot_all_bad_batch"


def is_all_bad_batch(batch: Any) -> bool:
    """Return whether filtering left a DataLoader pack with no valid samples."""

    return isinstance(batch, Mapping) and batch.get(ALL_BAD_BATCH_KEY) is True


def synchronized_bad_batch_rank_count(
    batch: Any,
    device: torch.device,
) -> Tuple[bool, int]:
    """Vote across ranks before any rank enters model collectives.

    A local all-bad pack must never be skipped independently: another rank may
    already hold a valid pack and would otherwise enter FSDP forward/backward,
    deadlocking the job.  Every rank calls this once per DataLoader batch; a
    positive result means all ranks must discard their current pack together.
    """

    local_all_bad = is_all_bad_batch(batch)
    votes = torch.tensor(
        int(local_all_bad),
        dtype=torch.int32,
        device=device,
    )
    all_reduce(votes)
    return local_all_bad, int(votes.item())
