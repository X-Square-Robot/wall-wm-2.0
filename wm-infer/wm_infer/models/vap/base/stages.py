from __future__ import annotations

from enum import IntEnum

import torch


class ARStage(IntEnum):
    """Logical IVAVA rank of the one chunk being denoised."""

    A0 = 1
    V0 = 2
    A1 = 3
    V1 = 4

    @property
    def chunk_index(self) -> int:
        return (int(self) - 1) // 2

    @property
    def is_video(self) -> bool:
        return int(self) % 2 == 0

    def chunk_slice(self, size: int, *, offset: int = 0) -> slice:
        start = offset + self.chunk_index * size
        return slice(start, start + size)

    def chunk_timesteps(self, timestep: torch.Tensor, config) -> tuple[torch.Tensor, torch.Tensor]:
        """Past chunks are clean, the active chunk is denoising, and future chunks have full noise."""
        ranks = torch.arange(1, 2 * int(config.num_interleave_chunks) + 1, device=timestep.device)

        def times_for(ranks, flow):
            full_time = float(flow["train_timesteps"])
            past_or_future = (ranks > self).to(timestep.dtype) * full_time
            return torch.where(ranks == self, timestep[:, None], past_or_future)

        return times_for(ranks[1::2], config.video_flow), times_for(ranks[::2], config.action_flow)
