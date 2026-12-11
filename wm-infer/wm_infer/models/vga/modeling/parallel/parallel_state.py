import torch.distributed as dist
from typing import Optional


_SP_GROUP: Optional[dist.ProcessGroup] = None


_SP_WORLD_SIZE: int = 1


_SP_RANK: int = 0


def get_sp_group() -> Optional[dist.ProcessGroup]:
    """Get the SP group that the current process belongs to"""
    return _SP_GROUP


def get_sp_world_size() -> int:
    """Get SP group size"""
    return _SP_WORLD_SIZE


def get_sp_rank() -> int:
    """Get the rank of current process within its SP group"""
    return _SP_RANK

