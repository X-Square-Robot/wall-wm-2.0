"""Centralized logging for x2robot_dataset_v2.

All modules in the library use the single logger ``x2robot_dataset_v2``.
By default a :class:`~logging.NullHandler` is attached so the library stays
silent unless the caller configures logging.

Quick start::

    import logging
    logging.basicConfig(level=logging.INFO)

Or use the convenience helper::

    import x2robot_dataset_v2
    x2robot_dataset_v2.set_log_level("INFO")
"""

from __future__ import annotations

import logging

logger: logging.Logger = logging.getLogger("x2robot_dataset_v2")
logger.addHandler(logging.NullHandler())


def suppress_non_main_rank() -> None:
    """Suppress INFO/DEBUG logs on non-main ranks in distributed training.

    Call once at the start of dataset construction.  On rank != 0, raises
    the logger level to WARNING so only warnings and errors are shown.
    On rank 0 (or non-distributed), this is a no-op.

    Detection order:
    1. ``torch.distributed.get_rank()`` if initialized
    2. ``RANK`` or ``LOCAL_RANK`` environment variable (set by torchrun/deepspeed
       before ``dist.init_process_group`` is called)
    3. Assume rank 0 (non-distributed)
    """
    rank = 0
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            rank = dist.get_rank()
    except Exception:
        pass

    if rank == 0:
        # Fallback: check env vars (set by torchrun before dist.init)
        import os
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))

    if rank != 0:
        logger.setLevel(max(logger.level, logging.WARNING))


def set_log_level(level: str | int = "INFO") -> None:
    """Set the log level for the ``x2robot_dataset_v2`` logger.

    Also attaches a :class:`~logging.StreamHandler` with a sensible format
    if none is configured yet (beyond the default NullHandler).

    Parameters
    ----------
    level:
        ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, etc., or an ``int``.
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    logger.setLevel(level)

    # Attach a StreamHandler if only NullHandler is present
    has_real_handler = any(
        not isinstance(h, logging.NullHandler) for h in logger.handlers
    )
    if not has_real_handler:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        logger.addHandler(handler)
