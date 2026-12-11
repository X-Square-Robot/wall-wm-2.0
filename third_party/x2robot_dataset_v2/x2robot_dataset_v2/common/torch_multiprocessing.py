"""Runtime defaults for PyTorch multiprocessing."""

from __future__ import annotations

import os
from typing import Optional

from x2robot_dataset_v2.log import logger

_logged_strategy: Optional[str] = None
_logged_nofile_limit: Optional[int] = None


def configure_file_descriptor_limit(
    min_soft_limit: Optional[int] = None,
) -> Optional[int]:
    """Raise the process nofile soft limit for DataLoader workers.

    Multi-worker DataLoader runs inherit the parent process resource limits.
    Large pretraining configs can keep many dataset files, numpy memmaps, and
    PyTorch shared-memory handles open at once, so the common shell default
    ``ulimit -n=1024`` is too low.

    Set ``X2ROBOT_MIN_NOFILE`` to override the requested soft limit. Values
    ``default``, ``none``, ``off``, ``disabled`` or ``0`` leave the limit
    unchanged. The soft limit cannot be raised above the hard limit without
    extra OS privileges, so this function clamps to the current hard limit.
    """
    desired_raw: object
    if min_soft_limit is None:
        desired_raw = os.environ.get("X2ROBOT_MIN_NOFILE", "65536")
    else:
        desired_raw = min_soft_limit

    if isinstance(desired_raw, str):
        desired_text = desired_raw.strip()
        if desired_text.lower() in {"", "default", "none", "off", "disabled", "0"}:
            return None
        try:
            desired = int(desired_text)
        except ValueError:
            logger.warning(
                "Invalid X2ROBOT_MIN_NOFILE=%r; keeping current nofile limit.",
                desired_raw,
            )
            return None
    else:
        desired = int(desired_raw)

    if desired <= 0:
        return None

    try:
        import resource
    except ImportError:  # pragma: no cover - resource is unavailable on Windows
        return None

    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):  # pragma: no cover - platform-specific failure
        return None

    if hard == resource.RLIM_INFINITY:
        target = desired
    else:
        target = min(desired, hard)

    if soft >= target:
        return soft

    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Unable to raise nofile soft limit from %s to %s (hard=%s): %s",
            soft,
            target,
            hard,
            exc,
        )
        return soft

    global _logged_nofile_limit
    if _logged_nofile_limit != target:
        logger.info(
            "Raised nofile soft limit: %s -> %s (hard=%s, override with "
            "X2ROBOT_MIN_NOFILE)",
            soft,
            target,
            hard,
        )
        _logged_nofile_limit = target
    return target


def configure_torch_multiprocessing_sharing(
    strategy: Optional[str] = None,
) -> Optional[str]:
    """Configure PyTorch's CPU tensor sharing strategy.

    Large x2robot batches contain many CPU tensor storages. PyTorch's Linux
    default, ``file_descriptor``, keeps one file descriptor per shared storage
    and can exhaust worker fd limits during long multi-worker DataLoader runs.
    ``file_system`` avoids that fd pressure and is the default for this package.

    Set ``X2ROBOT_TORCH_SHARING_STRATEGY`` to override. Values ``default``,
    ``none``, ``off``, ``disabled`` or ``0`` leave PyTorch unchanged.
    """
    desired = strategy
    if desired is None:
        desired = os.environ.get("X2ROBOT_TORCH_SHARING_STRATEGY", "file_system")

    desired = str(desired).strip()
    if desired.lower() in {"", "default", "none", "off", "disabled", "0"}:
        return None

    try:
        import torch.multiprocessing as mp
    except Exception as exc:  # pragma: no cover - torch import failure is env-specific
        logger.warning(
            "Unable to configure torch multiprocessing sharing strategy: %s", exc
        )
        return None

    available = mp.get_all_sharing_strategies()
    if desired not in available:
        logger.warning(
            "Requested torch multiprocessing sharing strategy %r is unavailable; "
            "available=%s. Keeping current strategy %r.",
            desired,
            sorted(available),
            mp.get_sharing_strategy(),
        )
        return mp.get_sharing_strategy()

    current = mp.get_sharing_strategy()
    if current != desired:
        mp.set_sharing_strategy(desired)

    global _logged_strategy
    if _logged_strategy != desired:
        logger.info(
            "Torch multiprocessing sharing strategy: %s "
            "(override with X2ROBOT_TORCH_SHARING_STRATEGY)",
            desired,
        )
        _logged_strategy = desired
    return desired
