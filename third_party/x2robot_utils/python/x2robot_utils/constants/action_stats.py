"""Per-dof normalization statistics supplied by the deployment.

Real min / max / quantile statistics are not shipped in the public source. A
deployment that needs the built-in normalizer supplies a JSON file through
``X2ROBOT_ACTION_STATS_PATH``::

    {"action_statistic_dof": {"<dataset>": {"<dof>": {"min": [...], "delta": [...]}}},
     "robochallenge_action_statistic_dof": {...}}

A flat ``{dataset: ...}`` object is also accepted and treated as
``action_statistic_dof``. Missing configuration yields empty tables; callers
that require statistics must pass an explicit ``customized_action_statistic_dof``
path and will fail clearly instead of normalizing against another dataset.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)


def _load(path: str | os.PathLike | None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not path:
        return {}, {}
    resolved = Path(path).expanduser()
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("action statistics file not found at %s; default stats are empty", resolved)
        return {}, {}
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read action statistics file {resolved}: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError(f"action statistics file {resolved} must contain an object")
    if "action_statistic_dof" in raw or "robochallenge_action_statistic_dof" in raw:
        base = raw.get("action_statistic_dof") or {}
        robochallenge = raw.get("robochallenge_action_statistic_dof") or {}
    else:
        base, robochallenge = raw, {}
    if not isinstance(base, dict) or not isinstance(robochallenge, dict):
        raise ValueError(f"action statistics file {resolved} has a non-object table")
    base = dict(base)
    base.update(robochallenge)
    return base, robochallenge


action_statistic_dof, robochallenge_action_statistic_dof = _load(
    os.environ.get("X2ROBOT_ACTION_STATS_PATH")
)

__all__ = ["action_statistic_dof", "robochallenge_action_statistic_dof"]
