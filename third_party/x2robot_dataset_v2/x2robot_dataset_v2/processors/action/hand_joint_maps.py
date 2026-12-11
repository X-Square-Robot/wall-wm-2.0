"""Canonical human-hand 22-DOF layout + external dexterous-hand remap tables.

Dexterous hands expose their joints in different orders and counts. To co-train
them under a single unified action key ``follow_*_hand_joint_pos``, each hand's
raw joint vector is **scattered** onto the canonical 22-DOF human-hand layout
below, so the same physical (or closest) joint lands on the same output
dimension. Slots a hand lacks are filled with NaN and excluded from the loss by
the epilogue's ``dof_mask = ~isnan(action)``.

Vendor-specific tables are not shipped in the public source. A deployment that
co-trains dexterous hands supplies a JSON file through
``X2ROBOT_HAND_REMAPS_PATH``::

    {"hand_remaps": {"<tag>": {"raw_dof": 12, "canon_to_raw": [0, 1, null, ...]}}}

``canon_to_raw`` is a length-22 list: for canonical slot ``c`` the entry is the
index into that hand's raw joint vector, or ``null`` when the hand has no such
DOF. Missing configuration leaves the table empty; a dexterous-hand action key
then fails with a clear error instead of silently using another hand's layout.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

HUMAN_HAND_DOF = 22

# Canonical human-hand 22-DOF order (FINAL). Index == output dimension.
# 屈伸(flexion-extension)和内外展(abduction-adduction), 命名里只取一端是惯例.
# 考虑无腕手
CANONICAL_JOINTS: List[str] = [
    "thumb_cmc_abduction",   # 0,  拇指CMC外展
    "thumb_cmc_flexion",     # 1,  拇指CMC屈伸
    "thumb_cmc_rotation",    # 2,  拇指CMC轴向旋转/对掌 (新增)
    "thumb_mcp_flexion",     # 3,  拇指MCP屈伸
    "thumb_ip_flexion",      # 4,  拇指IP屈伸
    "index_mcp_flexion",     # 5,  食指MCP屈伸
    "index_mcp_abduction",   # 6,  食指MCP外展
    "index_pip_flexion",     # 7,  食指PIP屈伸
    "index_dip_flexion",     # 8,  食指DIP屈伸
    "middle_mcp_flexion",    # 9,  中指MCP屈伸
    "middle_mcp_abduction",  # 10, 中指MCP外展
    "middle_pip_flexion",    # 11, 中指PIP屈伸
    "middle_dip_flexion",    # 12, 中指DIP屈伸
    "ring_mcp_flexion",      # 13, 无名指MCP屈伸
    "ring_mcp_abduction",    # 14, 无名指MCP外展
    "ring_pip_flexion",      # 15, 无名指PIP屈伸
    "ring_dip_flexion",      # 16, 无名指DIP屈伸
    "pinky_mcp_flexion",     # 17, 小指MCP屈伸
    "pinky_mcp_abduction",   # 18, 小指MCP外展
    "pinky_pip_flexion",     # 19, 小指PIP屈伸
    "pinky_dip_flexion",     # 20, 小指DIP屈伸
    "pinky_cmc_flexion",     # 21, 小指CMC屈伸 (新增)
]
assert len(CANONICAL_JOINTS) == HUMAN_HAND_DOF


def _validate_entry(tag: str, spec: object) -> Dict[str, object]:
    if not isinstance(spec, dict):
        raise ValueError(f"hand_remaps[{tag!r}] must be an object, got {type(spec).__name__}")
    raw_dof = spec.get("raw_dof")
    canon_to_raw = spec.get("canon_to_raw")
    if not isinstance(raw_dof, int) or isinstance(raw_dof, bool) or raw_dof <= 0:
        raise ValueError(f"hand_remaps[{tag!r}]: raw_dof must be a positive int, got {raw_dof!r}")
    if not isinstance(canon_to_raw, list) or len(canon_to_raw) != HUMAN_HAND_DOF:
        raise ValueError(
            f"hand_remaps[{tag!r}]: canon_to_raw must be length {HUMAN_HAND_DOF}, got {canon_to_raw!r}"
        )
    seen = set()
    for canonical, raw_index in enumerate(canon_to_raw):
        if raw_index is None:
            continue
        if not isinstance(raw_index, int) or isinstance(raw_index, bool) or not (0 <= raw_index < raw_dof):
            raise ValueError(
                f"hand_remaps[{tag!r}]: canon_to_raw[{canonical}]={raw_index!r} "
                f"out of range [0,{raw_dof})"
            )
        if raw_index in seen:
            raise ValueError(
                f"hand_remaps[{tag!r}]: raw index {raw_index} mapped to more than one canonical slot"
            )
        seen.add(raw_index)
    return {"raw_dof": raw_dof, "canon_to_raw": list(canon_to_raw)}


def load_hand_remaps(path: str | os.PathLike | None) -> Dict[str, Dict[str, object]]:
    """Load and validate an external dexterous-hand remap table.

    A missing path or file yields an empty table so public training remains
    usable without any vendor-specific data.
    """
    if not path:
        return {}
    resolved = Path(path).expanduser()
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("hand remap file not found at %s; dexterous-hand keys will fail", resolved)
        return {}
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read hand remap file {resolved}: {error}") from error
    if isinstance(raw, dict) and isinstance(raw.get("hand_remaps"), dict):
        raw = raw["hand_remaps"]
    if not isinstance(raw, dict):
        raise ValueError(f"hand remap file {resolved} must contain an object of entries")
    return {str(tag): _validate_entry(str(tag), spec) for tag, spec in raw.items()}


HAND_REMAPS: Dict[str, Dict[str, object]] = load_hand_remaps(
    os.environ.get("X2ROBOT_HAND_REMAPS_PATH")
)


def get_remap(vendor: Optional[str]) -> Optional[Dict[str, object]]:
    """Return the validated remap table for ``vendor`` or ``None``."""
    if not vendor:
        return None
    return HAND_REMAPS.get(vendor)


def validate_remaps() -> None:
    """Revalidate the in-memory table, including test-time monkeypatches."""
    for tag, spec in HAND_REMAPS.items():
        _validate_entry(str(tag), spec)


# Fail fast at import time if an external table is malformed.
validate_remaps()
