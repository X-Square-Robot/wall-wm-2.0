"""Caption helpers shared by EventClipFilter and VGTextProcessor.

Ported 1:1 from v1 ``x2robot_dataset/processors/vg_processor.py``:
``_is_nonempty_caption``, ``_resolve_distribute_caption``,
``_normalize_caption_text``, ``VGDataProcessor._compute_cfg_ratio``.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import random
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)
_NO_TEMPLATE_MISSES = 0  # per-process counter for the rate-limited 'no template' warning

#: HQ (human-annotated) caption sources, in v1 priority order.
HQ_CAPTION_KEYS = ("human_segment_caption", "action_caption")

#: LQ (auto-generated) caption sources, in v1 priority order.
LQ_CAPTION_KEYS = ("distribute", "subtask_generation")

#: Tier keys allowed in a structured ``instruction_path`` dict.
INSTRUCTION_PATH_TIERS = ("hq", "lq")


def validate_structured_instruction_path(instruction_path: Any) -> None:
    """Fail fast on structured ``instruction_path`` shape errors.

    Structured mode treats templates as the ONLY annotation source, so a
    typo'd tier key (``"HQ"``) or a bare-string tier value silently resolves
    to zero templates -- every episode then looks unannotated and all its
    events are dropped without a word.  No-op for the legacy flat-list form.
    """
    if not isinstance(instruction_path, dict):
        return
    if not instruction_path:
        raise ValueError(
            "instruction_path: empty structured dict resolves to zero "
            f"templates; use tier keys {list(INSTRUCTION_PATH_TIERS)} with "
            "template lists"
        )
    unknown = sorted(set(instruction_path) - set(INSTRUCTION_PATH_TIERS))
    if unknown:
        raise ValueError(
            f"instruction_path: unknown tier keys {unknown}; expected only "
            f"{list(INSTRUCTION_PATH_TIERS)}"
        )
    for tier, value in instruction_path.items():
        if not isinstance(value, list):
            raise ValueError(
                f"instruction_path[{tier!r}] must be a list of template "
                f"strings, got {value!r}"
            )
        bad = [t for t in value if not isinstance(t, str)]
        if bad:
            raise ValueError(
                f"instruction_path[{tier!r}] templates must be strings, "
                f"got {bad!r}"
            )


_WORD_CHAR_RE = re.compile(r"\w")


def is_nonempty_caption(value: Any) -> bool:
    """Exclude ``None``, empty string, ``"N/A"`` (case-insensitive), and
    strings with no word character at all (punctuation-only paraphrase
    entries such as ``"."`` occur in ``*_caption_aug`` lists)."""
    if value is None:
        return False
    s = str(value).strip()
    if s == "" or s.upper() == "N/A":
        return False
    return _WORD_CHAR_RE.search(s) is not None


def normalize_caption_text(s: str) -> str:
    """Underscores to spaces; collapse consecutive whitespace to one space."""
    if not s:
        return s
    return " ".join(s.replace("_", " ").split())


def resolve_distribute_caption(
    caption: Any,
    field_weights: Optional[Dict[str, float]] = None,
    rng: Optional[random.Random] = None,
) -> str:
    """Resolve one event segment's caption value to a single string.

    The value carried by a segment can be:

    - a **list** of paraphrases (text-augmentation, e.g. ``action_caption_list``):
      draw one uniformly at random (empty/``N/A`` entries filtered out);
    - a **dict** of named fields (e.g. Action100M ``plm_action`` / ``plm_caption``
      / ``gpt_*``): pick one field weighted by ``field_weights``;
    - a plain **string**: returned as-is.

    Empty strings and ``"N/A"`` are invalid and excluded from sampling.
    Called at sample time (with the per-sample, epoch-mixed ``rng``) so each
    draw may pick a different paraphrase/field -- augmentation re-rolls per
    epoch.
    """
    if isinstance(caption, list):
        cands = [c for c in caption if is_nonempty_caption(c)]
        if not cands:
            return ""
        chooser = rng if rng is not None else random
        return str(chooser.choice(cands)).strip()
    if not isinstance(caption, dict):
        s = (str(caption).strip() if caption else "") or ""
        return "" if s.upper() == "N/A" else s
    if not caption:
        return ""
    if field_weights:
        keys = [k for k in field_weights if is_nonempty_caption(caption.get(k))]
        if keys:
            weights = [field_weights[k] for k in keys]
            total = sum(weights)
            if total > 0:
                weights = [w / total for w in weights]
                chooser = rng if rng is not None else random
                chosen = chooser.choices(keys, weights=weights, k=1)[0]
                return (caption.get(chosen) or "").strip()
    for key in ("plm_caption", "plm_action", "gpt_summary_brief", "gpt_action_brief"):
        if is_nonempty_caption(caption.get(key)):
            return (caption.get(key) or "").strip()
    for v in caption.values():
        if is_nonempty_caption(v):
            return str(v).strip()
    return ""


def compute_event_cfg_ratio(
    event_length: int,
    *,
    cfg_min_ratio: float,
    cfg_max_ratio: float,
    cfg_min_frame_threshold: int,
    cfg_max_frame_threshold: int,
) -> float:
    """Cosine-ramp CFG caption-drop probability by event frame count.

    Events shorter than ``cfg_min_frame_threshold`` get ``cfg_min_ratio``,
    longer than ``cfg_max_frame_threshold`` get ``cfg_max_ratio``, and the
    range in between is interpolated with a half-cosine.
    """
    if event_length > cfg_max_frame_threshold:
        return cfg_max_ratio
    if event_length < cfg_min_frame_threshold:
        return cfg_min_ratio
    t = (event_length - cfg_min_frame_threshold) / (
        cfg_max_frame_threshold - cfg_min_frame_threshold
    )
    return cfg_min_ratio + (cfg_max_ratio - cfg_min_ratio) * (
        1 - math.cos(math.pi * t)
    ) / 2



@functools.lru_cache(maxsize=256)
def _load_instruction_file(path: str) -> Optional[dict]:
    """Parse an instruction JSON once per file (shared across episodes).

    Topic-level instruction files are keyed by every episode of the topic;
    without this cache each episode re-reads and re-parses the same file
    (build: once per episode per topic; sample time: per worker per episode).
    Bounded LRU so long pretrains do not accumulate every parsed file.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _merge_instruction_templates(
    templates: List[str],
    ep_name: str,
    fields: Dict[str, str],
) -> Dict[str, Any]:
    """Merge ``ep_name`` entries from every existing template file.

    Templates are formatted with ``fields`` (``{robot4}`` / ``{robot_id}`` /
    ``{topic_id}`` / ``{topic_path}``). Reversed iteration + ``update`` means
    earlier templates win on key collision -- so **order the most specific
    (deepest) template first**, otherwise a shallow template may spuriously
    match a deep episode whose intermediate dirs happen to align.
    """
    merged: Dict[str, Any] = {}
    for path_template in reversed(templates or []):
        try:
            path = path_template.format(**fields)
        except (KeyError, IndexError):
            continue
        if not os.path.isfile(path):
            continue
        all_instructions = _load_instruction_file(path)
        if all_instructions is None:
            continue
        ep_info = all_instructions.get(ep_name)
        if isinstance(ep_info, dict):
            merged.update(ep_info)
    return merged


def load_event_instruction_info(
    episode: Any,
    instruction_path: Any = None,
    hq_caption: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Load per-episode instruction annotations (events + instruction).

    Shared by ``EventClipFilter`` (slice time) and ``VGTextProcessor``
    (sample time) so both always see the same annotations.

    ``instruction_path`` accepts two forms:

    * **Structured** ``{"hq": [templates], "lq": [templates]}`` -- reads ONLY
      the templates of the tier selected by *hq_caption* (both merged when
      ``hq_caption is None``). Each tier may hold several templates to cover
      variable topic depth. **No implicit fallback**: if the tier's templates
      do not resolve, returns ``None`` (the caller discards the event). Express
      any desired fallback as an explicit template, e.g. the topic-local
      ``"{topic_path}/instruction.json"`` in the ``lq`` list.
    * **Flat list** (v1 legacy) -- positional partitioning: with >1 template an
      HQ topic reads only the first, an LQ topic the rest; then the implicit
      fallbacks below. ``None`` merges all templates (no partition).

    Legacy flat-list fallback order after the templates:
    1. topic-level ``instruction.json``; 2. episode ``<ep_name>.json``;
    3. ``episode.instruction``.

    Template fields: ``{robot4}`` (path[-4]), ``{robot_id}`` (path[-3]),
    ``{topic_id}`` (path[-2]), ``{topic_path}`` (episode's topic dir).

    Returns ``None`` when nothing is found.
    """
    ep_name = os.path.basename(episode.path)
    parts = [s for s in episode.path.split("/") if s]
    fields = {
        "robot4": parts[-4] if len(parts) >= 4 else "",
        "robot_id": parts[-3] if len(parts) >= 3 else "",
        "topic_id": parts[-2] if len(parts) >= 2 else "",
        "topic_path": "/" + "/".join(parts[:-1]) if len(parts) >= 2 else "",
    }

    # Structured config (approach A): templates are the ONLY source; no
    # implicit topic-local / episode-json / episode.instruction fallback.
    if isinstance(instruction_path, dict):
        validate_structured_instruction_path(instruction_path)
        if hq_caption is None:
            templates = list(instruction_path.get("hq", [])) + list(
                instruction_path.get("lq", [])
            )
        else:
            templates = instruction_path.get("hq" if hq_caption else "lq", [])
        merged = _merge_instruction_templates(templates, ep_name, fields)
        if not merged:
            # Structured mode drops every event of this episode. Rate-limited:
            # the streaming A-phase runs this on every screened episode, so
            # partial hq coverage would otherwise emit millions of lines.
            # First 20 in full, then one summary line per 10000 misses.
            tier = "hq+lq" if hq_caption is None else ("hq" if hq_caption else "lq")
            global _NO_TEMPLATE_MISSES
            _NO_TEMPLATE_MISSES += 1
            n = _NO_TEMPLATE_MISSES
            if n <= 20:
                logger.warning(
                    "instruction_path structured mode: no %s template matched "
                    "episode %s -- all of its events are dropped. Check that the "
                    "templates cover this topic depth and contain this episode.%s",
                    tier, episode.path,
                    " [further misses summarised every 10000]" if n == 20 else "",
                )
            elif n % 10000 == 0:
                logger.warning(
                    "instruction_path structured mode: %d episodes so far had no "
                    "%s template (latest: %s)", n, tier, episode.path)
        return merged or None

    # Strategy 0: explicit instruction_path templates (v1 flat-list behavior)
    if instruction_path:
        # v1 HQ/LQ template partitioning: HQ topics see only the first
        # (human-caption) template; LQ topics see only the remaining
        # (subtask + topic-local) templates. Single-template configs and
        # hq_caption=None skip partitioning.
        if hq_caption is not None and len(instruction_path) > 1:
            instruction_path = (
                instruction_path[:1] if hq_caption else instruction_path[1:]
            )
        merged = _merge_instruction_templates(instruction_path, ep_name, fields)
        if merged:
            return merged

    # Strategy 1: dedicated instruction.json at topic level
    topic_dir = os.path.dirname(episode.path)
    instr_path = os.path.join(topic_dir, "instruction.json")
    if os.path.isfile(instr_path):
        all_instructions = _load_instruction_file(instr_path)
        if all_instructions is not None and ep_name in all_instructions:
            return all_instructions[ep_name]

    # Strategy 2: instruction_info in the episode's own JSON
    json_path = os.path.join(episode.path, f"{ep_name}.json")
    if os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if "instruction_info" in raw:
                return raw["instruction_info"]
            for field in ("distribute", "subtask_generation", "instruction"):
                if field in raw:
                    return raw
        except (json.JSONDecodeError, OSError):
            pass

    # Strategy 3: episode-level instruction string
    if getattr(episode, "instruction", None):
        return {"instruction": episode.instruction}

    return None


__all__ = [
    "HQ_CAPTION_KEYS",
    "LQ_CAPTION_KEYS",
    "INSTRUCTION_PATH_TIERS",
    "is_nonempty_caption",
    "normalize_caption_text",
    "resolve_distribute_caption",
    "compute_event_cfg_ratio",
    "load_event_instruction_info",
    "validate_structured_instruction_path",
]
