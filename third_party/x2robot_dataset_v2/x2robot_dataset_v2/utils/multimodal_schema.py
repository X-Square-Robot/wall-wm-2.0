"""Schema normalization helpers for raw multimodal samples."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional


_DIALOGUE_KEYS = ("text", "conversations", "messages")
_TEXT_KEYS = ("text", "content", "value")
_ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
}


def normalize_multimodal_dialogues(item: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Normalize a raw multimodal item to ``{"role", "text"}`` turns.

    Supported input shapes include the internal ``text`` schema, LLaVA-style
    ``conversations`` with ``from/value``, and OpenAI-style ``messages`` with
    ``role/content``. Unsupported or empty turns are ignored.
    """
    raw_dialogues = _get_first_dialogue_value(item)
    if raw_dialogues is None:
        return []
    if isinstance(raw_dialogues, list):
        turns = raw_dialogues
    else:
        turns = [raw_dialogues]

    normalized: List[Dict[str, str]] = []
    for turn in turns:
        normalized_turn = _normalize_dialogue_turn(turn)
        if normalized_turn is not None:
            normalized.append(normalized_turn)
    return normalized


def iter_multimodal_text_values(item: Mapping[str, Any]) -> List[str]:
    """Return normalized dialogue text values from a raw multimodal item."""
    return [turn["text"] for turn in normalize_multimodal_dialogues(item)]


def _get_first_dialogue_value(item: Mapping[str, Any]) -> Any:
    for key in _DIALOGUE_KEYS:
        if key in item:
            value = item.get(key)
            if _has_dialogue_content(value):
                return value
    return None


def _has_dialogue_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value)
    if isinstance(value, list):
        return any(_normalize_dialogue_turn(turn) is not None for turn in value)
    return _normalize_dialogue_turn(value) is not None


def _normalize_dialogue_turn(turn: Any) -> Optional[Dict[str, str]]:
    if isinstance(turn, str):
        return {"role": "user", "text": turn}
    if not isinstance(turn, Mapping):
        return None

    text_value = _extract_turn_text(turn)
    if text_value is None:
        return None

    role_value = turn.get("role", turn.get("from", "user"))
    role = _normalize_role(role_value)
    normalized: Dict[str, str] = {"role": role, "text": text_value}

    reasoning = turn.get("reasoning")
    if isinstance(reasoning, str):
        normalized["reasoning"] = reasoning
    return normalized


def _extract_turn_text(turn: Mapping[str, Any]) -> Optional[str]:
    for key in _TEXT_KEYS:
        if key not in turn:
            continue
        return _coerce_text_value(turn[key])
    return None


def _coerce_text_value(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for part in value:
            text = _coerce_content_part(part)
            if text:
                parts.append(text)
        return "".join(parts)
    return None


def _coerce_content_part(part: Any) -> Optional[str]:
    if isinstance(part, str):
        return part
    if not isinstance(part, Mapping):
        return None
    for key in _TEXT_KEYS:
        value = part.get(key)
        if isinstance(value, str):
            return value
    return None


def _normalize_role(value: Any) -> str:
    if not isinstance(value, str):
        return "user"
    role = value.strip().lower()
    return _ROLE_ALIASES.get(role, role or "user")


__all__ = ["normalize_multimodal_dialogues", "iter_multimodal_text_values"]
