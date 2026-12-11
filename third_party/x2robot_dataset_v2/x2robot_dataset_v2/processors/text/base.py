"""Base classes, registry, and shared mixin for text processors."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from abc import abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.episode_identity import resolve_episode_identity
from x2robot_dataset_v2.processors.base import Processor

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %.3f", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", name, raw, default)
        return default


# ======================================================================
# Registry
# ======================================================================

TEXT_PROCESSOR_REGISTRY: Dict[str, type] = {}

DEFAULT_TRUNCATE_INSTRUCTION_KEYS: Tuple[str, ...] = (
    "subtask_generation",
    "distribute",
    "subtask_generation_zh",
    "distribute_zh",
    "subtask_caption",
    "action_caption",
    "human_segment_caption",
)


def register_text_processor(name: str) -> Callable:
    """Decorator to register a TextProcessor implementation.

    Example::

        @register_text_processor("custom")
        class MyTextProcessor(BaseTextProcessor):
            ...
    """

    def decorator(cls: type) -> type:
        TEXT_PROCESSOR_REGISTRY[name] = cls
        return cls

    return decorator


# ======================================================================
# Abstract base
# ======================================================================


class BaseTextProcessor(Processor):
    """Abstract base for text processing strategies.

    Subclasses must implement ``process()``.  The default ``__call__``
    extracts context from the pipeline data dict and delegates to
    ``process()``.  Subclasses may override ``__call__`` for custom
    pipeline behavior (e.g. MultimodalTextProcessor loads dialogues).
    """

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Default pipeline entry: extract context, call process(), update data."""
        episode = data.get("_episode")
        if episode is None:
            return data

        ep_sample_name = os.path.basename(episode.path)
        text_result = self.process(
            episode,
            sample_name=ep_sample_name,
            frame_idx=data.get("frame_idx", 0),
            rng=data.get("_rng"),
            dataset_name=episode.episode_type,
            cam_mapping=data.get("_cam_mapping", episode.cam_mapping),
            is_train=data.get("_is_train", True),
        )

        if "prefix_text" in text_result:
            data["prefix_text"] = text_result["prefix_text"]
            data["postfix_text"] = text_result.get("postfix_text", "")
        else:
            data["prefix_text"] = text_result.get("instruction_text", "")
            data["postfix_text"] = ""
        # Always surface the raw, unscaffolded instruction for consumers that
        # don't want chat-template markup (e.g. Pi0EpilogueProcessor → PaliGemma).
        if "instruction_text" in text_result:
            data["instruction_text"] = text_result["instruction_text"]
        if "generate_subtask" in text_result:
            data["generate_subtask"] = text_result["generate_subtask"]
        if "input_ids" in text_result:
            data["input_ids"] = text_result["input_ids"]
        # Subtask boundary used by ActionProcessor's
        # ``trunc_action_with_instruction`` to clip the future action window.
        if "period_ed" in text_result:
            data["period_ed"] = text_result["period_ed"]
        # CFG caption-drop probability (VGTextProcessor) -- surfaced for
        # epilogues/generators that need the per-sample conditioning state.
        if "cfg_ratio" in text_result:
            data["cfg_ratio"] = text_result["cfg_ratio"]
        # Window event caption (VGTextProcessor's optional ``event_caption``
        # output): a plain string per sample ("" = none), collated to a
        # ``List[str]`` and left untouched by the vga/vga_mot epilogues.
        if "event_caption" in text_result:
            data["event_caption"] = text_result["event_caption"]

        return data

    @abstractmethod
    def process(
        self,
        episode: Episode,
        sample_name: Optional[str] = None,
        frame_idx: int = 0,
        rng: Optional[random.Random] = None,
        event_caption: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Process episode metadata into text output.

        Parameters
        ----------
        episode :
            Episode metadata.
        sample_name :
            Optional per-sample name for multi-sample episodes.
        frame_idx :
            Current frame index (used for frame-level instruction lookup).
        rng :
            Random number generator for stochastic operations.
        event_caption :
            Optional event-level caption from EventClipFilter, overrides
            the normal instruction source.
        **kwargs :
            Additional context (e.g. ``cam_mapping``, ``dataset_name``).

        Returns
        -------
        dict
            Must include at least ``"instruction_text"`` (str).
            May also include ``"prefix_text"``, ``"postfix_text"``,
            ``"input_ids"``, ``"generate_subtask"`` etc.
        """
        ...


# ======================================================================
# Instruction loading mixin (shared across strategies)
# ======================================================================


class _InstructionLoaderMixin:
    """Shared instruction loading logic with caching.

    Instruction resolution priority (highest first):
    1. ``Episode.instruction`` field (set from YAML config).
    2. Files listed in ``instruction_path`` (earlier files override later).
    3. ``metadata.json`` or ``report.json`` in the episode directory.
    """

    def __init__(
        self,
        instruction_path: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        self.instruction_path = instruction_path
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._slow_text_io_warn_s = _env_float("X2ROBOT_SLOW_TEXT_IO_WARN_S", 2.0)
        self._slow_text_io_warn_max = _env_int("X2ROBOT_SLOW_IO_WARN_MAX", 200)
        self._slow_text_io_warn_count = 0

    def _maybe_warn_slow_text_io(
        self,
        *,
        duration_s: float,
        stat_s: float,
        read_s: float,
        path: str,
        episode: Episode,
        source: str,
        exists: bool,
    ) -> None:
        threshold_s = self._slow_text_io_warn_s
        if threshold_s <= 0.0 or duration_s < threshold_s:
            return
        if self._slow_text_io_warn_count >= self._slow_text_io_warn_max:
            return
        self._slow_text_io_warn_count += 1
        size = None
        if exists:
            try:
                size = os.path.getsize(path)
            except OSError:
                size = None
        logger.warning(
            "Slow text instruction IO: duration=%.3fs threshold=%.3fs "
            "stat_s=%.3fs read_s=%.3fs exists=%s size=%s source=%s "
            "path=%s episode_path=%s",
            duration_s,
            threshold_s,
            stat_s,
            read_s,
            exists,
            size,
            source,
            path,
            episode.path,
        )

    def _get_instruction_info(self, episode: Episode) -> Dict[str, Any]:
        """Load and merge instruction info from all sources."""
        if episode.path in self._cache:
            cached = self._cache[episode.path]
            if episode.instruction:
                self._apply_instruction_override(cached, episode.instruction)
            return cached

        info: Dict[str, Any] = {}

        identity = resolve_episode_identity(episode.path)
        robot_id = identity.robot_id or ""
        task_id = identity.topic_id
        topic_path = os.path.dirname(os.path.normpath(episode.path))

        if self.instruction_path is not None:
            for path_template in reversed(self.instruction_path):
                path = path_template.format(
                    robot_id=robot_id,
                    robot_type=identity.robot_type or "",
                    collection_id=identity.collection_id or "",
                    topic_id=task_id,
                    topic_path=topic_path,
                )
                t_path = time.perf_counter()
                exists = os.path.isfile(path)
                stat_s = time.perf_counter() - t_path
                read_s = 0.0
                if exists:
                    try:
                        t_read = time.perf_counter()
                        with open(path, "r", encoding="utf-8") as f:
                            file_info = json.load(f)
                        read_s = time.perf_counter() - t_read
                        self._merge_instruction_info(info, file_info)
                    except (json.JSONDecodeError, OSError, ValueError):
                        continue
                self._maybe_warn_slow_text_io(
                    duration_s=time.perf_counter() - t_path,
                    stat_s=stat_s,
                    read_s=read_s,
                    path=path,
                    episode=episode,
                    source="instruction_path",
                    exists=exists,
                )

        if episode.instruction:
            self._apply_instruction_override(info, episode.instruction)

        if not info:
            for filename in ("metadata.json", "report.json"):
                json_path = os.path.join(episode.path, filename)
                t_path = time.perf_counter()
                exists = os.path.isfile(json_path)
                stat_s = time.perf_counter() - t_path
                read_s = 0.0
                found_instruction = False
                if exists:
                    try:
                        t_read = time.perf_counter()
                        with open(json_path, "r", encoding="utf-8") as f:
                            meta = json.load(f)
                        read_s = time.perf_counter() - t_read
                        if "instruction" in meta:
                            info["instruction"] = meta["instruction"]
                            found_instruction = True
                    except (json.JSONDecodeError, OSError):
                        continue
                self._maybe_warn_slow_text_io(
                    duration_s=time.perf_counter() - t_path,
                    stat_s=stat_s,
                    read_s=read_s,
                    path=json_path,
                    episode=episode,
                    source=filename,
                    exists=exists,
                )
                if found_instruction:
                    break

        if not info:
            info = {"instruction": ""}

        self._cache[episode.path] = info
        return info

    def _get_frame_instruction(
        self,
        instruction_info: Dict[str, Any],
        frame_idx: int,
        truncate_keys: Optional[List[str]] = None,
    ) -> Tuple[Dict[str, Any], Optional[int]]:
        """Extract instruction info relevant to a specific frame.

        For dict-valued keys, find the frame range that contains ``frame_idx``.

        Returns
        -------
        frame_info : dict
            Per-frame instruction fields.
        period_ed : int or None
            ``end_frame + 1`` of the first matched range whose key is in
            ``truncate_keys`` (subtask boundary). ``None`` if no such match.
            Consumers (e.g. ``ActionProcessor`` with
            ``trunc_action_with_instruction=True``) use this to clip the
            future action window so it does not cross subtask boundaries.
            The current-frame text match is half-open
            ``start_frame <= frame_idx < end_frame``; action truncation keeps
            ``idx == end_frame`` as the final boundary-reaching action,
            matching v1 wallx behavior.
        """
        if truncate_keys is None:
            truncate_keys = list(DEFAULT_TRUNCATE_INSTRUCTION_KEYS)
        frame_info: Dict[str, Any] = {}
        period_ed: Optional[int] = None
        for key, value in instruction_info.items():
            if isinstance(value, dict):
                for frame_range, frame_instruction in value.items():
                    try:
                        start_frame, end_frame = map(int, frame_range.split(" "))
                    except (ValueError, AttributeError):
                        continue
                    if start_frame <= frame_idx < end_frame or start_frame == frame_idx:
                        sanitized = self._sanitize_instruction_value(frame_instruction)
                        if sanitized is None:
                            break
                        frame_info[key] = sanitized
                        # First-write-wins for period_ed across truncate_keys,
                        # matching v1 wallx behavior.
                        if period_ed is None and key in truncate_keys:
                            period_ed = end_frame + 1
                        break
            else:
                sanitized = self._sanitize_instruction_value(value)
                if sanitized is not None:
                    frame_info[key] = sanitized
        return frame_info, period_ed

    @staticmethod
    def _sanitize_instruction_value(value: Any) -> Any:
        """Normalize text instruction values before exposing frame_info."""
        max_words = 128

        def sanitize_text(text: str) -> Optional[str]:
            words = text.strip().split()
            if not words:
                return None
            if len(words) > max_words:
                words = words[:max_words]
            return " ".join(words)

        if isinstance(value, str):
            return sanitize_text(value)

        if isinstance(value, list):
            sanitized_list = []
            for item in value:
                if isinstance(item, str):
                    sanitized_item = sanitize_text(item)
                    if sanitized_item is not None:
                        sanitized_list.append(sanitized_item)
                else:
                    sanitized_list.append(item)
            return sanitized_list if sanitized_list else None

        return value

    def _get_instruction_period_end(
        self,
        instruction_info: Dict[str, Any],
        frame_idx: int,
        instruction_key: Optional[str],
        truncate_keys: Optional[List[str]] = None,
    ) -> Optional[int]:
        """Return the matched period end for the selected instruction key."""
        if instruction_key is None:
            return None
        if truncate_keys is None:
            truncate_keys = list(DEFAULT_TRUNCATE_INSTRUCTION_KEYS)
        if instruction_key not in truncate_keys:
            return None

        value = instruction_info.get(instruction_key)
        if not isinstance(value, dict):
            return None
        for frame_range in value:
            try:
                start_frame, end_frame = map(int, frame_range.split(" "))
            except (ValueError, AttributeError):
                continue
            if start_frame <= frame_idx < end_frame or start_frame == frame_idx:
                return end_frame + 1
        return None

    def _sample_instruction_from_keys(
        self,
        frame_info: Dict[str, Any],
        instruction_key_prob: Dict[str, float],
        rng: random.Random,
        return_key: bool = False,
    ) -> Any:
        """Sample one instruction from available keys based on probabilities."""
        exist_key = {
            k: instruction_key_prob[k]
            for k in instruction_key_prob
            if k in frame_info and frame_info[k] != ""
        }
        if not exist_key:
            instruction = frame_info.get("instruction", "")
            if return_key:
                return instruction, "instruction" if instruction else None
            return instruction

        total = sum(exist_key.values())
        exist_key = {k: v / total for k, v in exist_key.items()}
        chosen = rng.choices(
            list(exist_key.keys()), weights=list(exist_key.values()), k=1
        )[0]
        instruction = frame_info[chosen]
        if isinstance(instruction, list):
            instruction = rng.choice(instruction)

        # Truncate overly long instructions
        words = instruction.split(" ")
        if len(words) > 128:
            instruction = " ".join(words[:128])

        if return_key:
            return instruction, chosen
        return instruction

    @staticmethod
    def _apply_instruction_override(info: Dict[str, Any], instruction: str) -> None:
        """Apply a YAML-level instruction override to all sub-dicts."""
        for key, value in info.items():
            if isinstance(value, dict):
                value["instruction"] = instruction
        info["instruction"] = instruction

    @classmethod
    def _merge_instruction_info(
        cls,
        dst: Dict[str, Any],
        src: Dict[str, Any],
    ) -> None:
        """Merge instruction info without letting empty text erase usable text."""
        for key, value in src.items():
            if isinstance(value, dict):
                merged_value: Dict[str, Any] = {}
                if isinstance(dst.get(key), dict):
                    merged_value.update(dst[key])
                cls._merge_instruction_info(merged_value, value)
                if merged_value:
                    dst[key] = merged_value
                elif key in dst and not cls._has_non_empty_instruction_value(dst[key]):
                    dst.pop(key, None)
                continue

            if not cls._has_non_empty_instruction_value(value):
                if key in dst and cls._has_non_empty_instruction_value(dst[key]):
                    continue
                dst.pop(key, None)
                continue
            dst[key] = value

    @staticmethod
    def _has_non_empty_instruction_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, list):
            return any(
                _InstructionLoaderMixin._has_non_empty_instruction_value(item)
                for item in value
            )
        if isinstance(value, dict):
            return any(
                _InstructionLoaderMixin._has_non_empty_instruction_value(item)
                for item in value.values()
            )
        return True


__all__ = [
    "TEXT_PROCESSOR_REGISTRY",
    "register_text_processor",
    "DEFAULT_TRUNCATE_INSTRUCTION_KEYS",
    "BaseTextProcessor",
    "_InstructionLoaderMixin",
]
