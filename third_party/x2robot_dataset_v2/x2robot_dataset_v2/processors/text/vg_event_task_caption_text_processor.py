"""VGTextProcessor with TWO text columns: task instruction + event caption.

``type: vg_event_task_caption``. For event recipes (``EventClipFilter`` slices
each annotated event into a sub-episode) that feed an event-caption text tower:

* ``instruction_text`` / ``prefix_text`` -- the episode's TASK INSTRUCTION, the
  video tower's prompt. CFG dropping (``enable_cfg`` / ``cfg_*``) applies here
  exactly as in ``type: vg``.
* ``event_caption`` -- the event's own caption: the sub-episode's
  ``event_caption_source`` field at its exact ``event_bounds`` (containment of
  ``frame_idx`` as the robustness fallback), read from ``instruction_path`` (the
  same QC tree ``EventClipFilter`` sliced from). Training draws one paraphrase
  from an ``*_aug`` list; eval takes its first (canonical) entry. Never
  CFG-dropped and never replaced by the instruction: no match is ``""``, which
  the text tower treats as "no caption".
* ``instruction_source`` -- where the prompt came from: ``"task_file"`` |
  ``"episode"`` | ``"task_name"`` | ``"none"`` | ``"cfg_dropped"``.

Extra parameters (everything else is ``type: vg``'s):

task_instruction_path:
    Required. Templates of the files carrying the task instruction, keyed by
    episode name -- a list, or ``{"hq": [...], "lq": [...]}`` selected by the
    episode's ``hq_caption`` like ``instruction_path``. Same template fields as
    ``load_event_instruction_info`` (``{robot4}`` / ``{robot_id}`` /
    ``{topic_id}`` / ``{topic_path}``); earlier templates win. The QC caption
    tree carries no ``instruction`` field, hence a separate path.
task_instruction_fields:
    Fields tried in order, first non-empty wins (default ``["instruction"]``).
    A list value is a paraphrase list (train: one draw, eval: the first).
task_name_fallback:
    With no instruction in the files nor ``episode.instruction``, use the
    list's ``task_name`` (``_``/``-`` to spaces) when it reads as words -- one
    path segment, not a device id (default ``True``).
"""

from __future__ import annotations

import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from x2robot_dataset_v2.common.caption_utils import (
    _merge_instruction_templates,
    is_nonempty_caption,
    load_event_instruction_info,
    normalize_caption_text,
    resolve_distribute_caption,
    validate_structured_instruction_path,
)
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import register_text_processor
from x2robot_dataset_v2.processors.text.vg_text_processor import VGTextProcessor

# a task_name that is a word phrase ("cut-cucumber", "Fold_shorts"), not an id
# ("<domain>/<robot-id>", "<task>")
_WORDY_TASK_NAME = re.compile(r"^(?=.*[A-Za-z]{3})[A-Za-z0-9 _\-]+$")


@register_text_processor("vg_event_task_caption")
class VGEventTaskCaptionTextProcessor(VGTextProcessor):
    """See the module docstring."""

    def __init__(
        self,
        *,
        task_instruction_path: Any = None,
        task_instruction_fields: Optional[Sequence[str]] = None,
        task_name_fallback: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not task_instruction_path:
            raise ValueError(
                "vg_event_task_caption: task_instruction_path is required -- the QC "
                "caption tree has no instruction field"
            )
        if isinstance(task_instruction_path, str):
            task_instruction_path = [task_instruction_path]
        if isinstance(task_instruction_path, dict):
            validate_structured_instruction_path(task_instruction_path)
            self.task_instruction_path = {
                k: [str(t) for t in task_instruction_path.get(k) or []] for k in ("hq", "lq")
            }
        else:
            templates = [str(t) for t in task_instruction_path]
            self.task_instruction_path = {"hq": templates, "lq": templates}
        fields = list(task_instruction_fields or ["instruction"])
        if not fields:
            raise ValueError("vg_event_task_caption: task_instruction_fields must be non-empty")
        self.task_instruction_fields: Tuple[str, ...] = tuple(str(f) for f in fields)
        self.task_name_fallback = bool(task_name_fallback)
        self._qc_cache: Dict[Tuple[str, Optional[bool]], Optional[Dict[str, Any]]] = {}
        self._output_keys = frozenset(
            set(self._output_keys) | {"event_caption", "instruction_source"}
        )

    # ------------------------------------------------------------------
    def process(
        self,
        episode: Episode,
        sample_name: Optional[str] = None,
        frame_idx: int = 0,
        rng: Optional[random.Random] = None,
        event_caption: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        rng_obj: Any = rng if rng is not None else random
        is_train = kwargs.get("is_train", True)

        if event_caption is not None:
            caption = normalize_caption_text(str(event_caption))
        else:
            caption = self._event_caption_text(
                episode, sample_name, frame_idx, rng=rng_obj if is_train else None
            )

        prompt, source = self._task_instruction(episode, rng=rng_obj if is_train else None)
        cfg_ratio = self._compute_cfg_ratio(episode)
        if is_train and cfg_ratio > 0.0 and rng_obj.random() < cfg_ratio:
            prompt, source = "", "cfg_dropped"

        return {
            "instruction_text": prompt,
            "prefix_text": prompt,
            "postfix_text": "",
            "cfg_ratio": cfg_ratio,
            "event_caption": caption,
            "instruction_source": source,
        }

    # ------------------------------------------------------------------
    def _event_caption_text(
        self, episode: Episode, sample_name: Optional[str], frame_idx: int, rng: Any
    ) -> str:
        """The sub-episode's own caption, or ``""``; ``rng=None`` = canonical."""
        source = episode.event_caption_source
        if source is None or source == "instruction":
            return ""
        info = self._qc_info(episode)
        if not info:
            return ""
        if sample_name and isinstance(info.get(sample_name), dict):
            info = info[sample_name]
        events = info.get(source)
        if not isinstance(events, dict) or not events:
            return ""
        bounds = (
            tuple(int(b) for b in episode.event_bounds)
            if episode.event_bounds is not None
            else None
        )
        raw: Any = None
        for event_index, value in events.items():
            parsed = self._parse_event_index(event_index)
            if parsed is None:
                continue
            if bounds is not None and parsed == bounds:
                raw = value
                break
            if raw is None and parsed[0] <= frame_idx < parsed[1]:
                raw = value
        return self._pick_text(raw, rng)

    def _qc_info(self, episode: Episode) -> Optional[Dict[str, Any]]:
        """The QC annotation dict of this episode, from ``instruction_path`` on
        the tier the slice used (the loader EventClipFilter uses)."""
        hq = None if episode.hq_caption is None else bool(episode.hq_caption)
        key = (episode.path, hq)
        if key not in self._qc_cache:
            if len(self._qc_cache) >= 4096:
                self._qc_cache.clear()
            self._qc_cache[key] = load_event_instruction_info(
                episode, instruction_path=self.instruction_path, hq_caption=hq
            )
        return self._qc_cache[key]

    def _task_instruction(self, episode: Episode, rng: Any) -> Tuple[str, str]:
        tier = "lq" if episode.hq_caption is False else "hq"
        info = _merge_instruction_templates(
            self.task_instruction_path[tier],
            os.path.basename(os.path.normpath(episode.path)),
            _template_fields(episode.path),
        )
        for name in self.task_instruction_fields:
            text = self._pick_text(info.get(name), rng)
            if text:
                return text, "task_file"
        if is_nonempty_caption(episode.instruction):
            return normalize_caption_text(str(episode.instruction)), "episode"
        name = str(episode.task_name or "")
        if self.task_name_fallback and _WORDY_TASK_NAME.match(name):
            return normalize_caption_text(re.sub(r"[_\-]+", " ", name)), "task_name"
        return "", "none"

    def _pick_text(self, raw: Any, rng: Any) -> str:
        """str -> normalized; list -> one paraphrase (``rng=None``: the first);
        dict -> the base weighted field pick."""
        if isinstance(raw, list):
            items = [x for x in raw if is_nonempty_caption(x)]
            if not items:
                return ""
            raw = items[0] if rng is None else rng.choice(items)
        elif isinstance(raw, dict):
            return resolve_distribute_caption(raw, self.distribute_value_field_weights, rng=rng)
        text = normalize_caption_text(str(raw or ""))
        return text if is_nonempty_caption(text) else ""


def _template_fields(path: str) -> Dict[str, str]:
    """Template fields of ``load_event_instruction_info`` for an episode path."""
    parts: List[str] = [s for s in path.split("/") if s]
    return {
        "robot4": parts[-4] if len(parts) >= 4 else "",
        "robot_id": parts[-3] if len(parts) >= 3 else "",
        "topic_id": parts[-2] if len(parts) >= 2 else "",
        "topic_path": "/" + "/".join(parts[:-1]) if len(parts) >= 2 else "",
    }


__all__ = ["VGEventTaskCaptionTextProcessor"]
