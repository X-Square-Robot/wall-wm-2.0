"""VGTextProcessor whose PROMPT is the QC caption of the sampled window.

``type: vg_window_caption``. Same parameters as ``type: vg`` (``instruction_path``,
``event_caption_path``, ``event_caption_sources``, ``event_caption_horizon``, ...),
plus:

eval_caption_sources:
    Caption fields used when ``is_train`` is False. Default: ``event_caption_
    sources`` with any ``_aug`` suffix stripped, so training can draw
    paraphrases from the ``*_aug`` lists while evaluation reads the canonical
    text deterministically.

Behaviour. ``type: vg`` prompts with the episode's task instruction and only
carries the window caption as the side output ``event_caption``; under a
fixed-window recipe (no EventClipFilter) every sample of an episode therefore
gets the same prompt. Here the caption of the window ``[frame_idx, frame_idx
+ event_caption_horizon)`` -- every segment of the first configured caption
field that overlaps it by ``event_caption_min_overlap`` frames, in time order
-- becomes ``instruction_text`` / ``prefix_text`` whenever it is non-empty;
the task instruction is the fallback for windows and episodes without a QC
caption. CFG dropping applies to the final prompt exactly as in ``type: vg``.
``event_caption`` is still emitted (train: the same text as the prompt source;
eval: the canonical fields). ``caption_prompt_source`` says which one was used
(``"window_caption"`` | ``"instruction"`` | ``"cfg_dropped"``).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from x2robot_dataset_v2.common.caption_utils import (
    is_nonempty_caption,
    normalize_caption_text,
    resolve_distribute_caption,
)
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import register_text_processor
from x2robot_dataset_v2.processors.text.vg_text_processor import VGTextProcessor

AUG_SUFFIX = "_aug"


@register_text_processor("vg_window_caption")
class VGWindowCaptionTextProcessor(VGTextProcessor):
    """See the module docstring."""

    def __init__(
        self,
        *,
        eval_caption_sources: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.event_caption_path is None:
            raise ValueError(
                "vg_window_caption: event_caption_path (and event_caption_sources / "
                "event_caption_horizon) must be configured -- the window caption is the prompt"
            )
        if eval_caption_sources is None:
            eval_caption_sources = [
                s[: -len(AUG_SUFFIX)] if s.endswith(AUG_SUFFIX) else s
                for s in self.event_caption_sources
            ]
        eval_caption_sources = [str(s) for s in eval_caption_sources]
        if not eval_caption_sources:
            raise ValueError("vg_window_caption: eval_caption_sources must name at least one field")
        self.eval_caption_sources: Tuple[str, ...] = tuple(dict.fromkeys(eval_caption_sources))
        self._output_keys = frozenset(set(self._output_keys) | {"caption_prompt_source"})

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

        if is_train:
            window = self._resolve_window_event_caption(episode, sample_name, frame_idx, rng=rng)
        else:
            window = self._window_caption(episode, sample_name, frame_idx, self.eval_caption_sources, rng=None)

        if is_nonempty_caption(window):
            prompt, source = window, "window_caption"
        else:
            if event_caption is not None:
                raw: Any = event_caption
            else:
                raw = self._resolve_event_caption(
                    episode, sample_name, frame_idx, rng=rng_obj, is_train=is_train
                )
            if isinstance(raw, (dict, list)):
                prompt = resolve_distribute_caption(raw, self.distribute_value_field_weights, rng=rng)
            else:
                prompt = normalize_caption_text(str(raw or ""))
            source = "instruction"

        cfg_ratio = self._compute_cfg_ratio(episode)
        if is_train and cfg_ratio > 0.0 and rng_obj.random() < cfg_ratio:
            prompt, source = "", "cfg_dropped"

        return {
            "instruction_text": prompt,
            "prefix_text": prompt,
            "postfix_text": "",
            "cfg_ratio": cfg_ratio,
            "event_caption": window,
            "caption_prompt_source": source,
        }

    # ------------------------------------------------------------------
    def _window_caption(
        self,
        episode: Episode,
        sample_name: Optional[str],
        frame_idx: int,
        sources: Sequence[str],
        rng: Any = None,
    ) -> str:
        """``_resolve_window_event_caption`` over an explicit field list; with
        ``rng=None`` list-valued segments take their first (canonical) entry."""
        info = self._event_caption_info(episode, sample_name)
        if not info:
            return ""
        field = None
        for name in sources:
            value = info.get(name)
            if isinstance(value, dict) and value:
                field = value
                break
        if field is None:
            return ""
        start = int(frame_idx)
        end = start + int(self.event_caption_horizon)
        hits: List[Tuple[int, int, Any]] = []
        for key, raw in field.items():
            parsed = self._parse_event_index(key)
            if parsed is None:
                continue
            seg_start, seg_end = parsed
            if min(seg_end, end) - max(seg_start, start) >= self.event_caption_min_overlap:
                hits.append((seg_start, seg_end, raw))
        hits.sort(key=lambda t: (t[0], t[1]))
        pieces: List[str] = []
        for _s, _e, raw in hits:
            if isinstance(raw, list):
                text = normalize_caption_text(str(raw[0] if raw else ""))
            elif isinstance(raw, dict):
                text = resolve_distribute_caption(raw, self.distribute_value_field_weights, rng=rng)
            else:
                text = normalize_caption_text(str(raw or ""))
            if is_nonempty_caption(text):
                pieces.append(self._terminate_sentence(text.strip()))
        return self.event_caption_joiner.join(pieces)


__all__ = ["VGWindowCaptionTextProcessor"]
