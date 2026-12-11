"""VGTextProcessor -- event-level caption resolution for video generation.

v1 reference: ``vg_processor.get_frame_event_level`` caption handling:
distribute-field weighted sampling + per-clip CFG caption drop.

Pairs with ``EventClipFilter`` (slice mode): the filter stamps each event
sub-episode with ``event_caption_source`` + ``event_bounds``; this processor
resolves the actual caption text at ``__getitem__`` time:

1. Look up the event's caption from the recorded source field
   (``distribute`` / ``subtask_generation`` / ``human_segment_caption`` /
   ``action_caption``) by matching the recorded bounds, falling back to the
   plain ``instruction`` field -- or, when ``instruction_key_prob`` is
   configured, a per-sample weighted draw among the resolved
   ``instruction_info`` dict's top-level fields (e.g. ``instruction`` vs.
   ``detailed_instruction``), training only.
2. ``str`` captions are normalized (underscores to spaces, whitespace
   collapsed).  ``dict`` captions (Action100M ``plm_*`` / ``gpt_*`` fields)
   are resolved per-sample via ``distribute_value_field_weights`` -- each
   draw may pick a different field.
3. CFG caption drop: with probability ``cfg_ratio`` (fixed, or cosine-ramped
   by event length between ``cfg_min/max_frame_threshold``), the caption is
   blanked during training so the model learns the unconditional branch.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from x2robot_dataset_v2.common.caption_utils import (
    HQ_CAPTION_KEYS,
    compute_event_cfg_ratio,
    is_nonempty_caption,
    load_event_instruction_info,
    normalize_caption_text,
    resolve_distribute_caption,
    validate_structured_instruction_path,
)
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import (
    BaseTextProcessor,
    register_text_processor,
)


@register_text_processor("vg")
class VGTextProcessor(BaseTextProcessor):
    """Event-level VG caption processor (see module docstring).

    Instruction loading goes through the same helper as ``EventClipFilter``
    (``load_event_instruction_info``), so slice-time event selection and
    sample-time caption lookup always see the same annotations.

    Parameters
    ----------
    instruction_path:
        Instruction-file path templates (same as EventClipFilter's, so both
        see the same annotations).
    instruction_key_prob:
        Field-name -> weight mapping used ONLY for the plain-``instruction``
        fallback (step 1 above), e.g.
        ``{"instruction": 0.5, "detailed_instruction": 0.5}``.  Training only
        (mirrors ``cfg_ratio``'s ``is_train`` gating below); eval always uses
        the plain ``instruction`` field.  ``None`` (default): the plain
        ``instruction`` field, no draw.  Candidates are
        restricted, per episode, to configured keys present and non-empty in
        the resolved ``instruction_info``; weights are renormalized over just
        those, and the draw falls back to the plain ``instruction`` field
        when none of the configured keys are available for that episode
        (same semantics as ``WallxTaskInstructionTextProcessor``'s
        ``base_instruction_key_prob`` -- see
        ``_InstructionLoaderMixin._sample_instruction_from_keys``).
    distribute_value_field_weights:
        Field-name -> weight mapping for dict-valued ``distribute`` captions
        (e.g. ``{"plm_caption": 0.7, "plm_action": 0.3}``).  ``None`` uses
        the v1 fixed priority order.
    enable_cfg:
        Enable CFG caption dropping (default ``False``).
    cfg_fixed_ratio:
        Fixed drop probability.  When set (and ``enable_cfg``), overrides the
        dynamic ramp -- v1 used this for general video datasets
        (``cfg_general_fixed_ratio``); configure per-source in v2.
    cfg_min_ratio / cfg_max_ratio / cfg_min_frame_threshold / cfg_max_frame_threshold:
        Dynamic ramp parameters (v1 defaults: 0.0 / 1.0 / 121 / 300); the
        drop probability is cosine-interpolated by the event's valid frame
        count.
    """

    def __init__(
        self,
        instruction_path: Any = None,  # flat list (legacy) or {"hq": [...], "lq": [...]}
        instruction_key_prob: Optional[Dict[str, float]] = None,
        distribute_value_field_weights: Optional[Dict[str, float]] = None,
        enable_cfg: bool = False,
        cfg_fixed_ratio: Optional[float] = None,
        cfg_min_ratio: float = 0.0,
        cfg_max_ratio: float = 1.0,
        cfg_min_frame_threshold: int = 121,
        cfg_max_frame_threshold: int = 300,
        event_caption_path: Any = None,
        event_caption_sources: Optional[Sequence[str]] = None,
        event_caption_horizon: Optional[int] = None,
        event_caption_min_overlap: int = 1,
        event_caption_joiner: str = " ",
        **kwargs: Any,
    ) -> None:
        validate_structured_instruction_path(instruction_path)
        self.instruction_path = instruction_path
        # Optional second output, ``event_caption``: the HQ event caption(s)
        # covering the sampled window ``[frame_idx, frame_idx + horizon)``,
        # independent of what ``instruction_text`` carries (see the class
        # docstring). ``None`` (default) == no lookup, no output key.
        self.event_caption_path = self._normalize_event_caption_path(event_caption_path)
        self.event_caption_sources = tuple(
            event_caption_sources
            if event_caption_sources is not None
            else HQ_CAPTION_KEYS
        )
        self.event_caption_horizon = event_caption_horizon
        self.event_caption_min_overlap = int(event_caption_min_overlap)
        self.event_caption_joiner = str(event_caption_joiner)
        if self.event_caption_path is not None:
            if not self.event_caption_sources:
                raise ValueError(
                    "event_caption_sources must name at least one caption field"
                )
            if event_caption_horizon is None or int(event_caption_horizon) <= 0:
                raise ValueError(
                    "event_caption_path requires event_caption_horizon (> 0): the window "
                    "length, in episode frames, that the caption must describe -- pass the "
                    "recipe's action_horizon, never a literal."
                )
            self.event_caption_horizon = int(event_caption_horizon)
            if self.event_caption_min_overlap <= 0:
                raise ValueError("event_caption_min_overlap must be >= 1")
        self._event_caption_info_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        # None (default): the plain `instruction` field, no rng draw; an
        # explicit mapping opts into weighted sampling (see
        # _sample_instruction_field / _resolve_event_caption).
        self.instruction_key_prob = instruction_key_prob
        self._info_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self.distribute_value_field_weights = distribute_value_field_weights
        self.enable_cfg = bool(enable_cfg)
        self.cfg_fixed_ratio = cfg_fixed_ratio
        self.cfg_min_ratio = float(cfg_min_ratio)
        self.cfg_max_ratio = float(cfg_max_ratio)
        self.cfg_min_frame_threshold = int(cfg_min_frame_threshold)
        self.cfg_max_frame_threshold = int(cfg_max_frame_threshold)

        self.REQUIRED_INPUT_KEYS = frozenset()
        output_keys = {"instruction_text", "prefix_text", "postfix_text", "cfg_ratio"}
        if self.event_caption_path is not None:
            output_keys.add("event_caption")
        self._output_keys = frozenset(output_keys)

    # ------------------------------------------------------------------
    # Core interface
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
            raw_caption: Any = event_caption
        else:
            raw_caption = self._resolve_event_caption(
                episode,
                sample_name,
                frame_idx,
                rng=rng_obj,
                is_train=is_train,
            )

        if isinstance(raw_caption, (dict, list)):
            # Sample-time selection: dict -> weighted field pick (Action100M),
            # list -> uniform paraphrase pick (text augmentation). v1 does not
            # re-normalize these.
            caption = resolve_distribute_caption(
                raw_caption,
                self.distribute_value_field_weights,
                rng=rng,
            )
        else:
            caption = normalize_caption_text(str(raw_caption or ""))

        cfg_ratio = self._compute_cfg_ratio(episode)
        if is_train and cfg_ratio > 0.0 and rng_obj.random() < cfg_ratio:
            caption = ""

        result = {
            "instruction_text": caption,
            "prefix_text": caption,
            "postfix_text": "",
            "cfg_ratio": cfg_ratio,
        }
        if self.event_caption_path is not None:
            # Never CFG-dropped here: a consumer that wants an unconditional
            # mode handles it itself (an empty string means "no caption").
            result["event_caption"] = self._resolve_window_event_caption(
                episode, sample_name, frame_idx, rng=rng
            )
        return result

    # ------------------------------------------------------------------
    # Window event caption (the optional ``event_caption`` output)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_event_caption_path(value: Any) -> Optional[Dict[str, List[str]]]:
        """Templates for the caption files, always in structured form (so
        ``load_event_instruction_info`` uses them as the ONLY source and
        never falls back to a topic-local or per-episode ``instruction.json``,
        which for some releases is a degenerate one-segment copy of the task
        instruction). A plain list/str is taken as the ``hq`` tier."""
        if value is None:
            return None
        if isinstance(value, str):
            value = [value]
        if isinstance(value, (list, tuple)):
            value = {"hq": list(value)}
        if not isinstance(value, dict):
            raise TypeError(
                "event_caption_path must be a template, a list of templates or {'hq': [...]}"
            )
        validate_structured_instruction_path(value)
        if not any(value.get(t) for t in ("hq", "lq")):
            raise ValueError("event_caption_path must contain at least one template")
        return value

    def _event_caption_info(
        self, episode: Episode, sample_name: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        key = episode.path
        if key in self._event_caption_info_cache:
            return self._event_caption_info_cache[key]
        hq = (
            None
            if (self.event_caption_path.get("hq") and self.event_caption_path.get("lq"))
            else bool(self.event_caption_path.get("hq"))
        )
        info = load_event_instruction_info(
            episode, instruction_path=self.event_caption_path, hq_caption=hq
        )
        if (
            info is not None
            and sample_name
            and sample_name in info
            and isinstance(info[sample_name], dict)
        ):
            info = info[sample_name]
        if len(self._event_caption_info_cache) >= 4096:
            self._event_caption_info_cache.clear()
        self._event_caption_info_cache[key] = info
        return info

    def _resolve_window_event_caption(
        self,
        episode: Episode,
        sample_name: Optional[str],
        frame_idx: int,
        rng: Any = None,
    ) -> str:
        """The caption of the window ``[frame_idx, frame_idx + horizon)``:
        every segment of the first configured source field that overlaps
        the window by at least ``event_caption_min_overlap`` frames, in
        time order, joined with ``event_caption_joiner``. Segment keys are
        ``"start end"`` half-open frame ranges in the same units as
        ``frame_idx``; list-valued segments (paraphrases) draw one entry
        with ``rng``, dict-valued ones follow ``distribute_value_field_
        weights``. ``""`` when the episode has no caption file, no usable
        field, or no overlapping segment."""
        info = self._event_caption_info(episode, sample_name)
        if not info:
            return ""
        field = None
        for name in self.event_caption_sources:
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
            overlap = min(seg_end, end) - max(seg_start, start)
            if overlap >= self.event_caption_min_overlap:
                hits.append((seg_start, seg_end, raw))
        hits.sort(key=lambda t: (t[0], t[1]))
        pieces: List[str] = []
        for _s, _e, raw in hits:
            if isinstance(raw, (dict, list)):
                text = resolve_distribute_caption(
                    raw, self.distribute_value_field_weights, rng=rng
                )
            else:
                text = normalize_caption_text(str(raw or ""))
            if is_nonempty_caption(text):
                pieces.append(self._terminate_sentence(text.strip()))
        return self.event_caption_joiner.join(pieces)

    @staticmethod
    def _terminate_sentence(text: str) -> str:
        """Segments are joined into one caption: give each a terminator so
        "...on the desktop Dual arms retract" cannot happen."""
        return text if text[-1] in ".!?。！？;" else text + "."

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_event_caption(
        self,
        episode: Episode,
        sample_name: Optional[str],
        frame_idx: int,
        rng: Any = None,
        is_train: bool = True,
    ) -> Any:
        """Look up the raw caption value for this event sub-episode.

        Match priority within the recorded source field:

        1. Exact ``event_bounds`` match (the event this sub-episode was
           sliced from).
        2. Range containment of ``frame_idx`` (robustness fallback).
        3. Plain ``instruction`` / ``episode.instruction`` -- or, when
           ``instruction_key_prob`` is configured and ``is_train``, a
           weighted draw among ``instruction_key_prob``'s keys (see
           ``_sample_instruction_field``). Eval always takes the plain
           ``instruction`` field, matching ``cfg_ratio``'s ``is_train``
           gating below.
        """
        # Load the same instruction partition the slice used. EventClipFilter
        # stamps ``hq_caption`` on the sub-episode, so prefer that explicit
        # tier flag. Fall back to inferring it from a legacy HQ source-field
        # name only for sub-episodes cached before the flag was stamped (a
        # caption_sources field may not be a legacy HQ key, so the flag is the
        # authoritative signal).
        if episode.hq_caption is not None:
            hq = bool(episode.hq_caption)
        elif episode.event_caption_source is not None:
            hq = episode.event_caption_source in HQ_CAPTION_KEYS
        else:
            hq = None
        cache_key = (episode.path, hq)
        if cache_key in self._info_cache:
            info = self._info_cache[cache_key]
        else:
            info = load_event_instruction_info(
                episode,
                instruction_path=self.instruction_path,
                hq_caption=hq,
            )
            # Bounded per-episode memo: the heavy lifting (file parse) is the
            # LRU in caption_utils._load_instruction_file; this layer only
            # skips the per-call dict lookup, so cap it instead of holding
            # every episode's annotation dict per DataLoader worker forever.
            if len(self._info_cache) >= 4096:
                self._info_cache.clear()
            self._info_cache[cache_key] = info
        if info is None:
            return episode.instruction or ""
        if sample_name and sample_name in info:
            info = info[sample_name]

        source = episode.event_caption_source
        if source is not None and source != "instruction":
            events = info.get(source)
            if isinstance(events, dict) and events:
                bounds = (
                    tuple(int(b) for b in episode.event_bounds)
                    if episode.event_bounds is not None
                    else None
                )
                containment_match: Any = None
                for event_index, caption in events.items():
                    parsed = self._parse_event_index(event_index)
                    if parsed is None:
                        continue
                    if bounds is not None and parsed == bounds:
                        return caption
                    if containment_match is None and parsed[0] <= frame_idx < parsed[1]:
                        containment_match = caption
                if containment_match is not None:
                    return containment_match

        if is_train and self.instruction_key_prob is not None:
            instruction = self._sample_instruction_field(info, rng)
        else:
            instruction = info.get("instruction")
        if instruction:
            return instruction
        return episode.instruction or ""

    def _sample_instruction_field(self, info: Dict[str, Any], rng: Any) -> str:
        """Weighted draw among ``instruction_key_prob``'s keys (training only).

        Same rule as ``_InstructionLoaderMixin._sample_instruction_from_keys``
        (``processors/text/base.py``, ``WallxTaskInstructionTextProcessor``'s
        ``base_instruction_key_prob``): candidates are restricted to configured
        keys present and non-empty in ``info``, weights are renormalized over
        just those, and the draw falls back to the plain ``instruction`` field
        when none of the configured keys are available for this episode (not
        every episode carries every field, so the gap degrades silently).
        """
        exist_key = {
            k: w
            for k, w in self.instruction_key_prob.items()
            if k in info and info[k] != ""
        }
        if not exist_key:
            return info.get("instruction") or ""

        total = sum(exist_key.values())
        weights = [v / total for v in exist_key.values()]
        chosen = rng.choices(list(exist_key.keys()), weights=weights, k=1)[0]
        value = info[chosen]
        if isinstance(value, list):
            value = rng.choice(value)
        text = "" if value is None else str(value)
        words = text.split(" ")
        if len(words) > 128:
            text = " ".join(words[:128])
        return text

    @staticmethod
    def _parse_event_index(event_index: str) -> Optional[Tuple[int, int]]:
        try:
            parts = str(event_index).strip().split()
            return int(parts[0]), int(parts[1])
        except (ValueError, IndexError):
            return None

    def _compute_cfg_ratio(self, episode: Episode) -> float:
        if not self.enable_cfg:
            return 0.0
        if self.cfg_fixed_ratio is not None:
            return float(self.cfg_fixed_ratio)
        event_length = (
            len(episode.no_static_frames)
            if episode.no_static_frames is not None
            else max(0, episode.ed_frame - episode.st_frame)
        )
        return compute_event_cfg_ratio(
            event_length,
            cfg_min_ratio=self.cfg_min_ratio,
            cfg_max_ratio=self.cfg_max_ratio,
            cfg_min_frame_threshold=self.cfg_min_frame_threshold,
            cfg_max_frame_threshold=self.cfg_max_frame_threshold,
        )


__all__ = ["VGTextProcessor"]
