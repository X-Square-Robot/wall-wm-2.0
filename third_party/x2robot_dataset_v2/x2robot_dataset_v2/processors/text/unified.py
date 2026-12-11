"""TextProcessor -- unified factory/wrapper with strategy dispatch."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.processors.text.base import (
    TEXT_PROCESSOR_REGISTRY,
    BaseTextProcessor,
    _InstructionLoaderMixin,
)


class TextProcessor(BaseTextProcessor, _InstructionLoaderMixin):
    """Unified text processor with strategy dispatch.

    Can operate in two modes:

    1. **Direct mode**: instantiate directly with
       ``TextProcessor(tokenizer_mixin=..., instruction_path=...)``.

    2. **Strategy mode**: use ``TextProcessor.from_config(cfg)`` to create
       the appropriate strategy based on ``cfg["type"]``.

    Parameters
    ----------
    tokenizer_mixin :
        Optional tokenizer with ``tokenize(text) -> ids``.
    instruction_path :
        Optional list of instruction file path templates.
    strategy :
        Optional pre-built strategy instance. If set, ``process()`` delegates
        to the strategy.
    """

    def __init__(
        self,
        tokenizer_mixin: Optional[Any] = None,
        instruction_path: Optional[List[str]] = None,
        strategy: Optional[BaseTextProcessor] = None,
    ) -> None:
        _InstructionLoaderMixin.__init__(self, instruction_path=instruction_path)
        self.tokenizer_mixin = tokenizer_mixin
        self._strategy = strategy
        if self._strategy is not None:
            self._output_keys = self._strategy.output_keys
        else:
            self._output_keys = frozenset({"instruction_text"})

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "TextProcessor":
        """Create a TextProcessor from a config dict.

        Parameters
        ----------
        cfg : dict
            Must have ``"type"`` (str) key. Optional ``"params"`` (dict).
            May also contain ``"_globals"`` (injected by
            ``X2RobotDataset.from_config``); ``params.use_globals`` references
            are resolved into strategy params via ``resolve_params_with_globals``.

            Supported types: ``"simple"``, ``"embodied"``, ``"multimodal"``,
            ``"wallx"``.

        Returns
        -------
        TextProcessor
            With the appropriate internal strategy.
        """
        proc_type = cfg.get("type", "simple")

        strategy_cls = TEXT_PROCESSOR_REGISTRY.get(proc_type)
        if strategy_cls is None:
            raise ValueError(
                f"Unknown text processor type '{proc_type}'. "
                f"Available: {list(TEXT_PROCESSOR_REGISTRY.keys())}"
            )

        from x2robot_dataset_v2.common.globals_config import resolve_params_with_globals
        params = resolve_params_with_globals(cfg, strategy_cls)
        strategy = strategy_cls(**params)
        return cls(strategy=strategy)

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Pipeline entry: delegates to strategy's __call__ if available,
        otherwise falls back to BaseTextProcessor's default __call__."""
        if self._strategy is not None:
            return self._strategy(data)
        # Legacy mode (no strategy): use base __call__
        return super().__call__(data)

    # ------------------------------------------------------------------
    # Direct-call interface (backward compatible)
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
        """Process text for the given episode.

        If a strategy is set, delegates to it. Otherwise, uses the legacy
        simple processing logic.
        """
        if self._strategy is not None:
            result = self._strategy.process(
                episode, sample_name=sample_name, frame_idx=frame_idx,
                rng=rng, event_caption=event_caption, **kwargs,
            )
            # Apply tokenizer if configured
            if self.tokenizer_mixin is not None and "input_ids" not in result:
                text = result.get("instruction_text", "")
                result["input_ids"] = self.tokenizer_mixin.tokenize(text)
            return result

        # Legacy mode: simple instruction loading
        if event_caption:
            text = event_caption
            info = {"instruction": event_caption}
        else:
            info = self._get_instruction_info(episode)
            if sample_name and sample_name in info:
                sample_info = info[sample_name]
            else:
                sample_info = info
            text = sample_info.get("instruction", info.get("instruction", ""))

        result: Dict[str, Any] = {
            "instruction_text": text,
            "instruction_info": info,
        }
        if self.tokenizer_mixin is not None:
            result["input_ids"] = self.tokenizer_mixin.tokenize(text)
        return result


__all__ = ["TextProcessor"]
