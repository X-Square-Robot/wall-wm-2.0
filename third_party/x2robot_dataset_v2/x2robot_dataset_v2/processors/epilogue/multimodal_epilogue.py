"""MultimodalEpilogueProcessor -- conversation tokenization + labels."""

from __future__ import annotations

from typing import Any, Dict, Optional

from x2robot_dataset_v2.processors.epilogue.base import (
    EpilogueProcessor,
    register_epilogue,
)


@register_epilogue("multimodal")
class MultimodalEpilogueProcessor(EpilogueProcessor):
    """Multimodal pre-training post-processing: conversation tokenization + labels.

    Does not involve action/propri/special masks.  Suitable for multi-turn
    conversation datasets with images.

    Required ``params`` keys:

    - ``tokenizer_instance``: pre-instantiated tokenizer object
    - ``max_seq_length``: target sequence length (default 2048)
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, window_strategy=None) -> None:
        super().__init__(params, window_strategy=window_strategy)
        self.tokenizer = self.params.get("tokenizer_instance")
        self.hf_processor = self.params.get("hf_processor_instance")
        self.max_seq_length: int = self.params.get("max_seq_length", 2048)

        if self.tokenizer is None:
            processor_path = self.params.get("processor_path")
            if processor_path is not None:
                self._load_processor(processor_path)

    def _load_processor(self, processor_path: str) -> None:
        """Load tokenizer and HF processor from a pretrained model path."""
        from transformers import AutoProcessor

        hf_processor = AutoProcessor.from_pretrained(
            processor_path, use_fast=True,
        )
        tokenizer = hf_processor.tokenizer
        tokenizer.padding_side = self.params.get("padding_side", "left")

        if self.tokenizer is None:
            self.tokenizer = tokenizer
        if self.hf_processor is None:
            self.hf_processor = hf_processor

        self.REQUIRED_INPUT_KEYS = frozenset({
            "prefix_text", "image_observations",
        })
        self._output_keys = frozenset({
            "input_ids", "attention_mask", "labels",
        })

    # _process_vision is inherited from EpilogueProcessor base class

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the multimodal pipeline: vision -> image placeholders -> tokenize -> pad."""
        self.validate_inputs(frozenset(batch.keys()))
        batch = self._process_vision(batch)
        batch = self._replace_image_placeholders(batch)
        batch = self._tokenize_and_build_labels(batch)

        # Align key names with wallx epilogue so merge works correctly
        if "uid" in batch:
            batch["uids"] = batch.pop("uid")
        if "dataset_name" in batch:
            batch["dataset_names"] = batch["dataset_name"]

        return batch
