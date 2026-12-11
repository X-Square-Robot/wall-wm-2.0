"""VGEpilogueProcessor -- VG post-processing: image tokenization + labels."""

from __future__ import annotations

from typing import Any, Dict, Optional

from x2robot_dataset_v2.processors.epilogue.base import (
    EpilogueProcessor,
    register_epilogue,
)


@register_epilogue("vg")
class VGEpilogueProcessor(EpilogueProcessor):
    """VG post-processing: image tokenization + labels + padding.

    Does not involve action token encoding or proprioception injection.
    Suitable for video generation training.

    Required ``params`` keys:

    - ``tokenizer_instance``: pre-instantiated tokenizer object
    - ``max_seq_length``: target sequence length (default 4096)
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None, window_strategy=None) -> None:
        super().__init__(params, window_strategy=window_strategy)
        self.tokenizer = self.params.get("tokenizer_instance")
        self.max_seq_length: int = self.params.get("max_seq_length", 4096)

        self.REQUIRED_INPUT_KEYS = frozenset({
            "prefix_text", "image_observations",
        })
        self._output_keys = frozenset({
            "input_ids", "attention_mask", "labels",
        })

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the VG pipeline: image placeholders -> tokenize."""
        self.validate_inputs(frozenset(batch.keys()))
        batch = self._replace_image_placeholders(batch)
        batch = self._tokenize_and_build_labels(batch)
        return batch
