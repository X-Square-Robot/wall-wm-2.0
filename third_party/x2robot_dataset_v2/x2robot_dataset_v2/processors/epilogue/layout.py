"""Packed-sequence layout: the shared contract between the dataset-side packing
collator and the model-side (wall-x) block-diagonal / sequence-parallel attention.

For packing and sequence parallelism each *whole sample* is one attention block
(block-diagonal mask), so the only boundary information a packed row needs is the
ordered list of per-subsample token lengths. Intra-sample segment structure
(text / vision / action) is irrelevant to packing and deliberately omitted here —
the per-sample length the length kernel produces *is* the packing boundary.

``SequenceLayout`` is the single producer of:
  * ``cu_seqlens``              -> flash-attn varlen / flash_mask block boundaries
  * reset ``pack_position_ids_1d`` -> debug-only 1-D positions, each subsample restarts at 0
  * the SP-divisible padded length

Keeping this in one tiny, pure, dependency-light module lets both repos import the
*same* definition so the producer (dataset) and consumer (wall-x) can never drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import List

import torch


@dataclass(frozen=True)
class SequenceLayout:
    """The per-subsample token lengths of one packed row, in pack order.

    Example: packing three samples of lengths 40, 100, 30 ->
    ``SequenceLayout([40, 100, 30])``; total 170, cu_seqlens ``[0,40,140,170]``.
    """

    lengths: List[int]

    def __post_init__(self) -> None:
        if any(int(l) < 0 for l in self.lengths):
            raise ValueError(f"SequenceLayout: negative length in {self.lengths!r}")

    @property
    def total(self) -> int:
        return int(sum(self.lengths))

    @property
    def num_subsamples(self) -> int:
        return len(self.lengths)

    def cu_seqlens(self, dtype: torch.dtype = torch.int32) -> torch.Tensor:
        """``[0, l0, l0+l1, ...]`` — flash-attn varlen / flash_mask convention.

        Length is ``num_subsamples + 1``; the last entry equals ``total``.
        """
        return torch.tensor([0, *accumulate(int(l) for l in self.lengths)], dtype=dtype)

    def subsample_offsets(self) -> List[int]:
        """Start index of each subsample in the packed row (``cu_seqlens[:-1]``)."""
        return [0, *accumulate(int(l) for l in self.lengths)][:-1]

    def reset_position_ids(self, dtype: torch.dtype = torch.long) -> torch.Tensor:
        """1-D position ids that restart at 0 per subsample: ``0..l0-1, 0..l1-1, ...``

        This is the base (1-D RoPE) reset. For Qwen3.5 mRoPE the 3-D positions are
        built where ``image_grid_thw`` is available, but they reuse the *same*
        per-subsample reset boundary (``subsample_offsets``) so the rule is shared.
        """
        if not self.lengths:
            return torch.empty(0, dtype=dtype)
        return torch.cat([torch.arange(int(l), dtype=dtype) for l in self.lengths])

    def padded_total(self, multiple_of: int = 1) -> int:
        """Total length rounded up to a multiple of ``multiple_of``.

        Use with the sequence-parallel degree (and/or the packing cutoff) so a
        packed row splits evenly across the SP group. The pad amount is
        ``padded_total(m) - total``.
        """
        if multiple_of <= 1:
            return self.total
        t = self.total
        return ((t + multiple_of - 1) // multiple_of) * multiple_of


def pack_rows(
    input_ids_list: List[List[int]],
    *,
    pad_id: int,
    labels_list: "List[List[int]] | None" = None,
    pad_to: "int | None" = None,
    multiple_of: int = 1,
    ignore_index: int = -100,
) -> dict:
    """Concatenate per-subsample token rows into ONE packed row.

    The pure heart of sequence packing: it does *only* tensor assembly (no
    tokenizer, no decode), so it is trivially testable and reused by the epilogue
    packing path. Per-subsample ``input_ids`` (and optional ``labels``) are
    concatenated in order; the row is then padded.

    Padding target = ``max(total, pad_to or total)`` rounded up to ``multiple_of``
    (set ``multiple_of`` to the sequence-parallel degree so the row splits evenly;
    set ``pad_to`` to the packing cutoff for fixed-length rows). The pad amount is
    target - total.

    Returns a dict with batch dim 1:
      ``input_ids`` ``[1, L]``, ``attention_mask`` ``[1, L]`` (1 real / 0 pad),
      ``labels`` ``[1, L]`` (if given; pad -> ``ignore_index``),
      ``cu_seqlens`` ``[n+1]`` (block-diagonal boundaries),
      ``pack_position_ids_1d`` ``[L]`` (debug-only per-subsample reset; pad -> 0;
      Qwen3.5 builds model-facing 3-D mRoPE positions in WallX from ``pack_seq_lens``),
      ``layout`` the :class:`SequenceLayout`.
    """
    lengths = [int(len(x)) for x in input_ids_list]
    layout = SequenceLayout(lengths)
    total = layout.total
    target = max(total, int(pad_to) if pad_to is not None else total)
    if multiple_of > 1:
        target = ((target + multiple_of - 1) // multiple_of) * multiple_of

    input_ids = torch.full((1, target), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((1, target), dtype=torch.long)
    if total > 0:
        flat = torch.cat([torch.as_tensor(x, dtype=torch.long) for x in input_ids_list])
        input_ids[0, :total] = flat
        attention_mask[0, :total] = 1

    pack_position_ids_1d = torch.zeros(target, dtype=torch.long)
    pack_position_ids_1d[:total] = layout.reset_position_ids()

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "cu_seqlens": layout.cu_seqlens(),
        "pack_position_ids_1d": pack_position_ids_1d,
        "layout": layout,
    }
    if labels_list is not None:
        labels = torch.full((1, target), int(ignore_index), dtype=torch.long)
        if total > 0:
            flat_l = torch.cat([torch.as_tensor(x, dtype=torch.long) for x in labels_list])
            labels[0, :total] = flat_l
        out["labels"] = labels
    return out


__all__ = ["SequenceLayout", "pack_rows"]
