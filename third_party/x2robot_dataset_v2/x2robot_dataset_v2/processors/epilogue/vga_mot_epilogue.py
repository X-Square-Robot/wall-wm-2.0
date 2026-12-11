"""``"vga"``'s v1-style video+action batch, plus a sparse, far-past video
history per row with an explicit per-row valid length -- MoT chunk-AR
training's video-tower K/V prefix. Registered under ``"vga_mot"``.

The history frames are decoded, resized and (when configured) augmented by
the vision processor like every other frame: the paired window strategy
must be ``sparse_history_window``, which places ``history_length`` sparse
slots ahead of the current frame in ``image_observations`` and reports in
``frame_index_result.history_valid_mask`` which of them are real (a slot
that fell before the episode start is padding). This epilogue only stacks
those frames, zero-fills the padding slots, and turns the strategy's raw
frame numbers into RoPE lattice indices. It never decodes anything itself,
so it runs per batch in constant time and does not care how a corpus stores
its video.

Output keys added to ``vga``'s contract (all absent when
``num_history_frames == 0``):

- ``video_history_obs``: ``{viewN: [B, N, H, W, C] uint8}``, real slots
  right-aligned, padding slots all-zero;
- ``video_history_valid_len``: ``[B]`` long, real slots per row;
- ``video_history_valid_len_max``: int;
- ``video_history_frame_indices``: ``[B, N]`` long, ``(frame - st_frame) //
  video_rope_stride`` for real slots, 0 for padding;
- ``video_current_frame_index``: ``[B]`` long, same unit for the anchor.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from x2robot_dataset_v2.common.constants import canonical_view_sort_key
from x2robot_dataset_v2.processors.epilogue.base import register_epilogue
from x2robot_dataset_v2.processors.epilogue.vga_epilogue import VGAEpilogueProcessor
from x2robot_dataset_v2.strategies.window_strategy import SparseHistoryWindowStrategy

HISTORY_OUTPUT_KEYS = frozenset(
    {
        "video_history_obs",
        "video_history_valid_len",
        "video_history_valid_len_max",
        "video_history_frame_indices",
        "video_current_frame_index",
        "video_history_raw_steps",
    }
)


def _unwrap_current_index(frame_index_result: Any, row: int, *, batch_size: int) -> int:
    """Row ``row``'s current_index out of a (collated) ``frame_index_result``;
    the container's own length is asserted against ``batch_size`` so a
    disagreement fails loudly instead of reading row 0 for every row."""
    current = (
        frame_index_result.get("current_index")
        if isinstance(frame_index_result, dict)
        else None
    )
    if current is None:
        raise ValueError("frame_index_result.current_index is required")
    if isinstance(current, torch.Tensor):
        flat = current.flatten()
        if flat.numel() != batch_size:
            raise ValueError(
                "_unwrap_current_index: frame_index_result.current_index has "
                f"{flat.numel()} entries, expected batch_size={batch_size}"
            )
        return int(flat[row].item())
    if isinstance(current, (list, tuple)):
        if len(current) != batch_size:
            raise ValueError(
                "_unwrap_current_index: frame_index_result.current_index has "
                f"{len(current)} entries, expected batch_size={batch_size}"
            )
        return int(current[row])
    if batch_size != 1:
        raise ValueError(
            "_unwrap_current_index: frame_index_result.current_index is a "
            f"bare scalar but batch_size={batch_size} > 1"
        )
    return int(current)


def _as_row_matrix(
    value: Any, name: str, *, batch_size: int, width: int
) -> torch.Tensor:
    """A collated ``[B, N]`` field of ``frame_index_result`` as a tensor."""
    if value is None:
        raise ValueError(
            f"MotHistoryEpilogueProcessor requires frame_index_result.{name} -- "
            "is window.type 'sparse_history_window'?"
        )
    tensor = torch.as_tensor(np.asarray(value))
    if tensor.ndim == 1 and batch_size == 1:
        tensor = tensor.unsqueeze(0)
    if tuple(tensor.shape) != (batch_size, width):
        raise ValueError(
            f"MotHistoryEpilogueProcessor: frame_index_result.{name} has shape "
            f"{tuple(tensor.shape)}, expected ({batch_size}, {width})"
        )
    return tensor


def _pil_frames_to_tensor(frames: Sequence[Any]) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]))


@register_epilogue("vga_mot")
class MotHistoryEpilogueProcessor(VGAEpilogueProcessor):
    """``"vga"`` plus the sparse video history (module docstring).

    ``params`` (beyond ``VGAEpilogueProcessor``'s own, e.g. ``keep_unnorm``):

    - ``num_history_frames`` (required): history slots per row; ``0``
      disables history entirely (no ``video_history_*`` keys, any window
      strategy accepted).
    - ``history_stride`` (required when ``num_history_frames > 0``): raw
      frames between consecutive slots -- must equal the paired
      ``sparse_history_window``'s ``history_interval``.
    - ``prepend_episode_first_frame`` (default ``True``): must equal the
      strategy's ``pin_episode_first_frame``.
    - ``video_rope_stride`` (required when ``num_history_frames > 0``):
      raw-frame-to-RoPE-unit divisor for ``video_history_frame_indices`` /
      ``video_current_frame_index``; must divide ``history_stride``.

    The three strategy-mirroring params are cross-checked at construction
    (the model side reads them off this block, the frames come from the
    strategy; a drift between the two would silently train on a different
    lattice than the model was told).
    """

    def __init__(self, params=None, window_strategy=None) -> None:
        super().__init__(params, window_strategy=window_strategy)
        if "num_history_frames" not in self.params:
            raise ValueError(
                "processors.epilogue.params.num_history_frames is required "
                "for type 'vga_mot' (0 disables history)."
            )
        self.num_history_frames = int(self.params["num_history_frames"])
        if self.num_history_frames < 0:
            raise ValueError("num_history_frames must be >= 0")
        self.history_stride = 0
        self.video_rope_stride = 0
        self.prepend_episode_first_frame = bool(
            self.params.get("prepend_episode_first_frame", True)
        )
        if self.num_history_frames > 0:
            self._configure_history(window_strategy)
            self._output_keys = self._output_keys | HISTORY_OUTPUT_KEYS

    def _configure_history(self, window_strategy: Any) -> None:
        for name in ("history_stride", "video_rope_stride"):
            if name not in self.params:
                raise ValueError(
                    f"processors.epilogue.params.{name} is required when "
                    "num_history_frames > 0 (no default)."
                )
        self.history_stride = int(self.params["history_stride"])
        self.video_rope_stride = int(self.params["video_rope_stride"])
        if self.history_stride <= 0 or self.video_rope_stride <= 0:
            raise ValueError("history_stride and video_rope_stride must be positive")
        # Either the slots sit on the RoPE lattice (sparse still-frame
        # history: history_stride a multiple of video_rope_stride) or the
        # lattice sits on the slots (wall-x's mot_history_clip: frames every
        # video stride, one RoPE unit per VAE latent = several frames; the
        # model then ignores the per-frame indices and uses fixed offsets).
        if (
            self.history_stride % self.video_rope_stride != 0
            and self.video_rope_stride % self.history_stride != 0
        ):
            raise ValueError(
                f"processors.epilogue.params.history_stride={self.history_stride} "
                f"and video_rope_stride={self.video_rope_stride} must divide one "
                "another -- otherwise the integer division would bias each slot's "
                "RoPE spacing."
            )
        if not isinstance(window_strategy, SparseHistoryWindowStrategy):
            raise ValueError(
                "epilogue type 'vga_mot' with num_history_frames > 0 requires "
                "window.type: sparse_history_window (the strategy that puts the "
                f"history frames into image_observations); got "
                f"{type(window_strategy).__name__ if window_strategy is not None else None}."
            )
        checks = (
            (
                "num_history_frames",
                self.num_history_frames,
                "history_length",
                window_strategy.history_length,
            ),
            (
                "history_stride",
                self.history_stride,
                "history_interval",
                window_strategy.history_interval,
            ),
            (
                "prepend_episode_first_frame",
                self.prepend_episode_first_frame,
                "pin_episode_first_frame",
                window_strategy.pin_episode_first_frame,
            ),
        )
        for param, value, strategy_param, strategy_value in checks:
            if value != strategy_value:
                raise ValueError(
                    f"processors.epilogue.params.{param}={value!r} does not "
                    f"match window {strategy_param}={strategy_value!r} -- the "
                    "epilogue's declared lattice must equal the strategy's."
                )

    # ------------------------------------------------------------------

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        history = None
        if self.num_history_frames > 0:
            history = self._collect_history(batch)

        batch = super()._process_batch_impl(batch)

        if history is not None:
            batch.update(history)
        for key in (
            "_episode",
            "_decoder",
            "_window_strategy",
            "_config",
            "frame_index_result",
            "_takeover_target_bounds",
        ):
            batch.pop(key, None)
        return batch

    def _collect_history(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Read the history slots off ``image_observations`` /
        ``frame_index_result`` BEFORE the base epilogue consumes them."""
        episodes = batch.get("_episode")
        frame_result = batch.get("frame_index_result")
        image_observations = batch.get("image_observations")
        if (
            episodes is None
            or not isinstance(frame_result, dict)
            or image_observations is None
        ):
            raise ValueError(
                "MotHistoryEpilogueProcessor requires _episode, frame_index_result "
                "and image_observations in the collated batch"
            )
        batch_size = len(image_observations)
        if len(episodes) != batch_size:
            raise ValueError(
                "MotHistoryEpilogueProcessor: _episode has "
                f"{len(episodes)} rows but image_observations has {batch_size}"
            )
        raw_names = self._per_sample_name_lists(
            batch.get("camera_raw_names"), batch_size
        )
        if raw_names is None:
            raise ValueError("MotHistoryEpilogueProcessor requires camera_raw_names")
        logical_names = self._per_sample_name_lists(batch.get("camera_names"), batch_size)

        n = self.num_history_frames
        valid_mask = _as_row_matrix(
            frame_result.get("history_valid_mask"),
            "history_valid_mask",
            batch_size=batch_size,
            width=n,
        ).bool()
        history_indices = _as_row_matrix(
            frame_result.get("history_indices"),
            "history_indices",
            batch_size=batch_size,
            width=n,
        ).long()

        row_history: Dict[str, List[torch.Tensor]] = {}
        rope_rows: List[List[int]] = []
        current_rows: List[int] = []
        relative_rows = []
        for row in range(batch_size):
            episode = episodes[row]
            start = int(episode.st_frame)
            t0 = _unwrap_current_index(frame_result, row=row, batch_size=batch_size)
            relative_rows.append(history_indices[row] - t0)
            names_row = raw_names[row]
            logical_row = logical_names[row] if logical_names is not None else names_row
            sample_obs = image_observations[row]
            if not (len(sample_obs) == len(names_row) == len(logical_row)):
                raise ValueError(
                    f"MotHistoryEpilogueProcessor: row {row} has {len(sample_obs)} "
                    f"camera lists, {len(names_row)} raw names and {len(logical_row)} logical names"
                )
            # Match VGAEpilogueProcessor's current/future view slots exactly.
            # Raw camera filenames have different orders across data sources.
            order = sorted(range(len(names_row)), key=lambda i: canonical_view_sort_key(
                logical_row[i], names_row[i]))
            for slot_index, camera_index in enumerate(order, start=1):
                frames = sample_obs[camera_index]
                if len(frames) != n + 1:
                    raise ValueError(
                        f"MotHistoryEpilogueProcessor: row {row} camera "
                        f"{names_row[camera_index]!r} has {len(frames)} observation "
                        f"frames, expected {n} history + 1 current -- is "
                        "window.history_length == num_history_frames?"
                    )
                tensor = _pil_frames_to_tensor(frames[:n])
                tensor[~valid_mask[row]] = 0
                row_history.setdefault(f"view{slot_index}", []).append(tensor)
            rope = (history_indices[row] - start) // self.video_rope_stride
            rope_rows.append(
                torch.where(valid_mask[row], rope, torch.zeros_like(rope)).tolist()
            )
            current_rows.append((t0 - start) // self.video_rope_stride)

        valid_len = valid_mask.sum(dim=1).long()
        return {
            "video_history_obs": {
                slot: torch.stack(rows, dim=0) for slot, rows in row_history.items()
            },
            "video_history_valid_len": valid_len,
            "video_history_valid_len_max": int(valid_len.max()),
            "video_history_frame_indices": torch.tensor(rope_rows, dtype=torch.long),
            "video_current_frame_index": torch.tensor(current_rows, dtype=torch.long),
            "video_history_raw_steps": torch.stack(relative_rows),
        }


__all__ = ["MotHistoryEpilogueProcessor", "HISTORY_OUTPUT_KEYS"]
