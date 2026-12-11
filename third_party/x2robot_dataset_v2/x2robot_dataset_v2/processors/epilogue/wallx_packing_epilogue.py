"""WallxPackingEpilogue — materialize/concat sample packing for wall-x.

Motivation
----------
The legacy packing path runs the wall-x epilogue TWICE — once as
``measure_pack_lengths`` (to size a bin) and once as ``process_batch`` (to
assemble it). Stochastic epilogue steps (``state_drop_prob`` /
``state_augmentation_prob`` in ``_prepare_proprioception``) re-roll between the
two runs, so the measured length can differ from the assembled length and the
packed row over/underflows ``pack_cutoff``. This never bit Libero
(``use_state_string_representation: false`` → no stochastic length) but breaks a
mixed dataset with stochastic state representations.

This subclass replaces the double run with **materialize once, concat many**:

- :meth:`materialize_sample` runs the per-sample finalization EXACTLY ONCE (all
  stochastic steps baked in) and returns a finalized per-sample tensor-dict;
- :meth:`concat_packed_bin` concatenates N such dicts into one block-diagonal
  packed batch, reusing the inherited (packing-aware) ``_build_wallx_masks`` /
  ``_apply_flow_training_layout`` — WITHOUT re-running any stochastic step.

Because the stochastic steps run once and the result is used directly, the
measure/assemble desync cannot occur; no per-sample RNG seeding is needed.

Multi-flow (``num_flow_samples > 1``): supported under packing. ``materialize_sample``
expands each action row to ``k*t_block`` action tokens before tokenizing, and the
inherited ``_apply_flow_training_layout`` builds the packed block-diagonal flow
layout (per-sub-sample ``flow_block_id`` reset 0..k-1, k tiled action fields,
k-averaged flow loss). Cross-sample AND within-sample flow-block isolation come
from the packing block-diagonal segment; the RoPE reset comes from
``flow_block_id`` (per-sample 0..k-1). Supported on both the 2D-mask backends
(``sdpa`` / ``flash_attention_2_ki`` / ``flash_attention_2_triton``) and
``flash_mask``: the FlashMask kernel confines each flow token's amin/amax block
scan to its own pack segment (qwen35_attention_mask.cu ``pack_block_start`` /
``pack_block_end``), so reusing 0..k-1 across sub-samples resolves to the
intra-segment block (no leak). Requires the per-segment FlashMask kernel build;
older xcompute builds ignore pack bounds on the flash path and would leak.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from x2robot_dataset_v2.processors.epilogue.base import register_epilogue
from x2robot_dataset_v2.processors.epilogue.wallx_epilogue import (
    WallxEpilogueProcessor,
)


# Per-sample tensor fields concatenated along the ACTION axis (dim 0). A
# no-action sample (e.g. VQA) leaves these absent → concat skips it.
_ACTION_AXIS_FIELDS = (
    "action_chunk",
    "dof_mask",
    "proprioception",
    "agent_pos_mask",
    "action_ar",
)
# Per-sample tensor fields concatenated along the IMAGE axis (dim 0).
_IMAGE_AXIS_FIELDS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_history",
    "image_grid_thw_history",
    "pixel_values_videos",
    "video_grid_thw",
)


@register_epilogue("wallx_packing")
class WallxPackingEpilogue(WallxEpilogueProcessor):
    """Materialize/concat packing variant of the wall-x epilogue.

    Instantiated by the loader factory when packing is requested; the non-packed
    :class:`WallXEpilogueProcessor` is left completely untouched.
    """

    # ------------------------------------------------------------------
    # Stage 1: per-sample materialization (runs the epilogue steps ONCE)
    # ------------------------------------------------------------------
    def materialize_sample(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Finalize ONE sample into a packing-ready tensor-dict.

        ``batch`` is a 1-sample collated dict (same shape the async loader feeds
        ``measure_pack_lengths``). Mirrors that method through the text-affecting
        steps, but KEEPS every output (not just the length). All stochastic steps
        (state drop/aug) execute here, once, and are baked into ``input_ids``.
        """
        self.validate_inputs(frozenset(batch.keys()))
        is_train = batch.get("is_train", True)

        batch = self._drop_actionless_prompt_rows(batch)
        batch = self._prepare_actions(batch)
        batch = self._filter_subtask_actions(batch)
        batch = self._encode_ar_actions(batch)
        if self.use_state_string_representation:
            batch = self._prepare_proprioception(batch, is_train=is_train)
        batch = self._process_vision(batch)
        batch = self._replace_image_placeholders(batch)
        # Multi-flow (num_flow_samples>1): expand each action row's single base
        # block of ``t_block`` action tokens into ``k*t_block`` BEFORE tokenizing,
        # so the materialized ``input_ids`` (and hence ``token_len``) already
        # account for the k tiled flow blocks that concat_packed_bin's flow layout
        # will consume. No-op for k==1 (byte-identical to the legacy path).
        batch = self._expand_flow_action_tokens_in_text(batch)

        # Unpadded per-subsample token rows (same helper the assembler will use).
        ids_list, labels_list = self._build_packing_token_rows(batch)
        if len(ids_list) != 1:
            raise ValueError(
                "materialize_sample expects a single-sample batch; got "
                f"{len(ids_list)} rows"
            )
        input_ids = ids_list[0]
        labels = labels_list[0]

        # Overlong guard (multi-flow): with num_flow_samples>1 the action block is
        # expanded to k*t_block tokens; a long-context sample can push its tail past
        # max_seq_length so tokenization TRUNCATES action tokens. The packed flow
        # layout later asserts exactly k*t_block action tokens per row and would
        # otherwise ValueError -> kill the whole run. Detect the truncation here and
        # DROP the sample (token_len=0 -> the async packed loader skips it), matching
        # the non-packed overlong-drop intent. No-op for k==1.
        if self.num_flow_samples > 1:
            _act_id = self.tokenizer.convert_tokens_to_ids("<|action|>")
            _n_act = sum(1 for _t in input_ids if _t == _act_id)
            _ac = batch.get("action_chunk")
            if _ac is not None and hasattr(_ac, "shape") and _ac.ndim >= 2:
                _expected = int(_ac.shape[0]) * self.num_flow_samples * int(_ac.shape[1])
                if _n_act != _expected:
                    return {
                        "input_ids": [],
                        "labels": [],
                        "token_len": 0,
                        "dataset_name": self._first(batch.get("dataset_name")),
                        "_meta": {
                            "uid": self._first(batch.get("uid")),
                            "dropped_overlong": True,
                        },
                    }

        materialized: Dict[str, Any] = {
            "input_ids": input_ids,      # List[int], unpadded
            "labels": labels,            # List[int], unpadded
            "token_len": len(input_ids),
            # meta collected per sample; dataset_name drives freq-aware chunking
            "dataset_name": self._first(batch.get("dataset_name")),
            "_meta": {
                "uid": self._first(batch.get("uid")),
            },
        }
        # Action-axis tensors (present only for action samples).
        for key in _ACTION_AXIS_FIELDS:
            val = batch.get(key)
            if val is not None:
                materialized[key] = val
        # Image-axis tensors.
        for key in _IMAGE_AXIS_FIELDS:
            val = batch.get(key)
            if val is not None:
                materialized[key] = val
        # Optional per-sample scalars forwarded verbatim.
        for key in ("sample_time", "_images_per_sample"):
            if key in batch and batch[key] is not None:
                materialized[key] = batch[key]
        # Per-sample cost features for load-balanced packing (consumed by the
        # loader's CostModel; inert until balancing is enabled). ViT cost tracks
        # image count (measured driver); n_patches kept for resolution-sensitive
        # families. All cheap scalars derived from what we already materialized.
        grid = batch.get("image_grid_thw")
        if grid is not None and hasattr(grid, "shape") and grid.numel():
            n_img = int(grid.shape[0])
            n_patches = int(grid.prod(dim=-1).sum().item())
        else:
            n_img, n_patches = 0, 0
        action_chunk = batch.get("action_chunk")
        n_action = (
            int(action_chunk.shape[0])
            if action_chunk is not None and hasattr(action_chunk, "shape")
            else 0
        )
        materialized["_cost_features"] = {
            "token_len": len(input_ids),
            "len": len(input_ids),
            "n_img": n_img,
            "n_patches": n_patches,
            "n_action": n_action,
        }
        return materialized

    # ------------------------------------------------------------------
    # Stage 2: bin assembly (concatenate N finalized dicts)
    # ------------------------------------------------------------------
    def concat_packed_bin(
        self,
        materialized: List[Dict[str, Any]],
        *,
        pack_cutoff: Optional[int] = None,
        pack_multiple_of: int = 1,
    ) -> Dict[str, Any]:
        """Concatenate N materialized samples into one block-diagonal batch.

        Reuses the inherited packing-aware ``_build_wallx_masks`` /
        ``_apply_flow_training_layout`` (k==1). No stochastic step re-runs — the
        packed ``input_ids`` come straight from the materialized rows.
        """
        if not materialized:
            raise ValueError("concat_packed_bin got an empty bin")

        # Default the layout knobs from params (the async loader injects
        # pack_cutoff / pack_multiple_of there via _configure_epilogue).
        if pack_cutoff is None:
            pack_cutoff = self.params.get("pack_cutoff")
        if pack_multiple_of == 1:
            pack_multiple_of = int(self.params.get("pack_multiple_of", 1) or 1)

        ids_list = [m["input_ids"] for m in materialized]
        labels_list = [m["labels"] for m in materialized]

        # (1) Block-diagonal id/label layout + cu_seqlens/pack_seq_lens (base).
        batch: Dict[str, Any] = {}
        batch = self._pack_token_rows(
            batch,
            ids_list,
            labels_list,
            pad_to=pack_cutoff,
            multiple_of=pack_multiple_of,
        )

        # (2) Action axis: concat only the samples that carry actions (skip VQA).
        action_members = [m for m in materialized if m.get("action_chunk") is not None]
        for key in _ACTION_AXIS_FIELDS:
            parts = [m[key] for m in action_members if m.get(key) is not None]
            if parts:
                batch[key] = torch.cat(parts, dim=0)

        # (3) Image axis.
        for key in _IMAGE_AXIS_FIELDS:
            parts = [m[key] for m in materialized if m.get(key) is not None]
            if parts:
                batch[key] = torch.cat(parts, dim=0)

        # (4) Metadata the mask builders index into. Under packing
        #     _resolve_action_row_indices returns range(n_action) and callers read
        #     dataset_name[i] for the i-th ACTION row — so dataset_name MUST be
        #     aligned with the compact action rows, not the full sample list
        #     (a no-action VQA sample interspersed would otherwise misalign the
        #     per-dataset chunk_size / flow_loss lookups). The full per-sample
        #     names are kept separately for downstream metadata/logging.
        batch["dataset_name"] = [m["dataset_name"] for m in action_members]
        batch["_pack_sample_dataset_names"] = [
            m["dataset_name"] for m in materialized
        ]
        _images = [
            m["_images_per_sample"] for m in materialized if "_images_per_sample" in m
        ]
        if _images:
            batch["_images_per_sample"] = [n for sub in _images for n in _as_list(sub)]
        _times = [m["sample_time"] for m in materialized if "sample_time" in m]
        if _times:
            batch["sample_time"] = _times

        # (5) Rebuild masks with the inherited packing-aware code (moe /
        #     positional / valid_flow / flow_loss). ar_ratio row-drop is a
        #     mask-only random; running it once here is fine (no length effect).
        batch = self._build_wallx_masks(batch)
        batch = self._apply_flow_training_layout(batch)

        # Forward per-subsample lengths to the model (block-diagonal FlashMask).
        if "pack_seq_lens" in batch and isinstance(batch.get("positional_masks"), dict):
            batch["positional_masks"]["pack_seq_lens"] = batch["pack_seq_lens"]

        batch["_packed_sample_count"] = len(materialized)
        return batch

    # ------------------------------------------------------------------
    @staticmethod
    def _first(value: Any) -> Any:
        if isinstance(value, (list, tuple)) and value:
            return value[0]
        return value


def _as_list(x: Any) -> List[Any]:
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]
