"""WallxEpilogueProcessor -- wall-x VLA training pipeline."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from x2robot_dataset_v2.processors.epilogue.base import (
    EpilogueProcessor,
    register_epilogue,
)
from x2robot_dataset_v2.processors.epilogue.vla_epilogue import (
    VLAEpilogueProcessor,
)
from x2robot_dataset_v2.processors.epilogue.state_string import (
    format_state_string,
    normalize_state_string_keep_dims_by_dataset,
)

logger = logging.getLogger(__name__)


@register_epilogue("wallx")
@register_epilogue("mixed")  # backward-compat alias: wallx handles mixed batches natively
class WallxEpilogueProcessor(EpilogueProcessor):
    # Default whitelist used unless ``output_keys: null`` disables filtering.
    # Derived from the union of consumed kwargs in:
    #   - wall_x/model/qact/qwen3_5/modeling_qwen3_5_act.py (forward)
    #   - wall_x/model/qact/qwen2_5/modeling_qwen2_5_vl_act.py (train_step_forward)
    # Generator outputs (e.g. ``sample_time``) are injected AFTER epilogue in
    # ``collate_fn`` and bypass this filter naturally -- they don't need to
    # be listed here.
    _default_output_keys = frozenset({
        # text
        "input_ids", "attention_mask", "labels",
        # vision
        "pixel_values", "image_grid_thw",
        "pixel_values_history", "image_grid_thw_history", "history_image_mask",
        "pixel_values_videos", "video_grid_thw",
        # action / state
        "action_chunk", "dof_mask",
        "proprioception", "agent_pos_mask",
        # masks
        "moe_token_types", "positional_masks", "flow_loss_mask",
        # epilogue-generated flow time (optional; legacy generators still work)
        "sample_time",
        # qwen3.5-only
        "mm_token_type_ids",
    })

    """Batch-level post-processing aligned with wall-x training pipeline.

    Unlike :class:`VLAEpilogueProcessor`, this class does **not** contain any
    normalizer.  All action and proprioception data arrive **pre-normalized**
    from the sample-level ``ActionProcessor``.

    The 7-step pipeline:

    1. :meth:`_prepare_actions` -- slice action/flow/AR windows, build DOF masks
    2. :meth:`_encode_ar_actions` -- encode AR actions to tokens, replace
       ``<|action_ar|>`` placeholders in text
    3. :meth:`_prepare_proprioception` -- discretize pre-normalized proprioception,
       replace ``<|propri|>`` placeholders
    4. :meth:`_process_vision` -- run HF image processor to produce
       ``pixel_values`` + ``image_grid_thw``
    5. :meth:`_replace_image_placeholders` -- expand ``<|image_pad|>`` tokens
    6. :meth:`_tokenize_and_build_labels` -- tokenization + label generation
    7. :meth:`_build_wallx_masks` -- MoE / positional / flow-loss masks

    Required ``params`` keys:

    - ``tokenizer_instance``: pre-instantiated HF tokenizer
    - ``hf_processor_instance``: pre-instantiated HF processor (e.g.
      ``Qwen2VLProcessor``) with ``.image_processor`` attribute for
      generating ``pixel_values`` and ``image_grid_thw``

    Optional ``params`` keys:

    - ``action_tokenizer_instance``: action tokenizer with
      ``encode_to_tokens()`` (required only if ``action_horizon_ar > 0``)
    - ``action_horizon``: flow action horizon (default 0)
    - ``action_horizon_ar``: AR action horizon (default 0)
    - ``freq_mapping``: ``{dataset_name: int}`` mapping dataset types to
      their control frequencies for chunk size clamping
    - ``state_bins``: number of proprioception discretization bins (default 256)
    - ``state_augmentation_prob``: probability of masking propri dims (default 0.0)
    - ``state_augmentation_dims``: which dims to augment (default None = all)
    - ``state_string_keep_dims_by_dataset``: optional
      ``{dataset_name: [dim, ...]}`` mapping. Configured datasets emit full-width
      state strings with unkept/invalid dims set to -1.
    - ``state_drop_prob``: probability of dropping propri entirely (default 0.0)
    - ``visible_predict_ar_ratio``: AR visibility ratio for flow (default 0.0,
      matching wall-x where AR is invisible to flow by default)
    - ``enable_image_history``: whether to encode history images into Qwen3.5
      memory vision fields (default False)
    - ``image_history_drop_prob``: per-sample training probability to mask all
      history views and train on current observations only (default 0.0)
    - ``max_seq_length``: target sequence length (default 2048)
    - ``pad_prefix_to_same_length``: whether to pad prefix/postfix separately
      (default False)
    - ``use_state_string_representation``: whether to discretize proprioception
      and replace ``<|propri|>`` with bin indices (default False, matching
      wall-x where ``<|propri|>`` stays as a special token unless enabled)
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        window_strategy: Optional[Any] = None,
    ) -> None:
        params = dict(params or {})
        params.setdefault("output_keys", "default")
        super().__init__(params, window_strategy=window_strategy)
        p = self.params
        ws = self.window_strategy

        # Runtime instances: use explicit if provided, else build from processor_path
        self.tokenizer = p.get("tokenizer_instance")
        self.hf_processor = p.get("hf_processor_instance")
        self.action_tokenizer = p.get("action_tokenizer_instance")

        if self.tokenizer is None or self.hf_processor is None:
            processor_path = p.get("processor_path")
            if processor_path is not None:
                self._load_processor(processor_path)

        # Temporal params: prefer window_strategy, fall back to params
        self.action_horizon: int = getattr(ws, "action_horizon", 0) if ws else p.get("action_horizon", 0)
        self.action_horizon_ar: int = getattr(ws, "action_horizon_ar", 0) if ws else p.get("action_horizon_ar", 0)
        self.freq_mapping: Dict[str, int] = p.get("freq_mapping", {})
        self.state_bins: int = p.get("state_bins", 256)
        self.state_augmentation_prob: float = p.get("state_augmentation_prob", 0.0)
        self.state_augmentation_dims: Optional[List[int]] = p.get("state_augmentation_dims")
        self.state_string_keep_dims_by_dataset = (
            normalize_state_string_keep_dims_by_dataset(
                p.get("state_string_keep_dims_by_dataset", {})
            )
        )
        self.state_drop_prob: float = p.get("state_drop_prob", 0.0)
        self.visible_predict_ar_ratio: float = p.get("visible_predict_ar_ratio", 0.0)
        self.max_seq_length: int = p.get("max_seq_length", 2048)
        self.pad_prefix_to_same_length: bool = p.get("pad_prefix_to_same_length", False)
        self.use_state_string_representation: bool = p.get(
            "use_state_string_representation", False,
        )
        self.num_flow_samples: int = int(p.get("num_flow_samples", 1))
        if self.num_flow_samples < 1:
            raise ValueError("epilogue.params.num_flow_samples must be >= 1")
        # Optional: the model attention impl, so packed multi-flow can fail fast on
        # the FlashMask kernels (contiguous per-block ranges) that cannot represent
        # per-sub-sample reused flow-block ids. None => guard is inert.
        self._attn_implementation: Optional[str] = p.get("attn_implementation")
        self.flow_time_config: Dict[str, Any] = dict(p.get("flow_time", {}) or {})
        self.flow_time_enabled: bool = bool(self.flow_time_config.get("enabled", False))
        self.rtc_train_config: Dict[str, Any] = dict(p.get("rtc_train", {}) or {})
        self.rtc_train_enabled: bool = bool(self.rtc_train_config.get("enabled", False))
        self.rtc_preserve_first_sample: bool = bool(
            self.rtc_train_config.get("preserve_first_sample", False)
        )
        # use_per_token_tau: 前缀 token τ=1(clean) / 后缀用采样 timestep。目标栈
        # 里 pinned→τ=1 本就是唯一「钉 GT」机制，故默认 True == 现状；置 False
        # 退化为 chunk-wide τ（前缀也用采样 timestep、不再钉 GT）。
        self.use_per_token_tau: bool = bool(p.get("use_per_token_tau", True))
        # rtc_random_prefix_mask: 每 flow block 独立随机 drop 前缀帧（保留末 keep_last_k）。
        # drop 的前缀 KEY 后续在 attention mask builder 里对该 block 的 suffix(去噪)
        # QUERY 不可见。producer 见 _sample_rtc_random_prefix_drop。
        self.rtc_random_prefix_cfg: Dict[str, Any] = dict(
            p.get("rtc_random_prefix_mask", {}) or {}
        )
        self.rtc_random_prefix_enabled: bool = bool(
            self.rtc_random_prefix_cfg.get("enabled", False)
        )

        self.REQUIRED_INPUT_KEYS = frozenset({
            "prefix_text", "postfix_text",
            "dataset_name",
            # "action" is optional: multimodal-only batches have no action data.
            # _prepare_actions already guards with `if "action" in batch`.
            # "image_observations" is optional: text-only rows can share a batch
            # with visual rows as long as their prompts contain no image tokens.
        })
        self._output_keys = frozenset({
            "input_ids", "attention_mask", "labels",
            "pixel_values", "image_grid_thw",
            "pixel_values_history", "image_grid_thw_history", "history_image_mask",
            "action_chunk", "dof_mask",
            "moe_token_types", "positional_masks", "flow_loss_mask",
            "sample_time",
            "dataset_names", "uids",
        })

    # ---------------------------------------------------------------
    # Auto-load processor from path
    # ---------------------------------------------------------------

    def _load_processor(self, processor_path: str) -> None:
        """Load tokenizer and HF processor from a pretrained model path.

        Adds ``<|propri|>`` and ``<|action|>`` as special tokens so that
        tokenization is consistent with wall-x trainer.
        """
        from transformers import AutoProcessor

        hf_processor = AutoProcessor.from_pretrained(
            processor_path, use_fast=True,
        )
        tokenizer = hf_processor.tokenizer
        tokenizer.padding_side = self.params.get("padding_side", "left")

        # Add special tokens (same as wall-x trainer_utils.load_processor)
        special_tokens = self.params.get(
            "special_tokens", ["<|propri|>", "<|action|>"],
        )
        if special_tokens:
            tokenizer.add_tokens(special_tokens, special_tokens=True)

        if self.tokenizer is None:
            self.tokenizer = tokenizer
        if self.hf_processor is None:
            self.hf_processor = hf_processor

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the full wallx pipeline."""
        self.validate_inputs(frozenset(batch.keys()))
        is_train = batch.get("is_train", True)

        batch = self._step(
            "drop_actionless_prompts",
            self._drop_actionless_prompt_rows,
            batch,
        )
        batch = self._step("prepare_actions", self._prepare_actions, batch)
        batch = self._step("filter_subtask_actions", self._filter_subtask_actions, batch)
        batch = self._step("encode_ar_actions", self._encode_ar_actions, batch)
        if self.use_state_string_representation:
            batch = self._step("prepare_propri", self._prepare_proprioception, batch, is_train=is_train)
        batch = self._step("process_vision", self._process_vision, batch)
        batch = self._step(
            "replace_placeholders",
            self._replace_image_placeholders,
            batch,
        )
        batch = self._step(
            "expand_flow_action_tokens",
            self._expand_flow_action_tokens_in_text,
            batch,
        )
        # NOTE: there is no pre-tokenization overlong drop here (dropping
        # overlong samples, clearing the flat vision outputs and re-running
        # _process_vision): the base class does not provide the helpers that
        # step needs.
        batch = self._step("tokenize_labels", self._tokenize_and_build_labels, batch)
        batch = self._step("build_masks", self._build_wallx_masks, batch)
        batch = self._step("flow_training_layout", self._apply_flow_training_layout, batch)
        batch = self._step(
            "validate_flow_action_token_count",
            self._validate_flow_action_token_count,
            batch,
        )
        batch = self._step("pack_metadata", self._pack_metadata, batch)

        # Sequence-packing: forward the per-subsample token lengths to the model
        # via positional_masks so it can rebuild the block-diagonal FlashMask.
        # No-op (fallback) when packing is off (no "pack_seq_lens" key).
        if "pack_seq_lens" in batch and isinstance(batch.get("positional_masks"), dict):
            batch["positional_masks"]["pack_seq_lens"] = batch["pack_seq_lens"]

        return batch

    # ---------------------------------------------------------------
    # Step 1: Prepare actions (no normalization -- already done)
    # ---------------------------------------------------------------

    def _prepare_actions(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Slice action tensors into flow/AR windows and build DOF masks.

        Actions are already normalized at sample level by ``ActionProcessor``.
        This step only slices and handles NaN masking.
        """
        # Flow action chunk
        if self.action_horizon > 0 and "action" in batch:
            flow_action = batch["action"][:, :self.action_horizon, :]
            dof_mask = (~torch.isnan(flow_action)).float()
            flow_action = flow_action.clone()
            flow_action.nan_to_num_(nan=0.0)
            batch["action_chunk"] = flow_action
            batch["dof_mask"] = dof_mask

        return batch

    def _expand_flow_action_tokens_in_text(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Materialize multi-flow action tokens before tokenization.

        Text processors intentionally emit one base flow block of ``T`` action
        tokens.  Expanding it here keeps ``num_flow_samples`` owned by the
        epilogue and lets tokenizer padding see the real final text length.
        """
        k = self.num_flow_samples
        if k <= 1:
            return batch

        action_chunk = batch.get("action_chunk")
        if not torch.is_tensor(action_chunk) or action_chunk.ndim < 2:
            return batch

        n_action = int(action_chunk.shape[0])
        t_block = int(action_chunk.shape[1])
        if n_action == 0 or t_block == 0:
            return batch

        prefix_text = batch.get("prefix_text")
        postfix_text = batch.get("postfix_text")
        if not isinstance(prefix_text, list):
            return batch
        if postfix_text is None:
            postfix_text = [""] * len(prefix_text)
            batch["postfix_text"] = postfix_text
        if not isinstance(postfix_text, list):
            return batch

        rows_with_action_tokens = [
            i for i in range(len(prefix_text))
            if (
                isinstance(prefix_text[i], str)
                and "<|action|>" in prefix_text[i]
            )
            or (
                i < len(postfix_text)
                and isinstance(postfix_text[i], str)
                and "<|action|>" in postfix_text[i]
            )
        ]
        if not rows_with_action_tokens:
            return batch

        action_rows = self._resolve_action_row_indices(
            batch,
            n_action,
            rows_with_action_tokens=rows_with_action_tokens,
        )
        base_block = "<|action|>" * t_block
        expanded_block = "<|action|>" * (k * t_block)

        for row in action_rows:
            fields = []
            for key, texts in (
                ("postfix_text", postfix_text),
                ("prefix_text", prefix_text),
            ):
                if row < len(texts) and isinstance(texts[row], str):
                    count = texts[row].count("<|action|>")
                    if count:
                        fields.append((key, texts, count))

            total_count = sum(count for _, _, count in fields)
            debug_record = self._row_debug_record(
                batch,
                row,
                text_keys=("prefix_text", "postfix_text"),
            )
            if total_count == k * t_block:
                if not any(expanded_block in texts[row] for _, texts, _ in fields):
                    raise RuntimeError(
                        "Wallx preexpanded multi-flow action tokens must be "
                        f"contiguous: {debug_record}"
                    )
                continue
            if total_count != t_block:
                raise RuntimeError(
                    "Wallx multi-flow text expansion expected one base action "
                    f"block of length {t_block} or one expanded block of length "
                    f"{k * t_block}, got {total_count}: {debug_record}"
                )

            candidates = [
                (key, texts)
                for key, texts, count in fields
                if count == t_block and base_block in texts[row]
            ]
            if len(candidates) != 1:
                raise RuntimeError(
                    "Wallx multi-flow action tokens must appear as one "
                    f"contiguous base block before expansion: {debug_record}"
                )
            _key, texts = candidates[0]
            texts[row] = texts[row].replace(base_block, expanded_block, 1)

        batch["_flow_action_tokens_preexpanded"] = True
        return batch

    def _validate_flow_action_token_count(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Fail before model scatter when action tokens and embeddings disagree."""
        input_ids = batch.get("input_ids")
        action_chunk = batch.get("action_chunk")
        if not torch.is_tensor(input_ids):
            return batch

        action_token_id = self.tokenizer.convert_tokens_to_ids("<|action|>")
        if action_token_id is None or action_token_id < 0:
            return batch

        action_token_mask = input_ids == int(action_token_id)
        actual_tokens = int(action_token_mask.sum().item())
        if not torch.is_tensor(action_chunk):
            if actual_tokens == 0:
                return batch
            raise RuntimeError(
                "Wallx flow action token alignment mismatch: input_ids contain "
                f"{actual_tokens} <|action|> tokens but action_chunk is missing. "
                f"rows_with_action_tokens={torch.where(action_token_mask.any(dim=1))[0].detach().cpu().tolist()}"
            )

        if action_chunk.ndim < 2:
            raise RuntimeError(
                "Wallx flow action token alignment mismatch: action_chunk must "
                f"have at least 2 dims [B,T,...], got shape={tuple(action_chunk.shape)}"
            )

        expected_tokens = int(action_chunk.shape[0]) * int(action_chunk.shape[1])
        if actual_tokens == expected_tokens:
            return batch

        rows_with_tokens = [
            int(v) for v in torch.where(action_token_mask.any(dim=1))[0].detach().cpu().tolist()
        ]
        per_row_token_counts = {
            int(row): int(action_token_mask[row].sum().item())
            for row in rows_with_tokens[:16]
        }
        action_rows = self._coerce_index_list(batch.get("_action_sample_indices"))
        if action_rows is None:
            action_rows = rows_with_tokens if len(rows_with_tokens) == int(action_chunk.shape[0]) else []
        debug_rows = rows_with_tokens[:8]
        for row in list(action_rows or [])[:8]:
            if row not in debug_rows:
                debug_rows.append(int(row))
        debug_records = [
            self._row_debug_record(
                batch,
                row,
                text_keys=("prefix_text", "postfix_text"),
            )
            for row in debug_rows[:12]
        ]
        raise RuntimeError(
            "Wallx flow action token alignment mismatch before model scatter: "
            f"actual_action_tokens={actual_tokens}, "
            f"expected_action_tokens=action_chunk.shape[0]*action_chunk.shape[1]={expected_tokens}, "
            f"action_chunk_shape={tuple(action_chunk.shape)}, "
            f"dof_mask_shape={tuple(batch['dof_mask'].shape) if torch.is_tensor(batch.get('dof_mask')) else None}, "
            f"sample_time_shape={tuple(batch['sample_time'].shape) if torch.is_tensor(batch.get('sample_time')) else None}, "
            f"rows_with_action_tokens={rows_with_tokens}, "
            f"per_row_token_counts={per_row_token_counts}, "
            f"_action_sample_indices={action_rows}, "
            f"debug_records={debug_records}"
        )

    @staticmethod
    def _coerce_index_list(value: Any) -> Optional[List[int]]:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().tolist()
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        return [int(v) for v in value]

    @staticmethod
    def _chunk_size_for_name(
        name: str,
        freq_mapping: Dict[str, int],
        horizon: int,
    ) -> int:
        return min(freq_mapping[name], horizon) if name in freq_mapping else horizon

    @staticmethod
    def _value_at_row(batch: Dict[str, Any], key: str, row: int) -> Any:
        value = batch.get(key)
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.ndim > 0 and row < int(value.shape[0]):
                item = value[row]
                if item.ndim == 0:
                    return item.item()
                return {
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                }
            return None
        if isinstance(value, np.ndarray):
            if value.ndim > 0 and row < int(value.shape[0]):
                item = value[row]
                if np.ndim(item) == 0:
                    return item.item()
                return {
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                }
            return None
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if row < len(value):
                return value[row]
            return None
        return value

    @classmethod
    def _row_debug_record(
        cls,
        batch: Dict[str, Any],
        row: int,
        *,
        text_keys: Sequence[str],
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {"row": int(row)}
        for key in (
            "uid",
            "uids",
            "dataset_name",
            "dataset_names",
            "frame",
            "frame_idx",
            "_source_name",
            "_source_type",
            "_batch_sample_count",
        ):
            value = cls._value_at_row(batch, key, row)
            if value is not None:
                record[key] = value

        for key in text_keys:
            text = cls._value_at_row(batch, key, row)
            if isinstance(text, str):
                record[f"{key}_has_action"] = "<|action|>" in text
                record[f"{key}_has_action_ar"] = "<|action_ar|>" in text
                record[f"{key}_preview"] = text[:240].replace("\n", "\\n")

        return record

    @classmethod
    def _format_alignment_debug(
        cls,
        batch: Dict[str, Any],
        *,
        label: str,
        token_rows: Sequence[int],
        compact_rows: Optional[Sequence[int]],
        compact_count: int,
        index_key: str,
        text_keys: Sequence[str],
    ) -> str:
        token_set = {int(v) for v in token_rows}
        compact_set = {int(v) for v in compact_rows or []}
        suspect_rows = sorted(token_set ^ compact_set)
        if not suspect_rows:
            suspect_rows = sorted(token_set | compact_set)
        suspect_rows = suspect_rows[:8]

        full_batch_size = batch.get("_batch_sample_count")
        if full_batch_size is None:
            dataset_names = batch.get("dataset_name")
            full_batch_size = len(dataset_names) if dataset_names is not None else "unknown"

        debug_records = [
            cls._row_debug_record(batch, row, text_keys=text_keys)
            for row in suspect_rows
        ]
        compact_index_values = {
            key: batch.get(key)
            for key in ("_action_sample_indices", "_action_ar_sample_indices")
            if key in batch
        }
        available_metadata = [
            key for key in (
                "uid",
                "uids",
                "dataset_name",
                "dataset_names",
                "frame",
                "frame_idx",
                "_source_name",
                "_source_type",
                "_batch_sample_count",
                "_action_sample_indices",
                "_action_ar_sample_indices",
            )
            if key in batch
        ]

        return (
            f"Wallx mixed-batch {label} alignment mismatch: "
            f"rows with placeholder tokens are {[int(v) for v in token_rows]}, "
            f"but compact {label} rows map to "
            f"{[int(v) for v in compact_rows] if compact_rows is not None else None}. "
            f"compact_count={compact_count}, full_batch_size={full_batch_size}, "
            f"index_key={index_key}, suspect_rows={suspect_rows}, "
            f"available_metadata={available_metadata}, "
            f"compact_index_values={compact_index_values}, "
            f"suspect_row_records={debug_records}"
        )

    def _resolve_action_row_indices(
        self,
        batch: Dict[str, Any],
        n_action: int,
        *,
        rows_with_action_tokens: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Map compact action rows back to original full-batch rows.

        Wall-X expects full-batch text/metadata but compact action tensors.  The
        compact action row order must match the full rows carrying ``<|action|>``
        tokens.  Failing closed here is preferable to silently applying loss
        masks from the wrong dataset.
        """
        # Sequence packing: the N sub-samples are concatenated into one row, and
        # their compact action tensors stay in pack order. There is no per-sample
        # batch row to map to, so return identity indices [0..n_action) — callers
        # use these only for ``dataset_name[i]`` (still per-sample) and switch to
        # group-based flow-token cols under packing (see _build_wallx_masks /
        # _apply_flow_training_layout).
        if "pack_seq_lens" in batch:
            return list(range(n_action))

        action_rows = self._coerce_index_list(batch.get("_action_sample_indices"))

        if action_rows is None and rows_with_action_tokens is not None:
            token_rows = [int(v) for v in rows_with_action_tokens]
            if len(token_rows) == n_action:
                action_rows = token_rows

        if action_rows is None:
            dataset_names = batch.get("dataset_name")
            if dataset_names is not None and len(dataset_names) == n_action:
                action_rows = list(range(n_action))

        if action_rows is None:
            raise ValueError(
                "Wallx mixed-batch action alignment is ambiguous: compact "
                f"action rows={n_action}, full batch has "
                f"{len(batch.get('dataset_name', []))} dataset names, and "
                "_action_sample_indices is missing."
            )

        if len(action_rows) != n_action:
            raise ValueError(
                self._format_alignment_debug(
                    batch,
                    label="action",
                    token_rows=rows_with_action_tokens or [],
                    compact_rows=action_rows,
                    compact_count=n_action,
                    index_key="_action_sample_indices",
                    text_keys=("prefix_text", "postfix_text"),
                )
            )

        if rows_with_action_tokens is not None:
            token_rows = [int(v) for v in rows_with_action_tokens]
            if token_rows != action_rows:
                raise ValueError(
                    self._format_alignment_debug(
                        batch,
                        label="action",
                        token_rows=token_rows,
                        compact_rows=action_rows,
                        compact_count=n_action,
                        index_key="_action_sample_indices",
                        text_keys=("prefix_text", "postfix_text"),
                    )
                )

        return action_rows

    def _resolve_action_ar_row_indices(
        self,
        batch: Dict[str, Any],
        n_action_ar: int,
        *,
        rows_with_ar_tokens: Sequence[int],
    ) -> List[int]:
        action_ar_rows = self._coerce_index_list(batch.get("_action_ar_sample_indices"))
        if action_ar_rows is None:
            token_rows = [int(v) for v in rows_with_ar_tokens]
            if len(token_rows) == n_action_ar:
                action_ar_rows = token_rows

        if action_ar_rows is None:
            dataset_names = batch.get("dataset_name")
            if dataset_names is not None and len(dataset_names) == n_action_ar:
                action_ar_rows = list(range(n_action_ar))

        if action_ar_rows is None:
            raise ValueError(
                "Wallx mixed-batch AR action alignment is ambiguous: compact "
                f"action_ar rows={n_action_ar}, full batch has "
                f"{len(batch.get('dataset_name', []))} dataset names, and "
                "_action_ar_sample_indices is missing."
            )

        if len(action_ar_rows) != n_action_ar:
            raise ValueError(
                self._format_alignment_debug(
                    batch,
                    label="AR action",
                    token_rows=rows_with_ar_tokens,
                    compact_rows=action_ar_rows,
                    compact_count=n_action_ar,
                    index_key="_action_ar_sample_indices",
                    text_keys=("prefix_text", "postfix_text"),
                )
            )

        token_rows = [int(v) for v in rows_with_ar_tokens]
        if token_rows != action_ar_rows:
            raise ValueError(
                self._format_alignment_debug(
                    batch,
                    label="AR action",
                    token_rows=token_rows,
                    compact_rows=action_ar_rows,
                    compact_count=n_action_ar,
                    index_key="_action_ar_sample_indices",
                    text_keys=("prefix_text", "postfix_text"),
                )
            )

        return action_ar_rows

    @staticmethod
    def _dataset_names_for_rows(
        batch: Dict[str, Any],
        rows: Sequence[int],
    ) -> List[str]:
        dataset_names = batch.get("dataset_name")
        if dataset_names is None:
            return [""] * len(rows)
        if rows and max(rows) >= len(dataset_names):
            raise ValueError(
                "Wallx row alignment cannot resolve dataset_name: "
                f"max row={max(rows)} but len(dataset_name)={len(dataset_names)}."
            )
        return [str(dataset_names[row]) for row in rows]

    @staticmethod
    def _find_action_ar_target_rows(
        batch: Dict[str, Any],
    ) -> tuple[Optional[str], List[int]]:
        target_key: Optional[str] = None
        target_rows: List[int] = []
        for key in ("postfix_text", "prefix_text"):
            texts = batch.get(key)
            if texts is None:
                continue
            rows = [
                i for i, text in enumerate(texts)
                if isinstance(text, str) and "<|action_ar|>" in text
            ]
            if not rows:
                continue
            if target_key is not None:
                raise ValueError(
                    "Wallx AR action placeholder appears in multiple text "
                    f"fields: {target_key!r} and {key!r}."
                )
            target_key = key
            target_rows = rows
        return target_key, target_rows

    @staticmethod
    def _first_dim(value: Any) -> Optional[int]:
        if hasattr(value, "shape") and len(value.shape) > 0:
            return int(value.shape[0])
        if isinstance(value, list):
            return len(value)
        return None

    @staticmethod
    def _take_first_dim(value: Any, indices: Sequence[int]) -> Any:
        if isinstance(value, torch.Tensor):
            idx_t = torch.tensor(indices, dtype=torch.long, device=value.device)
            return value[idx_t]
        if isinstance(value, np.ndarray):
            return value[np.asarray(indices, dtype=np.int64)]
        if isinstance(value, list):
            return [value[i] for i in indices]
        raise TypeError(f"Cannot slice value of type {type(value).__name__}")

    @staticmethod
    def _rows_with_action_prompt_tokens(batch: Dict[str, Any]) -> List[int]:
        rows = set()
        for key in ("prefix_text", "postfix_text"):
            texts = batch.get(key)
            if texts is None:
                continue
            for i, text in enumerate(texts):
                if not isinstance(text, str):
                    continue
                if "<|action|>" in text or "<|action_ar|>" in text:
                    rows.add(i)
        return sorted(rows)

    def _resolve_present_action_rows(
        self,
        batch: Dict[str, Any],
        *,
        full_batch_size: int,
    ) -> Optional[List[int]]:
        action_rows = self._coerce_index_list(batch.get("_action_sample_indices"))
        if action_rows is not None:
            return action_rows

        for key in ("action", "action_chunk", "dof_mask", "action_ar"):
            if key not in batch:
                continue
            n_rows = self._first_dim(batch[key])
            if n_rows is None:
                continue
            if n_rows == full_batch_size:
                return list(range(full_batch_size))
            return None
        return None

    def _drop_actionless_prompt_rows(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Drop action-prompt rows whose sample-level action processing failed.

        Text is generated before actions in the sample pipeline.  If an action
        JSON/sidecar is missing or unreadable, the sample can still carry
        ``<|action|>``/``<|action_ar|>`` text while compact action tensors omit
        that row.  Remove those rows before action/AR alignment so a bad sample
        does not abort the distributed job.
        """
        token_rows = self._rows_with_action_prompt_tokens(batch)
        if not token_rows:
            return batch

        full_batch_size = batch.get("_batch_sample_count")
        if full_batch_size is None:
            dataset_names = batch.get("dataset_name")
            if dataset_names is not None:
                full_batch_size = len(dataset_names)
            else:
                full_batch_size = max(token_rows) + 1
        full_batch_size = int(full_batch_size)

        present_action_rows = self._resolve_present_action_rows(
            batch,
            full_batch_size=full_batch_size,
        )
        if present_action_rows is None:
            if not any(
                key in batch
                for key in ("action", "action_chunk", "dof_mask", "action_ar")
            ):
                raise ValueError(
                    "Wallx action-prompt rows are present, but the batch has "
                    "no sample-level action tensors."
                )
            return batch

        missing_rows = sorted(set(token_rows) - set(present_action_rows))
        if not missing_rows:
            return batch

        keep_rows = [i for i in range(full_batch_size) if i not in set(missing_rows)]
        if not keep_rows:
            raise ValueError(
                "Wallx cannot build a batch: all action-prompt rows are missing "
                "sample-level action tensors."
            )

        logger.warning(
            "Dropping %d Wallx action-prompt rows without action tensors: rows=%s "
            "records=%s",
            len(missing_rows),
            missing_rows[:16],
            [
                self._row_debug_record(
                    batch,
                    row,
                    text_keys=("prefix_text", "postfix_text"),
                )
                for row in missing_rows[:4]
            ],
        )

        for key, value in list(batch.items()):
            if key.startswith("_") and key.endswith("_sample_indices"):
                continue
            if self._first_dim(value) == full_batch_size:
                batch[key] = self._take_first_dim(value, keep_rows)

        row_map = {old_row: new_row for new_row, old_row in enumerate(keep_rows)}
        for key in (
            "_action_sample_indices",
            "_action_ar_sample_indices",
            "_proprioception_sample_indices",
            "_agent_pos_mask_sample_indices",
            "_generate_subtask_sample_indices",
        ):
            rows = self._coerce_index_list(batch.get(key))
            if rows is None:
                continue
            batch[key] = [row_map[row] for row in rows if row in row_map]

        batch["_batch_sample_count"] = len(keep_rows)
        return batch

    def _filter_action_aligned_field(
        self,
        batch: Dict[str, Any],
        key: str,
        *,
        field_rows: Optional[Sequence[int]],
        action_rows: Sequence[int],
        kept_action_rows: Sequence[int],
    ) -> bool:
        if key not in batch:
            return False

        value = batch[key]
        n_rows = self._first_dim(value)
        if n_rows is None:
            return False

        rows = list(field_rows) if field_rows is not None else None
        if rows is None:
            dataset_names = batch.get("dataset_name")
            if n_rows == len(action_rows):
                rows = list(action_rows)
            elif dataset_names is not None and n_rows == len(dataset_names):
                rows = list(range(n_rows))
            else:
                raise ValueError(
                    f"Wallx subtask filtering cannot align field {key!r}: "
                    f"rows={n_rows}, len(action_rows)={len(action_rows)}, "
                    f"full_batch={len(dataset_names) if dataset_names is not None else 'unknown'}."
                )
        elif len(rows) != n_rows:
            raise ValueError(
                f"Wallx subtask filtering cannot align field {key!r}: "
                f"len(index_rows)={len(rows)} but field rows={n_rows}."
            )

        row_to_pos = {int(row): pos for pos, row in enumerate(rows)}
        missing = [row for row in kept_action_rows if row not in row_to_pos]
        if missing:
            raise ValueError(
                f"Wallx subtask filtering cannot align field {key!r}: "
                f"kept action rows {missing} are missing from field rows {rows}."
            )

        take_positions = [row_to_pos[row] for row in kept_action_rows]
        if take_positions:
            batch[key] = self._take_first_dim(value, take_positions)
            return True

        batch.pop(key, None)
        return False

    # ---------------------------------------------------------------
    # Step 1.5: Filter subtask actions
    # ---------------------------------------------------------------

    def _filter_subtask_actions(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Remove action data for subtask (VQA-only) samples.

        Subtask samples have ``generate_subtask=True`` and no ``<|action|>``
        tokens in their text.  Their action data must be excluded from
        ``action_chunk`` / ``dof_mask`` so that the batch dimension matches
        the number of ``<|action|>`` token groups in ``input_ids``.

        This mirrors V1 behavior where ``frame.pop("action")`` was called
        for subtask samples.
        """
        subtask_flags = batch.get("generate_subtask")
        if subtask_flags is None:
            return batch

        if isinstance(subtask_flags, torch.Tensor):
            subtask_flags = subtask_flags.detach().cpu().tolist()
        subtask_flags = [bool(s) for s in subtask_flags]
        if not any(subtask_flags):
            return batch

        compact_action_rows = None
        for key in ("action_chunk", "action_ar", "action"):
            value = batch.get(key)
            if hasattr(value, "shape"):
                compact_action_rows = int(value.shape[0])
                break

        action_rows = self._coerce_index_list(batch.get("_action_sample_indices"))
        if action_rows is None:
            dataset_names = batch.get("dataset_name")
            if (
                compact_action_rows is not None
                and dataset_names is not None
                and len(dataset_names) == compact_action_rows
            ):
                action_rows = list(range(compact_action_rows))
            else:
                raise ValueError(
                    "Wallx subtask filtering cannot map compact "
                    "generate_subtask flags back to full batch rows; "
                    "_action_sample_indices is missing."
                )
        if compact_action_rows is not None and len(action_rows) != compact_action_rows:
            raise ValueError(
                "Wallx subtask alignment mismatch: "
                f"len(_action_sample_indices)={len(action_rows)} but "
                f"compact action rows={compact_action_rows}."
            )

        subtask_rows = self._coerce_index_list(
            batch.get("_generate_subtask_sample_indices")
        )
        if subtask_rows is None:
            dataset_names = batch.get("dataset_name")
            if dataset_names is not None and len(dataset_names) == len(subtask_flags):
                subtask_rows = list(range(len(subtask_flags)))
            elif len(subtask_flags) == len(action_rows):
                subtask_rows = list(action_rows)
            else:
                raise ValueError(
                    "Wallx subtask filtering cannot map generate_subtask flags "
                    "back to full batch rows; _generate_subtask_sample_indices "
                    "is missing."
                )
        if len(subtask_rows) != len(subtask_flags):
            raise ValueError(
                "Wallx subtask alignment mismatch: "
                f"len(_generate_subtask_sample_indices)={len(subtask_rows)} "
                f"but len(generate_subtask)={len(subtask_flags)}."
            )

        subtask_by_row = dict(zip(subtask_rows, subtask_flags))
        action_subtask_flags = [
            bool(subtask_by_row.get(row, False)) for row in action_rows
        ]

        action_idx = [i for i, s in enumerate(action_subtask_flags) if not s]
        kept_action_rows = [action_rows[i] for i in action_idx]

        action_ar_rows = self._coerce_index_list(batch.get("_action_ar_sample_indices"))
        propri_rows = self._coerce_index_list(batch.get("_proprioception_sample_indices"))
        agent_pos_mask_rows = self._coerce_index_list(
            batch.get("_agent_pos_mask_sample_indices")
        )

        for key in ("action", "action_chunk", "dof_mask", "unnorm_action"):
            self._filter_action_aligned_field(
                batch,
                key,
                field_rows=action_rows,
                action_rows=action_rows,
                kept_action_rows=kept_action_rows,
            )

        action_ar_kept = self._filter_action_aligned_field(
            batch,
            "action_ar",
            field_rows=action_ar_rows,
            action_rows=action_rows,
            kept_action_rows=kept_action_rows,
        )
        propri_kept = self._filter_action_aligned_field(
            batch,
            "proprioception",
            field_rows=propri_rows,
            action_rows=action_rows,
            kept_action_rows=kept_action_rows,
        )
        unnorm_propri_kept = self._filter_action_aligned_field(
            batch,
            "unnorm_proprioception",
            field_rows=propri_rows,
            action_rows=action_rows,
            kept_action_rows=kept_action_rows,
        )
        agent_pos_mask_kept = self._filter_action_aligned_field(
            batch,
            "agent_pos_mask",
            field_rows=agent_pos_mask_rows,
            action_rows=action_rows,
            kept_action_rows=kept_action_rows,
        )

        # Mark subtask samples with a non-action dataset name so that
        # downstream channel-loss filtering (which checks dataset_name
        # against _ACTION_DATASET_NAMES) naturally excludes them.
        # This matches V1 behavior: frame["dataset_name"] = "x2_subtask_generation"
        if "dataset_name" in batch:
            for i, is_subtask in enumerate(action_subtask_flags):
                if is_subtask:
                    batch["dataset_name"][action_rows[i]] = "x2_subtask_generation"

        # Track filtered indices for downstream flow_loss_mask alignment
        batch["_action_sample_indices"] = kept_action_rows
        if action_ar_kept:
            batch["_action_ar_sample_indices"] = kept_action_rows
        else:
            batch.pop("_action_ar_sample_indices", None)
        if propri_kept or unnorm_propri_kept:
            batch["_proprioception_sample_indices"] = kept_action_rows
        else:
            batch.pop("_proprioception_sample_indices", None)
        if agent_pos_mask_kept:
            batch["_agent_pos_mask_sample_indices"] = kept_action_rows
        else:
            batch.pop("_agent_pos_mask_sample_indices", None)

        return batch

    # ---------------------------------------------------------------
    # Step 2: AR action encoding
    # ---------------------------------------------------------------

    def _encode_ar_actions(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Encode pre-normalized AR actions to tokens and replace placeholders.

        No normalization is applied here -- ``action_ar`` is already normalized
        by the sample-level ``ActionProcessor``.
        """
        if "action_ar" not in batch or self.action_horizon_ar <= 0:
            # Strip AR placeholders
            for key in ("prefix_text", "postfix_text"):
                if key in batch:
                    batch[key] = [
                        t.replace("<|action_ar|><|im_end|>\n", "")
                        for t in batch[key]
                    ]
            return batch

        target_key = None
        rows_with_ar_tokens: List[int] = []
        if self.action_tokenizer is not None:
            target_key, rows_with_ar_tokens = self._find_action_ar_target_rows(batch)
            if target_key is None:
                raise ValueError(
                    "Wallx AR action encoding received action_ar data but no "
                    "<|action_ar|> placeholder in prefix_text/postfix_text."
                )
            action_ar_rows = self._resolve_action_ar_row_indices(
                batch,
                int(batch["action_ar"].shape[0]),
                rows_with_ar_tokens=rows_with_ar_tokens,
            )
        else:
            action_ar_rows = []

        ar_actions = batch["action_ar"][:, :self.action_horizon_ar, :]

        # DOF mask
        ar_dof_mask = (~torch.isnan(ar_actions)).float()
        ar_actions = ar_actions.clone()
        ar_actions.nan_to_num_(nan=0.0)

        # Encode to tokens
        if self.action_tokenizer is not None:
            obs_state = batch.get("proprioception")
            ar_actions_for_encode: Any = ar_actions
            if getattr(self.action_tokenizer, "needs_action_crop", False):
                action_ar_names = self._dataset_names_for_rows(batch, action_ar_rows)
                require_ar_sizes = [
                    self._chunk_size_for_name(
                        name, self.freq_mapping, self.action_horizon_ar,
                    )
                    for name in action_ar_names
                ]
                ar_actions_for_encode = [
                    action[
                        :require_ar_sizes[i],
                        ar_dof_mask[i, 0].bool(),
                    ]
                    for i, action in enumerate(ar_actions)
                ]
            encoded_tokens = self.action_tokenizer.encode_to_tokens(
                ar_actions_for_encode,
                dof_mask=ar_dof_mask,
                obs_state=obs_state,
            )

            token_strings = VLAEpilogueProcessor._action_tokens_to_strings(
                encoded_tokens
            )

            texts = batch[target_key]
            for token_idx, row_idx in enumerate(rows_with_ar_tokens):
                texts[row_idx] = texts[row_idx].replace(
                    "<|action_ar|><|im_end|>\n",
                    token_strings[token_idx],
                )
            batch[target_key] = texts
        else:
            for key in ("prefix_text", "postfix_text"):
                if key in batch:
                    batch[key] = [
                        t.replace("<|action_ar|><|im_end|>\n", "")
                        for t in batch[key]
                    ]

        return batch

    # ---------------------------------------------------------------
    # Step 3: Proprioception discretization
    # ---------------------------------------------------------------

    def _prepare_proprioception(
        self, batch: Dict[str, Any], is_train: bool = True,
    ) -> Dict[str, Any]:
        """Discretize pre-normalized proprioception and replace ``<|propri|>``.

        Uses ``batch["proprioception"]`` directly (already normalized at sample
        level).  No normalizer is called here.
        """
        prefix_text: List[str] = batch["prefix_text"]
        if not any("<|propri|>" in t for t in prefix_text):
            return batch

        propri = batch.get("proprioception")
        if propri is None:
            batch["prefix_text"] = [
                t.replace("<|propri|>", "") for t in prefix_text
            ]
            return batch

        # Already normalized, directly discretize
        propri_np = (
            propri.cpu().numpy() if isinstance(propri, torch.Tensor) else propri
        )
        bins = np.linspace(-1, 1, self.state_bins + 1)[:-1]
        discretized = np.digitize(propri_np, bins) - 1
        if discretized.ndim == 3:
            discretized = discretized[:, 0, :]

        # NaN mask from sample-level
        agent_pos_mask = batch.get("agent_pos_mask")
        if agent_pos_mask is not None:
            mask_np = (
                agent_pos_mask.cpu().numpy()
                if isinstance(agent_pos_mask, torch.Tensor)
                else agent_pos_mask
            )
            if mask_np.ndim == 3:
                mask_np = mask_np[:, 0, :]
            mask_bool = mask_np.astype(bool)
        else:
            mask_bool = np.ones(discretized.shape, dtype=bool)

        # State augmentation (training only)
        rng = np.random.default_rng()
        if is_train and self.state_augmentation_prob > 0:
            if self.state_augmentation_dims is not None:
                aug_mask = np.zeros(discretized.shape, dtype=bool)
                valid_dims = [
                    d for d in self.state_augmentation_dims
                    if d < discretized.shape[1]
                ]
                if valid_dims:
                    aug_mask[:, valid_dims] = (
                        rng.random((discretized.shape[0], len(valid_dims)))
                        < self.state_augmentation_prob
                    )
            else:
                aug_mask = (
                    rng.random(discretized.shape) < self.state_augmentation_prob
                )
            discretized[aug_mask] = -1

        # Replace <|propri|> placeholders
        propri_idx = 0
        dataset_names = batch.get("dataset_name", [])
        propri_rows = (
            self._coerce_index_list(batch.get("_proprioception_sample_indices"))
            or []
        )
        for i in range(len(prefix_text)):
            if "<|propri|>" in prefix_text[i]:
                if (
                    is_train
                    and self.state_drop_prob > 0
                    and rng.random() < self.state_drop_prob
                ):
                    prefix_text[i] = prefix_text[i].replace("<|propri|>", "")
                else:
                    dataset_row = (
                        propri_rows[propri_idx]
                        if propri_idx < len(propri_rows)
                        else propri_idx
                    )
                    dataset_name = (
                        str(dataset_names[dataset_row])
                        if dataset_row < len(dataset_names)
                        else ""
                    )
                    state_str = format_state_string(
                        discretized[propri_idx],
                        mask_bool[propri_idx],
                        dataset_name,
                        self.state_string_keep_dims_by_dataset,
                    )
                    prefix_text[i] = prefix_text[i].replace(
                        "<|propri|>", state_str
                    )
                propri_idx += 1

        batch["prefix_text"] = prefix_text
        return batch

    # _process_vision is inherited from EpilogueProcessor base class

    # ---------------------------------------------------------------
    # Step 7: Mask construction
    # ---------------------------------------------------------------

    def _build_wallx_masks(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Build MoE, positional, and flow-loss masks.

        Identical logic to wall-x ``_process_batch`` mask construction,
        but without any normalizer dependency.
        """
        if self.tokenizer is None or "input_ids" not in batch:
            return batch

        input_ids = batch["input_ids"]
        labels = batch.get("labels")
        bs, seqlen = input_ids.shape

        # --- MoE token types ---
        action_token_id = self.tokenizer.convert_tokens_to_ids("<|action|>")
        if action_token_id is not None:
            flow_action_mask = input_ids == action_token_id
        else:
            flow_action_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        batch["moe_token_types"] = flow_action_mask

        # --- Positional masks ---
        positional_masks: Dict[str, torch.Tensor] = {}

        # AR predict token positions
        if labels is not None:
            ar_ratio = self.visible_predict_ar_ratio
            if ar_ratio < 1.0:
                ar_predict_mask = labels != -100
                if ar_ratio > 0.0:
                    row_mask = (
                        torch.rand(bs, device=ar_predict_mask.device) < ar_ratio
                    )
                    ar_predict_mask = ar_predict_mask.clone()
                    ar_predict_mask[row_mask] = False
                positional_masks["ar_predict_token_positions"] = ar_predict_mask

        # Padding positions must come from attention_mask when available. Some
        # tokenizers use eos as pad, and id-based masking would hide real eos tokens.
        if "attention_mask" in batch and torch.is_tensor(batch["attention_mask"]):
            positional_masks["padding_positions"] = batch["attention_mask"].to(torch.bool) == 0
        else:
            pad_token_id = self.tokenizer.pad_token_id
            if pad_token_id is None:
                pad_token_id = self.tokenizer.eos_token_id
            positional_masks["padding_positions"] = input_ids == pad_token_id

        rows_with_action = torch.where(flow_action_mask.any(dim=1))[0]
        rows_with_action_list = [int(v) for v in rows_with_action.detach().cpu().tolist()]

        action_rows: Optional[List[int]] = None
        if "dof_mask" in batch:
            action_rows = self._resolve_action_row_indices(
                batch,
                int(batch["dof_mask"].shape[0]),
                rows_with_action_tokens=rows_with_action_list,
            )

        # Valid flow action positions (frequency-aware chunk clamping)
        if flow_action_mask.any() and "dataset_name" in batch:
            dataset_names = batch["dataset_name"]
            if action_rows is not None:
                require_sizes = [
                    self._chunk_size_for_name(
                        dataset_names[row], self.freq_mapping, self.action_horizon,
                    )
                    for row in action_rows
                ]
            else:
                require_sizes = [
                    self._chunk_size_for_name(
                        dataset_names[row], self.freq_mapping, self.action_horizon,
                    )
                    for row in rows_with_action_list
                ]

            valid_flow_positions = flow_action_mask.clone()
            if "pack_seq_lens" in batch:
                # Packed: all flow tokens live in row 0 as N consecutive groups of
                # ``action_horizon``; group i is sub-sample i's action chunk.
                flow_cols = torch.where(flow_action_mask[0])[0]
                t_block = self.action_horizon
                for i, chunk_size in enumerate(require_sizes):
                    grp = flow_cols[i * t_block:(i + 1) * t_block]
                    if chunk_size < len(grp):
                        valid_flow_positions[0, grp[chunk_size:]] = False
            else:
                for idx, row_idx in enumerate(rows_with_action):
                    if idx >= len(require_sizes):
                        break
                    col_indices = torch.where(flow_action_mask[row_idx])[0]
                    chunk_size = require_sizes[idx]
                    if chunk_size < len(col_indices):
                        valid_flow_positions[row_idx, col_indices[chunk_size:]] = (
                            False
                        )
            positional_masks["valid_flow_action_positions"] = (
                valid_flow_positions
            )

        batch["positional_masks"] = positional_masks

        # --- Flow loss mask ---
        if "dof_mask" in batch and "dataset_name" in batch:
            dof_mask = batch["dof_mask"]
            all_names = batch["dataset_name"]
            action_rows = self._resolve_action_row_indices(
                batch,
                int(dof_mask.shape[0]),
                rows_with_action_tokens=rows_with_action_list,
            )
            action_names = [all_names[i] for i in action_rows]
            n_action = dof_mask.shape[0]
            flow_loss_mask = torch.zeros(
                n_action, dof_mask.shape[1],
                dtype=dof_mask.dtype,
                device=dof_mask.device,
            )
            for i in range(n_action):
                name = action_names[i]
                chunk_size = self._chunk_size_for_name(
                    name, self.freq_mapping, self.action_horizon,
                )
                flow_loss_mask[i, :chunk_size] = 1.0
            batch["flow_loss_mask"] = flow_loss_mask

        return batch

    # ---------------------------------------------------------------
    # Step 8: Optional multi-flow / RTC training layout
    # ---------------------------------------------------------------

    def _apply_flow_training_layout(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Build opt-in dataset-side flow training layout metadata.

        Defaults are intentionally inert.  When enabled, the epilogue becomes
        the source of truth for multi-flow token tiling, valid action masks,
        RTC pinned prefixes, and per-token flow timesteps.
        """
        k = self.num_flow_samples
        rtc_on = self.rtc_train_enabled and bool(batch.get("is_train", True))
        needs_layout = k > 1 or rtc_on or self.flow_time_enabled
        if not needs_layout:
            return batch
        if "action_chunk" not in batch or "moe_token_types" not in batch:
            return batch

        action_chunk = batch["action_chunk"]
        if action_chunk.ndim != 3:
            raise ValueError(
                "Wallx flow training layout expects action_chunk with shape [B,T,D]; "
                f"got {tuple(action_chunk.shape)}"
            )
        n_action, t_block = int(action_chunk.shape[0]), int(action_chunk.shape[1])
        if n_action == 0 or t_block == 0:
            return batch

        flow_mask = batch["moe_token_types"].bool()
        full_batch_size, seq_len = flow_mask.shape
        action_rows = self._resolve_action_row_indices(
            batch,
            n_action,
            rows_with_action_tokens=[
                int(v) for v in torch.where(flow_mask.any(dim=1))[0].detach().cpu().tolist()
            ],
        )
        action_names = [batch["dataset_name"][row] for row in action_rows]
        valid_action_mask = self._build_valid_action_mask(
            action_names,
            n_action=n_action,
            t_block=t_block,
            k=k,
            device=action_chunk.device,
        )

        packing = "pack_seq_lens" in batch

        if packing:
            # Packed: every flow token lives in row 0 as ``n_action`` consecutive
            # groups (sub-sample order). For k==1 each group is one ``t_block``
            # block whose id is the sub-sample index — cross-sample flow isolation
            # rides on the multisample-flow mechanism. For k>1 each group is ``k``
            # contiguous ``t_block`` blocks whose ids RESET to 0..k-1 per
            # sub-sample: this drives (a) block-diagonal flow attention so the k
            # denoising samples stay independent within the sample, and (b) the
            # per-block RoPE reset (each block shares block-0's baseline
            # positions -- update_position_ids_kernel maps block b's within-block
            # ordinal to the same-sub-sample block-0's ordinal, which per-sample
            # 0..k-1 numbering makes correct; globally-unique ids would corrupt it).
            #
            # Cross-sample AND within-sample flow-block isolation come from the
            # packing block-diagonal segment: the model confines each token's mask
            # to its own pack segment (pack_seq_lens -> pack_block_bounds). On the
            # 2D-mask path this is an elementwise same-block test + segment clamp; on
            # the FlashMask path the kernel now restricts the flow-block amin/amax
            # scan to the query's segment (qwen35_attention_mask.cu, pack_block_start
            # /pack_block_end args), so reusing 0..k-1 across sub-samples resolves to
            # the intra-segment block only -- no leak. Both paths are verified
            # (flash startend matches the 2D dense exactly for packed Scheme A).
            # Requires the per-segment FlashMask kernel build; older xcompute builds
            # ignore pack bounds on the flash path and would leak, so training with
            # flash_mask on a packed multi-flow batch needs the rebuilt kernel.
            flow_block_id = torch.full_like(flow_mask, -1, dtype=torch.long)
            _fc = torch.where(flow_mask[0])[0]
            expected = n_action * k * t_block
            if int(_fc.numel()) != expected:
                raise ValueError(
                    "Wallx packed flow layout: expected "
                    f"{expected} flow tokens in row 0 (n_action={n_action}, k={k}, "
                    f"t_block={t_block}), got {int(_fc.numel())}. Ensure "
                    "materialize_sample expands each action row to k*t_block "
                    "tokens before tokenization."
                )
            for _i in range(n_action):
                base = _i * k * t_block
                for _b in range(k):
                    seg = _fc[base + _b * t_block: base + (_b + 1) * t_block]
                    # k==1 keeps the legacy per-sub-sample id (=_i); k>1 resets to
                    # the intra-sample flow-block index (=_b).
                    flow_block_id[0, seg] = _i if k == 1 else _b
            if k > 1:
                self._expand_action_fields(batch, k)
        else:
            # Non-packed: each action row carries its own flow tokens.
            token_counts = [
                int(flow_mask[row].sum().item())
                for row in action_rows
            ] if k > 1 else []
            if k > 1 and all(count == k * t_block for count in token_counts):
                flow_block_id = self._build_preexpanded_flow_block_id(
                    flow_mask=flow_mask,
                    action_rows=action_rows,
                    t_block=t_block,
                    k=k,
                )
                self._expand_action_fields(batch, k)
            elif k > 1:
                raise ValueError(
                    "Wallx flow training layout found invalid action token counts: "
                    f"num_flow_samples={k} requires pre-tokenization expansion to "
                    f"{k * t_block} tokens per action row, got {token_counts}; "
                    f"action_rows={action_rows}. Ensure "
                    "_expand_flow_action_tokens_in_text runs before tokenization."
                )
            else:
                flow_block_id = torch.where(
                    flow_mask,
                    torch.zeros_like(flow_mask, dtype=torch.long),
                    torch.full_like(flow_mask, -1, dtype=torch.long),
                )

        positional_masks = dict(batch.get("positional_masks", {}) or {})
        positional_masks["flow_block_id"] = flow_block_id
        valid_flow_positions = torch.zeros_like(flow_mask, dtype=torch.bool)
        if packing:
            flow_cols_all = torch.where(flow_mask[0])[0]
            expected = n_action * k * t_block
            if int(flow_cols_all.numel()) != expected:
                raise ValueError(
                    "Wallx packed flow layout: expected "
                    f"{expected} flow tokens in row 0, got {int(flow_cols_all.numel())}"
                )
            for compact_i in range(n_action):
                cols = flow_cols_all[compact_i * k * t_block:(compact_i + 1) * k * t_block]
                valid_flow_positions[0, cols] = valid_action_mask[compact_i]
        else:
            for compact_i, row in enumerate(action_rows):
                cols = torch.where(flow_mask[row])[0]
                if int(cols.numel()) != k * t_block:
                    raise ValueError(
                        "Wallx flow training layout produced an invalid flow token count "
                        f"for row {row}: expected {k * t_block}, got {int(cols.numel())}"
                    )
                valid_flow_positions[row, cols] = valid_action_mask[compact_i]
        positional_masks["valid_flow_action_positions"] = valid_flow_positions

        rtc_pinned_action = torch.zeros_like(valid_action_mask, dtype=torch.bool)
        if rtc_on:
            rtc_pinned_action = self._sample_rtc_pinned_action_mask(
                n_action=n_action,
                k=k,
                t_block=t_block,
                device=action_chunk.device,
            )
            rtc_pinned_seq = torch.zeros(full_batch_size, seq_len, dtype=torch.bool, device=flow_mask.device)
            if packing:
                # Packed: all flow tokens are in row 0 as ``n_action`` groups of
                # ``k*t_block`` (sub-sample order); mirror the valid_flow scatter.
                flow_cols_all = torch.where(flow_mask[0])[0]
                for compact_i in range(n_action):
                    cols = flow_cols_all[
                        compact_i * k * t_block:(compact_i + 1) * k * t_block
                    ]
                    rtc_pinned_seq[0, cols] = rtc_pinned_action[compact_i]
            else:
                for compact_i, row in enumerate(action_rows):
                    cols = torch.where(flow_mask[row])[0]
                    rtc_pinned_seq[row, cols] = rtc_pinned_action[compact_i]
            if bool(rtc_pinned_seq.any()):
                positional_masks["rtc_pinned"] = rtc_pinned_seq
                rope_gap = int(self.rtc_train_config.get("rope_gap", 0))
                if rope_gap > 0:
                    positional_masks["rtc_rope_gap"] = rope_gap
                # rtc_random_prefix_mask: 随机 drop 前缀帧（drop 的前缀 KEY 后续在
                # attention mask builder 里对同 block 的 suffix QUERY 不可见）。
                if self.rtc_random_prefix_enabled:
                    rtc_random_drop_action = self._sample_rtc_random_prefix_drop(
                        rtc_pinned_action,
                        num_flow_samples=k,
                        drop_prob=float(self.rtc_random_prefix_cfg.get("drop_prob", 0.0)),
                        keep_last_k=int(self.rtc_random_prefix_cfg.get("keep_last_k", 0)),
                    )
                    if bool(rtc_random_drop_action.any()):
                        rtc_drop_seq = torch.zeros(
                            full_batch_size, seq_len, dtype=torch.bool, device=flow_mask.device
                        )
                        for compact_i, row in enumerate(action_rows):
                            cols = torch.where(flow_mask[row])[0]
                            rtc_drop_seq[row, cols] = rtc_random_drop_action[compact_i]
                        positional_masks["rtc_random_drop"] = rtc_drop_seq

        batch["positional_masks"] = positional_masks
        batch["flow_loss_mask"] = (
            valid_action_mask & ~rtc_pinned_action
        ).to(dtype=action_chunk.dtype)

        if self.flow_time_enabled or k > 1 or rtc_on:
            batch["sample_time"] = self._sample_flow_time(
                n_action=n_action,
                k=k,
                t_block=t_block,
                device=action_chunk.device,
                rtc_pinned_action=rtc_pinned_action if rtc_on else None,
            )

        return batch

    def _build_valid_action_mask(
        self,
        action_names: Sequence[str],
        *,
        n_action: int,
        t_block: int,
        k: int,
        device: torch.device,
    ) -> torch.Tensor:
        valid = torch.zeros(n_action, k * t_block, dtype=torch.bool, device=device)
        for i, name in enumerate(action_names):
            chunk_size = self._chunk_size_for_name(name, self.freq_mapping, t_block)
            chunk_size = max(0, min(int(chunk_size), t_block))
            for block_i in range(k):
                start = block_i * t_block
                valid[i, start : start + chunk_size] = True
        return valid

    @staticmethod
    def _build_preexpanded_flow_block_id(
        *,
        flow_mask: torch.Tensor,
        action_rows: Sequence[int],
        t_block: int,
        k: int,
    ) -> torch.Tensor:
        flow_block_id = torch.full_like(flow_mask, -1, dtype=torch.long)
        expected = k * t_block
        for row in action_rows:
            pos = torch.where(flow_mask[row])[0]
            if int(pos.numel()) != expected:
                raise ValueError(
                    "Wallx preexpanded multi-flow layout requires each action "
                    f"row to have {expected} flow tokens; row {row} has "
                    f"{int(pos.numel())}"
                )
            start = int(pos[0].item())
            end = int(pos[-1].item()) + 1
            if end - start != expected or not bool(flow_mask[row, start:end].all()):
                raise ValueError(
                    "Wallx preexpanded multi-flow layout requires contiguous "
                    f"flow tokens; row={row}, start={start}, end={end}, "
                    f"expected_len={expected}"
                )
            for block_i in range(k):
                block_start = start + block_i * t_block
                block_end = block_start + t_block
                flow_block_id[row, block_start:block_end] = block_i
        return flow_block_id

    @staticmethod
    def _expand_action_fields(batch: Dict[str, Any], k: int) -> None:
        for key in ("action_chunk", "dof_mask"):
            value = batch.get(key)
            if torch.is_tensor(value) and value.dim() >= 2:
                repeats = [1] * value.dim()
                repeats[1] = k
                batch[key] = value.repeat(*repeats)

    def _sample_rtc_pinned_action_mask(
        self,
        *,
        n_action: int,
        k: int,
        t_block: int,
        device: torch.device,
    ) -> torch.Tensor:
        pinned = torch.zeros(n_action, k, t_block, dtype=torch.bool, device=device)
        max_delay = int(self.rtc_train_config.get("max_delay", 0))
        prob = float(self.rtc_train_config.get("prob", 0.0))
        eff_delay = min(max_delay, max(0, t_block - 1))
        if eff_delay <= 0 or prob <= 0.0:
            return pinned.reshape(n_action, k * t_block)
        enable = torch.rand(n_action, k, device=device) < prob
        if self.rtc_preserve_first_sample and k > 1:
            enable[:, 0] = False
        delays = torch.randint(1, eff_delay + 1, (n_action, k), device=device)
        delays = torch.where(enable, delays, torch.zeros_like(delays))
        steps = torch.arange(t_block, device=device)
        pinned = steps.view(1, 1, -1) < delays.unsqueeze(-1)
        return pinned.reshape(n_action, k * t_block)

    @staticmethod
    def _sample_rtc_random_prefix_drop(
        rtc_pinned_action: torch.Tensor,
        num_flow_samples: int,
        drop_prob: float,
        keep_last_k: int,
        rand: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Per-block random prefix-column drop mask for RTC.

        每个 flow block 独立：前 ``D_b`` 个 pinned(GT前缀)帧里，前
        ``max(D_b - keep_last_k, 0)`` 个「可 drop」，各自以 ``drop_prob`` i.i.d.
        drop；末 ``keep_last_k`` 帧永远保留（最近上下文锚）。suffix(去噪)帧永不 drop。
        ``num_flow_samples=1`` 退化为 baseline 单 block。纯函数（可传 rand 做确定性单测）。

        Args:
            rtc_pinned_action: bool/0-1 ``[B, K*T]``，pinned 前缀 flow 位为 True。
            num_flow_samples: K；``T = (K*T) // K``。
            drop_prob: 每个可 drop 帧的 Bernoulli drop 概率。
            keep_last_k: 末尾永不 drop 的前缀帧数。
            rand: 可选 ``[B, K, T]`` 均匀张量（确定性测试用），None 时 torch.rand 采样。

        Returns:
            bool ``[B, K*T]``，被 drop 的前缀 flow 位为 True。
        """
        k = int(num_flow_samples)
        B, KT = rtc_pinned_action.shape
        T = KT // k
        device = rtc_pinned_action.device
        if drop_prob <= 0.0:
            return torch.zeros(B, KT, dtype=torch.bool, device=device)
        pin = rtc_pinned_action.bool().reshape(B, k, T)
        d_b = pin.sum(dim=-1)  # [B, K] 每 block pinned 帧数
        n_maskable = (d_b - int(keep_last_k)).clamp(min=0)  # [B, K]
        tidx = torch.arange(T, device=device)
        eligible = tidx[None, None, :] < n_maskable[:, :, None]  # [B, K, T]
        if rand is None:
            rand = torch.rand(B, k, T, device=device)
        bern = rand < drop_prob
        return (bern & eligible).reshape(B, KT)

    def _sample_flow_time(
        self,
        *,
        n_action: int,
        k: int,
        t_block: int,
        device: torch.device,
        rtc_pinned_action: Optional[torch.Tensor],
    ) -> torch.Tensor:
        cfg = self.flow_time_config
        schedule = cfg.get("schedule", "beta")
        if schedule == "uniform":
            time = torch.rand(n_action, k, device=device)
        elif schedule == "beta":
            alpha = float(cfg.get("alpha", 1.5))
            beta = float(cfg.get("beta", 1.0))
            dist = torch.distributions.Beta(
                torch.tensor(alpha, device=device),
                torch.tensor(beta, device=device),
            )
            time = 1.0 - dist.sample((n_action, k))
        elif schedule == "logit_normal":
            mean = float(cfg.get("mean", 0.0))
            sigma = float(cfg.get("sigma", 1.0))
            eps = float(cfg.get("eps", 1e-5))
            z = torch.randn(n_action, k, device=device) * sigma + mean
            time = torch.sigmoid(z).clamp(eps, 1.0 - eps)
        elif schedule == "cosine":
            u = torch.rand(n_action, k, device=device)
            time = 1.0 - torch.cos(u * torch.pi / 2.0)
        else:
            raise ValueError(
                f"Unknown epilogue flow_time schedule {schedule!r}; "
                "choose from 'uniform', 'beta', 'logit_normal', 'cosine'"
            )

        time_shift = float(cfg.get("time_shift", 1.0))
        if time_shift != 1.0:
            time = (time_shift * time) / (1.0 + (time_shift - 1.0) * time)
        time = time * float(cfg.get("s", 0.999))

        if k == 1 and rtc_pinned_action is None:
            return time[:, 0]
        per_token = time.repeat_interleave(t_block, dim=1)
        if rtc_pinned_action is not None and self.use_per_token_tau:
            per_token = torch.where(
                rtc_pinned_action.bool(),
                torch.ones_like(per_token),
                per_token,
            )
        return per_token

    # ---------------------------------------------------------------
    # Step 9: Pack metadata
    # ---------------------------------------------------------------

    def _pack_metadata(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Consolidate metadata keys for downstream consumption."""
        if "uid" in batch:
            batch["uids"] = batch.pop("uid")
        if "dataset_name" in batch:
            batch["dataset_names"] = batch["dataset_name"]
        return batch
