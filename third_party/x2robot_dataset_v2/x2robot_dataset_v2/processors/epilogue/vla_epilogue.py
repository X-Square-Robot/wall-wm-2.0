"""VLAEpilogueProcessor -- full VLA post-processing with action AR + propri."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from x2robot_dataset_v2.processors.epilogue.base import (
    EpilogueProcessor,
    register_epilogue,
)
from x2robot_dataset_v2.processors.epilogue.state_string import (
    format_state_string,
    normalize_state_string_keep_dims_by_dataset,
)

logger = logging.getLogger(__name__)


@register_epilogue("vla")
class VLAEpilogueProcessor(EpilogueProcessor):
    """Full VLA post-processing: action AR tokens + propri + tokenization + masks.

    Corresponds to the old ``wallx_processor._process_batch()`` logic.
    The 6-step pipeline:

    1. :meth:`_encode_and_replace_action_tokens` -- encode actions to AR tokens
       and replace ``<|action_ar|>`` placeholders.
    2. :meth:`_inject_proprioception` -- discretize proprioception state and
       replace ``<|propri|>`` placeholders.
    3. :meth:`_replace_image_placeholders` -- expand ``<|image_pad|>`` to the
       correct number of image tokens.
    4. :meth:`_tokenize_and_build_labels` -- full tokenization + label generation.
    5. :meth:`_build_masks` -- construct AR/flow/moe/padding mask tensors.

    Input contract -- these keys must be present in the collated batch
    (produced by the sample-level processors):

    - ``prefix_text``: instruction text from TextProcessor
    - ``image_observations``: processed images from VisionProcessor
    - ``action``: normalized prediction action from ActionProcessor
    - ``proprioception``: normalized proprioception from ActionProcessor
    - ``dataset_name``: episode type string (metadata)

    Required ``params`` keys:

    - ``tokenizer_instance``: pre-instantiated tokenizer object
    - ``action_tokenizer_instance``: pre-instantiated action tokenizer (with
      ``encode_to_tokens()`` method)
    - ``normalizer_action``: action normalizer (optional, with ``normalize_data()``)
    - ``normalizer_propri``: proprioception normalizer (optional)
    - ``state_bins``: number of discretization bins for proprioception (default 256)
    - ``state_augmentation_prob``: probability of masking propri dims (default 0.0)
    - ``state_string_keep_dims_by_dataset``: optional
      ``{dataset_name: [dim, ...]}`` mapping. Configured datasets emit full-width
      state strings with unkept/invalid dims set to -1.
    - ``state_drop_prob``: probability of dropping propri entirely (default 0.0)
    - ``max_seq_length``: target sequence length (default 2048)
    - ``visible_predict_ar_ratio``: ratio for AR visibility masking (default 0.0)
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        window_strategy: Optional[Any] = None,
    ) -> None:
        super().__init__(params, window_strategy=window_strategy)
        p = self.params
        ws = self.window_strategy

        self.tokenizer = p.get("tokenizer_instance")
        self.action_tokenizer = p.get("action_tokenizer_instance")
        self.normalizer_action = p.get("normalizer_action")
        self.normalizer_propri = p.get("normalizer_propri")
        self.state_bins: int = p.get("state_bins", 256)
        self.state_augmentation_prob: float = p.get("state_augmentation_prob", 0.0)
        self.state_augmentation_dims: Optional[List[int]] = p.get("state_augmentation_dims")
        self.state_string_keep_dims_by_dataset = (
            normalize_state_string_keep_dims_by_dataset(
                p.get("state_string_keep_dims_by_dataset", {})
            )
        )
        self.state_drop_prob: float = p.get("state_drop_prob", 0.0)
        self.max_seq_length: int = p.get("max_seq_length", 2048)
        self.visible_predict_ar_ratio: float = p.get("visible_predict_ar_ratio", 0.0)

        # Temporal params: prefer window_strategy, fall back to params
        self.action_horizon_ar: int = getattr(ws, "action_horizon_ar", 0) if ws else p.get("action_horizon_ar", 0)
        self.action_horizon: int = getattr(ws, "action_horizon", 0) if ws else p.get("action_horizon", 0)

        self.REQUIRED_INPUT_KEYS = frozenset({
            "prefix_text", "image_observations", "action",
            "proprioception", "dataset_name",
        })
        self._output_keys = frozenset({
            "input_ids", "attention_mask", "labels",
            "pixel_values", "image_grid_thw",
            "pixel_values_history", "image_grid_thw_history", "history_image_mask",
            "action_chunk", "dof_mask",
            "moe_token_types", "positional_masks", "flow_loss_mask",
        })

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the full 6-step VLA pipeline."""
        self.validate_inputs(frozenset(batch.keys()))

        # Step 1: Action AR encoding + token replacement
        batch = self._encode_and_replace_action_tokens(batch)

        # Step 2: Proprioception injection
        batch = self._inject_proprioception(batch)

        # Step 3: Image placeholder replacement
        batch = self._replace_image_placeholders(batch)

        # Step 4: Unified tokenization + labels
        batch = self._tokenize_and_build_labels(batch)

        # Step 5: Mask construction
        batch = self._build_masks(batch)

        return batch

    # ---------------------------------------------------------------
    # Step 1: Action AR encoding
    # ---------------------------------------------------------------

    def _encode_and_replace_action_tokens(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Encode continuous actions to AR tokens and replace ``<|action_ar|>``.

        Pipeline:
        1. Extract ``action_ar`` from batch (shape: ``(B, horizon_ar, dof)``).
        2. Handle NaN values with a DOF mask.
        3. Normalize via ``normalizer_action`` if available.
        4. Encode through ``action_tokenizer.encode_to_tokens()``.
        5. Convert token IDs to string representations.
        6. Replace ``<|action_ar|><|im_end|>\\n`` in postfix/prefix text.
        """
        if "action_ar" not in batch or self.action_horizon_ar <= 0:
            # No AR action -- strip placeholders
            for key in ("prefix_text", "postfix_text"):
                if key in batch:
                    batch[key] = [
                        t.replace("<|action_ar|><|im_end|>\n", "")
                        for t in batch[key]
                    ]
            return batch

        dataset_names: List[str] = batch.get("dataset_name", [])
        ar_actions = batch["action_ar"][:, :self.action_horizon_ar, :]

        # DOF mask: True where values are valid (not NaN)
        ar_dof_mask = (~torch.isnan(ar_actions)).float()
        ar_actions = ar_actions.clone()
        ar_actions.nan_to_num_(nan=0.0)

        # Normalize
        if self.normalizer_action is not None:
            ar_actions = self.normalizer_action.normalize_data(
                ar_actions, dataset_names
            )

        # Encode to tokens via action_tokenizer
        if self.action_tokenizer is not None:
            obs_state = batch.get("_propri_normalized")  # set in step 2 if available
            encoded_tokens = self.action_tokenizer.encode_to_tokens(
                ar_actions,
                dof_mask=ar_dof_mask,
                obs_state=obs_state,
            )

            # Convert token lists to string representation
            token_strings = self._action_tokens_to_strings(encoded_tokens)

            # Pick the text field that actually carries <|action_ar|>.
            # WallxTextProcessor puts the AR placeholder in prefix_text when
            # put_ar_predict_in_postfix=False (the default), so checking
            # "postfix_text in batch" alone would silently leave the prefix
            # placeholder in place.
            target_key = None
            for key in ("postfix_text", "prefix_text"):
                if key in batch and any("<|action_ar|>" in t for t in batch[key]):
                    target_key = key
                    break

            if target_key is not None:
                texts = batch[target_key]
                token_idx = 0
                for i in range(len(texts)):
                    if "<|action_ar|>" in texts[i]:
                        if token_idx < len(token_strings):
                            texts[i] = texts[i].replace(
                                "<|action_ar|><|im_end|>\n",
                                token_strings[token_idx],
                            )
                            token_idx += 1
                batch[target_key] = texts
        else:
            # No action tokenizer -- strip placeholders
            for key in ("prefix_text", "postfix_text"):
                if key in batch:
                    batch[key] = [
                        t.replace("<|action_ar|><|im_end|>\n", "")
                        for t in batch[key]
                    ]

        # Store processed action for flow head
        if self.action_horizon > 0 and "action" in batch:
            flow_action = batch["action"][:, :self.action_horizon, :]
            dof_mask = (~torch.isnan(flow_action)).float()
            flow_action = flow_action.clone()
            flow_action.nan_to_num_(nan=0.0)
            if self.normalizer_action is not None:
                flow_action = self.normalizer_action.normalize_data(
                    flow_action, dataset_names
                )
            batch["action_chunk"] = flow_action
            batch["dof_mask"] = dof_mask

        return batch

    @staticmethod
    def _action_tokens_to_strings(encoded_tokens) -> List[str]:
        """Convert encoded action tokens to their concatenated string form.

        Wall-x mixin ``encode_to_tokens`` returns ``List[List[str]]`` where
        each element is already a fully-formed special token string
        (``<|action_token_X|>`` for fast / spatialvla, ``<rvq_group>`` /
        ``<rvq_rQ_X>`` for v3.1 delta).  Concatenate them and append the
        assistant end marker, matching legacy ``get_action_token_strs``.
        Do not wrap string tokens again, or the HF tokenizer will fail to
        recognize the special tokens.

        Integer inputs are tolerated and wrapped as ``<|action_token_X|>`` for
        backward compatibility with hypothetical legacy tokenizers.
        """
        result: List[str] = []
        for sample_tokens in encoded_tokens:
            if isinstance(sample_tokens, (list, tuple)):
                pieces = [
                    t if isinstance(t, str) else f"<|action_token_{int(t)}|>"
                    for t in sample_tokens
                ]
                token_str = "".join(pieces)
            else:
                token_str = str(sample_tokens)
            result.append(token_str + "<|im_end|>\n")
        return result

    # ---------------------------------------------------------------
    # Step 2: Proprioception injection
    # ---------------------------------------------------------------

    def _inject_proprioception(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Discretize proprioception and replace ``<|propri|>`` placeholders.

        Pipeline:
        1. Extract ``obs.agent_pos`` from batch.
        2. Handle NaN with a mask.
        3. Normalize via ``normalizer_propri`` if available.
        4. Discretize into ``state_bins`` bins via ``np.digitize`` on [-1, 1].
        5. Apply state augmentation (random dimension masking) with probability
           ``state_augmentation_prob``.
        6. Apply state drop (replace with empty string) with probability
           ``state_drop_prob``.
        7. Replace ``<|propri|>`` in ``prefix_text`` with space-separated bin indices.
        """
        prefix_text: List[str] = batch["prefix_text"]

        # Check if any sample has <|propri|> placeholder
        has_propri_placeholder = any("<|propri|>" in t for t in prefix_text)
        if not has_propri_placeholder:
            return batch

        # Extract proprioception
        agent_pos = None
        if "obs" in batch and isinstance(batch["obs"], dict) and "agent_pos" in batch["obs"]:
            agent_pos = batch["obs"]["agent_pos"]
        elif "agent_pos" in batch:
            agent_pos = batch["agent_pos"]

        if agent_pos is None:
            # No propri data -- strip placeholders
            batch["prefix_text"] = [t.replace("<|propri|>", "") for t in prefix_text]
            return batch

        # NaN handling
        agent_pos_mask = (~torch.isnan(agent_pos)).float()
        agent_pos = agent_pos.clone()
        agent_pos.nan_to_num_(nan=0.0)

        # Normalize
        dataset_names: List[str] = batch.get("dataset_name", [])
        if self.normalizer_propri is not None:
            norm_propri = self.normalizer_propri.normalize_data(
                agent_pos, dataset_names
            )
        else:
            norm_propri = agent_pos

        # Store for potential use in step 1 (action encoding)
        batch["_propri_normalized"] = norm_propri

        # Discretize: map normalized [-1, 1] values to bin indices [0, state_bins-1]
        propri_np = norm_propri.cpu().numpy() if isinstance(norm_propri, torch.Tensor) else norm_propri
        bins = np.linspace(-1, 1, self.state_bins + 1)[:-1]
        discretized = np.digitize(propri_np, bins) - 1
        # Use first timestep only: (B, 1, D) -> (B, D)
        if discretized.ndim == 3:
            discretized = discretized[:, 0, :]

        mask_np = agent_pos_mask.cpu().numpy() if isinstance(agent_pos_mask, torch.Tensor) else agent_pos_mask
        if mask_np.ndim == 3:
            mask_np = mask_np[:, 0, :]
        mask_bool = mask_np.astype(bool)

        # State augmentation: randomly set some dims to -1 (invalid)
        rng = np.random.default_rng()
        if self.state_augmentation_prob > 0:
            if self.state_augmentation_dims is not None:
                aug_mask = np.zeros(discretized.shape, dtype=bool)
                valid_dims = [d for d in self.state_augmentation_dims if d < discretized.shape[1]]
                if valid_dims:
                    aug_mask[:, valid_dims] = (
                        rng.random((discretized.shape[0], len(valid_dims)))
                        < self.state_augmentation_prob
                    )
            else:
                aug_mask = rng.random(discretized.shape) < self.state_augmentation_prob
            discretized[aug_mask] = -1

        # Replace <|propri|> in prefix_text
        propri_idx = 0
        for i in range(len(prefix_text)):
            if "<|propri|>" in prefix_text[i]:
                if self.state_drop_prob > 0 and rng.random() < self.state_drop_prob:
                    # Drop entire proprioception
                    prefix_text[i] = prefix_text[i].replace("<|propri|>", "")
                else:
                    dataset_name = (
                        str(dataset_names[propri_idx])
                        if propri_idx < len(dataset_names)
                        else ""
                    )
                    state_str = format_state_string(
                        discretized[propri_idx],
                        mask_bool[propri_idx],
                        dataset_name,
                        self.state_string_keep_dims_by_dataset,
                    )
                    prefix_text[i] = prefix_text[i].replace("<|propri|>", state_str)
                propri_idx += 1

        batch["prefix_text"] = prefix_text

        # Store agent_pos related info for downstream
        batch["agent_pos_mask"] = agent_pos_mask
        batch["unnorm_proprioception"] = agent_pos
        if self.normalizer_propri is not None:
            batch["proprioception"] = norm_propri

        return batch

    # ---------------------------------------------------------------
    # Step 5: Mask construction
    # ---------------------------------------------------------------

    def _build_masks(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Construct mask tensors for AR/flow/MoE/padding.

        Produces the following keys in batch:

        - ``moe_token_types``: bool mask where ``<|action|>`` tokens appear.
        - ``positional_masks.ar_predict_token_positions``: bool mask of AR
          prediction token positions (labels != -100), with optional
          ``visible_predict_ar_ratio`` masking.
        - ``positional_masks.valid_flow_action_positions``: bool mask of flow
          action positions that are within the required chunk size.
        - ``positional_masks.padding_positions``: bool mask of padding tokens.
        - ``flow_loss_mask``: ``(B, horizon)`` mask indicating valid flow loss
          positions.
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
                ar_predict_mask = labels != -100  # (bs, seqlen)
                if ar_ratio > 0.0:
                    # With probability ar_ratio, make AR part visible to flow
                    # (set ar_predict_mask to False for those rows)
                    row_mask = torch.rand(bs, device=ar_predict_mask.device) < ar_ratio
                    ar_predict_mask = ar_predict_mask.clone()
                    ar_predict_mask[row_mask] = False
                positional_masks["ar_predict_token_positions"] = ar_predict_mask

        # Padding positions
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        positional_masks["padding_positions"] = input_ids == pad_token_id

        # Valid flow action positions (within required chunk size per dataset)
        if flow_action_mask.any() and "dataset_name" in batch:
            freq_mapping = self.params.get("freq_mapping", {})
            dataset_names = batch["dataset_name"]
            # Compute per-sample required flow chunk size
            require_sizes = []
            for name in dataset_names:
                if name in freq_mapping:
                    require_sizes.append(
                        min(freq_mapping[name], self.action_horizon)
                    )
                else:
                    require_sizes.append(self.action_horizon)

            valid_flow_positions = flow_action_mask.clone()
            rows_with_action = torch.where(flow_action_mask.any(dim=1))[0]
            for idx, row_idx in enumerate(rows_with_action):
                if idx >= len(require_sizes):
                    break
                col_indices = torch.where(flow_action_mask[row_idx])[0]
                chunk_size = require_sizes[idx]
                if chunk_size < len(col_indices):
                    valid_flow_positions[row_idx, col_indices[chunk_size:]] = False
            positional_masks["valid_flow_action_positions"] = valid_flow_positions

        batch["positional_masks"] = positional_masks

        # --- Flow loss mask ---
        if "dof_mask" in batch and "dataset_name" in batch:
            dof_mask = batch["dof_mask"]
            freq_mapping = self.params.get("freq_mapping", {})
            dataset_names = batch["dataset_name"]
            flow_loss_mask = torch.zeros(
                dof_mask.shape[0], dof_mask.shape[1], dtype=dof_mask.dtype
            )
            for i, name in enumerate(dataset_names):
                chunk_size = (
                    min(freq_mapping[name], self.action_horizon)
                    if name in freq_mapping
                    else self.action_horizon
                )
                flow_loss_mask[i, :chunk_size] = 1.0
            batch["flow_loss_mask"] = flow_loss_mask

        return batch
