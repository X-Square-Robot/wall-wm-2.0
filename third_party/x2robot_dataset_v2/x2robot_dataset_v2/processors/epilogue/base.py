"""EpilogueProcessor base class, registry, and shared helpers.

This module provides the abstract base class for batch-level post-processing,
the ``EPILOGUE_REGISTRY`` for strategy lookup, the ``register_epilogue``
decorator, and two shared helper methods used by multiple subclasses.
"""

from __future__ import annotations

import logging
import time as _time
from abc import abstractmethod
from typing import Any, Callable, Dict, List, Optional, Type

from x2robot_dataset_v2.processors.base import Processor
from x2robot_dataset_v2.processors.epilogue.layout import pack_rows

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

EPILOGUE_REGISTRY: Dict[str, Type["EpilogueProcessor"]] = {}


def register_epilogue(name: str):
    """Class decorator that registers an epilogue strategy under *name*.

    Example::

        @register_epilogue("my_strategy")
        class MyEpilogue(EpilogueProcessor):
            ...
    """

    def decorator(cls: Type["EpilogueProcessor"]) -> Type["EpilogueProcessor"]:
        if name in EPILOGUE_REGISTRY:
            raise ValueError(
                f"Epilogue '{name}' is already registered by "
                f"{EPILOGUE_REGISTRY[name].__name__}"
            )
        EPILOGUE_REGISTRY[name] = cls
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class EpilogueProcessor(Processor):
    """Base class for batch-level post-processing.

    Subclasses implement :meth:`process_batch` to transform a collated batch
    dictionary into model-ready inputs.

    Each subclass should set ``REQUIRED_INPUT_KEYS`` and ``_output_keys`` in
    ``__init__`` to declare its input/output contract.  Call
    ``self.validate_inputs(frozenset(batch.keys()))`` at the beginning of
    ``process_batch()`` to verify required keys are present.

    Configuration is driven by YAML::

        epilogue:
          type: vla
          params:
            tokenizer: qwen2_vl
            max_seq_length: 2048
    """

    # Subclasses MAY override to declare a default model-consumed key set.
    # Used when YAML sets ``output_keys: default``.  Empty by default --
    # base class does not assume any model contract.
    _default_output_keys: frozenset = frozenset()

    # Always preserved when the output filter is active, regardless of
    # ``output_keys`` config.  These come from MetadataProcessor / wallx
    # _pack_metadata and are commonly consumed by training/logging code.
    _METADATA_KEEP_KEYS: frozenset = frozenset({
        "uid", "uids",
        "dataset_name", "dataset_names",
        "frame", "frame_idx",
    })
    _INTERNAL_KEEP_KEYS: frozenset = frozenset({
        "_source_type", "_source_name",
        "_tagged_idx", "_frame_local_idx", "_images_per_sample",
        "_is_train", "_batch_sample_count",
        "_action_sample_indices", "_action_ar_sample_indices",
        "_proprioception_sample_indices", "_agent_pos_mask_sample_indices",
        "_generate_subtask_sample_indices",
        "_epilogue_profile",
    })

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        window_strategy: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.params = params or {}
        self.window_strategy = window_strategy
        self._profiling = False
        self._profile_data: Dict[str, float] = {}
        image_history_drop_prob = float(
            self.params.get("image_history_drop_prob", 0.0)
        )
        if not 0.0 <= image_history_drop_prob <= 1.0:
            raise ValueError(
                "epilogue.params.image_history_drop_prob must be in [0, 1], "
                f"got {image_history_drop_prob}"
            )

        # Resolve ``output_keys`` from params:
        #   - missing / None  -> filter disabled (backward compatible)
        #   - "default"       -> use ``self._default_output_keys``
        #   - list/tuple/set  -> use exactly the user-specified whitelist
        raw = self.params.get("output_keys")
        if raw is None:
            self._effective_output_keys: Optional[frozenset] = None
        elif isinstance(raw, str) and raw == "default":
            self._effective_output_keys = frozenset(self._default_output_keys)
        elif isinstance(raw, (list, tuple, set, frozenset)):
            self._effective_output_keys = frozenset(raw)
        else:
            raise ValueError(
                f"epilogue.params.output_keys must be None, the string "
                f"'default', or a list of key names; got {raw!r}"
            )

    # -------------------------------------------------------------------
    # Template method: profiling lifecycle
    # -------------------------------------------------------------------

    def collate_samples(
        self,
        samples: List[Any],
        collate_fn: Callable[[List[Any]], Any],
    ) -> Any:
        """Collate raw samples before :meth:`process_batch` runs.

        The default keeps the historical behavior by delegating to the
        dataset's nested collator.  Epilogues that assemble ragged samples
        (for example variable-length event packing) may override this hook so
        the generic collator does not try to stack incompatible shapes first.

        Implementations should only prepare the input for
        :meth:`process_batch`; model-facing assembly remains in
        :meth:`_process_batch_impl` so profiling and output filtering still
        apply normally.
        """
        return collate_fn(samples)

    def process_batch(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Template method: set up profiling, delegate to subclass, attach results.

        Subclasses should override :meth:`_process_batch_impl` instead of
        this method.  Use :meth:`_step` inside ``_process_batch_impl`` to
        get per-step timing automatically.
        """
        if self._profiling:
            self._profile_data = {}

        batch = self._process_batch_impl(batch)

        if self._effective_output_keys is not None:
            batch = self._filter_outputs(batch)

        if self._profiling:
            batch["_epilogue_profile"] = self._profile_data

        return batch

    # -------------------------------------------------------------------
    # Output filter
    # -------------------------------------------------------------------

    def _filter_outputs(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Restrict ``batch`` to the configured output whitelist.

        The retained set is ``_effective_output_keys`` ∪ ``_METADATA_KEEP_KEYS``
        plus a small allowlist of internal bookkeeping keys.  Runtime context
        objects such as ``_config`` / ``_episode`` / ``_decoder`` are consumed
        before this point and should not be returned to the training loop.
        """
        keep = (
            self._effective_output_keys
            | self._METADATA_KEEP_KEYS
            | self._INTERNAL_KEEP_KEYS
        )
        return {
            k: v for k, v in batch.items()
            if k in keep
        }

    @abstractmethod
    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Transform a collated sample batch into model-ready input.

        Subclasses implement this method.  Use ``self._step(name, fn, ...)``
        for automatic per-step profiling.

        Parameters
        ----------
        batch:
            Dictionary produced by the DataLoader's ``collate_fn``.  Typical
            keys include ``prefix_text``, ``postfix_text``, ``image_observations``,
            ``obs``, ``action``, ``action_ar``, ``dataset_name``, etc.

        Returns
        -------
        dict
            Model-ready input dictionary (e.g. ``input_ids``, ``labels``,
            ``attention_mask``, ``pixel_values``, mask tensors, ...).
        """
        ...

    # -------------------------------------------------------------------
    # Profiling helper
    # -------------------------------------------------------------------

    def _step(self, name: str, fn, *args, **kwargs):
        """Execute *fn* and record its duration under *name* when profiling.

        When profiling is disabled this is a trivial passthrough with
        negligible overhead (one ``if`` check).

        Usage in subclass ``_process_batch_impl``::

            batch = self._step("process_vision", self._process_vision, batch)
        """
        if self._profiling:
            t0 = _time.perf_counter()
            result = fn(*args, **kwargs)
            self._profile_data[name] = _time.perf_counter() - t0
            return result
        return fn(*args, **kwargs)

    @staticmethod
    def from_config(
        cfg: Dict[str, Any],
        window_strategy: Optional[Any] = None,
    ) -> "EpilogueProcessor":
        """Construct an EpilogueProcessor from a YAML-style config dict.

        Parameters
        ----------
        cfg:
            Must contain ``type`` (str) and optionally ``params`` (dict).
        window_strategy:
            Optional WindowStrategy carrying ``action_horizon``,
            ``action_horizon_ar``.  When provided, epilogue reads
            temporal params from it instead of requiring them in
            ``params``.
        """
        epilogue_type = cfg.get("type", "vla")
        if epilogue_type not in EPILOGUE_REGISTRY:
            raise KeyError(
                f"Unknown epilogue type '{epilogue_type}'. "
                f"Available: {list(EPILOGUE_REGISTRY.keys())}"
            )
        cls = EPILOGUE_REGISTRY[epilogue_type]
        params = dict(cfg.get("params", {}))
        # Merge top-level keys (e.g. processor_path) into params
        for key in ("processor_path",):
            if key in cfg and key not in params:
                params[key] = cfg[key]
        return cls(params=params, window_strategy=window_strategy)

    # -------------------------------------------------------------------
    # Shared helper methods (used by multiple subclasses)
    # -------------------------------------------------------------------

    def _process_vision(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Run HF image processor to produce ``pixel_values`` and ``image_grid_thw``.

        Converts current-frame PIL images from sample-level ``VisionProcessor``
        into the tensor format required by the vision encoder (e.g. Qwen2-VL).

        When ``epilogue.params.enable_image_history`` is true, also converts the
        history frames from ``image_observations`` into
        ``pixel_values_history`` / ``image_grid_thw_history`` for Qwen3.5 memory
        vision. If ``hf_processor`` is not set, this step is a no-op.
        """
        hf_processor = getattr(self, "hf_processor", None)
        if hf_processor is None:
            return batch

        # Extract current frame (last in each camera's history) for each sample
        raw_history = batch.get("image_observations")
        enable_image_history = bool(self.params.get("enable_image_history", False))
        image_history_drop_prob = float(
            self.params.get("image_history_drop_prob", 0.0)
        )
        history_images: List[Any] = []
        history_rows: List[List[Any]] = []
        original_history_lengths: List[int] = []
        history_mask_rows: List[List[bool]] = []
        history_drop_mask: List[bool] = []

        if raw_history is None:
            images = None
        elif enable_image_history:
            images = []
            rng = np.random.default_rng()
            train_flags = self._sample_train_flags(batch, len(raw_history))
            for sample_idx, sample in enumerate(raw_history):
                if not isinstance(sample, (list, tuple)):
                    raise ValueError(
                        "enable_image_history=True requires image_observations "
                        f"to be nested as samples -> cameras -> frames; got "
                        f"{type(sample).__name__} at sample {sample_idx}"
                    )

                drop_sample_history = (
                    train_flags[sample_idx]
                    and image_history_drop_prob > 0.0
                    and rng.random() < image_history_drop_prob
                )
                history_drop_mask.append(drop_sample_history)
                sample_current_images = []
                for cam_idx, cam_frames in enumerate(sample):
                    if not isinstance(cam_frames, (list, tuple)):
                        raise ValueError(
                            "enable_image_history=True requires each camera entry "
                            "to be a frame sequence ending with the current frame; "
                            f"got {type(cam_frames).__name__} at sample "
                            f"{sample_idx}, camera {cam_idx}"
                        )
                    if len(cam_frames) == 0:
                        raise ValueError(
                            "enable_image_history=True received an empty frame "
                            f"sequence at sample {sample_idx}, camera {cam_idx}"
                        )

                    sample_current_images.append(cam_frames[-1])
                    cam_history = list(cam_frames[:-1])
                    original_history_lengths.append(len(cam_history))
                    if drop_sample_history:
                        cam_history = []
                    history_rows.append(cam_history)
                images.append(sample_current_images)

            expected_history = (
                max(original_history_lengths) if original_history_lengths else 0
            )
            batch["_image_history_frames_per_image"] = expected_history
            batch["_image_history_drop_mask"] = history_drop_mask
            if expected_history > 0:
                current_images_flat = [
                    current_img for sample_imgs in images for current_img in sample_imgs
                ]
                for current_img, cam_history in zip(current_images_flat, history_rows):
                    valid_count = len(cam_history)
                    if valid_count > expected_history:
                        raise ValueError(
                            "enable_image_history=True produced more history frames "
                            f"than expected: {valid_count} > {expected_history}"
                        )
                    padded_history = list(cam_history)
                    padded_history.extend(
                        [current_img] * (expected_history - valid_count)
                    )
                    history_images.extend(padded_history)
                    history_mask_rows.append(
                        [True] * valid_count
                        + [False] * (expected_history - valid_count)
                    )
        else:
            self._raise_if_image_history_disabled(raw_history)
            images = [
                [cam_frames[-1] for cam_frames in sample]
                for sample in raw_history
            ]
        if images is None or len(images) == 0:
            return batch

        # Flatten nested per-sample image lists, recording per-sample counts
        if images and isinstance(images[0], (list, tuple)):
            images_per_sample = [len(sample_imgs) for sample_imgs in images]
            images = [img for sample_imgs in images for img in sample_imgs]
        else:
            images_per_sample = [1] * len(images)
        batch["_images_per_sample"] = images_per_sample
        if not images:
            return batch

        image_processor = getattr(hf_processor, "image_processor", None)
        if image_processor is None:
            logger.warning(
                "hf_processor has no image_processor attribute, "
                "skipping pixel_values generation"
            )
            return batch

        image_outputs = image_processor(
            images=images, return_tensors="pt"
        )
        if "pixel_values" in image_outputs:
            batch["pixel_values"] = image_outputs["pixel_values"]
        if "image_grid_thw" in image_outputs:
            batch["image_grid_thw"] = image_outputs["image_grid_thw"]

        if enable_image_history and history_images:
            history_outputs = image_processor(
                images=history_images, return_tensors="pt"
            )
            if "pixel_values" in history_outputs:
                batch["pixel_values_history"] = history_outputs["pixel_values"]
            if "image_grid_thw" in history_outputs:
                batch["image_grid_thw_history"] = history_outputs["image_grid_thw"]
            batch["history_image_mask"] = torch.tensor(
                history_mask_rows, dtype=torch.bool
            )

        return batch

    @staticmethod
    def _raise_if_image_history_disabled(raw_history: Any) -> None:
        for sample_idx, sample in enumerate(raw_history):
            if not isinstance(sample, (list, tuple)):
                continue
            for cam_idx, cam_frames in enumerate(sample):
                if isinstance(cam_frames, (list, tuple)) and len(cam_frames) > 1:
                    raise ValueError(
                        "image_observations contains history frames, but "
                        "epilogue.params.enable_image_history is false. Set "
                        "enable_image_history: true when window.history_length > 0 "
                        f"(first history sequence at sample {sample_idx}, "
                        f"camera {cam_idx}, frames={len(cam_frames)})."
                    )

    @staticmethod
    def _sample_train_flags(batch: Dict[str, Any], sample_count: int) -> List[bool]:
        """Return one train/eval flag per collated sample."""
        raw = batch.get("_is_train", batch.get("is_train", True))
        if isinstance(raw, torch.Tensor):
            values = raw.detach().cpu().tolist()
        elif isinstance(raw, np.ndarray):
            values = raw.tolist()
        elif isinstance(raw, (list, tuple)):
            values = list(raw)
        else:
            values = [raw] * sample_count

        if len(values) == 0:
            return [True] * sample_count
        if len(values) < sample_count:
            values.extend([values[-1]] * (sample_count - len(values)))
        return [bool(v) for v in values[:sample_count]]

    def _replace_image_placeholders(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Replace ``<|image_pad|>`` in text with the correct number of tokens.

        Uses ``image_grid_thw`` from the image processor to compute how many
        placeholder tokens each image requires, then replaces one
        ``<|image_pad|>`` occurrence at a time.

        This mirrors the old ``preprocesser_call`` image placeholder logic.
        """
        prefix_text: List[str] = batch["prefix_text"]
        image_grid_thw = batch.get("image_grid_thw")
        merge_size: int = self.params.get("merge_size", 2)

        if image_grid_thw is not None and len(image_grid_thw) > 0:
            # _images_per_sample tracks how many images each sample contributed
            # to the flat image_grid_thw, used as a safety net to keep
            # grid_index aligned if a sample's placeholder count differs.
            images_per_sample = batch.get("_images_per_sample")
            grid_index = 0
            for i in range(len(prefix_text)):
                n_images_i = images_per_sample[i] if images_per_sample else 0
                if "<|image_pad|>" not in prefix_text[i]:
                    grid_index += n_images_i
                    continue
                placeholders_replaced = 0
                while "<|image_pad|>" in prefix_text[i]:
                    if grid_index >= len(image_grid_thw):
                        raise RuntimeError(
                            f"Image placeholder count exceeds actual images "
                            f"in sample {i}: {prefix_text[i][:120]}..."
                        )
                    thw = image_grid_thw[grid_index]
                    num_tokens = int(thw.prod().item()) // (merge_size**2)
                    prefix_text[i] = prefix_text[i].replace(
                        "<|image_pad|>",
                        "<|placeholder|>" * num_tokens,
                        1,
                    )
                    grid_index += 1
                    placeholders_replaced += 1
                grid_index += n_images_i - placeholders_replaced
                prefix_text[i] = prefix_text[i].replace(
                    "<|placeholder|>", "<|image_pad|>"
                )

        batch["prefix_text"] = prefix_text
        return batch

    def _tokenize_and_build_labels(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Tokenize prefix+postfix text and build labels with assistant masking.

        Steps:
        1. Concatenate ``prefix_text`` and ``postfix_text`` per sample.
        2. Tokenize the concatenated text with padding.
        3. Build labels: only assistant reply regions get valid label IDs;
           everything else is set to -100.

        Uses ``self.tokenizer`` (set in subclass ``__init__`` either from
        ``params["tokenizer_instance"]`` or auto-loaded from ``processor_path``).

        When ``params["packing"]`` is set, the incoming ``batch`` is treated as one
        bin (its samples are concatenated into a single block-diagonal packed row);
        see :meth:`_pack_and_build_labels`. Default (``packing`` off) path below is
        byte-identical to before.
        """
        if self.params.get("packing", False):
            return self._pack_and_build_labels(batch)

        tokenizer = getattr(self, "tokenizer", None) or self.params.get("tokenizer_instance")
        if tokenizer is None:
            raise RuntimeError(
                "EpilogueProcessor requires a tokenizer. Either pass "
                "'tokenizer_instance' in params or set 'processor_path'."
            )

        max_seq_length: int = self.params.get("max_seq_length", 2048)
        padding_side: str = self.params.get("padding_side", "left")
        # Optional fixed-length padding floor. When set, batches whose dynamic
        # max-seq is shorter than ``fixed_pad_to`` are padded up to it; batches
        # already longer fall through to the existing dynamic path (capped by
        # ``max_seq_length``). Motivation: linear-attention chunkwise kernels
        # round seq_len up to ``chunk_size`` boundaries, so a stable seq_len
        # eliminates per-step chunk-count fluctuations.
        fixed_pad_to: Optional[int] = self.params.get("fixed_pad_to", None)

        prefix_text: List[str] = batch["prefix_text"]
        postfix_text: List[str] = batch.get("postfix_text", [""] * len(prefix_text))
        batch_size = len(prefix_text)

        # Concatenate prefix + postfix
        full_text = [p + s for p, s in zip(prefix_text, postfix_text)]

        # Tokenize
        text_inputs = tokenizer(
            full_text,
            return_tensors="pt",
            padding=True,
            padding_side=padding_side,
            truncation=True,
            max_length=max_seq_length,
        )

        input_ids = text_inputs["input_ids"]
        attention_mask = text_inputs["attention_mask"]

        # Conditional pad-up to fixed_pad_to. We add fresh pad columns rather
        # than re-tokenize: cheaper and keeps target-token positions intact
        # for the right-padding label-alignment logic below (actual_end is
        # derived from attention_mask.sum(), which is unchanged by added 0s).
        if fixed_pad_to is not None and fixed_pad_to > 0:
            target_len = min(int(fixed_pad_to), max_seq_length)
            cur_len = input_ids.shape[1]
            if cur_len < target_len:
                pad_id = tokenizer.pad_token_id
                if pad_id is None:
                    pad_id = tokenizer.eos_token_id
                delta = target_len - cur_len
                pad_ids_block = torch.full(
                    (batch_size, delta), pad_id, dtype=input_ids.dtype
                )
                pad_mask_block = torch.zeros(
                    (batch_size, delta), dtype=attention_mask.dtype
                )
                if padding_side == "right":
                    input_ids = torch.cat([input_ids, pad_ids_block], dim=1)
                    attention_mask = torch.cat(
                        [attention_mask, pad_mask_block], dim=1
                    )
                else:
                    input_ids = torch.cat([pad_ids_block, input_ids], dim=1)
                    attention_mask = torch.cat(
                        [pad_mask_block, attention_mask], dim=1
                    )

        # --- Build labels (only last assistant reply region) ---
        # Mirrors V1 logic: split by assistant marker, take the last part
        # as the target, align from the right end of the sequence.
        assistant_marker = "<|im_start|>assistant\n"
        labels = torch.full_like(input_ids, -100)

        # Tokenize the target (last assistant reply) for each sample
        targets = []
        for i in range(batch_size):
            text = prefix_text[i] + postfix_text[i]
            parts = text.split(assistant_marker)
            targets.append(parts[-1] if len(parts) > 1 else "")

        target_tokens = tokenizer(
            targets,
            padding=False,
            truncation=True,
            max_length=max_seq_length,
        )

        for i in range(batch_size):
            tgt_len = len(target_tokens.input_ids[i])
            if tgt_len <= 0:
                continue
            if padding_side == "right":
                # Right padding: valid tokens occupy [0, attention_mask.sum()),
                # PAD占据 [actual_end, seqlen). 必须以 actual_end 反推 target 起点，
                # 否则 labels[-tgt_len:] 会落在 PAD 区域，被下面的 PAD 屏蔽全部清成 -100。
                actual_end = int(attention_mask[i].sum().item())
                start = max(0, actual_end - tgt_len)
                labels[i, start:actual_end] = input_ids[i, start:actual_end]
            else:
                labels[i, -tgt_len:] = input_ids[i, -tgt_len:]

        # Mask out special tokens in labels.  ``<|latent_query|>`` is the
        # Being-H0.7 latent WAM placeholder; safe to list here even when the
        # tokenizer does not have it -- ``convert_tokens_to_ids`` returns
        # ``unk_token_id`` and the mask becomes a no-op (labels never equal
        # the unk id at meaningful positions).
        special_tokens_to_mask = ["<|action|>", "<|propri|>", "<|latent_query|>"]
        unk_id = tokenizer.unk_token_id
        for tok_str in special_tokens_to_mask:
            tok_id = tokenizer.convert_tokens_to_ids(tok_str)
            if tok_id is not None and tok_id != unk_id:
                labels[labels == tok_id] = -100
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id
        labels[labels == pad_token_id] = -100

        batch["labels"] = labels

        batch["input_ids"] = input_ids
        batch["attention_mask"] = attention_mask
        return batch

    def _pack_and_build_labels(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Packing path: concatenate the bin's samples into ONE block-diagonal row.

        Mirrors the per-sample tokenize + assistant-region label logic of
        :meth:`_tokenize_and_build_labels`, but (1) tokenizes each subsample
        *unpadded*, (2) concatenates token-ids via :func:`pack_rows` (not strings,
        so ``cu_seqlens`` is exact), (3) emits ``cu_seqlens`` (block-diagonal
        boundaries) and debug-only per-subsample-reset ``pack_position_ids_1d``.
        For a single-sample
        bin with ``pack_multiple_of=1`` and no ``pack_cutoff`` the result is
        identical to the default path (golden invariant).

        Params: ``pack_cutoff`` (per-row budget / fixed pad target, optional),
        ``pack_multiple_of`` (sequence-parallel degree for divisible rows, default 1).
        """
        tokenizer = self._require_tokenizer()
        pack_cutoff: Optional[int] = self.params.get("pack_cutoff", None)
        pack_multiple_of: int = self.params.get("pack_multiple_of", 1)

        ids_list, labels_list = self._build_packing_token_rows(batch, tokenizer=tokenizer)
        return self._pack_token_rows(
            batch,
            ids_list,
            labels_list,
            tokenizer=tokenizer,
            pad_to=pack_cutoff,
            multiple_of=pack_multiple_of,
        )

    def _require_tokenizer(self):
        tokenizer = getattr(self, "tokenizer", None) or self.params.get("tokenizer_instance")
        if tokenizer is None:
            raise RuntimeError(
                "EpilogueProcessor requires a tokenizer. Either pass "
                "'tokenizer_instance' in params or set 'processor_path'."
            )
        return tokenizer

    def _build_packing_token_rows(
        self,
        batch: Dict[str, Any],
        *,
        tokenizer: Any = None,
    ) -> tuple[List[List[int]], List[List[int]]]:
        """Tokenize each subsample exactly as packing will consume it.

        This is shared by the real packing path and the online length-aware
        dataloader.  It intentionally does not concatenate rows or allocate the
        padded packed tensor, so callers can cheaply inspect per-subsample
        lengths before deciding a bin.
        """
        tokenizer = tokenizer or self._require_tokenizer()
        max_seq_length: int = self.params.get("max_seq_length", 2048)
        prefix_text: List[str] = batch["prefix_text"]
        postfix_text: List[str] = batch.get("postfix_text", [""] * len(prefix_text))
        assistant_marker = "<|im_start|>assistant\n"

        ids_list: List[List[int]] = []
        labels_list: List[List[int]] = []
        for pre, post in zip(prefix_text, postfix_text):
            full = pre + post
            enc = tokenizer(
                full, truncation=True, max_length=max_seq_length
            )["input_ids"]
            # Target = last assistant reply; its token length labels the tail.
            parts = full.split(assistant_marker)
            target = parts[-1] if len(parts) > 1 else ""
            tgt_len = (
                len(tokenizer(target, truncation=True, max_length=max_seq_length)["input_ids"])
                if target
                else 0
            )
            lab = [-100] * len(enc)
            if tgt_len > 0:
                start = max(0, len(enc) - tgt_len)
                lab[start:] = enc[start:]
            ids_list.append(enc)
            labels_list.append(lab)
        return ids_list, labels_list

    def _pack_token_rows(
        self,
        batch: Dict[str, Any],
        ids_list: List[List[int]],
        labels_list: List[List[int]],
        *,
        tokenizer: Any = None,
        pad_to: Optional[int] = None,
        multiple_of: int = 1,
    ) -> Dict[str, Any]:
        """Assemble already-tokenized packing rows into the final packed batch."""
        tokenizer = tokenizer or self._require_tokenizer()

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        packed = pack_rows(
            ids_list,
            pad_id=pad_id,
            labels_list=labels_list,
            pad_to=pad_to,
            multiple_of=multiple_of,
        )

        # Special-token masking, same set as the default path (pad already masked
        # to -100 by pack_rows).
        labels = packed["labels"]
        unk_id = tokenizer.unk_token_id
        for tok_str in ("<|action|>", "<|propri|>", "<|latent_query|>"):
            tok_id = tokenizer.convert_tokens_to_ids(tok_str)
            if tok_id is not None and tok_id != unk_id:
                labels[labels == tok_id] = -100

        batch["input_ids"] = packed["input_ids"]
        batch["attention_mask"] = packed["attention_mask"]
        batch["labels"] = labels
        batch["cu_seqlens"] = packed["cu_seqlens"]
        # Do not expose top-level ``position_ids`` here: Qwen3.5 needs 3-D mRoPE
        # positions built in WallX from pack_seq_lens. Keep the 1-D reset vector only
        # as optional debug metadata.
        batch["pack_position_ids_1d"] = packed["pack_position_ids_1d"]
        # Per-subsample token lengths (one list per packed row) — the model side
        # rebuilds the block-diagonal FlashMask from these (positional_masks
        # ["pack_seq_lens"] -> pack_block_bounds). Mirrors cu_seqlens.
        batch["pack_seq_lens"] = [list(packed["layout"].lengths)]
        return batch

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(params={self.params!r})"
