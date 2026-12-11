"""Pi0EpilogueProcessor — flat batch finisher for openpi-style pi0 / pi05 models.

Output schema mirrors wall-x ``convert_wallx_to_observation`` Format B (the
pre-processed/flat path): ``pixel_values`` + ``input_ids`` + ``attention_mask``
+ ``proprioception`` + ``action_chunk``. The wall-x ``PI0Adapter`` consumes
this directly.

Tokenization uses **SentencePiece** with PI's ``paligemma_tokenizer.model``,
matching the pretraining tokenizer of the official pi0 / pi05 checkpoints.
HuggingFace ``AutoProcessor``
ships a different tokenizer impl whose token ids do **not** align with the
pretrained embedding table, so we deliberately do not use it here. The HF
image processor belongs to ``Pi05VideoVisionProcessor`` final pixel preprocessing.

For pi05 (``pi05: true`` + ``use_state_string_representation: true``) the
normalized proprioception is digitized to 256 bins and embedded into the
prompt as ``Task: <text>, State: <bin_ids>;\\nAction: ``, matching the
reference pi05 PaliGemma tokenizer exactly.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from x2robot_dataset_v2.processors.epilogue.base import (
    EpilogueProcessor,
    register_epilogue,
)

logger = logging.getLogger(__name__)

# Override via params["sp_tokenizer_path"] or env PALIGEMMA_TOKENIZER_MODEL.
_DEFAULT_SP_MODEL = "models/paligemma_tokenizer.model"


@register_epilogue("pi0")
class Pi0EpilogueProcessor(EpilogueProcessor):
    """Batch finisher for openpi pi0 / pi05 models.

    Pipeline:

    1. ``_tokenize_prompt``: tokenize prompt with PI's SentencePiece tokenizer.
       For pi0:  ``"<text>\\n"`` (BOS via ``add_bos=True``).
       For pi05: ``"Task: <text>, State: <bin_ids>;\\nAction: "`` where
       ``bin_ids`` is the normalized proprioception digitized to 256 bins on
       ``[-1, 1]``. Padded/truncated to ``max_token_len``.
    2. ``_stack_actions``: slice/coerce action chunk to ``[B, action_horizon, dof]``
       float32 and rename to ``action_chunk``.

    Input contract — these keys must be in the collated batch:

    - ``pixel_values``: from ``Pi05VideoVisionProcessor``,
      ``[B, num_cams, C, H, W]`` float in ``[-1, 1]``
    - ``instruction_text`` (or ``prefix_text`` fallback): from TextProcessor,
      ``list[B]`` of str
    - ``action``: from ActionProcessor, ``[B, max_horizon, dof]``
    - ``proprioception``: from ActionProcessor, ``[B, obs_horizon, dof]`` or
      ``[B, dof]``
    - ``agent_pos_mask`` *(only when pi05 + use_state_string_representation)*:
      ``[B, obs_horizon, dof]`` or ``[B, dof]`` float; non-zero entries mark
      real (non-padded) state dims that are emitted into the prompt.

    Output keys this processor newly adds:

    - ``input_ids``       ``[B, max_token_len]``          int64
    - ``attention_mask``  ``[B, max_token_len]``          bool
    - ``action_chunk``    ``[B, action_horizon, dof]``    float32

    (``proprioception`` from ActionProcessor flows through unchanged; the
    wall-x adapter picks it up directly.)

    Optional ``params``:

    - ``sp_tokenizer_path`` *(str)*: explicit path to PI's
      ``paligemma_tokenizer.model`` (SentencePiece). Falls back to env
      ``PALIGEMMA_TOKENIZER_MODEL`` then to ``models/paligemma_tokenizer.model``.
    - ``max_token_len`` *(int, default 48)*: prompt token length. Set ``200``
      for pi05 (state-as-tokens is ~14–28 tokens long; long state + long
      instruction overflows 48).
    - ``pi05`` *(bool, default False)*: whether the model is pi05. Controls
      prompt template and state injection.
    - ``use_state_string_representation`` *(bool, default False)*: only
      effective when ``pi05`` is True. When True, normalized proprioception
      is digitized and embedded into the prompt.
    - ``action_horizon`` *(int, default 0)*: if ``window_strategy`` carries
      ``action_horizon`` it is preferred; otherwise reads from params.
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        window_strategy: Optional[Any] = None,
    ) -> None:
        super().__init__(params, window_strategy=window_strategy)
        p = self.params
        ws = self.window_strategy

        moved_image_params = {
            "image_preprocess",
            "image_resolution",
            "processor_path",
            "hf_processor_instance",
            "cam_augmentation_args",
        }.intersection(p)
        if moved_image_params:
            raise ValueError(
                "Pi0 image preprocessing moved to processors.vision.params; "
                "move these params out of "
                f"processors.epilogue.params: {sorted(moved_image_params)}"
            )

        # ── Text tokenizer (SentencePiece — pretraining-aligned) ──
        # The official pi0 / pi05 base checkpoints were pretrained with this
        # SentencePiece model, so swapping in HF's tokenizer corrupts the
        # input-embedding alignment.
        sp_path: str = (
            p.get("sp_tokenizer_path")
            or os.environ.get("PALIGEMMA_TOKENIZER_MODEL")
            or _DEFAULT_SP_MODEL
        )
        self._sp = self._load_sp_tokenizer(sp_path)

        self.max_token_len: int = p.get("max_token_len", 48)
        self.pi05: bool = bool(p.get("pi05", False))
        self.use_state_string_representation: bool = bool(
            p.get("use_state_string_representation", False)
        )
        # state_digitize_clip:
        #   True  (default): np.clip(state, -1, 1) before np.digitize. Without
        #       the clip, normalized state values outside
        #       [-1, 1] produce disc=-1 ("-1" string), which is not a valid
        #       state bin and may not align with the model's state-token
        #       vocabulary.
        #   False: skip clip. Use when bit-exact matching the JAX baseline,
        #       which lets disc fall to -1 for out-of-range values.
        self.state_digitize_clip: bool = bool(
            p.get("state_digitize_clip", True)
        )
        self.action_horizon: int = (
            getattr(ws, "action_horizon", 0) if ws else p.get("action_horizon", 0)
        )

        # Either instruction_text (raw, preferred — pi0 doesn't want chat scaffold)
        # or prefix_text (fallback — may include chat tokens if wallx_text upstream).
        required = {"pixel_values", "action", "proprioception"}
        if self.pi05 and self.use_state_string_representation:
            # state injection reads the NaN-presence mask emitted by ActionProcessor
            required.add("agent_pos_mask")
        self.REQUIRED_INPUT_KEYS = frozenset(required)
        # Only keys *newly added* by this processor. proprioception flows through.
        self._output_keys = frozenset({
            "input_ids", "attention_mask", "action_chunk",
        })

    # ---------------------------------------------------------------
    # Setup
    # ---------------------------------------------------------------

    @staticmethod
    def _load_sp_tokenizer(sp_path: str):
        """Load PI's SentencePiece tokenizer (paligemma_tokenizer.model)."""
        try:
            import sentencepiece
        except ImportError as e:
            raise ImportError(
                "Pi0EpilogueProcessor needs the 'sentencepiece' package "
                "(matches the tokenizer used to pretrain the pi0/pi05 checkpoints). "
                "Install it: pip install sentencepiece"
            ) from e

        if not os.path.exists(sp_path):
            raise FileNotFoundError(
                f"Pi0EpilogueProcessor: SentencePiece model not found at {sp_path!r}. "
                "Set params['sp_tokenizer_path'] or env PALIGEMMA_TOKENIZER_MODEL."
            )
        with open(sp_path, "rb") as f:
            return sentencepiece.SentencePieceProcessor(model_proto=f.read())

    # ---------------------------------------------------------------
    # Pipeline
    # ---------------------------------------------------------------

    def _process_batch_impl(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_inputs(frozenset(batch.keys()))
        batch = self._step("tokenize_prompt", self._tokenize_prompt, batch)
        batch = self._step("stack_actions", self._stack_actions, batch)
        # ActionProcessor writes ``batch["obs"] = {"agent_pos": ...}``. Wall-x's
        # ``convert_wallx_to_observation`` switches to "Format A" whenever
        # ``"obs" in batch`` and then expects obs to carry per-camera images —
        # which we don't put there. Drop it so wall-x takes the Format-B path
        # (rebuilds obs from top-level ``pixel_values``/``proprioception``/...).
        batch.pop("obs", None)
        return batch

    def _tokenize_prompt(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Tokenize prompt with PI's SentencePiece tokenizer.

        Prefers ``instruction_text`` (the unscaffolded version emitted by
        wallx/multimodal text processors) over ``prefix_text``. ``prefix_text``
        is the chat-templated version (with ``<|im_start|>`` etc.) which
        PaliGemma can't tokenize sensibly.

        - pi0  prompt: ``"<cleaned_text>"`` then ``"\\n"`` appended as a
          separate "start of answer" token.
        - pi05 prompt: ``"Task: <cleaned_text>, State: <bin_ids>;\\nAction: "``
          where ``bin_ids`` is the normalized proprioception digitized to 256
          bins on ``[-1, 1]``. Only the non-padded state dims (per
          ``agent_pos_mask``) are emitted.

        State extraction takes the last observation step
        (``proprioception[:, -1, :]``) when proprioception is shape
        ``[B, obs_horizon, dof]``, matching the JAX ``PiJaxDataProcessor``
        convention.
        """
        if "instruction_text" in batch:
            prompts: List[str] = list(batch["instruction_text"])
        elif "prefix_text" in batch:
            prompts = list(batch["prefix_text"])
        else:
            raise KeyError(
                "Pi0EpilogueProcessor needs 'instruction_text' or 'prefix_text' "
                "in batch — neither found."
            )

        pi05_states = self._extract_pi05_states(batch) if (
            self.pi05 and self.use_state_string_representation
        ) else None

        tokens_list: List[np.ndarray] = []
        mask_list: List[np.ndarray] = []
        for i, prompt in enumerate(prompts):
            state = pi05_states[i] if pi05_states is not None else None
            tok, msk = self._sp_tokenize_one(prompt, state=state)
            tokens_list.append(tok)
            mask_list.append(msk)

        batch["input_ids"] = torch.from_numpy(
            np.stack(tokens_list, axis=0).astype(np.int64)
        )
        batch["attention_mask"] = torch.from_numpy(
            np.stack(mask_list, axis=0).astype(bool)
        )
        return batch

    def _extract_pi05_states(self, batch: Dict[str, Any]) -> List[np.ndarray]:
        """Per-sample normalized state, masked to real (non-padded) dims.

        Accepts either ``[B, obs_horizon, D]`` (then takes ``[:, -1, :]``) or
        ``[B, D]``. The mask follows the same shape rules.
        """
        prop = batch.get("proprioception")
        if prop is None:
            raise KeyError(
                "Pi0EpilogueProcessor: pi05+use_state_string_representation requires "
                "'proprioception' in batch."
            )
        mask = batch.get("agent_pos_mask")
        if mask is None:
            raise KeyError(
                "Pi0EpilogueProcessor: pi05+use_state_string_representation requires "
                "'agent_pos_mask' in batch (emitted by ActionProcessor)."
            )

        if isinstance(prop, torch.Tensor):
            prop = prop.detach().cpu().numpy()
        if isinstance(mask, torch.Tensor):
            mask = mask.detach().cpu().numpy()

        if prop.ndim == 3:
            prop = prop[:, -1, :]
            mask = mask[:, -1, :]
        elif prop.ndim != 2:
            raise ValueError(
                f"proprioception must be [B, dof] or [B, obs_horizon, dof], "
                f"got shape {tuple(prop.shape)}"
            )

        mask_bool = mask.astype(bool)
        return [prop[i, mask_bool[i]] for i in range(prop.shape[0])]

    def _sp_tokenize_one(
        self,
        prompt: str,
        state: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """SentencePiece tokenize one (prompt, optional state) pair.

        Returns ``(tokens, mask)`` of length ``self.max_token_len``. Padded
        positions hold token id 0 and ``mask=False``.
        """
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # Clamp into the bin range — normalizer stats may not strictly
            # bound runtime values; np.digitize would otherwise return an
            # out-of-vocab index (clipped by default; set
            # state_digitize_clip=False to keep the raw JAX baseline
            # behavior).
            if self.state_digitize_clip:
                state = np.clip(state, -1.0, 1.0)
            disc = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
            state_str = " ".join(map(str, disc))
            full_prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
            tokens = self._sp.encode(full_prompt, add_bos=True)
        else:
            # pi0 path: BOS + text, then "\n" tokenized separately.
            tokens = self._sp.encode(cleaned, add_bos=True) + self._sp.encode("\n")

        n = len(tokens)
        if n < self.max_token_len:
            pad = self.max_token_len - n
            mask = [True] * n + [False] * pad
            tokens = tokens + [0] * pad
        else:
            if n > self.max_token_len:
                logger.warning(
                    "Pi0EpilogueProcessor: token length %d exceeds max_token_len %d, "
                    "truncating. Consider raising max_token_len (pi05 default = 200).",
                    n, self.max_token_len,
                )
            tokens = tokens[: self.max_token_len]
            mask = [True] * self.max_token_len

        return np.asarray(tokens, dtype=np.int64), np.asarray(mask, dtype=bool)

    def _stack_actions(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Coerce action to tensor [B, action_horizon, dof] float32; rename to action_chunk."""
        action = batch["action"]
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)
        elif isinstance(action, list):
            action = torch.stack([torch.as_tensor(a) for a in action], dim=0)
        elif not isinstance(action, torch.Tensor):
            action = torch.as_tensor(action)

        if self.action_horizon > 0 and action.shape[1] >= self.action_horizon:
            action = action[:, : self.action_horizon]
        batch["action_chunk"] = action.float()
        return batch
