"""x2robot_dataset_v2 -> openpi (JAX pi05) batch bridge.

Produces the same numpy dict contract as the v1 PiJaxDataProcessor, while
reading the raw batch from X2RobotDataset v2.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from wall_x.data.backends.x2robot_v2.jax_image_preprocess import (
    resize_sft_frame_to_jax_square,
    resolve_v2_dataset_config_path,
)

logger = logging.getLogger(__name__)

_OPENPI_CAM_KEYS = {
    "face_view": "base_0_rgb",
    "left_wrist_view": "left_wrist_0_rgb",
    "right_wrist_view": "right_wrist_0_rgb",
}
_OPENPI_IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


class Pi0V2JaxPostprocessor:
    """Convert a v2 raw batch to the openpi numpy layout for JAX pi05."""

    _INSTRUCTION_MARKER = "Instruction:"
    _PI05_STATE_BINS = 256

    def __init__(
        self,
        cam_order: Tuple[str, ...] = (
            "face_view",
            "left_wrist_view",
            "right_wrist_view",
        ),
        target_size: int = 224,
        use_state_string_representation: bool = False,
        paligemma_tokenizer_path: Optional[str] = None,
        max_token_len: int = 48,
        state_actual_dim: Optional[int] = None,
        action_slice_indices: Optional[List[int]] = None,
        propri_slice_indices: Optional[List[int]] = None,
        action_dim: int = 32,
    ) -> None:
        self.cam_order = cam_order
        self.target_size = target_size
        self.use_state_string_representation = use_state_string_representation
        self.max_token_len = max_token_len
        self.state_actual_dim = state_actual_dim
        self.action_slice_indices = action_slice_indices
        self.propri_slice_indices = propri_slice_indices
        self.action_dim = action_dim

        self._sp_tokenizer = None
        if use_state_string_representation:
            if not paligemma_tokenizer_path:
                raise ValueError(
                    "Pi0V2JaxPostprocessor: paligemma_tokenizer_path is required "
                    "when use_state_string_representation=True"
                )
            import sentencepiece

            self._sp_tokenizer = sentencepiece.SentencePieceProcessor(
                model_file=paligemma_tokenizer_path
            )
            logger.info(
                "Pi0V2JaxPostprocessor: loaded PaliGemma tokenizer from %s "
                "(max_token_len=%d, state_actual_dim=%s, state_bins=%d).",
                paligemma_tokenizer_path,
                max_token_len,
                state_actual_dim,
                self._PI05_STATE_BINS,
            )

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        ims = batch.get("image_observations")
        if ims is None:
            raise KeyError(
                "Pi0V2JaxPostprocessor: 'image_observations' missing from batch. "
                "Set vision_processor.type=default (or video) in the v2 yaml."
            )
        batch_size = len(ims)
        result: Dict[str, Any] = {}

        image_dict: Dict[str, np.ndarray] = {}
        image_mask_dict: Dict[str, np.ndarray] = {}
        for camera_index, camera in enumerate(self.cam_order):
            openpi_key = _OPENPI_CAM_KEYS.get(camera)
            if openpi_key is None:
                continue
            frames = []
            for batch_index in range(batch_size):
                per_camera = ims[batch_index][camera_index]
                if not per_camera:
                    raise ValueError(
                        f"sample {batch_index} cam={camera} has no frames "
                        "in image_observations"
                    )
                frames.append(
                    resize_sft_frame_to_jax_square(
                        per_camera[-1], target_size=self.target_size
                    )
                )
            image_dict[openpi_key] = np.stack(frames, axis=0)
            image_mask_dict[openpi_key] = np.ones(batch_size, dtype=bool)

        if not image_dict:
            raise ValueError(
                f"No camera in cam_order={self.cam_order} matches "
                f"the supported cameras={tuple(_OPENPI_CAM_KEYS)}"
            )

        for key in _OPENPI_IMAGE_KEYS:
            if key not in image_dict:
                reference = next(iter(image_dict.values()))
                image_dict[key] = np.zeros_like(reference)
                image_mask_dict[key] = np.zeros(batch_size, dtype=bool)
        result["image"] = image_dict
        result["image_mask"] = image_mask_dict

        proprioception = batch.get("proprioception")
        state = None
        if proprioception is not None:
            if proprioception.ndim == 3 and proprioception.shape[1] == 1:
                proprioception = proprioception.squeeze(1)
            if self.propri_slice_indices is not None:
                indices = torch.as_tensor(
                    self.propri_slice_indices,
                    dtype=torch.long,
                    device=proprioception.device,
                )
                proprioception = proprioception.index_select(-1, indices)
            state = proprioception.detach().cpu().numpy().astype(np.float32)

        prefix_text = batch.get("prefix_text", [""] * batch_size)
        instructions = [self._extract_instruction(text) for text in prefix_text]

        if state is not None:
            state_batch, state_dim = state.shape
            if state_dim > self.action_dim:
                raise ValueError(
                    f"proprioception width {state_dim} exceeds "
                    f"configured action_dim {self.action_dim}"
                )
            padded_state = np.zeros((state_batch, self.action_dim), dtype=np.float32)
            padded_state[:, :state_dim] = state
            result["state"] = padded_state

            if self.use_state_string_representation:
                actual_dim = self.state_actual_dim or state_dim
                tokens = []
                masks = []
                for index, instruction in enumerate(instructions):
                    token, mask = self._tokenize_pi05(
                        instruction, state[index, :actual_dim]
                    )
                    tokens.append(token)
                    masks.append(mask)
                result["tokenized_prompt"] = np.stack(tokens).astype(np.int32)
                result["tokenized_prompt_mask"] = np.stack(masks).astype(bool)

        action = batch.get("action")
        if action is not None:
            if self.action_slice_indices is not None:
                indices = torch.as_tensor(
                    self.action_slice_indices,
                    dtype=torch.long,
                    device=action.device,
                )
                action = action.index_select(-1, indices)
            actions = action.detach().cpu().numpy().astype(np.float32)
            action_batch, horizon, action_dim = actions.shape
            if action_dim < self.action_dim:
                actions = np.pad(
                    actions,
                    ((0, 0), (0, 0), (0, self.action_dim - action_dim)),
                )
            result["actions"] = actions

        tokenized_prompt = result.get("tokenized_prompt")
        indicator_batch = (
            tokenized_prompt.shape[0] if tokenized_prompt is not None else batch_size
        )
        result["advantage_indicator"] = np.zeros(indicator_batch, dtype=np.int8)
        return result

    def _tokenize_pi05(self, prompt: str, state) -> Tuple[Any, Any]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        bins = np.linspace(-1.0, 1.0, self._PI05_STATE_BINS + 1)[:-1]
        discretized = (np.digitize(state, bins=bins) - 1).astype(int).tolist()
        state_string = " ".join(map(str, discretized))
        full_prompt = f"Task: {cleaned}, State: {state_string};\nAction: "
        tokens = self._sp_tokenizer.encode(full_prompt, add_bos=True)
        token_count = len(tokens)
        if token_count < self.max_token_len:
            padding = self.max_token_len - token_count
            tokens = tokens + [0] * padding
            mask = [True] * token_count + [False] * padding
        else:
            if token_count > self.max_token_len and not getattr(
                self, "_truncate_warned", False
            ):
                self._truncate_warned = True
                logger.warning(
                    "Pi05 prompt tokens %d > max_token_len %d; truncating "
                    "(this message logged once per process).",
                    token_count,
                    self.max_token_len,
                )
            tokens = tokens[: self.max_token_len]
            mask = [True] * self.max_token_len
        return np.asarray(tokens, dtype=np.int64), np.asarray(mask, dtype=bool)

    @classmethod
    def _extract_instruction(cls, text: str) -> str:
        if not isinstance(text, str):
            return ""
        marker_index = text.find(cls._INSTRUCTION_MARKER)
        if marker_index < 0:
            return text.strip()
        marker_index += len(cls._INSTRUCTION_MARKER)
        newline_index = text.find("\n", marker_index)
        if newline_index < 0:
            return text[marker_index:].strip()
        return text[marker_index:newline_index].strip()


def build_pi0_v2_jax_postprocessor(
    training_config: Dict[str, Any],
    v2_config: Dict[str, Any],
    *,
    cam_order: Tuple[str, ...] | None = None,
    action_dim: int | None = None,
) -> Pi0V2JaxPostprocessor:
    """Build the raw-v2 bridge from the JAX training and dataset configs."""

    data_section = training_config.get("data", {}) or {}
    agent_pos_config = training_config.get("agent_pos_config") or data_section.get(
        "agent_pos_config"
    )
    pp_config = v2_config.get("dataset", {}).get("pi0_postprocess", {}) or {}
    kwargs: Dict[str, Any] = {
        "use_state_string_representation": bool(
            training_config.get("use_state_string_representation", False)
        ),
        "max_token_len": int(training_config.get("max_token_len", 200)),
        "action_dim": int(
            action_dim
            if action_dim is not None
            else training_config.get("action_dim", 32)
        ),
    }
    if cam_order is not None:
        kwargs["cam_order"] = cam_order
    if agent_pos_config:
        kwargs["state_actual_dim"] = sum(
            int(value) for value in agent_pos_config.values()
        )
    for key in (
        "paligemma_tokenizer_path",
        "action_slice_indices",
        "propri_slice_indices",
    ):
        if key in pp_config:
            value = pp_config[key]
            kwargs[key] = list(value) if key.endswith("_indices") else value
    return Pi0V2JaxPostprocessor(**kwargs)


def build_pi0_v2_jax_postprocessor_from_training_config(
    training_config_path: str,
    *,
    dataset_config_path: str | None = None,
    cam_order: Tuple[str, ...] | None = None,
    action_dim: int | None = None,
) -> Pi0V2JaxPostprocessor:
    """Load the paired YAMLs and build the same bridge used by JAX SFT."""

    import yaml

    with open(training_config_path) as file:
        training_config = yaml.safe_load(file) or {}
    resolved = resolve_v2_dataset_config_path(
        training_config_path, dataset_config_path=dataset_config_path
    )
    with resolved.open() as file:
        v2_config = yaml.safe_load(file) or {}
    return build_pi0_v2_jax_postprocessor(
        training_config,
        v2_config,
        cam_order=cam_order,
        action_dim=action_dim,
    )
