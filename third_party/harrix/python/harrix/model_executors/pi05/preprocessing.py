"""Backend-neutral PI0.5 model input preprocessing.

This module stops at NumPy model semantics. Torch/JAX executors own only
native tensor packing, device placement and runtime execution.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections.abc import Mapping

import numpy as np
import yaml

from harrix.common.robot import RobotExecutorRequest
from harrix.model_executors.base import InputPreprocessor
from harrix.model_executors.pi05.spec import Pi05ModelSpec
from harrix.model_executors.rtc import validate_rtc_batch

logger = logging.getLogger(__name__)

_DEFAULT_TOKENIZER_PATH = "models/paligemma_tokenizer.model"


def _resolve_stats_path(raw_path: str, dataset_config_path: str) -> str:
    if os.path.isabs(raw_path) and os.path.isfile(raw_path):
        return raw_path

    import wall_x

    wallx_root = os.path.abspath(
        os.path.join(os.path.dirname(wall_x.__file__), "..")
    )
    candidates = [
        os.path.join(wallx_root, raw_path),
        os.path.join(os.path.dirname(dataset_config_path), raw_path),
        os.path.abspath(raw_path),
    ]
    resolved = next((path for path in candidates if os.path.isfile(path)), None)
    if resolved is None:
        raise FileNotFoundError(
            f"stats_file={raw_path!r} not found; tried: {candidates}"
        )
    return resolved


def _ordered_state_norm_arrays(
    stats: Mapping,
    layout: Mapping[str, int],
    *,
    min_key: str,
    delta_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    mins = []
    deltas = []
    for key, width in layout.items():
        if key not in stats:
            raise KeyError(f"normalizer stats missing key {key!r}")
        minimum = np.asarray(stats[key][min_key], dtype=np.float32)
        delta = np.asarray(stats[key][delta_key], dtype=np.float32)
        if minimum.ndim != 1 or minimum.shape[0] != width:
            raise ValueError(
                f"normalizer {key!r} minimum shape {minimum.shape} != [{width}]"
            )
        if delta.shape != minimum.shape:
            raise ValueError(
                f"normalizer {key!r} delta shape {delta.shape} "
                f"!= {minimum.shape}"
            )
        if np.any(delta == 0):
            raise ValueError(f"normalizer {key!r} contains zero delta")
        mins.append(minimum)
        deltas.append(delta)
    return np.concatenate(mins), np.concatenate(deltas)


def _ordered_action_norm_arrays(
    stats: Mapping,
    layout: Mapping[str, int],
    *,
    min_key: str,
    delta_key: str,
    action_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve checkpoint action stats in model key order.

    Relative-action checkpoints may store one row per timestep while absolute
    fields remain one-dimensional. When any field is temporal, broadcast the
    one-dimensional fields across the action horizon before concatenating.
    """

    per_timestep = any(
        np.asarray(stats[key][min_key]).ndim == 2 for key in layout
    )
    mins = []
    deltas = []
    for key, width in layout.items():
        if key not in stats:
            raise KeyError(f"normalizer stats missing key {key!r}")
        minimum = np.asarray(stats[key][min_key], dtype=np.float32)
        delta = np.asarray(stats[key][delta_key], dtype=np.float32)
        if delta.shape != minimum.shape:
            raise ValueError(
                f"normalizer {key!r} delta shape {delta.shape} "
                f"!= {minimum.shape}"
            )
        if np.any(delta == 0):
            raise ValueError(f"normalizer {key!r} contains zero delta")
        if minimum.ndim == 1:
            if minimum.shape != (width,):
                raise ValueError(
                    f"normalizer {key!r} minimum shape {minimum.shape} "
                    f"!= [{width}]"
                )
            if per_timestep:
                minimum = np.broadcast_to(
                    minimum, (action_horizon, width)
                ).copy()
                delta = np.broadcast_to(
                    delta, (action_horizon, width)
                ).copy()
        elif minimum.ndim == 2:
            expected = (action_horizon, width)
            if minimum.shape != expected:
                raise ValueError(
                    f"normalizer {key!r} minimum shape {minimum.shape} "
                    f"!= {expected}"
                )
        else:
            raise ValueError(
                f"normalizer {key!r} has unsupported shape {minimum.shape}"
            )
        mins.append(minimum)
        deltas.append(delta)
    axis = -1 if per_timestep else 0
    return np.concatenate(mins, axis=axis), np.concatenate(deltas, axis=axis)


@dataclasses.dataclass(frozen=True)
class Pi05PreparedBatch:
    """One prepared batch, plus the batch-level facts the samples cannot hold.

    pi05 returned a bare list, so anything true of the batch rather than of a
    sample had nowhere to live -- which is why both engines re-derived the RTC
    batch from the samples instead of being handed it. Every other family
    already had a container for this reason.
    """

    samples: tuple["Pi05PreparedSample", ...]
    rtc_batch: object = None

    def __len__(self):
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)


@dataclasses.dataclass(frozen=True)
class Pi05PreparedSample:
    """Backend-neutral PI0.5 model input."""

    images: Mapping[str, np.ndarray]
    normalized_state: np.ndarray
    padded_state: np.ndarray
    token_ids: np.ndarray
    token_mask: np.ndarray
    instruction: str
    action_context: object
    rtc: object | None


class Pi05PromptEncoder:
    """Shared PI0.5 state-string SentencePiece encoder."""

    def __init__(self, *, params: Mapping, max_token_len: int):
        import sentencepiece

        tokenizer_path = (
            params.get("sp_tokenizer_path")
            or os.environ.get("PALIGEMMA_TOKENIZER_MODEL")
            or os.environ.get("PALIGEMMA_TOKENIZER_PATH")
            or _DEFAULT_TOKENIZER_PATH
        )
        with open(tokenizer_path, "rb") as file:
            self._tokenizer = sentencepiece.SentencePieceProcessor(
                model_proto=file.read()
            )
        self.max_token_len = int(
            params.get("max_token_len", max_token_len)
        )
        self.clip_state = bool(params.get("state_digitize_clip", True))

    def encode(
        self,
        instruction: str,
        normalized_state: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        cleaned = (instruction or "").strip().replace("_", " ").replace("\n", " ")
        state = np.asarray(normalized_state, dtype=np.float32)
        if self.clip_state:
            state = np.clip(state, -1.0, 1.0)
        bins = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        state_text = " ".join(map(str, bins))
        prompt = f"Task: {cleaned}, State: {state_text};\nAction: "
        tokens = list(self._tokenizer.encode(prompt, add_bos=True))
        tokens = tokens[: self.max_token_len]
        mask = [True] * len(tokens)
        if len(tokens) < self.max_token_len:
            pad = self.max_token_len - len(tokens)
            tokens.extend([0] * pad)
            mask.extend([False] * pad)
        return np.asarray(tokens, np.int64), np.asarray(mask, bool)


class Pi05InputPreprocessor(InputPreprocessor):
    """Shared PI0.5 request → backend-neutral NumPy model input."""

    _CAMERAS = {
        "face_view": "base_0_rgb",
        "left_wrist_view": "left_wrist_0_rgb",
        "right_wrist_view": "right_wrist_0_rgb",
    }

    def __init__(
        self,
        model_spec: Pi05ModelSpec,
        *,
        action_dim: int,
        max_token_len: int,
        clip_normalized_state: bool = False,
    ):
        from x2robot_dataset_v2.common.globals_config import extract_globals
        from x2robot_dataset_v2.processors.vision.base import BaseVisionProcessor

        with open(model_spec.dataset_config_path) as file:
            raw = yaml.safe_load(file) or {}
        dataset = raw["dataset"]
        vision_config = dict(dataset["processors"]["vision"])
        vision_config["_globals"] = extract_globals(dataset)
        self._vision_processor = BaseVisionProcessor.from_config(vision_config)
        self._image_size = int(
            model_spec.epilogue_params.get("image_resolution", 224)
        )
        self.model_spec = model_spec
        self.action_dim = int(action_dim)
        self.clip_normalized_state = bool(clip_normalized_state)
        self.prompt_encoder = Pi05PromptEncoder(
            params=model_spec.epilogue_params,
            max_token_len=max_token_len,
        )

    def prepare_batch(
        self,
        requests: list[RobotExecutorRequest],
    ) -> list[Pi05PreparedSample]:
        samples = tuple(self.prepare_sample(request) for request in requests)
        return Pi05PreparedBatch(
            samples=samples,
            # Validated once here rather than once per track: both engines
            # re-derived this from the samples, which is the same family work
            # written twice.
            rtc_batch=validate_rtc_batch([sample.rtc for sample in samples]),
        )

    @property
    def image_size(self) -> int:
        return self._image_size

    def prepare_sample(self, request: RobotExecutorRequest) -> Pi05PreparedSample:
        if not isinstance(request, RobotExecutorRequest):
            raise TypeError(
                f"PI0.5 preprocessor expects RobotExecutorRequest, got "
                f"{type(request).__name__}"
            )
        observation = request.observation
        images = {}
        for source_key, model_key in self._CAMERAS.items():
            image_value = observation.views[source_key]
            if hasattr(image_value, "detach"):
                image_value = image_value.detach().cpu().numpy()
            raw_image = np.asarray(image_value)
            if raw_image.dtype != np.uint8:
                if not np.issubdtype(raw_image.dtype, np.floating):
                    raise TypeError(
                        f"{source_key} must be uint8 or floating RGB; "
                        f"got {raw_image.dtype}"
                    )
                if not np.isfinite(raw_image).all():
                    raise ValueError(f"{source_key} contains non-finite values")
                minimum = float(raw_image.min())
                maximum = float(raw_image.max())
                if minimum >= 0.0 and maximum <= 1.0:
                    raw_image = np.rint(raw_image * 255.0).astype(np.uint8)
                elif minimum >= -1.0 and maximum <= 1.0:
                    raw_image = np.rint(
                        (raw_image + 1.0) * 127.5
                    ).astype(np.uint8)
                else:
                    raise ValueError(
                        f"{source_key} floating range [{minimum}, {maximum}] "
                        "is neither [0, 1] nor [-1, 1]"
                    )
            processed = self._vision_processor.process(
                {source_key: [raw_image]},
                cam_mapping={source_key: source_key},
                num_history=0,
                num_future=0,
                is_train=False,
            )
            intermediate = np.asarray(
                processed["image_observations"][0][0],
                dtype=np.uint8,
            )
            if intermediate.shape[:2] != (self._image_size, self._image_size):
                from PIL import Image

                intermediate = np.asarray(
                    Image.fromarray(intermediate).resize(
                        (self._image_size, self._image_size),
                        Image.BILINEAR,
                    ),
                    dtype=np.uint8,
                )
            images[model_key] = (
                intermediate.astype(np.float32) / 255.0 * 2.0 - 1.0
            )

        action_context = observation.state
        raw_state = np.asarray(
            action_context.get_agent_pos(
                self.model_spec.obs_action_keys,
                strict=True,
            ),
            dtype=np.float32,
        ).reshape(-1)
        normalized = (
            (raw_state - self.model_spec.state_min)
            / self.model_spec.state_delta
            * 2.0
            - 1.0
        ).astype(np.float32)
        if self.clip_normalized_state:
            normalized = np.clip(normalized, -1.0, 1.0)
        indices = self.model_spec.proprio_slice_indices
        if indices is not None:
            normalized = normalized[np.asarray(indices, dtype=np.int64)]

        padded = np.zeros(self.action_dim, dtype=np.float32)
        width = min(len(normalized), self.action_dim)
        padded[:width] = normalized[:width]
        tokens, token_mask = self.prompt_encoder.encode(
            request.instruction,
            normalized,
        )
        return Pi05PreparedSample(
            images=images,
            normalized_state=normalized,
            padded_state=padded,
            token_ids=tokens,
            token_mask=token_mask,
            instruction=request.instruction,
            action_context=action_context,
            rtc=request.rtc,
        )


__all__ = [
    "Pi05InputPreprocessor",
    "Pi05ModelSpec",
    "Pi05PreparedSample",
]
