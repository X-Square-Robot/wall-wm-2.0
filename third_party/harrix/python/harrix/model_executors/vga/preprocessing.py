"""VGA request preprocessing before backend execution."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image

from harrix.common.robot import RobotExecutorRequest, RobotObservation
from harrix.model_executors.vga.config import action_horizon_for_frames
from harrix.model_executors.base import InputPreprocessor


@dataclasses.dataclass(frozen=True)
class VGAPreparedSample:
    prompt: str
    images: tuple[np.ndarray, ...]
    normalized_state: np.ndarray
    view_ids: tuple[int, ...]
    action_context: object


@dataclasses.dataclass(frozen=True)
class VGAPreparedBatch:
    samples: tuple[VGAPreparedSample, ...]
    num_frames: int
    action_sampling_steps: int
    decode_video: bool = False

    @property
    def action_contexts(self):
        """Same role as the qwen families': the state decoded actions land in."""

        return [sample.action_context for sample in self.samples]


class VGAInputPreprocessor(InputPreprocessor):
    """Holds every per-call option's default, so they resolve in one place.

    ``num_frames`` falls back to the model spec, and the other two to the
    values below. ``default_decode_video`` used to sit on the executor while
    ``default_action_sampling_steps`` sat here, which put two settings of the
    same kind in two places and left neither obviously authoritative.
    """

    def __init__(
        self,
        model_spec,
        *,
        default_action_sampling_steps: int,
        default_decode_video: bool = False,
    ):
        if (
            isinstance(default_action_sampling_steps, bool)
            or not isinstance(default_action_sampling_steps, int)
            or default_action_sampling_steps < 1
        ):
            raise ValueError("default_action_sampling_steps must be a positive integer")
        if not isinstance(default_decode_video, bool):
            raise TypeError("default_decode_video must be a boolean")
        self.model_spec = model_spec
        self.default_action_sampling_steps = default_action_sampling_steps
        self.default_decode_video = default_decode_video

    def prepare_batch(self, requests, *, decode_video=None) -> VGAPreparedBatch:
        requests = list(requests)
        if not requests:
            raise ValueError("VGA prepare_batch requires at least one request")
        if decode_video is None:
            decode_video = self.default_decode_video
        if not isinstance(decode_video, bool):
            raise TypeError("VGA decode_video must be a boolean")
        if not all(
            isinstance(request, RobotExecutorRequest) for request in requests
        ):
            raise TypeError(
                "VGA preprocessor requires RobotExecutorRequest values"
            )

        # A caller holding the neutral request -- an evaluation environment,
        # which has no way to know it is talking to VGA -- omits the VGA
        # extensions entirely. Reading them off the subclass would make this
        # the one family a simulator cannot drive without special-casing it.
        # Absent means "use the checkpoint's value", which is what _option
        # already does with None.
        frame_counts = {
            self._option(
                getattr(request, "num_frames", None),
                "num_frames",
                self.model_spec.num_frames,
            )
            for request in requests
        }
        action_steps = {
            self._option(
                getattr(request, "action_sampling_steps", None),
                "action_sampling_steps",
                self.default_action_sampling_steps,
            )
            for request in requests
        }
        if len(frame_counts) != 1:
            raise ValueError(f"mixed VGA num_frames values: {sorted(frame_counts)}")
        if len(action_steps) != 1:
            raise ValueError(
                f"mixed VGA action_sampling_steps values: {sorted(action_steps)}"
            )
        num_frames = frame_counts.pop()
        sampling_steps = action_steps.pop()
        action_horizon_for_frames(num_frames, self.model_spec.skip_interval)
        if num_frames % 4 != 1:
            raise ValueError("num_frames must satisfy num_frames % 4 == 1")
        if sampling_steps < 1:
            raise ValueError("action_sampling_steps must be positive")

        return VGAPreparedBatch(
            samples=tuple(self.prepare_sample(request) for request in requests),
            num_frames=num_frames,
            action_sampling_steps=sampling_steps,
            decode_video=decode_video,
        )

    @staticmethod
    def _option(value, name, default):
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"VGA {name} must be an integer")
        return value

    def prepare_sample(self, request: RobotExecutorRequest) -> VGAPreparedSample:
        if not isinstance(request.instruction, str) or not request.instruction.strip():
            raise ValueError("VGA instruction must be a non-empty string")
        observation = request.observation
        if not isinstance(observation, RobotObservation):
            raise TypeError("VGA request observation must be RobotObservation")
        if not isinstance(observation.views, Mapping):
            raise TypeError("VGA observation views must be a mapping")
        state = np.asarray(
            observation.state.get_agent_pos(
                self.model_spec.obs_action_keys,
                strict=True,
            ),
            dtype=np.float32,
        )
        expected_state_shape = (1, 1, self.model_spec.action_dim)
        if tuple(state.shape) != expected_state_shape:
            raise ValueError(
                "VGA state must have shape "
                f"{expected_state_shape}, got {tuple(state.shape)}"
            )
        if not np.isfinite(state).all():
            raise ValueError("VGA state contains NaN or Inf")
        normalized_state = self.model_spec.state_normalizer.normalize_data(
            torch.from_numpy(state),
            dataset_names=[self.model_spec.norm_key],
        )
        if tuple(normalized_state.shape) != expected_state_shape:
            raise ValueError(
                "VGA normalized state must have shape "
                f"{expected_state_shape}, got {tuple(normalized_state.shape)}"
            )
        if not torch.isfinite(normalized_state).all():
            raise ValueError("VGA normalized state contains NaN or Inf")

        images = tuple(
            self._prepare_image(observation.views.get(key), key)
            for key in self.model_spec.rgb_keys
        )
        return VGAPreparedSample(
            prompt=self.model_spec.prompt_template.format(
                instruction=request.instruction
            ),
            images=images,
            normalized_state=normalized_state.cpu().numpy(),
            view_ids=tuple(
                self.model_spec.physical_view_ids[key]
                for key in self.model_spec.rgb_keys
            ),
            action_context=observation.state,
        )

    def _prepare_image(self, value, key) -> np.ndarray:
        if value is None:
            raise KeyError(f"VGA request is missing camera {key!r}")
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        image = np.asarray(value)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                f"VGA camera {key!r} must have shape [H,W,3], got {image.shape}"
            )
        if image.dtype != np.uint8:
            if not np.issubdtype(image.dtype, np.floating):
                raise TypeError(f"VGA camera {key!r} must be uint8 or floating RGB")
            if not np.isfinite(image).all():
                raise ValueError(f"VGA camera {key!r} contains NaN or Inf")
            minimum = float(image.min())
            maximum = float(image.max())
            if minimum < 0 or maximum > 1:
                raise ValueError(
                    f"VGA camera {key!r} floating range must be [0,1], "
                    f"got [{minimum}, {maximum}]"
                )
            image = (image * 255).astype(np.uint8)
        resized = Image.fromarray(image).resize(
            (self.model_spec.width, self.model_spec.height)
        )
        return np.asarray(resized, dtype=np.uint8).copy()


__all__ = [
    "VGAInputPreprocessor",
    "VGAPreparedBatch",
    "VGAPreparedSample",
]
