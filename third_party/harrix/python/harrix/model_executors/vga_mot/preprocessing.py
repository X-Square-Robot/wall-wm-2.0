"""vga_mot request preprocessing before backend execution."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np
import torch

from harrix.model_executors.vga_mot.conventions import gripper_raw_to_ratio
import torch.nn.functional as F

from harrix.common.robot import RobotExecutorRequest, RobotObservation
from harrix.model_executors.base import InputPreprocessor
from harrix.model_executors.vga_mot.spec import CAMERA_ORDER

#: (H, W) each tile resizes to before mosaicing -- face on top at full size,
#: both wrists on the bottom at half size. Matches wall_x's
#: ``model/vga/mot/build_training_inputs.py::_mosaic`` (face 256x320, wrists
#: 128x160 each, giving a 384x320 mosaic); reimplemented here rather than
#: imported because preprocessing may not import wall_x (this family's
#: import-boundary test) and MoT's chunk-AR ``step()`` takes one already-
#: mosaic'd frame, not the batched multi-frame clip that function handles.
_MOSAIC_TOP_HW = (256, 320)
_MOSAIC_BOTTOM_HW = (128, 160)


@dataclasses.dataclass(frozen=True)
class VgaMotPreparedSample:
    obs_pixels: torch.Tensor  #: [3, 384, 320], mosaic'd, [-1, 1]
    agent_pos: torch.Tensor  #: [action_dim], raw physical proprio
    #: [action_dim], the SAME physical reading as agent_pos, normalized into
    #: model_spec.proprio_normalizer's z-scored convention when one is
    #: resolved (identical to agent_pos, i.e. still raw, otherwise). This is
    #: what the engine feeds MotChunkARPolicy.step() -- never agent_pos
    #: directly -- so the engine (forward-pass only, see
    #: model_executor_roles.py's contract) never normalizes anything itself.
    #: agent_pos itself stays raw unconditionally: it is also what
    #: postprocessing's anchor check compares the request's own fresh
    #: observation state against, independent of whatever step() echoed back.
    proprio_condition: torch.Tensor
    instruction: str
    session_key: object
    action_context: object
    #: The frames observed between the previous call and this one (oldest
    #: first, excluding obs_pixels), each mosaic'd like obs_pixels -- what a
    #: mot_history_clip checkpoint's step(recent_frames=...) consumes. Empty
    #: unless the client attached RobotObservation.recent_views.
    recent_frames: tuple[torch.Tensor, ...] = ()


@dataclasses.dataclass(frozen=True)
class VgaMotPreparedBatch:
    samples: tuple[VgaMotPreparedSample, ...]

    @property
    def action_contexts(self):
        """Same role as the other families': the state decoded actions land in."""

        return [sample.action_context for sample in self.samples]


class VgaMotInputPreprocessor(InputPreprocessor):
    def __init__(self, model_spec):
        self.model_spec = model_spec

    def prepare_batch(self, requests) -> VgaMotPreparedBatch:
        requests = list(requests)
        if not requests:
            raise ValueError("vga_mot prepare_batch requires at least one request")
        if not all(isinstance(request, RobotExecutorRequest) for request in requests):
            raise TypeError(
                "vga_mot preprocessor requires RobotExecutorRequest values"
            )
        return VgaMotPreparedBatch(
            samples=tuple(self.prepare_sample(request) for request in requests)
        )

    def prepare_sample(self, request: RobotExecutorRequest) -> VgaMotPreparedSample:
        if not isinstance(request.instruction, str) or not request.instruction.strip():
            raise ValueError("vga_mot instruction must be a non-empty string")
        observation = request.observation
        if not isinstance(observation, RobotObservation):
            raise TypeError("vga_mot request observation must be RobotObservation")
        if not isinstance(observation.views, Mapping):
            raise TypeError("vga_mot observation views must be a mapping")

        state = np.asarray(
            observation.state.get_agent_pos(
                self.model_spec.obs_action_keys,
                strict=True,
            ),
            dtype=np.float32,
        )
        expected_shape = (1, 1, self.model_spec.action_dim)
        if tuple(state.shape) != expected_shape:
            raise ValueError(
                "vga_mot state must have shape "
                f"{expected_shape}, got {tuple(state.shape)}"
            )
        if not np.isfinite(state).all():
            raise ValueError("vga_mot state contains NaN or Inf")

        agent_pos = torch.from_numpy(state.reshape(-1).copy())
        proprio_normalizer = self.model_spec.proprio_normalizer
        # A checkpoint trained on the [0, 1] gripper opening ratio z-scored
        # THAT quantity for its chunk-start proprio; feed it the same.
        proprio_physical = gripper_raw_to_ratio(agent_pos, self.model_spec.gripper_ratio)
        proprio_condition = (
            proprio_normalizer.normalize_data(proprio_physical.unsqueeze(0)).squeeze(0)
            if proprio_normalizer is not None
            else proprio_physical
        )

        return VgaMotPreparedSample(
            obs_pixels=_mosaic_frame(
                observation.views, camera_resize_hw=self.model_spec.camera_resize_hw, layout=self.model_spec.mosaic_layout
            ),
            agent_pos=agent_pos,
            proprio_condition=proprio_condition,
            instruction=self.model_spec.prompt_template.format(
                instruction=request.instruction
            ),
            session_key=getattr(request, "session_key", None),
            action_context=observation.state,
            recent_frames=tuple(
                _mosaic_frame(views, camera_resize_hw=self.model_spec.camera_resize_hw, layout=self.model_spec.mosaic_layout)
                for views in getattr(observation, "recent_views", ())
            ),
        )


def _as_uint8_rgb(value, key) -> np.ndarray:
    if value is None:
        raise KeyError(f"vga_mot request is missing camera {key!r}")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            f"vga_mot camera {key!r} must have shape [H,W,3], got {image.shape}"
        )
    if image.dtype != np.uint8:
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError(f"vga_mot camera {key!r} must be uint8 or floating RGB")
        if not np.isfinite(image).all():
            raise ValueError(f"vga_mot camera {key!r} contains NaN or Inf")
        minimum, maximum = float(image.min()), float(image.max())
        if minimum < 0 or maximum > 1:
            raise ValueError(
                f"vga_mot camera {key!r} floating range must be [0,1], "
                f"got [{minimum}, {maximum}]"
            )
        image = (image * 255).astype(np.uint8)
    return image


def _resize_bilinear(image: np.ndarray, size) -> torch.Tensor:
    tensor = (
        torch.from_numpy(np.ascontiguousarray(image))
        .float()
        .permute(2, 0, 1)
        .unsqueeze(0)
    )
    resized = F.interpolate(
        tensor, size=size, mode="bilinear", align_corners=False, antialias=True
    )
    return resized.squeeze(0)


def _dataset_fixed_resize(image: np.ndarray, size, interpolation="bilinear") -> np.ndarray:
    """The exact resize x2robot_dataset_v2's ``VideoVisionProcessor``
    (``resize_mode: fixed``) applies to every training frame before the
    mosaic: torchvision ``resize`` on the uint8 ``[C, H, W]`` tensor,
    BILINEAR, library-default antialias -- same call, same arguments, so the
    same pixels come out."""

    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    resized = TF.resize(tensor, list(size), interpolation=(InterpolationMode.BICUBIC if interpolation == "bicubic" else InterpolationMode.BILINEAR))
    return resized.permute(1, 2, 0).numpy()


def _mosaic_frame(views: Mapping[str, object], *, camera_resize_hw=None, layout="top_320x384") -> torch.Tensor:
    """One already-mosaic'd ``[3, 384, 320]`` frame in ``[-1, 1]``.

    Camera-mosaic composition is the caller's job (wall_x's ``policy.py``
    docstring); this is that caller, for exactly the fixed three-camera,
    one-frame-per-call case MoT's chunk-AR ``step()`` takes.

    ``camera_resize_hw``: when set, every camera is first resized to it the
    way the training vision processor resized every frame (see
    ``_dataset_fixed_resize``), and only then to its tile -- the two
    resamples training's pixels went through, in the same order with the
    same kernels. ``None`` resamples once, straight to the tile.
    """

    if layout not in ("top_320x384", "top_384x480"):
        raise ValueError(f"Unsupported mosaic layout: {layout}")
    if layout == "top_384x480" and camera_resize_hw is not None:
        raise ValueError("Single-resize layout cannot use camera_resize_hw")
    sizes = ((320, 384), (160, 192), (160, 192)) if layout == "top_384x480" else (_MOSAIC_TOP_HW, _MOSAIC_BOTTOM_HW, _MOSAIC_BOTTOM_HW)
    frames = []
    for key, size in zip(CAMERA_ORDER, sizes):
        image = _as_uint8_rgb(views.get(key), key)
        if layout == "top_384x480":
            image = _dataset_fixed_resize(image, size, interpolation="bicubic")
            frames.append(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float())
            continue
        if camera_resize_hw is not None:
            image = _dataset_fixed_resize(image, camera_resize_hw)
        frames.append(_resize_bilinear(image, size))
    top, left, right = frames
    bottom = torch.cat((left, right), dim=-1)
    mosaic = torch.cat((top, bottom), dim=-2)
    return mosaic / 255.0 * 2.0 - 1.0


__all__ = [
    "VgaMotInputPreprocessor",
    "VgaMotPreparedBatch",
    "VgaMotPreparedSample",
]
