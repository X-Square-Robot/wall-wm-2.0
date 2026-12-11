from __future__ import annotations
from collections.abc import Mapping
import numpy as np
import torch
import torch.nn.functional as F
CAMERA_ORDER = ("face_view", "left_wrist_view", "right_wrist_view")


_MOSAIC_TOP_HW = (256, 320)


_MOSAIC_BOTTOM_HW = (128, 160)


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
    """Match the training resize on uint8 frames before assembling the camera mosaic."""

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

