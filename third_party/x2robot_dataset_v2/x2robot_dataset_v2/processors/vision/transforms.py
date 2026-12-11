"""Reusable transforms for vision processors."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


class GaussianNoisePIL:
    """Add Gaussian sensor noise to a PIL image.

    ``sigma`` is a stddev on the [0,1] pixel scale (multiplied by 255 internally).
    Accepts a scalar or a ``[min, max]`` range; a range is sampled uniformly per
    call. Randomness goes through the torch global RNG so it is aligned by the
    same seeding mechanism as the other Random* transforms.
    """

    def __init__(self, sigma):
        if isinstance(sigma, (list, tuple)):
            self.sigma_min, self.sigma_max = float(sigma[0]), float(sigma[1])
        else:
            self.sigma_min = self.sigma_max = float(sigma)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = torch.from_numpy(np.asarray(img)).float()  # HWC uint8 -> float
        if self.sigma_max > self.sigma_min:
            sigma = torch.empty(1).uniform_(self.sigma_min, self.sigma_max).item()
        else:
            sigma = self.sigma_min
        noise = torch.randn(arr.shape) * (sigma * 255.0)
        out = (arr + noise).clamp_(0, 255).to(torch.uint8).numpy()
        return Image.fromarray(out)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(sigma=[{self.sigma_min}, {self.sigma_max}])"


class RandomEdgeTranslatePIL:
    """Randomly translate a PIL image and replicate the revealed border."""

    def __init__(self, max_dx: int, max_dy: int) -> None:
        if max_dx < 0 or max_dy < 0:
            raise ValueError("random_translate bounds must be non-negative")
        self.max_dx = int(max_dx)
        self.max_dy = int(max_dy)

    def __call__(self, img: Image.Image) -> Image.Image:
        dx = int(torch.randint(-self.max_dx, self.max_dx + 1, ()).item())
        dy = int(torch.randint(-self.max_dy, self.max_dy + 1, ()).item())
        tensor = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).unsqueeze(0)
        translated = edge_translate(
            tensor,
            dx=dx,
            dy=dy,
            max_dx=self.max_dx,
            max_dy=self.max_dy,
        )
        array = translated[0].permute(1, 2, 0).numpy()
        return Image.fromarray(array)


class RandomDirectionalMotionBlurPIL:
    """Apply directional motion blur to a PIL image with probability ``p``."""

    def __init__(
        self,
        *,
        probability: float,
        angle_radians,
        length,
        kernel_size: int,
    ) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("directional_motion_blur probability must be in [0, 1]")
        if len(angle_radians) != 2 or len(length) != 2:
            raise ValueError(
                "directional_motion_blur angle_radians and length must be pairs"
            )
        self.probability = float(probability)
        self.angle_min, self.angle_max = map(float, angle_radians)
        self.length_min, self.length_max = map(float, length)
        self.kernel_size = int(kernel_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        if not bool((torch.rand(()) < self.probability).item()):
            return img

        tensor = (
            torch.from_numpy(np.asarray(img).copy())
            .to(torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        angle = self.angle_min + torch.rand(()) * (self.angle_max - self.angle_min)
        length = self.length_min + torch.rand(()) * (self.length_max - self.length_min)
        blurred = directional_motion_blur(
            tensor,
            angle=angle,
            length=length,
            kernel_size=self.kernel_size,
        )
        array = (
            blurred[0]
            .permute(1, 2, 0)
            .mul(255.0)
            .round()
            .clamp(0, 255)
            .to(torch.uint8)
            .numpy()
        )
        return Image.fromarray(array)


def edge_translate(
    images: torch.Tensor,
    *,
    dx: int,
    dy: int,
    max_dx: int,
    max_dy: int,
) -> torch.Tensor:
    """Translate BCHW images and fill revealed pixels by edge replication."""
    if images.ndim != 4:
        raise ValueError(
            f"edge_translate expects BCHW input, got {tuple(images.shape)}"
        )
    if max_dx < 0 or max_dy < 0:
        raise ValueError("edge_translate bounds must be non-negative")
    if not -max_dx <= dx <= max_dx or not -max_dy <= dy <= max_dy:
        raise ValueError("edge_translate offset exceeds configured bounds")

    _n, _c, height, width = images.shape
    padded = F.pad(images, (max_dx, max_dx, max_dy, max_dy), mode="replicate")
    top = max_dy - dy
    left = max_dx - dx
    return padded[:, :, top : top + height, left : left + width]


def directional_motion_blur(
    images: torch.Tensor,
    *,
    angle: torch.Tensor,
    length: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    """Blur BCHW images with the anti-aliased directional line kernel."""
    if images.ndim != 4:
        raise ValueError(
            f"directional_motion_blur expects BCHW input, got {tuple(images.shape)}"
        )
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(
            "directional_motion_blur kernel_size must be a positive odd int"
        )

    center = (kernel_size - 1) / 2.0
    coords = (
        torch.arange(kernel_size, device=images.device, dtype=images.dtype) - center
    )
    dx = coords.reshape(1, -1)
    dy = coords.reshape(-1, 1)
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    along = dx * cos_a + dy * sin_a
    perpendicular = -dx * sin_a + dy * cos_a
    kernel = torch.clamp(1.0 - torch.abs(perpendicular), 0.0, 1.0)
    kernel = kernel * (torch.abs(along) <= length / 2.0)
    kernel = kernel / torch.clamp(kernel.sum(), min=1e-6)
    channels = images.shape[1]
    weight = kernel.reshape(1, 1, kernel_size, kernel_size).expand(
        channels, 1, kernel_size, kernel_size
    )
    padding = kernel_size // 2
    padded = F.pad(images, (padding, padding, padding, padding), mode="replicate")
    return F.conv2d(padded, weight, groups=channels)


__all__ = [
    "GaussianNoisePIL",
    "RandomDirectionalMotionBlurPIL",
    "RandomEdgeTranslatePIL",
    "directional_motion_blur",
    "edge_translate",
]
