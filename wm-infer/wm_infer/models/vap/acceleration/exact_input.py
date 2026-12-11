"""Checkpoint-specific RGB normalization and its CUDA BF16 lookup table."""
import torch


class ExactUint8Preprocessor:
    """Cache the 256 normalized byte values for contiguous CPU video."""

    def __init__(self, *, direct_uint8=False):
        self.direct_uint8 = direct_uint8
        self._lookup = None

    def normalize(self, pixels, device, dtype):
        # Older checkpoints first converted bytes to unit-range floats on the input device.
        if pixels.dtype == torch.uint8 and not self.direct_uint8:
            pixels = pixels.float() / 255
        scale = 2.0 / 255 if pixels.dtype == torch.uint8 else 2.0
        return (pixels.to(device, torch.float32) * scale - 1.0).to(dtype)

    @torch.no_grad()
    def __call__(self, pixels, *, device, dtype):
        device = torch.device(device)
        if (pixels.device.type != "cpu" or pixels.dtype != torch.uint8
                or not pixels.is_contiguous() or device.type != "cuda"
                or dtype != torch.bfloat16):
            return None
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if self._lookup is None or self._lookup.device != device:
            values = torch.arange(256, device="cpu", dtype=torch.uint8)
            self._lookup = self.normalize(values, device, dtype)
        normalized = self._lookup[pixels.to(device).long()]
        return normalized.permute(0, 4, 1, 2, 3)
