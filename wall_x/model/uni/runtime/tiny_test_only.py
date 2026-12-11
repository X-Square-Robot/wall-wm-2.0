import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyVAE(nn.Module):
    """Fixed 3-channel video -> 4-channel, temporal-4, spatial-4x4 codec."""

    latent_dim = 4
    temporal_downsample_factor = 4

    def __init__(self):
        super().__init__()
        self.register_buffer('encode_matrix', torch.tensor([
            [0.50, 0.25, -0.10], [-0.20, 0.40, 0.35],
            [0.15, -0.30, 0.55], [0.25, 0.10, 0.20],
        ]))
        self.register_buffer('decode_matrix', torch.tensor([
            [0.8, -0.2, 0.1, 0.3], [0.1, 0.7, -0.3, 0.2],
            [-0.2, 0.2, 0.8, 0.1],
        ]))

    def encode(self, video, device=None, **kwargs):
        del kwargs
        if isinstance(video, list):
            video = torch.stack(video)
        value = video.to(device=device, dtype=self.encode_matrix.dtype)
        positions = torch.arange(0, value.shape[2], 4, device=value.device)
        value = value.index_select(2, positions)
        batch, channels, frames, height, width = value.shape
        value = F.adaptive_avg_pool2d(
            value.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width),
            (4, 4),
        ).reshape(batch, frames, channels, 4, 4).permute(0, 2, 1, 3, 4)
        matrix = self.encode_matrix.to(device=value.device, dtype=value.dtype)
        return torch.einsum('oc,bcthw->bothw', matrix, value)

    def decode(self, latents, device=None, **kwargs):
        del kwargs
        value = latents.to(device=device, dtype=self.decode_matrix.dtype)
        matrix = self.decode_matrix.to(device=value.device, dtype=value.dtype)
        value = torch.einsum('co,bothw->bcthw', matrix, value)
        batch, channels, _, _, _ = value.shape
        return F.interpolate(
            value, size=(9, 16, 16), mode='trilinear', align_corners=True,
        ).reshape(batch, channels, 9, 16, 16)


class TinyTokenizer:
    seq_len = 8
    clean = False

    def __call__(self, prompts, return_mask=True, add_special_tokens=True):
        del return_mask, add_special_tokens
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = torch.zeros((len(prompts), self.seq_len), dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for row, prompt in enumerate(prompts):
            encoded = [1 + (ord(char) + 17 * index) % 126
                       for index, char in enumerate(str(prompt)[:self.seq_len])]
            if not encoded:
                encoded = [1]
            ids[row, :len(encoded)] = torch.tensor(encoded)
            mask[row, :len(encoded)] = True
        return ids, mask


class TinyTextEncoder(nn.Module):
    dim = 16

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(127, self.dim)

    def forward(self, ids, mask=None):
        value = self.embedding(ids)
        if mask is not None:
            value = value * mask.unsqueeze(-1).to(value.dtype)
        return value
