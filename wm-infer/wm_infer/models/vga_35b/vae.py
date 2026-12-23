# SPDX-License-Identifier: Apache-2.0
# Adapted from DiffSynth-Studio for standalone inference. See THIRD_PARTY_NOTICES.md.
"""MiniMax-H3 video VAE: uint8 frames to normalized latents and back."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .packing import latents_of

TILE, TILE_OVERLAP = 256, 64
SPATIAL, TEMPORAL = 16, 4                    # pixels / frames per latent
CLIP_FRAMES, CLIP_LATENTS = 17, 5            # every 17-frame clip is encoded on its own into 5 latents
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LATENT_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
    -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
    0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
    0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264)
LATENT_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
    2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
    1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
    0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523)


def _channel_stats(values, x):
    return torch.tensor(values, dtype=torch.float32, device=x.device).view(1, -1, 1, 1, 1)


def _normalize(x, mean, std):
    """Per-channel ``(x - mean) / std`` of an fp32 [B, C, T, H, W] tensor (torchvision ``Normalize``)."""
    return (x - _channel_stats(mean, x)) / _channel_stats(std, x)


def _reflect_pad(x, left, right, top, bottom):
    # Reflect padding of H/W through the 2-D kernel.
    b, c, t, h, w = x.shape
    x = F.pad(x.reshape(b, c * t, h, w), (left, right, top, bottom), mode="reflect")
    return x.view(b, c, t, h + top + bottom, w + left + right)


class CausalConv3d(nn.Conv3d):
    """Reflect padding in space, causal zero padding in time."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                         padding_mode="reflect")

    def forward(self, x):
        if self.padding[1] or self.padding[2]:
            x = _reflect_pad(x, self.padding[2], self.padding[2], self.padding[1], self.padding[1])
        x = F.pad(x, (0, 0, 0, 0, 2 * self.padding[0], 0))
        return F.conv3d(x, self.weight, self.bias, stride=self.stride)


class FrameGroupNorm(nn.GroupNorm):
    """GroupNorm over each frame separately."""

    def forward(self, x):
        b, c, t, h, w = x.shape
        y = super().forward(x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, 1, h, w))
        return y.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


def _group_norm(channels):
    return FrameGroupNorm(32, channels, eps=1e-6)


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm1 = _group_norm(in_channels)
        self.norm2 = _group_norm(out_channels)
        self.conv1 = CausalConv3d(in_channels, out_channels, 3, padding=1)
        self.conv2 = CausalConv3d(out_channels, out_channels, 3, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = CausalConv3d(in_channels, out_channels, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if hasattr(self, "nin_shortcut"):
            x = self.nin_shortcut(x)
        return x + h


class Downsample3D(nn.Module):
    def __init__(self, channels, time_stride):
        super().__init__()
        self.conv = CausalConv3d(channels, channels, 3, stride=(time_stride, 2, 2), padding=(1, 0, 0))

    def forward(self, x):
        return self.conv(_reflect_pad(x, 0, 1, 0, 1))


class Encoder(nn.Module):
    def __init__(self, ch=128, ch_mult=(1, 2, 2, 4, 4, 8), space_down=(2, 2, 2, 2, 1, 1),
                 time_down=(1, 2, 2, 1, 1, 1), num_res_blocks=2, z_channels=24):
        super().__init__()
        widths = [ch * m for m in ch_mult]
        self.conv_in = CausalConv3d(3, widths[0], 3, padding=1)
        self.down = nn.ModuleList()
        for i, width in enumerate(widths):
            level = nn.Module()
            level.block = nn.ModuleList([ResnetBlock3D(widths[max(i - 1, 0)] if j == 0 else width, width)
                                         for j in range(num_res_blocks)])
            if space_down[i] * time_down[i] > 1:
                level.downsample = Downsample3D(width, time_down[i])
            self.down.append(level)
        self.norm_out = _group_norm(widths[-1])
        self.conv_out = CausalConv3d(widths[-1], 2 * z_channels, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)
        for level in self.down:
            for block in level.block:
                h = block(h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


def _apply_rope(x, rope):
    cos, sin = (r.to(x.dtype) for r in rope)
    rot = cos.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    x1, x2 = torch.chunk(x_rot, 2, dim=-1)
    return torch.cat((x_rot * cos + torch.cat((-x2, x1), dim=-1) * sin, x_pass), dim=-1)


class Attention(nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        self.head_dim = head_dim
        dim = heads * head_dim
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-5, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-5, elementwise_affine=False)
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, rope):
        b, s, _ = x.shape
        q, k, v = torch.chunk(self.to_qkv(x).view(b, s, -1, 3 * self.head_dim), 3, dim=-1)
        q, k = _apply_rope(self.norm_q(q), rope), _apply_rope(self.norm_k(k), rope)
        if q.is_cuda:
            from flash_attn.cute import flash_attn_func
            out = flash_attn_func(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1))
            out = out[0] if isinstance(out, tuple) else out
        else:
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        return self.to_out(out.reshape(b, s, -1))


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim * 8)
        self.w2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        gate, x = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * x)


class TransformerBlock(nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        dim = heads * head_dim
        self.norm1 = nn.RMSNorm(dim, eps=1e-5)
        self.attn = Attention(heads, head_dim)
        self.scale1 = nn.Parameter(torch.empty(dim))
        self.norm2 = nn.RMSNorm(dim, eps=1e-5)
        self.ff = FeedForward(dim)
        self.scale2 = nn.Parameter(torch.empty(dim))

    def forward(self, x, rope):
        x = x + self.attn(self.norm1(x), rope) * self.scale1
        return x + self.ff(self.norm2(x)) * self.scale2


def _rope(ids, dim=48, base=100.0):
    """3-D RoPE over ``dim`` of the head channels; ``ids`` [B, N, 3] in [-1, 1]."""
    inv_freq = 1 / base ** torch.arange(0, 1, 2 * 3 / dim, dtype=torch.float32, device=ids.device)
    angles = (2.0 * torch.pi * ids[:, :, :, None] * inv_freq[None, None, None, :]).flatten(2, 3).tile(2).unsqueeze(2)
    return torch.cos(angles), torch.sin(angles)


def _token_ids(t, h, w, device):
    coords = [2.0 * (torch.arange(0.5, n, dtype=torch.float32, device=device) / n) - 1.0 for n in (t, h, w)]
    return torch.stack(torch.meshgrid(*coords, indexing="ij"), dim=-1).flatten(0, 2).unsqueeze(0)


class ViT3DDecoder(nn.Module):
    """Latent patches plus 4 register tokens and one empty token through 36 transformer blocks."""

    def __init__(self, in_channels=24, heads=32, head_dim=64, num_layers=36, num_register_tokens=4):
        super().__init__()
        dim = heads * head_dim
        self.x_embedder = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.empty(1, num_register_tokens, dim))
        self.transformer_blocks = nn.ModuleList([TransformerBlock(heads, head_dim) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim, eps=1e-5)
        self.proj_out = nn.Linear(dim, 3 * TEMPORAL * SPATIAL * SPATIAL)

    def forward(self, z):
        b, c, t, h, w = z.shape
        x = self.x_embedder(z.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c))
        n = x.shape[1]
        x = torch.cat([x, self.register_tokens.expand(b, -1, -1), torch.zeros_like(x[:, :1])], dim=1)
        ids = torch.cat([_token_ids(t, h, w, z.device).expand(b, -1, -1),
                         torch.zeros(b, x.shape[1] - n, 3, dtype=torch.float32, device=z.device)], dim=1)
        rope = _rope(ids)
        for block in self.transformer_blocks:
            x = block(x, rope)
        out = self.proj_out(self.norm_out(x))[:, :n]
        out = out.view(b, t, h, w, 3, TEMPORAL, SPATIAL, SPATIAL).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out.reshape(b, 3, t * TEMPORAL, h * SPATIAL, w * SPATIAL)


def _split_tiles(size):
    """Tile starts and overlaps along one pixel axis: 256-pixel tiles, overlaps of at least 64 in steps of 16."""
    if TILE >= size:
        return [0], []
    n = -(-size // TILE)
    while TILE * n - TILE_OVERLAP * (n - 1) < size:
        n += 1
    overlaps = [TILE_OVERLAP] * (n - 1)
    for i in range((TILE * n - TILE_OVERLAP * (n - 1) - size) // SPATIAL):
        overlaps[i % (n - 1)] += SPATIAL
    starts = [0]
    for o in overlaps:
        starts.append(starts[-1] + TILE - o)
    return starts, overlaps


def _blend(a, b, extent, dim):
    """Linear cross-fade from the tail of ``a`` into the head of ``b`` along ``dim``."""
    shape = [1] * a.ndim
    shape[dim] = extent
    w = (torch.arange(extent, device=b.device, dtype=b.dtype) / extent).view(shape)
    blended = a.narrow(dim, -extent, extent) * (1 - w) + b.narrow(dim, 0, extent) * w
    return torch.cat([blended, b.narrow(dim, extent, b.shape[dim] - extent)], dim=dim)


def _tiled(fn, x, scale_in, scale_out):
    """Run ``fn`` on overlapping spatial tiles of ``x`` and blend the outputs.

    Tiles are laid out on the pixel grid; one unit of ``x`` spans ``scale_in`` pixels, one output unit ``scale_out``.
    """
    ys, y_ovl = _split_tiles(x.shape[-2] * scale_in)
    xs, x_ovl = _split_tiles(x.shape[-1] * scale_in)
    span = TILE // scale_in
    rows = [[fn(x[..., i // scale_in:i // scale_in + span, j // scale_in:j // scale_in + span]) for j in xs]
            for i in ys]
    ly = [o // scale_out for o in y_ovl]
    lx = [o // scale_out for o in x_ovl]
    out = []
    for i, row in enumerate(rows):
        parts = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend(rows[i - 1][j], tile, ly[i - 1], dim=-2)
            if j > 0:
                tile = _blend(row[j - 1], tile, lx[j - 1], dim=-1)
            if i < len(rows) - 1:
                tile = tile[..., :-ly[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, :-lx[j]]
            parts.append(tile)
        out.append(torch.cat(parts, dim=-1))
    return torch.cat(out, dim=-2)


class H3VideoVAE(nn.Module):
    """Causal 3D conv encoder (x16 space, x4 time, 24 channels) and ViT decoder of MiniMax-H3."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.quant_conv = nn.Conv3d(48, 48, 1)
        self.post_quant_conv = nn.Conv3d(24, 24, 1)
        self.decoder = ViT3DDecoder()

    def _encode_tile(self, x):
        return self.quant_conv(self.encoder(x))

    def _decode_tile(self, z):
        return self.decoder(self.post_quant_conv(z))

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 [F, H, W, 3] -> normalized latents [1, 24, T, H/16, W/16] in the parameter dtype.

        F is a length 17q + 1 + 4m (m <= 4) with T = 5q + 1 + m latents. A single frame is encoded as an image.
        Longer clips are padded with their last frame to whole 17-frame clips, each encoded on its own.
        """
        weight = self.quant_conv.weight
        frames = frames.to(weight.device)
        if frames.shape[0] == 1:
            moments = _tiled(self._encode_tile, self._pixels(frames, weight.dtype), 1, SPATIAL)
        else:
            keep = latents_of(frames.shape[0])
            clips = -(-keep // CLIP_LATENTS)
            pad = clips * CLIP_FRAMES - frames.shape[0]
            x = self._pixels(torch.cat([frames, frames[-1:].expand(pad, *frames.shape[1:])]), weight.dtype)
            moments = torch.cat([_tiled(self._encode_tile, x[:, :, c * CLIP_FRAMES:(c + 1) * CLIP_FRAMES], 1, SPATIAL)
                                 [:, :, :keep - c * CLIP_LATENTS] for c in range(clips)], dim=2)
        mean, logvar = torch.chunk(moments, 2, dim=1)
        std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
        # The posterior is sampled with a fixed seed and rounded through fp16, for training and inference alike.
        eps = torch.randn(mean.shape, generator=torch.Generator().manual_seed(42), dtype=mean.dtype)
        z = (mean + std * eps.to(mean.device)).to(torch.float16)
        z = (z.float() - _channel_stats(LATENT_MEAN, z)) / _channel_stats(LATENT_STD, z)
        return z.to(weight.dtype)

    @staticmethod
    def _pixels(frames, dtype):
        x = frames.to(torch.float32) * (1 / 255)
        x = x.permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return _normalize(x, PIXEL_MEAN, PIXEL_STD).to(dtype)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Normalized latents [1, 24, T, h, w] (T >= 3) -> uint8 frames [F, 16h, 16w, 3] on the CPU."""
        weight = self.post_quant_conv.weight
        std, mean = _channel_stats(LATENT_STD, weight), _channel_stats(LATENT_MEAN, weight)
        z = latents.to(weight.device, torch.float32) * std + mean
        video = self._decode_clips(z.to(weight.dtype)).float()
        mean = tuple(-m / s for m, s in zip(PIXEL_MEAN, PIXEL_STD))
        video = _normalize(video, mean, tuple(1.0 / s for s in PIXEL_STD)).clamp(0, 1)
        video = (video * 255.0).clip(0, 255).to(torch.uint8)
        return video[0].permute(1, 2, 3, 0).cpu()

    def _decode_clips(self, z):
        """Decode 7-latent windows with a stride of 5 latents and cross-fade 5 frames between them.

        A window decodes to 28 frames. Frames 3-19 are the 17 frames of its clip, frames 23-27 are cross-faded
        into the head of the next clip, and the other frames are dropped.
        """
        t = z.shape[2]
        pad = -(t + 3) % CLIP_LATENTS
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        parts, tail = [], None
        for s in range(0, z.shape[2] - 2, CLIP_LATENTS):
            clip = _tiled(self._decode_tile, z[:, :, s:s + CLIP_LATENTS + 2], SPATIAL, 1)
            head = clip[:, :, 3:20]
            parts.append(head if tail is None else _blend(tail, head, 5, dim=-3))
            tail = clip[:, :, 23:]
        parts.append(tail)
        q, r = divmod(t - 1, CLIP_LATENTS)
        return torch.cat(parts, dim=2)[:, :, :CLIP_FRAMES * q + 1 + TEMPORAL * r]
