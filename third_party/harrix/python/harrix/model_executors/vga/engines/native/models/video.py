"""Single-device VGA open-loop Video model."""

import math

import torch
import torch.nn as nn
from einops import rearrange

from harrix.model_executors.vga.engines.native.core.ops import (
    precompute_freqs_cis_3d,
    sinusoidal_embedding_1d,
)
from harrix.model_executors.vga.engines.native.models.video_dit import DiTBlock


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if t_mod.ndim == 3:
            shift, scale = (
                self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod.unsqueeze(2)
            ).chunk(2, dim=2)
            x = (
                self.norm(x).to(t_mod.dtype) * (1 + scale.squeeze(2)) + shift.squeeze(2)
            ).to(x.dtype)
        else:
            shift, scale = (
                self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
            ).chunk(2, dim=1)
            x = (self.norm(x).to(t_mod.dtype) * (1 + scale) + shift).to(x.dtype)
        return self.head(x)


class WanModel(nn.Module):
    """Single-GPU Wan DiT used by VGA inference."""

    def __init__(
        self,
        *,
        dim=None,
        in_dim=None,
        ffn_dim=None,
        out_dim=None,
        text_dim=None,
        freq_dim=None,
        eps=None,
        patch_size=None,
        num_heads=None,
        num_layers=None,
        has_image_input=False,
        has_image_pos_emb=False,
        has_ref_conv=False,
        add_control_adapter=False,
        seperated_timestep=False,
        require_vae_embedding=True,
        require_clip_embedding=True,
        fuse_vae_embedding_in_latents=False,
        enable_sp=False,
    ):
        super().__init__()
        required = {
            "dim": dim,
            "in_dim": in_dim,
            "ffn_dim": ffn_dim,
            "out_dim": out_dim,
            "text_dim": text_dim,
            "freq_dim": freq_dim,
            "eps": eps,
            "patch_size": patch_size,
            "num_heads": num_heads,
            "num_layers": num_layers,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                "WanModel requires all architecture arguments; missing "
                + ", ".join(missing)
            )
        if has_ref_conv or add_control_adapter or enable_sp:
            raise NotImplementedError(
                "Harrix open-loop DiT only supports single-GPU fused conditioning"
            )
        self.dim = dim
        self.freq_dim = freq_dim
        self.patch_size = tuple(patch_size)
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
                for _ in range(num_layers)
            ]
        )
        self.head = Head(dim, out_dim, self.patch_size, eps)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)

    def move_rope_frequencies(self, device):
        target = torch.device(device)
        if any(value.device != target for axis in self.freqs for value in axis):
            self.freqs = tuple(
                tuple(value.to(device=target) for value in axis) for axis in self.freqs
            )

    def patchify(self, x):
        x = x.to(
            device=self.patch_embedding.weight.device,
            dtype=self.patch_embedding.weight.dtype,
        )
        return self.patch_embedding(x)

    def unpatchify(self, x, grid_size):
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0],
            h=grid_size[1],
            w=grid_size[2],
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )


def _time_condition(dit, latents, timestep, fuse_vae_embedding_in_latents):
    time_dtype = dit.time_embedding[0].weight.dtype
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        tokens_per_frame = latents.shape[3] * latents.shape[4] // 4
        timestep = torch.cat(
            [
                torch.zeros(
                    (1, tokens_per_frame),
                    dtype=timestep.dtype,
                    device=latents.device,
                ),
                torch.ones(
                    (latents.shape[2] - 1, tokens_per_frame),
                    dtype=timestep.dtype,
                    device=latents.device,
                )
                * timestep,
            ]
        ).flatten()
        embedding = sinusoidal_embedding_1d(
            dit.freq_dim, timestep, output_dtype=time_dtype
        ).unsqueeze(0)
        t = dit.time_embedding(embedding)
        return t, dit.time_projection(t).unflatten(2, (6, dit.dim))

    embedding = sinusoidal_embedding_1d(dit.freq_dim, timestep, output_dtype=time_dtype)
    t = dit.time_embedding(embedding)
    return t, dit.time_projection(t).unflatten(1, (6, dit.dim))


def _cached_time_condition(
    dit,
    latents,
    timestep,
    fuse_vae_embedding_in_latents,
    cache,
    cache_key,
):
    if cache is None:
        return _time_condition(dit, latents, timestep, fuse_vae_embedding_in_latents)
    if cache_key is None:
        raise ValueError("time_cache_key is required when time cache is enabled")
    key = (
        cache_key,
        tuple(latents.shape),
        latents.dtype,
        latents.device,
        timestep.dtype,
        timestep.device,
        bool(fuse_vae_embedding_in_latents),
        bool(dit.seperated_timestep),
    )
    return cache.get_or_create(
        "video",
        dit,
        key,
        lambda: _time_condition(dit, latents, timestep, fuse_vae_embedding_in_latents),
    )


def _embed_context(dit, context, clip_feature, action_context, num_views, cache=None):
    if cache is not None and cache.video_context is not None:
        return cache.video_context

    expected_dim = dit.text_embedding[0].in_features
    if context.shape[-1] != expected_dim:
        raise ValueError(
            f"context dim {context.shape[-1]} != text embedding dim {expected_dim}"
        )
    context = dit.text_embedding(context)
    img_seq_len = 257

    if clip_feature is not None and dit.require_clip_embedding:
        image_context = dit.img_emb(clip_feature)
        img_seq_len = image_context.shape[1]
        context = torch.cat([image_context, context], dim=1)

    if action_context is not None:
        if action_context.ndim != 3:
            raise ValueError("action_context must have shape [B, S, D]")
        batch_size = context.shape[0] // num_views
        if action_context.shape[0] == batch_size:
            action_context = action_context.repeat_interleave(num_views, dim=0)
        elif action_context.shape[0] == 1:
            action_context = action_context.expand(context.shape[0], -1, -1)
        else:
            raise ValueError(
                f"action_context batch must be {batch_size} or 1, "
                f"got {action_context.shape[0]}"
            )
        context = torch.cat([action_context, context], dim=1)

    result = (context, img_seq_len)
    if cache is not None:
        cache.video_context = result
    return result


def _rope_frequencies(dit, f, h, w, device):
    (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = dit.freqs

    def expand(frequency_f, frequency_h, frequency_w):
        return (
            torch.cat(
                [
                    frequency_f[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    frequency_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    frequency_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(1, f * h * w, -1)
            .to(device)
        )

    return (
        expand(f_cos, h_cos, w_cos),
        expand(f_sin, h_sin, w_sin),
    )


def _prepare_view_rope(dit, view_ids, num_views, batch_views, f, h, w, device):
    if not isinstance(view_ids, torch.Tensor):
        raise ValueError("view_ids must be a torch.Tensor with shape [B, V]")
    if not isinstance(num_views, int) or num_views < 1:
        raise ValueError(f"num_views must be a positive integer, got {num_views!r}")
    if batch_views % num_views:
        raise ValueError(
            f"batch dim {batch_views} is not divisible by num_views {num_views}"
        )

    (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = dit.freqs
    batch_size = batch_views // num_views
    if tuple(view_ids.shape) != (batch_size, num_views):
        raise ValueError(
            f"view_ids shape must be ({batch_size}, {num_views}), "
            f"got {tuple(view_ids.shape)}"
        )
    if torch.any(view_ids < 0) or torch.any(view_ids >= len(f_cos)):
        raise ValueError(
            f"view_ids must be within [0, {len(f_cos)}), got {view_ids.tolist()}"
        )
    view_ids = view_ids.to(
        f_cos.device,
        dtype=torch.long,
        non_blocking=view_ids.device.type == "cpu" and view_ids.is_pinned(),
    )

    def expand(frequency_f, frequency_h, frequency_w):
        view_frequency = frequency_f[view_ids]
        result = torch.cat(
            [
                view_frequency.view(batch_size, num_views, 1, 1, -1).expand(
                    batch_size, num_views, h, w, -1
                ),
                frequency_h[:h]
                .view(1, 1, h, 1, -1)
                .expand(batch_size, num_views, h, w, -1),
                frequency_w[:w]
                .view(1, 1, 1, w, -1)
                .expand(batch_size, num_views, h, w, -1),
            ],
            dim=-1,
        ).reshape(batch_size, num_views * h * w, -1)
        return result.repeat_interleave(f, dim=0).to(device)

    return view_ids, (
        expand(f_cos, h_cos, w_cos),
        expand(f_sin, h_sin, w_sin),
    )


def _view_frequencies(dit, view_ids, num_views, batch_views, f, h, w, device):
    return _prepare_view_rope(dit, view_ids, num_views, batch_views, f, h, w, device)[1]


def _run_blocks(
    dit,
    x,
    context,
    t_mod,
    freqs,
    view_freqs,
    shape,
    num_views,
    img_seq_len,
    view_mask,
    collect_block_features,
    cache=None,
):
    f, h, w = shape
    features = []
    for block_index, block in enumerate(dit.blocks):
        context_kv_cache = (
            None
            if cache is None
            else cache.video_context_kv.setdefault(block_index, {})
        )
        x = block(
            x,
            context,
            t_mod,
            freqs,
            view_freqs,
            num_views,
            f,
            h,
            w,
            img_seq_len=img_seq_len,
            view_mask=view_mask,
            context_kv_cache=context_kv_cache,
        )
        if collect_block_features:
            features.append(rearrange(x, "b (f h w) c -> b f h w c", f=f, h=h, w=w))
    return x, features


def model_fn(
    *,
    dit,
    latents,
    timestep,
    context,
    num_views,
    view_ids,
    clip_feature=None,
    y=None,
    action_context=None,
    view_mask=None,
    fuse_vae_embedding_in_latents=False,
    return_video_features=False,
    cache=None,
    time_cache=None,
    time_cache_key=None,
):
    """Run the VGA Video DiT forward."""
    if latents.shape[0] != context.shape[0]:
        raise ValueError(
            f"latents/context batch mismatch: {latents.shape[0]} != {context.shape[0]}"
        )

    t, t_mod = _cached_time_condition(
        dit,
        latents,
        timestep,
        fuse_vae_embedding_in_latents,
        time_cache,
        time_cache_key,
    )
    if y is not None and dit.require_vae_embedding:
        latents = torch.cat([latents, y], dim=1)
    context, img_seq_len = _embed_context(
        dit, context, clip_feature, action_context, num_views, cache
    )

    x = dit.patchify(latents)
    f, h, w = x.shape[2:]
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
    if cache is not None and cache.video_rope is not None:
        freqs = cache.video_rope
    else:
        freqs = _rope_frequencies(dit, f, h, w, x.device)
        if cache is not None and freqs[0].shape[0] != x.shape[0]:
            freqs = tuple(
                value.expand(x.shape[0], -1, -1).contiguous() for value in freqs
            )
        if cache is not None:
            cache.video_rope = freqs

    if cache is not None and cache.view_rope is not None:
        view_freqs = cache.view_rope
    else:
        view_freqs = _view_frequencies(
            dit, view_ids, num_views, x.shape[0], f, h, w, x.device
        )
        if cache is not None:
            cache.view_rope = view_freqs

    x, block_features = _run_blocks(
        dit,
        x,
        context,
        t_mod,
        freqs,
        view_freqs,
        (f, h, w),
        num_views,
        img_seq_len,
        view_mask,
        return_video_features,
        cache,
    )
    rgb_output = dit.unpatchify(dit.head(x, t), (f, h, w))

    if not return_video_features:
        return rgb_output
    video_features = rearrange(x, "b (f h w) c -> b f h w c", f=f, h=h, w=w).mean(
        dim=(2, 3)
    )
    return rgb_output, video_features, block_features
