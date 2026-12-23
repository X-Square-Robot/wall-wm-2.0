# Adapted from DiffSynth-Studio for standalone inference. See THIRD_PARTY_NOTICES.md.
"""MiniMax-H3 DiT with a layer-paired action expert.

Stage i pairs video block i (checkpoint name ``blocks.i``) with action block i.
The action block attends to its own tokens and to the K/V that video block i
attended with; the video never reads action tokens. Row-wise projections of
text and action tokens run per event so that results do not depend on the
other events of a pack.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from .packing import ActionInput, PackedSeq

MODALITIES = 3
ACTION_TIME_ROWS = 32
FP32_MODULES = ("video_patch_proj", "audio_patch_proj", "final_layer.video_out", "final_layer.audio_out",
                "time_embedder")


@dataclass(frozen=True)
class H3Spec:
    layers: int = 50
    dim: int = 5376
    heads: int = 56
    head_dim: int = 128
    ffn: int = 14336
    refiner_layers: int = 2
    latent_channels: int = 24
    audio_channels: int = 32
    text_dim: int = 5120
    action_dim: int = 20
    action_hidden: int = 1024
    action_ffn: int = 2731
    embodiments: int = 4
    time_table_rows: int = 64

    @property
    def time_dim(self):
        return self.dim // 2

    @property
    def action_time_dim(self):
        return round(self.time_dim * self.action_hidden / self.dim)


def attention(q, k, v, cu_q, cu_k, max_q, max_k, scale):
    """Non-causal attention of every query segment over its key segment; q/k/v [rows, heads, head_dim]."""
    if q.is_cuda:
        from flash_attn.cute import flash_attn_varlen_func
        out = flash_attn_varlen_func(q.contiguous(), k.contiguous(), v.contiguous(), cu_seqlens_q=cu_q,
                                     cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k,
                                     softmax_scale=scale, causal=False, deterministic=True)
        return out[0] if isinstance(out, tuple) else out
    out = torch.empty_like(q)
    bq, bk = cu_q.tolist(), cu_k.tolist()
    for qs, qe, ks, ke in zip(bq[:-1], bq[1:], bk[:-1], bk[1:]):
        o = F.scaled_dot_product_attention(q[qs:qe].transpose(0, 1)[None], k[ks:ke].transpose(0, 1)[None],
                                           v[ks:ke].transpose(0, 1)[None], scale=scale)
        out[qs:qe] = o[0].transpose(0, 1)
    return out


def rope_frequencies(positions, head_dim):
    """[rows, 3] (t, h, w) coordinates -> [rows, 6 * head_dim // 8] fp32 angles."""
    n = head_dim // 8
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, n, dtype=torch.float32, device=positions.device) / n))
    t, h, w = (positions.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)).unbind(dim=1)
    half = torch.cat((t, h, w), dim=-1)
    return torch.cat((half, half), dim=-1)


def apply_rope(x, freqs):
    rot = freqs.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    cos = torch.cos(freqs).to(x.dtype).unsqueeze(1)
    sin = torch.sin(freqs).to(x.dtype).unsqueeze(1)
    x1, x2 = torch.chunk(x_rot, 2, dim=-1)
    x_rot = x_rot * cos + torch.cat((-x2, x1), dim=-1) * sin
    return torch.cat((x_rot, x_pass), dim=-1)


class _SelectRows(torch.autograd.Function):
    """``table.index_select(0, rows)`` whose table gradient (in training) is a one-hot GEMM accumulated in fp32."""

    @staticmethod
    def forward(ctx, table, rows):
        ctx.save_for_backward(rows)
        ctx.shape, ctx.dtype = tuple(table.shape), table.dtype
        return table.index_select(0, rows)

    @staticmethod
    def backward(ctx, grad):
        rows, = ctx.saved_tensors
        onehot = torch.arange(ctx.shape[0], device=grad.device, dtype=rows.dtype)[:, None] == rows[None, :]
        acc = torch.matmul(onehot.to(torch.float32), grad.reshape(grad.shape[0], -1).float())
        return acc.reshape(ctx.shape).to(ctx.dtype), None


def modulate(x, shift, scale, rows):
    return (x * (1.0 + _SelectRows.apply(scale, rows)) + _SelectRows.apply(shift, rows)).to(x.dtype)


def gate(x, gate_table, other, rows):
    return (x + _SelectRows.apply(gate_table, rows) * other).to(x.dtype)


def per_segment(fn, x, segments):
    return torch.cat([fn(x[s:e]) for s, e in segments], dim=0)


class MLP(nn.Module):
    def __init__(self, dim, ffn):
        super().__init__()
        self.fc1 = nn.Linear(dim, ffn * 2, bias=False)
        self.fc2 = nn.Linear(ffn, dim, bias=False)

    def forward(self, x):
        gate_, up = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate_) * up)


class TimeEmbedder(nn.Module):
    def __init__(self, hidden, out):
        super().__init__()
        self.proj_in = nn.Linear(256, hidden)
        self.proj_out = nn.Linear(hidden, out)

    def forward(self, t, dtype):
        freqs = torch.exp(-math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=t.device) / 128)
        args = t.to(torch.float32)[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(F.silu(self.proj_in(t_freq.to(dtype))))


class AdaLN(nn.Module):
    def __init__(self, dim, time_dim, chunks, modalities):
        super().__init__()
        self.chunks, self.modalities = chunks, modalities
        self.linear = nn.Linear(time_dim, chunks * dim * modalities)

    def forward(self, t_emb):
        x = self.linear(F.silu(t_emb).to(self.linear.weight.dtype))
        return x.view(x.shape[0] * self.modalities, -1).chunk(self.chunks, dim=-1)


class Attention(nn.Module):
    def __init__(self, dim, heads, head_dim):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.qkv_proj = nn.Linear(dim, heads * head_dim * 3, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-5)
        self.out_proj = nn.Linear(heads * head_dim, dim, bias=False)

    def forward(self, x, rope, cu_seqlens, max_seqlen):
        """-> (output, K, V); K/V are the tensors the attention consumed."""
        rows = x.shape[0]
        q, k, v = self.qkv_proj(x).view(rows, self.heads, 3, self.head_dim).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = attention(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, self.head_dim ** -0.5)
        return self.out_proj(out.reshape(rows, -1)), k, v


class RefinerBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.norm1 = nn.RMSNorm(spec.dim, eps=1e-5)
        self.norm2 = nn.RMSNorm(spec.dim, eps=1e-5)
        self.attn = Attention(spec.dim, spec.heads, spec.head_dim)
        self.mlp = MLP(spec.dim, spec.ffn)

    def forward(self, x, segments):
        out = []
        for s, e in segments:
            h = x[s:e]
            cu = torch.tensor([0, e - s], dtype=torch.int32, device=x.device)
            h = h + self.attn(self.norm1(h), None, cu, e - s)[0]
            out.append(h + self.mlp(self.norm2(h)))
        return torch.cat(out, dim=0)


class TokenRefiner(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.blocks = nn.ModuleList(RefinerBlock(spec) for _ in range(spec.refiner_layers))
        self.final_norm = nn.RMSNorm(spec.dim, eps=1e-5)

    def forward(self, x, segments):
        for block in self.blocks:
            x = block(x, segments)
        return self.final_norm(x)


class VideoBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.norm1 = nn.RMSNorm(spec.dim, eps=1e-5)
        self.norm2 = nn.RMSNorm(spec.dim, eps=1e-5)
        self.attn = Attention(spec.dim, spec.heads, spec.head_dim)
        self.mlp = MLP(spec.dim, spec.ffn)
        self.adaln_proj = AdaLN(spec.dim, spec.time_dim, 6, MODALITIES)

    def forward(self, x, ctx):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln_proj(ctx.t_emb)
        h, k, v = self.attn(modulate(self.norm1(x), shift1, scale1, ctx.rows), ctx.rope, ctx.cu_seqlens,
                            ctx.max_seqlen)
        x = gate(x, gate1, h, ctx.rows)
        x = gate(x, gate2, self.mlp(modulate(self.norm2(x), shift2, scale2, ctx.rows)), ctx.rows)
        return x, k, v


class ActionBlock(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d, inner = spec.action_hidden, spec.heads * spec.head_dim
        self.heads, self.head_dim = spec.heads, spec.head_dim
        self.norm1 = nn.RMSNorm(d, eps=1e-5)
        self.norm2 = nn.RMSNorm(d, eps=1e-5)
        self.qkv_proj = nn.Linear(d, inner * 3, bias=False)
        self.q_norm = nn.RMSNorm(spec.head_dim, eps=1e-5)
        self.k_norm = nn.RMSNorm(spec.head_dim, eps=1e-5)
        self.out_proj = nn.Linear(inner, d, bias=False)
        self.mlp = MLP(d, spec.action_ffn)
        self.adaln_proj = AdaLN(d, spec.action_time_dim, 6, 1)

    def forward(self, a, video_k, video_v, ctx):
        segs = ctx.segments
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln_proj(ctx.t_emb)
        rows = a.shape[0]
        h = modulate(self.norm1(a), shift1, scale1, ctx.rows)
        q, k, v = per_segment(self.qkv_proj, h, segs).view(rows, self.heads, 3, self.head_dim).unbind(2)
        q = apply_rope(self.q_norm(q), ctx.rope)
        k = apply_rope(self.k_norm(k), ctx.rope)
        ks, vs = [], []
        for (s, e), kv in zip(segs, ctx.kv_ranges):
            if kv is not None:
                ks.append(video_k[kv[0]:kv[1]])
                vs.append(video_v[kv[0]:kv[1]])
            ks.append(k[s:e])
            vs.append(v[s:e])
        out = attention(q, torch.cat(ks), torch.cat(vs), ctx.cu_q, ctx.cu_kv, ctx.max_q, ctx.max_kv,
                        self.head_dim ** -0.5)
        a = gate(a, gate1, per_segment(self.out_proj, out.reshape(rows, -1), segs), ctx.rows)
        h = modulate(self.norm2(a), shift2, scale2, ctx.rows)
        return gate(a, gate2, per_segment(self.mlp, h, segs), ctx.rows)


class PairedStage(nn.Module):
    def __init__(self, spec, action_expert):
        super().__init__()
        self.video = VideoBlock(spec)
        if action_expert:
            self.action = ActionBlock(spec)

    def forward(self, x, ctx, a=None, actx=None):
        if a is None:
            return self.video(x, ctx)[0], None
        with torch.no_grad():
            x, k, v = self.video(x, ctx)
        return x, self.action(a, k, v, actx)


class FinalLayer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.norm = nn.RMSNorm(spec.dim, eps=1e-5)
        self.adaln_proj = AdaLN(spec.dim, spec.time_dim, 2, 1)
        self.video_out = nn.Linear(spec.dim, spec.latent_channels * 4)
        self.audio_out = nn.Linear(spec.dim, spec.audio_channels)

    def forward(self, x, t_emb, t_index, video_pos, audio_pos):
        shift, scale = self.adaln_proj(t_emb)

        def project(linear, pos):
            h = modulate(self.norm(x.index_select(0, pos)), shift, scale, t_index.index_select(0, pos))
            return linear(h.to(torch.float32))

        return project(self.video_out, video_pos), project(self.audio_out, audio_pos)


class ActionFinalLayer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.norm = nn.RMSNorm(spec.action_hidden, eps=1e-5)
        self.adaln_proj = AdaLN(spec.action_hidden, spec.action_time_dim, 2, 1)
        self.action_out = nn.Linear(spec.action_hidden, spec.action_dim)

    def forward(self, a, ctx):
        shift, scale = self.adaln_proj(ctx.t_emb)
        return per_segment(self.action_out, modulate(self.norm(a), shift, scale, ctx.rows), ctx.segments)


@dataclass
class _Context:
    t_emb: torch.Tensor
    rows: torch.Tensor
    rope: torch.Tensor
    cu_seqlens: torch.Tensor = None
    max_seqlen: int = 0
    segments: list = None
    kv_ranges: list = None
    cu_q: torch.Tensor = None
    cu_kv: torch.Tensor = None
    max_q: int = 0
    max_kv: int = 0


class VGA35BModel(nn.Module):
    def __init__(self, spec: H3Spec, *, action_expert: bool = True):
        super().__init__()
        self.spec = spec
        self.video_patch_proj = nn.Linear(spec.latent_channels * 4, spec.dim)
        self.audio_patch_proj = nn.Linear(spec.audio_channels, spec.dim)
        self.condition_proj = nn.Linear(spec.text_dim, spec.dim)
        self.time_embedder = TimeEmbedder(spec.dim, spec.time_dim)
        self.token_refiner = TokenRefiner(spec)
        self.stages = nn.ModuleList(PairedStage(spec, action_expert) for _ in range(spec.layers))
        self.final_layer = FinalLayer(spec)
        if action_expert:
            d = spec.action_hidden
            self.action_in = nn.Sequential(nn.Linear(spec.action_dim, d), nn.SiLU(), nn.Linear(d, d))
            self.action_time = TimeEmbedder(d, spec.action_time_dim)
            self.action_final = ActionFinalLayer(spec)
            self.action_embodiment = nn.Embedding(spec.embodiments, spec.action_time_dim)

    def _embed(self, seq: "PackedSeq"):
        dtype = seq.text.dtype
        vis = self.video_patch_proj(seq.vis_rows.to(torch.float32))
        txt = torch.cat([self.condition_proj(seq.text[s:e]) for s, e in seq.text_segments], dim=0)
        txt = self.token_refiner(txt, seq.text_segments)
        audio = self.audio_patch_proj(seq.audio_rows.to(torch.float32))
        x = torch.zeros((seq.positions.shape[0], self.spec.dim), device=seq.text.device, dtype=dtype)
        x = x.index_copy(0, seq.text_pos, txt.to(dtype)).index_copy(0, seq.vis_pos, vis.to(dtype))
        x = x.index_copy(0, seq.audio_pos, audio.to(dtype))
        ctx = _Context(t_emb=self.time_embedder(seq.t_table, torch.float32), rows=seq.t_index * MODALITIES + seq.tags,
                       rope=rope_frequencies(seq.positions, self.spec.head_dim), cu_seqlens=seq.cu_seqlens,
                       max_seqlen=seq.max_seqlen)
        return x, ctx

    def _action_context(self, act: "ActionInput", bounds, dtype):
        """``bounds``: rows (start, end) of every event in the video K/V."""
        device = act.values.device
        cu = act.cu_seqlens.tolist()
        segments = list(zip(cu[:-1], cu[1:]))
        events = range(len(segments)) if act.events is None else act.events
        kv_ranges = [None if i < 0 else bounds[i] for i in events]
        cu_kv = [0]
        for (s, e), kv in zip(segments, kv_ranges):
            cu_kv.append(cu_kv[-1] + e - s + (0 if kv is None else kv[1] - kv[0]))
        pad = ACTION_TIME_ROWS - len(segments)
        emb = self.action_embodiment(act.embodiment)
        t_emb = self.action_time(torch.cat([act.t, act.t.new_zeros(pad)]), dtype)
        t_emb = t_emb + torch.cat([emb, emb.new_zeros(pad, emb.shape[1])]).to(dtype)
        lengths = torch.tensor([e - s for s, e in segments], device=device)
        return _Context(t_emb=t_emb, rows=torch.repeat_interleave(torch.arange(len(segments), device=device), lengths),
                        rope=rope_frequencies(act.positions, self.spec.head_dim), segments=segments,
                        kv_ranges=kv_ranges, cu_q=act.cu_seqlens.to(device=device, dtype=torch.int32),
                        cu_kv=torch.tensor(cu_kv, dtype=torch.int32, device=device),
                        max_q=max(e - s for s, e in segments),
                        max_kv=max(e - s for s, e in zip(cu_kv[:-1], cu_kv[1:])))

    def _action_out(self, a, act, actx):
        out = self.action_final(a, actx)
        return out if act.dof_mask is None else out * act.dof_mask.to(out.dtype)

    def forward_video(self, seq: "PackedSeq") -> tuple[torch.Tensor, torch.Tensor]:
        """-> (video rows [N_out, 96], audio rows [N_aud, 32]) in fp32; the video output is x0 - eps."""
        x, ctx = self._embed(seq)
        for stage in self.stages:
            x = stage(x, ctx)[0]
        return self.final_layer(x, ctx.t_emb, seq.t_index, seq.out_pos, seq.audio_pos)

    @torch.no_grad()
    def video_kv_cache(self, seq: "PackedSeq") -> list[tuple[torch.Tensor, torch.Tensor]]:
        x, ctx = self._embed(seq)
        kv = []
        for stage in self.stages:
            x, k, v = stage.video(x, ctx)
            kv.append((k, v))
        return kv

    def forward_action_from_kv(self, kv, act: "ActionInput", seq: "PackedSeq | None" = None) -> torch.Tensor:
        dtype = kv[0][0].dtype
        bounds = [(0, kv[0][0].shape[0])] if seq is None else _bounds(seq)
        actx = self._action_context(act, bounds, dtype)
        a = per_segment(self.action_in, act.values.to(dtype), actx.segments)
        for stage, (k, v) in zip(self.stages, kv):
            a = stage.action(a, k, v, actx)
        return self._action_out(a, act, actx)

    def forward_paired(self, seq: "PackedSeq", act: "ActionInput") -> torch.Tensor:
        """Training forward: video side under no_grad; action block i reads the K/V of video block i."""
        with torch.no_grad():
            x, ctx = self._embed(seq)
        actx = self._action_context(act, _bounds(seq), x.dtype)
        a = per_segment(self.action_in, act.values.to(x.dtype), actx.segments)
        for stage in self.stages:
            x, a = stage(x, ctx, a, actx)
        return self._action_out(a, act, actx)


def _bounds(seq):
    cu = seq.cu_seqlens.tolist()
    return list(zip(cu[:-1], cu[1:]))


class LoRALinear(nn.Linear):
    """Linear with a bypass low-rank update; the fused qkv projection gets one adapter per q/k/v part.

    The base ``weight``/``bias`` are the wrapped module's parameters. Fused qkv output row
    ``h * 3 * D + p * D + d`` is head h, part p, channel d.
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float, heads: int | None = None):
        nn.Module.__init__(self)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight, self.bias = linear.weight, linear.bias
        self.rank, self.alpha, self.heads = rank, float(alpha), heads
        self.scale = self.alpha / rank
        kw = dict(device=linear.weight.device, dtype=linear.weight.dtype)
        if heads is None:
            self.lora_A = nn.Parameter(torch.zeros(rank, self.in_features, **kw))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, **kw))
            return
        for part in "qkv":
            setattr(self, f"lora_A_{part}", nn.Parameter(torch.zeros(rank, self.in_features, **kw)))
            setattr(self, f"lora_B_{part}", nn.Parameter(torch.zeros(self.out_features // 3, rank, **kw)))

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        if self.heads is None:
            update = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        else:
            lead = x.shape[:-1]
            parts = [F.linear(F.linear(x, getattr(self, f"lora_A_{p}").to(x.dtype)),
                              getattr(self, f"lora_B_{p}").to(x.dtype)).reshape(*lead, self.heads, -1)
                     for p in "qkv"]
            update = torch.stack(parts, dim=-2).reshape(*lead, self.out_features)
        return base + update * self.scale


LORA_TARGETS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def inject_lora(model: VGA35BModel, rank: int, alpha: int) -> None:
    """Wrap the four Linears of every refiner and video block; adapters start at zero."""
    blocks = [f"token_refiner.blocks.{i}" for i in range(len(model.token_refiner.blocks))]
    blocks += [f"stages.{i}.video" for i in range(len(model.stages))]
    names = [f"{block}.{target}" for block in blocks for target in LORA_TARGETS]
    for name in names:
        parent, leaf = name.rsplit(".", 1)
        owner = model.get_submodule(parent)
        heads = owner.heads if leaf == "qkv_proj" else None
        setattr(owner, leaf, LoRALinear(getattr(owner, leaf), rank, alpha, heads))


def set_lora_scale(model: VGA35BModel, scale: float) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.scale = module.alpha / module.rank * scale
