import os
import types
import torch
import torch.nn as nn
import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple
from einops import rearrange
from wall_x.utils.io import hash_state_dict_keys
from wall_x.model.vga.modeling.wan_camera_controller import SimpleAdapter
from wall_x.model.core.ops import rmsnorm, rope
from wall_x.model.vga.checkpoint_layout import PackedProjectionCheckpointMixin

# SP (Sequence Parallelism) support
from wall_x.distributed import (
    get_sp_world_size,
    get_sp_rank,
    sp_shard,
    sp_gather,
    sp_all_to_all_4d,
    sp_all_gather_4d,
    sp_sum_grad,
)

# SP functions are imported above; mark SP as available
SP_AVAILABLE = True

USE_PARALLEL_VIEW_ATTN = os.getenv("USE_PARALLEL_VIEW_ATTN", "False").lower() == "true"


class _PackedProjectionView(nn.Module):
    """Legacy q/k/v view used by distributed state_dict FQN traversal."""

    def __init__(self, packed, index, parts):
        super().__init__()
        self._packed, self._index, self._parts = packed, index, parts

    def _slice(self, tensor):
        width = tensor.shape[0] // self._parts
        return tensor.narrow(0, self._index * width, width)

    @property
    def weight(self):
        return self._slice(self._packed.weight)

    @property
    def bias(self):
        return self._slice(self._packed.bias)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


def _validate_all_packed_projection_inputs(module, state_dict, prefix=""):
    """Check this VGA subtree before its child modules are loaded."""
    from wall_x.model.vga.checkpoint_layout import validate_packed_projection_inputs

    validate_packed_projection_inputs(state_dict, module, prefix=prefix)


def _assert_rope_freqs_fp32(cos: torch.Tensor, sin: torch.Tensor):
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32, (
        "xcompute RoPE requires fp32 cos/sin. If this trips under FSDP2, "
        "check MixedPrecisionPolicy.cast_forward_inputs."
    )


# Attention primitives live in attention.py; the dense dispatcher is re-imported
# here so existing `from ...wan_dit import flash_attention` call sites keep working.
# The varlen (segment-isolated, block-diagonal) primitives + cu_seqlens builder
# are imported for the seg-isolated forward (``seg_wan_forward``) below.
from wall_x.model.vga.modeling.attention import (  # noqa: E402
    flash_attention,
    build_cu_seqlens,
    _varlen_self_attn,
    _varlen_self_attn_sp,
    _seg_view_attn_sp,
    _varlen_cross_attn,
)

# SelfAttention's sequence-parallel path calls flash_attn.flash_attn_func
# directly, so the module itself must stay bound in this namespace.
try:
    import flash_attn
except ModuleNotFoundError:
    # optional dep: keep the name bound so the SP attn refs (flash_attn.flash_attn_func
    # below) resolve at import time; that path is only taken when flash_attn is installed.
    flash_attn = None


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def split_modulation(
    modulation: torch.Tensor, t_mod: torch.Tensor
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Split a block's ``[1, 6, dim]`` AdaLN modulation against ``t_mod``
    (``[B, 6, dim]`` shared, or ``[B, L, 6, dim]`` per-token) into
    ``shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp``.
    Shared by ``DiTBlock`` and ``ActionBlock``; SP sequence-sharding of the
    per-token result is caller-side, not done here.
    """
    has_seq = t_mod.dim() == 4
    chunk_dim = 2 if has_seq else 1
    mod = modulation.to(dtype=t_mod.dtype, device=t_mod.device)
    parts = (mod.unsqueeze(1) if has_seq else mod) + t_mod
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = parts.chunk(
        6, dim=chunk_dim
    )
    if has_seq:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            shift_msa.squeeze(2),
            scale_msa.squeeze(2),
            gate_msa.squeeze(2),
            shift_mlp.squeeze(2),
            scale_mlp.squeeze(2),
            gate_mlp.squeeze(2),
        )
    return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp


def _sp_local_seq_chunk(t: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Slice a full-length tensor to this SP rank's local sequence chunk.

    Zero-pads to a multiple of ``sp_size`` first, exactly like ``sp_shard``, so
    the chunk length matches the sequence-sharded activation even when the
    sequence is not divisible by ``sp_size`` (the padding is trimmed by
    ``sp_gather``). Identity when sequence parallelism is off.
    """
    sp = get_sp_world_size()
    if sp <= 1:
        return t
    rem = t.shape[dim] % sp
    if rem:
        pad_shape = list(t.shape)
        pad_shape[dim] = sp - rem
        t = torch.cat([t, t.new_zeros(pad_shape)], dim=dim)
    chunk = t.shape[dim] // sp
    return t.narrow(dim, get_sp_rank() * chunk, chunk)


def sinusoidal_embedding_1d(dim, position, output_dtype=None):
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(
                dim // 2
            ),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(output_dtype if output_dtype is not None else position.dtype)


def precompute_freqs_cis(
    dim: int,
    end: int = 1024,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
):
    """1d rope precompute — returns (cos, sin) each of shape [end, dim//2].

    Args:
        dim: head dimension.
        end: sequence length.
        theta: RoPE base.
        device: optional device to place the precomputed frequencies on. If None,
            uses PyTorch default device (keeps previous behavior, typically CPU).
    """
    if device is None:
        base = torch.arange(0, dim, 2)[: (dim // 2)].float()
        freqs = 1.0 / (theta ** (base / dim))
        positions = torch.arange(end, device=freqs.device).float()
    else:
        base = torch.arange(0, dim, 2, device=device)[: (dim // 2)].float()
        freqs = 1.0 / (theta ** (base / dim))
        positions = torch.arange(end, device=device).float()

    freqs = torch.outer(positions, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def precompute_freqs_cis_3d(
    dim: int,
    end: int = 1024,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
):
    """3d rope precompute — each element is a (cos, sin) tuple."""
    f_cs = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta, device)
    h_cs = precompute_freqs_cis(dim // 3, end, theta, device)
    w_cs = precompute_freqs_cis(dim // 3, end, theta, device)
    return f_cs, h_cs, w_cs


def precompute_freqs_cis_4d(
    dim: int,
    end: int = 1024,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
):
    """4D rope precompute (f, h, w, view) — each element is a (cos, sin) tuple."""
    quarter_dim = dim // 4
    f_cs = precompute_freqs_cis(quarter_dim, end, theta, device)
    h_cs = precompute_freqs_cis(quarter_dim, end, theta, device)
    w_cs = precompute_freqs_cis(quarter_dim, end, theta, device)
    view_cs = precompute_freqs_cis(quarter_dim, end, theta, device)
    return f_cs, h_cs, w_cs, view_cs


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        # xcompute's CUDA-only norm can corrupt host memory on CPU inputs.
        if not x.is_cuda:
            return (self.norm(x.float()) * self.weight).to(x.dtype)
        return rmsnorm(x, self.weight, self.eps)


class AttentionModule(nn.Module):
    def __init__(self, num_heads, enable_sp: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.enable_sp = enable_sp

    def compute_flops(self, q):
        B, S, _ = q.shape
        head_dim = self.num_heads
        total_dim = q.shape[-1]
        head_dim = total_dim // self.num_heads
        flops = 4 * B * self.num_heads * S * S * head_dim
        self.__flops__ += flops

    def forward(self, q, k, v, mask: Optional[torch.Tensor] = None):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, mask=mask)
        if getattr(self, "__flops__", False):
            self.compute_flops(q)
        return x


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        enable_sp: bool = True,
        head_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        # head_dim decoupled from dim: a narrower tower can still be built with
        # the video tower's head_dim so its K/V can join the video attention.
        self.head_dim = head_dim if head_dim is not None else dim // num_heads
        self.enable_sp = enable_sp
        inner_dim = self.head_dim * num_heads

        self.qkv = nn.Linear(dim, inner_dim * 3)
        self.o = nn.Linear(inner_dim, dim)
        self.norm_q = RMSNorm(inner_dim, eps=eps)
        self.norm_k = RMSNorm(inner_dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def project_qkv(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # chunk views are strided across the packed output; RoPE and the
        # native attention kernels require each projection to be contiguous.
        return self.norm_q(q.contiguous()), self.norm_k(k.contiguous()), v.contiguous()

    def __getattr__(self, name):
        if name in ("q", "k", "v") and "qkv" in self._modules:
            return _PackedProjectionView(self.qkv, ("q", "k", "v").index(name), 3)
        return super().__getattr__(name)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        _validate_all_packed_projection_inputs(self, state_dict, prefix)
        packed_w, packed_b = prefix + "qkv.weight", prefix + "qkv.bias"
        if packed_w not in state_dict and prefix + "q.weight" in state_dict:
            state_dict[packed_w] = torch.cat(
                [state_dict[prefix + name + ".weight"] for name in ("q", "k", "v")],
                dim=0,
            )
            state_dict[packed_b] = torch.cat(
                [state_dict[prefix + name + ".bias"] for name in ("q", "k", "v")],
                dim=0,
            )
            for name in ("q", "k", "v"):
                state_dict.pop(prefix + name + ".weight", None)
                state_dict.pop(prefix + name + ".bias", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def state_dict(self, *args, **kwargs):
        destination = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        weight = destination.pop(prefix + "qkv.weight")
        bias = destination.pop(prefix + "qkv.bias")
        for idx, name in enumerate(("q", "k", "v")):
            start = idx * weight.shape[0] // 3
            end = (idx + 1) * weight.shape[0] // 3
            destination[prefix + name + ".weight"] = weight[start:end]
            destination[prefix + name + ".bias"] = bias[start:end]
        return destination

    def forward(self, x, freqs, mask: Optional[torch.Tensor] = None):
        q, k, v = self.project_qkv(x)
        cos_freqs, sin_freqs = freqs
        # Expand cos/sin to match batch size (xcompute kernel doesn't broadcast on batch dim)
        B = q.shape[0]
        if cos_freqs.shape[0] != B:
            cos_freqs = cos_freqs.expand(B, -1, -1).contiguous()
            sin_freqs = sin_freqs.expand(B, -1, -1).contiguous()
        _assert_rope_freqs_fp32(cos_freqs, sin_freqs)
        # TODO: support action dit using sequence parallelism?
        # TODO: decouple this part to a separate module
        # Currently video dit and action dit both use this self attention module,
        # so we need to handle the sequence parallelism here, currently action dit is not
        # using sequence parallelism.
        if get_sp_world_size() > 1 and self.enable_sp is True:
            _sp_world_size = get_sp_world_size()  # noqa: F841
            num_heads = self.num_heads

            # Reshape to [B, S_local, H, D_head]
            q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
            k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
            v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)

            # All-to-all: sequence sharding -> head sharding
            # [B, S_local, H, D_head] -> [B, S, H/sp, D_head]
            q = sp_all_to_all_4d(q)
            k = sp_all_to_all_4d(k)
            v = sp_all_to_all_4d(v)

            # RoPE in the native interleaved convention (q, k stay [B, S, H/sp, D]);
            # interleave=True pairs (2d, 2d+1) directly -- no layout round-trip.
            q, k = rope(q, k, cos_freqs, sin_freqs, interleave=True)

            x = flash_attn.flash_attn_func(q, k, v, deterministic=True)

            # All-to-all backward: head sharding -> sequence sharding
            # [B, S, H/sp, D_head] -> [B, S_local, H, D_head]
            x = sp_all_gather_4d(x)

            # Reshape back to [B, S_local, D]
            x = rearrange(x, "b s n d -> b s (n d)")
            o = self.o(x)
        else:
            # RoPE in the native interleaved convention: the head-split reshapes
            # are free views, and interleave=True pairs (2d, 2d+1) directly --
            # the old interleaved↔half-split round-trip cost four copies here.
            q = rearrange(q, "b s (n d) -> b s n d", n=self.num_heads)
            k = rearrange(k, "b s (n d) -> b s n d", n=self.num_heads)
            q, k = rope(q, k, cos_freqs, sin_freqs, interleave=True)
            q = rearrange(q, "b s n d -> b s (n d)")
            k = rearrange(k, "b s n d -> b s (n d)")

            x = self.attn(q, k, v, mask=mask)
            o = self.o(x)

        return o


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        has_image_input: bool = False,
        multi_views: bool = False,
        view_as_tokens: bool = False,
        num_views: int = 3,
        enable_sp: bool = False,
        head_dim: Optional[int] = None,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim if head_dim is not None else dim // num_heads
        self.num_views = num_views
        self.enable_sp = enable_sp
        self.view_as_tokens = view_as_tokens
        inner_dim = self.head_dim * num_heads

        self.q = nn.Linear(dim, inner_dim)
        self.packed_kv = os.environ.get("WALLX_CROSS_KV_PACKED", "0").lower() in (
            "1", "true", "on"
        )
        if multi_views and (not view_as_tokens):
            context_dim = dim * num_views
        else:
            context_dim = dim
        if self.packed_kv:
            self.kv = nn.Linear(context_dim, inner_dim * 2)
        else:
            self.k = nn.Linear(context_dim, inner_dim)
            self.v = nn.Linear(context_dim, inner_dim)

        self.o = nn.Linear(inner_dim, dim)
        self.norm_q = RMSNorm(inner_dim, eps=eps)
        self.norm_k = RMSNorm(inner_dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            if self.packed_kv:
                self.kv_img = nn.Linear(dim, inner_dim * 2)
            else:
                self.k_img = nn.Linear(dim, inner_dim)
                self.v_img = nn.Linear(dim, inner_dim)
            self.norm_k_img = RMSNorm(inner_dim, eps=eps)

        # Cross-attention does not use SP (context is not sharded)
        self.attn = AttentionModule(self.num_heads, enable_sp=False)

    def project_kv(self, context):
        if self.packed_kv:
            k, v = self.kv(context).chunk(2, dim=-1)
        else:
            k, v = self.k(context), self.v(context)
        return k.contiguous(), v.contiguous()

    def project_img_kv(self, image):
        if self.packed_kv:
            k, v = self.kv_img(image).chunk(2, dim=-1)
        else:
            k, v = self.k_img(image), self.v_img(image)
        return k.contiguous(), v.contiguous()

    def __getattr__(self, name):
        views = {"k": ("kv", 0), "v": ("kv", 1),
                 "k_img": ("kv_img", 0), "v_img": ("kv_img", 1)}
        if name in views and views[name][0] in self._modules:
            packed, index = views[name]
            return _PackedProjectionView(getattr(self, packed), index, 2)
        return super().__getattr__(name)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.packed_kv:
            _validate_all_packed_projection_inputs(self, state_dict, prefix)
            for packed, names in (("kv", ("k", "v")), ("kv_img", ("k_img", "v_img"))):
                packed_w, packed_b = prefix + packed + ".weight", prefix + packed + ".bias"
                if packed_w not in state_dict and prefix + names[0] + ".weight" in state_dict:
                    state_dict[packed_w] = torch.cat(
                        [state_dict[prefix + name + ".weight"] for name in names], dim=0
                    )
                    state_dict[packed_b] = torch.cat(
                        [state_dict[prefix + name + ".bias"] for name in names], dim=0
                    )
                    for name in names:
                        state_dict.pop(prefix + name + ".weight", None)
                        state_dict.pop(prefix + name + ".bias", None)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def state_dict(self, *args, **kwargs):
        destination = super().state_dict(*args, **kwargs)
        if self.packed_kv:
            prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
            for packed, names in (("kv", ("k", "v")), ("kv_img", ("k_img", "v_img"))):
                if prefix + packed + ".weight" not in destination:
                    continue
                weight = destination.pop(prefix + packed + ".weight")
                bias = destination.pop(prefix + packed + ".bias")
                for idx, name in enumerate(names):
                    start = idx * weight.shape[0] // 2
                    end = (idx + 1) * weight.shape[0] // 2
                    destination[prefix + name + ".weight"] = weight[start:end]
                    destination[prefix + name + ".bias"] = bias[start:end]
        return destination

    def forward(self, x: torch.Tensor, y: torch.Tensor, img_seq_len: int = 257):
        if self.has_image_input:
            img = y[:, :img_seq_len]
            ctx = y[:, img_seq_len:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k, v = self.project_kv(ctx)
        k = self.norm_k(k)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img, v_img = self.project_img_kv(img)
            k_img = self.norm_k_img(k_img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class GateModule(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(PackedProjectionCheckpointMixin, nn.Module):
    def __init__(
        self,
        has_image_input: bool,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        enable_sp: bool = False,
        head_dim: Optional[int] = None,
        has_cross_attn: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        # head_dim decoupled from dim: lets a narrower tower (action/text) be
        # built with the video tower's head_dim so its K/V can join its attention.
        self.head_dim = head_dim if head_dim is not None else dim // num_heads
        self.ffn_dim = ffn_dim
        self.enable_sp = enable_sp

        self.self_attn = SelfAttention(
            dim, num_heads, eps, enable_sp=enable_sp, head_dim=self.head_dim
        )
        # A block without cross-attention (e.g. a text tower) never gets
        # ``self.cross_attn``/``self.norm3`` at all -- ``DiTBlock.forward``
        # feature-detects them via ``hasattr``, like ``view_attn`` below.
        if has_cross_attn:
            self.cross_attn = CrossAttention(
                dim,
                num_heads,
                eps,
                has_image_input=has_image_input,
                enable_sp=enable_sp,
                head_dim=self.head_dim,
            )
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        if has_cross_attn:
            self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        _validate_all_packed_projection_inputs(self, state_dict, prefix)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def forward(
        self,
        x,
        context=None,
        t_mod=None,
        freqs=None,
        view_freqs=None,
        v=None,
        f=None,
        h=None,
        w=None,
        img_seq_len=257,
        view_mask: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        *,
        step_fn: Optional[Callable[["DiTBlock", torch.Tensor], Any]] = None,
    ):
        """Dense DiT layer forward (the positional signature ``WanModel.forward``
        and the seg path use), or -- when ``step_fn`` is given -- a delegated
        per-layer step: ``return step_fn(self, x)``, every other argument
        ignored. The MoT path (``wall_x.model.vga.mot.forward``) runs its own
        per-layer math (joint attention with the other tower's K/V) through
        this hook so it executes INSIDE this block's ``__call__``: FSDP2's
        pre/post-forward hooks, activation checkpointing and any other
        ``nn.Module`` hook then apply exactly as for a dense call, and nothing
        is ever written onto the instance's ``forward``. ``step_fn`` is a
        plain callable (never a container of tensors), so FSDP2's forward-
        input casting leaves it alone. Keyword-only, default ``None``: the
        positional dense call is unchanged."""
        if step_fn is not None:
            return step_fn(self, x)
        has_seq = len(t_mod.shape) == 4

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            split_modulation(self.modulation, t_mod)
        )
        if has_seq and get_sp_world_size() > 1:
            # x is Ulysses sequence-sharded; slice each full-length per-token
            # modulation tensor to this rank's chunk to match x.
            shift_msa = _sp_local_seq_chunk(shift_msa)
            scale_msa = _sp_local_seq_chunk(scale_msa)
            gate_msa = _sp_local_seq_chunk(gate_msa)
            shift_mlp = _sp_local_seq_chunk(shift_mlp)
            scale_mlp = _sp_local_seq_chunk(scale_mlp)
            gate_mlp = _sp_local_seq_chunk(gate_mlp)
        original_input_x = x
        # origin wan attn
        input_x = modulate(self.norm1(original_input_x), shift_msa, scale_msa)
        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs, mask=mask))

        # multi view attn (skip if this block has no view attention modules)
        if not hasattr(self, "view_attn"):
            if hasattr(self, "cross_attn"):
                x = x + self.cross_attn(self.norm3(x), context)
            input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
            x = self.gate(x, gate_mlp, self.ffn(input_x))
            return x

        if has_seq:
            # Wan 2.2: t_mod is (1, seq_len, 6, dim) — take first 3 modulation params along dim=2
            shift_view, scale_view, gate_view = (
                self.modulation_view.unsqueeze(1).to(
                    dtype=t_mod.dtype, device=t_mod.device
                )
                + t_mod[:, :, :3, :]
            ).chunk(3, dim=2)
            shift_view = shift_view.squeeze(2)
            scale_view = scale_view.squeeze(2)
            gate_view = gate_view.squeeze(2)
            if get_sp_world_size() > 1:
                # x is sequence-sharded; slice the per-token view shift/scale to
                # the local chunk for the modulate() below. gate_view stays full
                # (re-sharded at its point of use in the SP branch).
                shift_view = _sp_local_seq_chunk(shift_view)
                scale_view = _sp_local_seq_chunk(scale_view)
        else:
            # Wan 2.1: t_mod is (1, 6, dim) — take first 3 modulation params along dim=1
            shift_view, scale_view, gate_view = (
                self.modulation_view.to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod[:, :3, :]
            ).chunk(3, dim=1)

        # Reform multi view attention, it's mathematical equivalent, mainly for overlap all2all communication.
        if not USE_PARALLEL_VIEW_ATTN:
            input_x = modulate(self.norm_view(x), shift_view, scale_view)
        else:
            input_x = modulate(self.norm_view(original_input_x), shift_view, scale_view)

        # TODO: decouple this part to a separate module
        if get_sp_world_size() > 1:
            if view_mask is not None:
                raise NotImplementedError(
                    "View/Patch masking only supports non-SP mode. "
                    "Set sp_size=1 or disable masking."
                )
            q = self.view_attn.norm_q(self.view_attn.q(input_x))
            k = self.view_attn.norm_k(self.view_attn.k(input_x))
            val = self.view_attn.v(input_x)
            num_heads = self.num_heads

            # Reshape to [B, S_local, H, D_head]
            q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
            k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
            val = rearrange(val, "b s (n d) -> b s n d", n=num_heads)

            # All-to-all: sequence sharding -> head sharding
            # [B, S_local, H, D_head] -> [B, S, H/sp, D_head]
            q = sp_all_to_all_4d(q)
            k = sp_all_to_all_4d(k)
            val = sp_all_to_all_4d(val)

            q = rearrange(
                q, "(b v) (f h w) n d -> (b f) (v h w) n d", v=v, f=f, h=h, w=w
            )
            k = rearrange(
                k, "(b v) (f h w) n d -> (b f) (v h w) n d", v=v, f=f, h=h, w=w
            )
            val = rearrange(
                val, "(b v) (f h w) n d -> (b f) (v h w) n d", v=v, f=f, h=h, w=w
            )

            # Apply RoPE using xcompute kernel (q, k stay [B, S, N, D])
            view_cos, view_sin = view_freqs
            # Expand cos/sin to match batch size (xcompute kernel doesn't broadcast on batch dim)
            B_view = q.shape[0]
            if view_cos.shape[0] != B_view:
                view_cos = view_cos.expand(B_view, -1, -1).contiguous()
                view_sin = view_sin.expand(B_view, -1, -1).contiguous()
            _assert_rope_freqs_fp32(view_cos, view_sin)
            # RoPE in the native interleaved convention -- no layout round-trip.
            q, k = rope(q, k, view_cos, view_sin, interleave=True)

            # x = flash_attention(q, k, val, num_heads=h_local)
            attn_out = flash_attn.flash_attn_func(q, k, val, deterministic=True)

            attn_out = rearrange(
                attn_out, "(b f) (v h w) n d -> (b v) (f h w) n d", v=v, f=f, h=h, w=w
            )

            # All-to-all backward: head sharding -> sequence sharding
            # [B, S, H/sp, D_head] -> [B, S_local, H, D_head]
            attn_out = sp_all_gather_4d(attn_out)

            # Reshape back to [B, S_local, D]
            attn_out = rearrange(attn_out, "b s n d -> b s (n d)")
            attn_out = self.view_attn.o(attn_out)
            if has_seq:
                # Wan 2.2: gate_view is (1, S_full, dim) per-view layout, but
                # attn_out is (v, S_local, dim) after SP sharding. Slice gate_view
                # to the local sequence chunk to match.
                gate_view_local = _sp_local_seq_chunk(gate_view)
                multi_view_output_attn = gate_view_local * self.view_projector(attn_out)
            else:
                # Wan 2.1: gate_view is (1, 1, dim), broadcasts freely.
                multi_view_output_attn = gate_view * self.view_projector(attn_out)
        else:
            input_x = rearrange(
                input_x, "(b v) (f h w) d -> (b f) (v h w) d", v=v, f=f, h=h, w=w
            )
            if view_mask is not None:
                view_mask = (
                    view_mask[:, None, :, :]
                    .repeat(1, f, 1, 1)
                    .flatten(0, 1)[:, None, :, :]
                )
            attn_out = self.view_projector(
                self.view_attn(input_x, view_freqs, mask=view_mask)
            )
            if has_seq:
                # Wan 2.2: gate_view is per-token in per-view layout (1, f*h*w, dim),
                # but attn_out is in per-frame layout (f, v*h*w, dim).
                # Rearrange back to per-view layout before applying gate.
                attn_out = rearrange(
                    attn_out,
                    "(b f) (v h w) d -> (b v) (f h w) d",
                    v=v,
                    f=f,
                    h=h,
                    w=w,
                )
                multi_view_output_attn = gate_view * attn_out
            else:
                # Wan 2.1: gate_view is (1, 1, dim), broadcasts freely.
                multi_view_output_attn = gate_view * attn_out
                multi_view_output_attn = rearrange(
                    multi_view_output_attn,
                    "(b f) (v h w) d -> (b v) (f h w) d",
                    v=v,
                    f=f,
                    h=h,
                    w=w,
                )

        x = x + multi_view_output_attn

        if hasattr(self, "cross_attn"):
            x = x + self.cross_attn(self.norm3(x), context, img_seq_len=img_seq_len)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(
        self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float
    ):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (
                self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
                + t_mod.unsqueeze(2)
            ).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            shift, scale = (
                self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
            ).chunk(2, dim=1)
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


class WanModel(PackedProjectionCheckpointMixin, torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
        enable_sp: bool = True,  # Sequence Parallelism
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents
        self.enable_sp = enable_sp
        self.num_heads = num_heads

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        # text_dim: UMT5 / T5 outputs are typically 4096; Qwen VL adapters project backbone hidden_size
        # to qwen_proj_out_dim (often 4096) via project_out so context matches this Linear's in_features.
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    has_image_input, dim, num_heads, ffn_dim, eps, enable_sp=enable_sp
                )
                for _ in range(num_layers)
            ]
        )
        self.head = Head(dim, out_dim, patch_size, eps)

        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(
                1280, dim, has_pos_emb=has_image_pos_emb
            )  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(
                in_dim_control_adapter,
                dim,
                kernel_size=patch_size[1:],
                stride=patch_size[1:],
            )
        else:
            self.control_adapter = None

    def patchify(
        self,
        x: torch.Tensor,
        control_camera_latents_input: Optional[torch.Tensor] = None,
    ):
        x = x.to(
            device=self.patch_embedding.weight.device,
            dtype=self.patch_embedding.weight.dtype,
        )
        x = self.patch_embedding(x)
        if (
            self.control_adapter is not None
            and control_camera_latents_input is not None
        ):
            control_camera_latents_input = control_camera_latents_input.to(
                device=self.patch_embedding.weight.device,
                dtype=self.patch_embedding.weight.dtype,
            )
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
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

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        timestep = timestep.to(device=x.device, dtype=torch.float32)
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep, output_dtype=x.dtype)
        )
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))

        # context shape: [B, L, text_dim] -> [B, L, dim]; text_dim must match nn.Linear(text_dim, dim) in_features
        context = self.text_embedding(context)

        img_seq_len = 257
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            img_seq_len = clip_embdding.shape[1]
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x)

        # Build cos/sin freqs for xcompute rope kernel
        (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = self.freqs
        cos_freqs = (
            torch.cat(
                [
                    f_cos[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    h_cos[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    w_cos[:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(1, f * h * w, -1)
            .to(x.device)
        )
        sin_freqs = (
            torch.cat(
                [
                    f_sin[:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    h_sin[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    w_sin[:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(1, f * h * w, -1)
            .to(x.device)
        )
        freqs = (cos_freqs, sin_freqs)

        # ★★★ SP: Sequence Parallelism - shard hidden states ★★★
        original_seq_len = None
        if self.enable_sp and SP_AVAILABLE and get_sp_world_size() > 1:
            x, original_seq_len = sp_shard(x, dim=1)
            # Also shard freqs (RoPE)
            sp_rank = get_sp_rank()
            sp_world_size = get_sp_world_size()
            cos_freqs, sin_freqs = freqs
            seq_len = cos_freqs.shape[1]
            # Pad freqs if needed
            remainder = seq_len % sp_world_size
            if remainder != 0:
                pad_len = sp_world_size - remainder
                cos_freqs = torch.cat(
                    [cos_freqs, cos_freqs[:, -1:].expand(-1, pad_len, -1)], dim=1
                )
                sin_freqs = torch.cat(
                    [sin_freqs, sin_freqs[:, -1:].expand(-1, pad_len, -1)], dim=1
                )
                seq_len = cos_freqs.shape[1]
            chunk_size = seq_len // sp_world_size
            cos_freqs = cos_freqs[
                :, sp_rank * chunk_size : (sp_rank + 1) * chunk_size, :
            ]
            sin_freqs = sin_freqs[
                :, sp_rank * chunk_size : (sp_rank + 1) * chunk_size, :
            ]
            freqs = (cos_freqs, sin_freqs)

        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)

            return custom_forward

        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu(pin_memory=True):
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x,
                            context,
                            t_mod,
                            freqs,
                            img_seq_len,
                            use_reentrant=False,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x,
                        context,
                        t_mod,
                        freqs,
                        img_seq_len,
                        use_reentrant=False,
                    )
            else:
                x = block(x, context, t_mod, freqs, img_seq_len=img_seq_len)

        # ★★★ SP: gather hidden states ★★★
        if (
            self.enable_sp
            and SP_AVAILABLE
            and get_sp_world_size() > 1
            and original_seq_len is not None
        ):
            x = sp_gather(x, original_seq_len, dim=1)

        # RGB output
        rgb_output = self.head(x, t)
        rgb_output = self.unpatchify(rgb_output, (f, h, w))

        return rgb_output

    @staticmethod
    def state_dict_converter():
        return WanModelStateDictConverter()


class WanModelStateDictConverter:
    def __init__(self):
        pass

    def from_diffusers(self, state_dict):
        rename_dict = {
            "blocks.0.attn1.norm_k.weight": "blocks.0.self_attn.norm_k.weight",
            "blocks.0.attn1.norm_q.weight": "blocks.0.self_attn.norm_q.weight",
            "blocks.0.attn1.to_k.bias": "blocks.0.self_attn.k.bias",
            "blocks.0.attn1.to_k.weight": "blocks.0.self_attn.k.weight",
            "blocks.0.attn1.to_out.0.bias": "blocks.0.self_attn.o.bias",
            "blocks.0.attn1.to_out.0.weight": "blocks.0.self_attn.o.weight",
            "blocks.0.attn1.to_q.bias": "blocks.0.self_attn.q.bias",
            "blocks.0.attn1.to_q.weight": "blocks.0.self_attn.q.weight",
            "blocks.0.attn1.to_v.bias": "blocks.0.self_attn.v.bias",
            "blocks.0.attn1.to_v.weight": "blocks.0.self_attn.v.weight",
            "blocks.0.attn2.norm_k.weight": "blocks.0.cross_attn.norm_k.weight",
            "blocks.0.attn2.norm_q.weight": "blocks.0.cross_attn.norm_q.weight",
            "blocks.0.attn2.to_k.bias": "blocks.0.cross_attn.k.bias",
            "blocks.0.attn2.to_k.weight": "blocks.0.cross_attn.k.weight",
            "blocks.0.attn2.to_out.0.bias": "blocks.0.cross_attn.o.bias",
            "blocks.0.attn2.to_out.0.weight": "blocks.0.cross_attn.o.weight",
            "blocks.0.attn2.to_q.bias": "blocks.0.cross_attn.q.bias",
            "blocks.0.attn2.to_q.weight": "blocks.0.cross_attn.q.weight",
            "blocks.0.attn2.to_v.bias": "blocks.0.cross_attn.v.bias",
            "blocks.0.attn2.to_v.weight": "blocks.0.cross_attn.v.weight",
            "blocks.0.ffn.net.0.proj.bias": "blocks.0.ffn.0.bias",
            "blocks.0.ffn.net.0.proj.weight": "blocks.0.ffn.0.weight",
            "blocks.0.ffn.net.2.bias": "blocks.0.ffn.2.bias",
            "blocks.0.ffn.net.2.weight": "blocks.0.ffn.2.weight",
            "blocks.0.norm2.bias": "blocks.0.norm3.bias",
            "blocks.0.norm2.weight": "blocks.0.norm3.weight",
            "blocks.0.scale_shift_table": "blocks.0.modulation",
            "condition_embedder.text_embedder.linear_1.bias": "text_embedding.0.bias",
            "condition_embedder.text_embedder.linear_1.weight": "text_embedding.0.weight",
            "condition_embedder.text_embedder.linear_2.bias": "text_embedding.2.bias",
            "condition_embedder.text_embedder.linear_2.weight": "text_embedding.2.weight",
            "condition_embedder.time_embedder.linear_1.bias": "time_embedding.0.bias",
            "condition_embedder.time_embedder.linear_1.weight": "time_embedding.0.weight",
            "condition_embedder.time_embedder.linear_2.bias": "time_embedding.2.bias",
            "condition_embedder.time_embedder.linear_2.weight": "time_embedding.2.weight",
            "condition_embedder.time_proj.bias": "time_projection.1.bias",
            "condition_embedder.time_proj.weight": "time_projection.1.weight",
            "patch_embedding.bias": "patch_embedding.bias",
            "patch_embedding.weight": "patch_embedding.weight",
            "scale_shift_table": "head.modulation",
            "proj_out.bias": "head.head.bias",
            "proj_out.weight": "head.head.weight",
        }
        state_dict_ = {}
        for name, param in state_dict.items():
            if name in rename_dict:
                state_dict_[rename_dict[name]] = param
            else:
                name_ = ".".join(name.split(".")[:1] + ["0"] + name.split(".")[2:])
                if name_ in rename_dict:
                    name_ = rename_dict[name_]
                    name_ = ".".join(
                        name_.split(".")[:1]
                        + [name.split(".")[1]]
                        + name_.split(".")[2:]
                    )
                    state_dict_[name_] = param
        if hash_state_dict_keys(state_dict) == "cb104773c6c2cb6df4f9529ad5c60d0b":
            config = {
                "model_type": "t2v",
                "patch_size": (1, 2, 2),
                "text_len": 512,
                "in_dim": 16,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "window_size": (-1, -1),
                "qk_norm": True,
                "cross_attn_norm": True,
                "eps": 1e-6,
            }
        else:
            config = {}
        return state_dict_, config

    def from_civitai(self, state_dict):
        state_dict = {
            name: param
            for name, param in state_dict.items()
            if not name.startswith("vace")
        }
        state_dict = {
            name: param
            for name, param in state_dict.items()
            if name.split(".")[0]
            not in [
                "pose_patch_embedding",
                "face_adapter",
                "face_encoder",
                "motion_encoder",
            ]
        }
        if hash_state_dict_keys(state_dict) == "9269f8db9040a9d860eaca435be61814":
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 16,
                "dim": 1536,
                "ffn_dim": 8960,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 12,
                "num_layers": 30,
                "eps": 1e-6,
            }
        elif hash_state_dict_keys(state_dict) == "aafcfd9672c3a2456dc46e1cb6e52c70":
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 16,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
            }
        elif hash_state_dict_keys(state_dict) == "6bfcfb3b342cb286ce886889d519a77e":
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 36,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
            }
        elif hash_state_dict_keys(state_dict) == "6d6ccde6845b95ad9114ab993d917893":
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 36,
                "dim": 1536,
                "ffn_dim": 8960,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 12,
                "num_layers": 30,
                "eps": 1e-6,
            }
        elif hash_state_dict_keys(state_dict) == "349723183fc063b2bfc10bb2835cf677":
            # 1.3B PAI control
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 48,
                "dim": 1536,
                "ffn_dim": 8960,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 12,
                "num_layers": 30,
                "eps": 1e-6,
            }
        elif hash_state_dict_keys(state_dict) == "efa44cddf936c70abd0ea28b6cbe946c":
            # 14B PAI control
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 48,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
            }
        elif hash_state_dict_keys(state_dict) == "3ef3b1f8e1dab83d5b71fd7b617f859f":
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 36,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
                "has_image_pos_emb": True,
            }
        elif hash_state_dict_keys(state_dict) == "70ddad9d3a133785da5ea371aae09504":
            # 1.3B PAI control v1.1
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 48,
                "dim": 1536,
                "ffn_dim": 8960,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 12,
                "num_layers": 30,
                "eps": 1e-6,
                "has_ref_conv": True,
            }
        elif hash_state_dict_keys(state_dict) == "26bde73488a92e64cc20b0a7485b9e5b":
            # 14B PAI control v1.1
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 48,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
                "has_ref_conv": True,
            }
        elif hash_state_dict_keys(state_dict) == "ac6a5aa74f4a0aab6f64eb9a72f19901":
            # 1.3B PAI control-camera v1.1
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 32,
                "dim": 1536,
                "ffn_dim": 8960,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 12,
                "num_layers": 30,
                "eps": 1e-6,
                "has_ref_conv": False,
                "add_control_adapter": True,
                "in_dim_control_adapter": 24,
            }
        elif hash_state_dict_keys(state_dict) == "b61c605c2adbd23124d152ed28e049ae":
            # 14B PAI control-camera v1.1
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 32,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
                "has_ref_conv": False,
                "add_control_adapter": True,
                "in_dim_control_adapter": 24,
            }
        elif hash_state_dict_keys(state_dict) == "1f5ab7703c6fc803fdded85ff040c316":
            # Wan-AI/Wan2.2-TI2V-5B
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 48,
                "dim": 3072,
                "ffn_dim": 14336,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 48,
                "num_heads": 24,
                "num_layers": 30,
                "eps": 1e-6,
                "seperated_timestep": True,
                "require_clip_embedding": False,
                "require_vae_embedding": False,
                "fuse_vae_embedding_in_latents": True,
            }
        elif hash_state_dict_keys(state_dict) == "5b013604280dd715f8457c6ed6d6a626":
            # Wan-AI/Wan2.2-I2V-A14B
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 36,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
                "require_clip_embedding": False,
            }
        elif hash_state_dict_keys(state_dict) == "2267d489f0ceb9f21836532952852ee5":
            # Wan2.2-Fun-A14B-Control
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 52,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
                "has_ref_conv": True,
                "require_clip_embedding": False,
            }
        elif hash_state_dict_keys(state_dict) == "47dbeab5e560db3180adf51dc0232fb1":
            # Wan2.2-Fun-A14B-Control-Camera
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 36,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6,
                "has_ref_conv": False,
                "add_control_adapter": True,
                "in_dim_control_adapter": 24,
                "require_clip_embedding": False,
            }
        else:
            config = {}
        return state_dict, config


# ═══════════════════════════════════════════════════════════════════════════
# Segment-Isolated DiT forward for Variable-Length Multi-Segment Video Training.
# (Merged into this module — the seg-isolated forward lives alongside WanModel.)
# ═══════════════════════════════════════════════════════════════════════════
#
# Adapted to this module's architecture (xcompute RoPE, cos/sin freq format,
# Sequence Parallelism awareness).
#
# The seg-isolated forward is a **free function** ``seg_wan_forward(model, ...)``
# that operates on an ordinary ``WanModel`` instance — there is no subclass and no
# ``__class__`` swap. ``model_fn_wan_video`` calls it directly when a batch carries
# ``segment_latent_boundaries``; otherwise it delegates to
# ``WanModel.forward(model, ...)``. The equivalence/leakage tests likewise build a
# plain ``WanModel`` and call ``seg_wan_forward(model, ...)`` directly.
#
# Because the seg path adds no new parameters, pretrained Wan checkpoints load
# unchanged (``seg_state_dict_converter`` == ``WanModel.state_dict_converter``).
#
# Core mechanism
# --------------
# - Self-attention:   flash_attn_varlen_func — each segment is a separate "batch
#                     entry" in the packed sequence, completely blocking cross-segment
#                     information flow.
# - Cross-attention:  flash_attn_varlen_func — each segment's video tokens attend
#                     exclusively to that segment's own CLIP + text conditioning.
# - Multi-view attn:  Unchanged.  Operates per-frame across views; frames belong to
#                     exactly one segment, so no cross-segment leakage.
# - RoPE:             Temporal positions restart at each segment boundary.
#                     Spatial positions (h, w) are global and unchanged.
#
# Example
# -------
#     Segments:  seg0 = latent frames [0,3)   seg1 = latent frames [3,8)
#     h=11, w=14  →  seg0 tokens = 3*11*14 = 462,  seg1 tokens = 5*11*14 = 770
#     With V=3 views:
#         cu_seqlens_self = [0, 462, 1232, 1694, 2464, 2926, 3696]
#         (6 independent attention groups, one per view × segment)
#
# ``WanModel``, ``sinusoidal_embedding_1d``, ``WanModelStateDictConverter`` are
# defined above in this module; the varlen attention primitives
# (``build_cu_seqlens``, ``_varlen_self_attn``, ``_varlen_cross_attn``) are
# imported from attention.py near the top of this file.


# ═══════════════════════════════════════════════════════════════════════
# Segment-aware RoPE utilities
# (varlen attention primitives + build_cu_seqlens live in attention.py)
# ═══════════════════════════════════════════════════════════════════════


def build_segment_rope_cossin(
    freqs_cis_3d: Tuple,
    segment_latent_boundaries: List[Tuple[int, int]],
    f: int,
    h: int,
    w: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build 3-D RoPE frequencies (cos/sin format) with per-segment temporal reset.

    Temporal positions restart from 0 at each segment boundary while
    spatial (h, w) positions remain global.

    Returns (cos_freqs, sin_freqs) each of shape ``[1, f*h*w, freq_dim]``.
    """
    f_positions: List[int] = []
    for seg_start, seg_end in segment_latent_boundaries:
        f_positions.extend(range(seg_end - seg_start))
    f_idx = torch.tensor(f_positions, device=device)

    (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = freqs_cis_3d
    if f_idx.numel() != f:
        raise ValueError(
            f"[seg] build_segment_rope f_idx len {f_idx.numel()} != f {f} "
            "(boundaries sum != patchified frames); "
            f"boundaries={segment_latent_boundaries}"
        )
    if f_idx.numel() and int(f_idx.max()) >= f_cos.shape[0]:
        raise ValueError(
            f"[seg] build_segment_rope f_idx OOB: max={int(f_idx.max())} >= "
            f"f_cos len {f_cos.shape[0]}; boundaries={segment_latent_boundaries}"
        )

    cos_freqs = torch.cat(
        [
            f_cos.to(device)[f_idx].view(f, 1, 1, -1).expand(f, h, w, -1),
            h_cos.to(device)[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            w_cos.to(device)[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(1, f * h * w, -1)

    sin_freqs = torch.cat(
        [
            f_sin.to(device)[f_idx].view(f, 1, 1, -1).expand(f, h, w, -1),
            h_sin.to(device)[:h].view(1, h, 1, -1).expand(f, h, w, -1),
            w_sin.to(device)[:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        dim=-1,
    ).reshape(1, f * h * w, -1)

    return cos_freqs, sin_freqs


# ───────────────────────────────────────────────────────────────────
# Block-level forward with segment isolation
# ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False)
class SegAttnContext:
    """Per-forward segment attention metadata, built once in ``seg_wan_forward``
    and passed to every block (replaces a 16-arg parameter clump)."""

    cu_self: torch.Tensor
    max_self: int
    packed_text: torch.Tensor
    packed_clip: Optional[torch.Tensor]
    cu_cross_q: torch.Tensor
    cu_k_text: torch.Tensor
    cu_k_clip: Optional[torch.Tensor]
    max_cross_q: int
    max_k_text: int
    max_k_clip: Optional[int]
    view_freqs: Optional[Tuple[torch.Tensor, torch.Tensor]]
    v: int
    f: int
    h: int
    w: int
    img_seq_len: int


@dataclass(frozen=True, eq=False)
class SegSpContext:
    """Ulysses sequence-parallel context for the seg block forward.

    ``x``/``t_mod`` arrive sequence-sharded to ``local_real`` real tokens (of a
    ``seq_real`` full sequence); ``cu_q_local``/``max_q_local`` are the global
    per-segment groups intersected with this rank's token window.
    """

    seq_real: int
    local_real: int
    cu_q_local: torch.Tensor
    max_q_local: int


def seg_block_forward(
    block: nn.Module,
    x: torch.Tensor,
    t_mod: torch.Tensor,
    freqs: Tuple[torch.Tensor, torch.Tensor],
    seg: SegAttnContext,
    sp: Optional[SegSpContext] = None,
) -> torch.Tensor:
    """Run a DiTBlock with segment-isolated self- and cross-attention.

    Modulation and residual accumulation are computed in fp32 to prevent
    bf16 overflow over many layers, then cast back for attention kernels.

    When ``sp`` is set (Ulysses SP), ``x``/``t_mod`` arrive sequence-sharded:
    self/view attention a2a to the full sequence, cross-attn runs local-q
    against the full packed kv with the rank-local ``cu_q_local``.
    """
    orig_dtype = x.dtype
    orig = x

    # t_mod shape dispatch (mirrors DiTBlock.forward):
    #   [1, 6, dim]        — single shared timestep (default, broadcasts over tokens)
    #   [1, seq, 6, dim]   — per-token, per-segment timestep diversification
    # The 4-D path is reached only when seg_wan_forward was given an explicit
    # per-segment timestep vector. shift/scale/gate end up [1, seq, dim] and
    # broadcast over the BV (multi-view) batch dim — same as the 3-D path's
    # [1, 1, dim].
    _has_seq = t_mod.dim() == 4
    if _has_seq:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.modulation.float().unsqueeze(1) + t_mod.float()
        ).chunk(6, dim=2)
        shift_msa = shift_msa.squeeze(2)
        scale_msa = scale_msa.squeeze(2)
        gate_msa = gate_msa.squeeze(2)
        shift_mlp = shift_mlp.squeeze(2)
        scale_mlp = scale_mlp.squeeze(2)
        gate_mlp = gate_mlp.squeeze(2)
    else:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.modulation.float() + t_mod.float()
        ).chunk(6, dim=1)

    # ── 1. Segment-isolated self-attention ──
    inp = (block.norm1(x.float()) * (1 + scale_msa) + shift_msa).to(orig_dtype)
    if sp is not None:
        sa_out = _varlen_self_attn_sp(
            block.self_attn, inp, freqs, seg.cu_self, seg.max_self, sp.seq_real
        )
    else:
        sa_out = _varlen_self_attn(
            block.self_attn, inp, freqs, seg.cu_self, seg.max_self
        )
    x = (x.float() + gate_msa * sa_out.float()).to(orig_dtype)

    # ── 2. Multi-view attention (per-frame, naturally segment-local) ──
    # 2604 decides multi-view by the presence of view_attn modules on the
    # block (no enable_multi_view flag; see wan_dit.DiTBlock.forward).
    if hasattr(block, "view_attn"):
        if _has_seq:
            sv, ss, sg = (
                block.modulation_view.float().unsqueeze(1) + t_mod.float()[:, :, :3, :]
            ).chunk(3, dim=2)
            sv = sv.squeeze(2)
            ss = ss.squeeze(2)
            sg = sg.squeeze(2)
        else:
            sv, ss, sg = (
                block.modulation_view.float() + t_mod.float()[:, :3, :]
            ).chunk(3, dim=1)
        view_input = x if not USE_PARALLEL_VIEW_ATTN else orig
        inp = (block.norm_view(view_input.float()) * (1 + ss) + sv).to(orig_dtype)
        if sp is not None:
            # Reach into view_attn submodules (like _varlen_self_attn does) so
            # the module-level SelfAttention SP branch cannot double-shard.
            va = block.view_projector(
                _seg_view_attn_sp(
                    block.view_attn,
                    inp,
                    seg.view_freqs,
                    seg.v,
                    seg.f,
                    seg.h,
                    seg.w,
                    sp.seq_real,
                )
            )
        else:
            inp = rearrange(
                inp,
                "(b v) (f h w) d -> (b f) (v h w) d",
                v=seg.v,
                f=seg.f,
                h=seg.h,
                w=seg.w,
            )
            va = block.view_projector(block.view_attn(inp, seg.view_freqs))
            va = rearrange(
                va,
                "(b f) (v h w) d -> (b v) (f h w) d",
                v=seg.v,
                f=seg.f,
                h=seg.h,
                w=seg.w,
            )
        x = (x.float() + sg * va.float()).to(orig_dtype)

    # ── 3. Segment-isolated cross-attention ──
    if sp is not None:
        # Local-q cross-attention: no a2a needed — each rank's tokens attend
        # to the full (replicated) packed text/CLIP kv, with the global cu_q
        # intersected to this rank's token window (cu_q_local). Only the last
        # rank can carry sp padding rows; slice them off and zero-fill after.
        _lr = sp.local_real
        _s_loc = x.shape[1]
        if _lr > 0:
            ca_out = _varlen_cross_attn(
                block.cross_attn,
                block.norm3(x[:, :_lr]),
                seg.packed_text,
                seg.packed_clip,
                sp.cu_q_local,
                seg.cu_k_text,
                seg.cu_k_clip,
                sp.max_q_local,
                seg.max_k_text,
                seg.max_k_clip,
            )
        else:
            ca_out = x.new_zeros(x.shape[0], 0, x.shape[2])
        if ca_out.shape[1] < _s_loc:
            ca_out = torch.cat(
                [
                    ca_out,
                    ca_out.new_zeros(x.shape[0], _s_loc - ca_out.shape[1], x.shape[2]),
                ],
                dim=1,
            )
    else:
        ca_out = _varlen_cross_attn(
            block.cross_attn,
            block.norm3(x),
            seg.packed_text,
            seg.packed_clip,
            seg.cu_cross_q,
            seg.cu_k_text,
            seg.cu_k_clip,
            seg.max_cross_q,
            seg.max_k_text,
            seg.max_k_clip,
        )
    x = (x.float() + ca_out.float()).to(orig_dtype)

    # ── 4. FFN ──
    inp = (block.norm2(x.float()) * (1 + scale_mlp) + shift_mlp).to(orig_dtype)
    ffn_out = block.ffn(inp)
    x = (x.float() + gate_mlp * ffn_out.float()).to(orig_dtype)
    return x


# ═══════════════════════════════════════════════════════════════════════
# Segment-isolated forward (free functions)
# ═══════════════════════════════════════════════════════════════════════
#
# ``seg_wan_forward`` is a plain function operating on an ordinary
# ``WanModel`` instance — there is NO subclass involved. ``model_fn_wan_video``
# dispatches to it directly when the batch carries ``segment_latent_boundaries``;
# otherwise it calls ``WanModel`` as usual. The equivalence/leakage tests build a
# plain ``WanModel`` and call ``seg_wan_forward(model, ...)`` directly.


def _reset_seg_block_forwards(model: "WanModel") -> None:
    """Drop any prior monkey-patched ``forward`` from the underlying
    DiTBlocks so that the next dispatch (segment-mode or not) starts
    from the original class method.

    Why per-call reset is required:
    - In segment mode we replace ``inner.forward`` with a closure that
      captures per-call segment context and uses the 4-arg signature
      ``(self, x, t_mod, cos, sin)``.
    - The patches must persist through gradient-checkpointing recompute
      (which re-invokes ``block(...)`` during backward), so we cannot
      simply restore in a ``finally`` block at the end of forward.
    - But the patches must be cleared before any *subsequent* call,
      because:
        (a) the no-segment fallback runs ``WanModel.forward(model, ...)``,
            where ``WanModel.forward`` calls ``block(x, context, t_mod,
            freqs, view_freqs, v, f, h, w, img_seq_len=...)`` — the original
            9-arg signature — which would crash against the patched
            4-arg forward.
        (b) a subsequent segment forward needs to capture its OWN
            context, not the previous call's stale closure.
    - Clearing the instance attribute ``__dict__["forward"]`` cleanly
      re-exposes the class method ``DiTBlock.forward``.
    """
    for block in model.blocks:
        inner = getattr(block, "_fsdp_wrapped_module", block)
        inner.__dict__.pop("forward", None)


def _make_seg_block_forward(seg: SegAttnContext, sp: Optional[SegSpContext] = None):
    """Build the per-call DiTBlock.forward closure used in segment mode.

    Returns an *unbound* function ``(self, x, t_mod, cos, sin)`` capturing the
    per-call segment context (``seg``) + optional SP context (``sp``) and
    dispatching to ``seg_block_forward``. The caller binds it onto each block via
    ``types.MethodType`` so the block's own ``self`` is supplied.
    """

    def _seg_forward(self, x, *args, **kwargs):
        # The seg monkey-patch is left in place after the training forward (so GC
        # recompute sees the same forward). Inference/validation re-invokes the
        # block via ``model_fn_wan_video`` with the FULL DiTBlock signature
        # ``(x, context, t_mod, freqs, view_freqs, v, f, h, w, img_seq_len=...)``,
        # which this seg closure (training signature ``(x, t_mod, cos, sin)``)
        # cannot accept. Dispatch by signature: route inference calls to the
        # original (non-seg) ``DiTBlock.forward`` — a validation sample does not
        # need per-segment isolation. Instance-level patch leaves the class
        # ``forward`` untouched, so ``type(self).forward`` is the original.
        if "img_seq_len" in kwargs or len(args) >= 5:
            return type(self).forward(self, x, *args, **kwargs)
        t_mod, cos, sin = args
        return seg_block_forward(self, x, t_mod, (cos, sin), seg, sp)

    return _seg_forward


def seg_wan_forward(
    model: "WanModel",
    x: torch.Tensor,
    timestep: torch.Tensor,
    context: Optional[torch.Tensor] = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    num_views: int = 1,
    return_block_features: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    # ── segment args ──
    segment_latent_boundaries: Optional[List[Tuple[int, int]]] = None,
    clip_per_segment: Optional[List[torch.Tensor]] = None,
    text_per_segment: Optional[List[torch.Tensor]] = None,
    # Per-segment diffusion timestep (opt-in). 1-D tensor of length
    # num_segs. When provided (and multi-segment) the time embedding /
    # adaLN modulation become per-token so each segment's frames are
    # conditioned on their own sigma. None → single shared timestep.
    video_timestep_per_segment: Optional[torch.Tensor] = None,
    # Multi-view RoPE: per-sample view positions [B, V]. Built the 2604 way
    # (f_cos indexed by view_ids), so the seg arm's view attention matches
    # the 2604 baseline exactly.
    view_ids: Optional[torch.Tensor] = None,
    **kwargs,
):
    """Segment-isolated WanModel forward (free function).

    ``model`` is an ordinary ``WanModel`` instance (no subclass required).
    Routes through per-segment block-diagonal attention when
    ``segment_latent_boundaries`` is provided; otherwise delegates to
    ``WanModel.forward(model, ...)``.

    New segment args (all optional — omit for standard behaviour):
        segment_latent_boundaries:  List[(start, end)] in **latent-frame** space.
        clip_per_segment:           List[Tensor(V, 257, 1280)] per segment.
        text_per_segment:           List[Tensor(1, L_i, text_dim)] per segment.
    """
    # Reset patches from any prior call before deciding which path to take.
    # Must run BEFORE the no-segment fallback so WanModel.forward() reaches
    # the unmodified DiTBlock.forward.
    _reset_seg_block_forwards(model)

    # ── fallback: no segments → parent forward ──
    if segment_latent_boundaries is None:
        return WanModel.forward(
            model,
            x,
            timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            num_views=num_views,
            return_block_features=return_block_features,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **kwargs,
        )

    # flash_attn varlen is preferred but optional: _sdpa_varlen provides a
    # mathematically-identical SDPA block-diagonal fallback (see top of
    # file) so seg-isolated attention runs on any torch (e.g. the torch
    # 2.10 env where flash_attn isn't built).

    device = x.device
    v = num_views
    BV = x.shape[0]
    if v < 1 or BV != v:
        raise ValueError(
            "Segment-isolated attention currently supports one model sample; "
            f"got flattened batch {BV} with num_views={v}"
        )
    B = 1
    num_segs = len(segment_latent_boundaries)
    dtype = next(model.parameters()).dtype

    # Per-segment diffusion timestep is active only with an explicit
    # per-segment vector AND a genuinely multi-segment batch.
    _per_seg_video_ts = (
        video_timestep_per_segment is not None
        and torch.is_tensor(video_timestep_per_segment)
        and video_timestep_per_segment.numel() == num_segs
        and num_segs > 1
    )

    # ═══════ 1. Time embedding ═══════
    # I2V first-frame conditioning (Wan2.2-TI2V-5B: seperated_timestep +
    # fuse_vae_embedding_in_latents). Each segment's FIRST latent frame is the
    # clean observed anchor and must be embedded at timestep 0 — exactly what the
    # baseline model_fn (seperated_timestep) and deployment inference
    # (_clamp_condition_latents keeps that frame clean) do. Without it the packed
    # DiT treats the observation frame as fully-noised → train/infer mismatch +
    # elevated video_loss. Gated on the model's own flags, so non-TI2V backbones
    # and the equivalence tests (seperated_timestep=False) are byte-for-byte
    # unchanged. training_loss restores every segment's first latent to its clean
    # VAE value after noising and excludes that observation frame from video loss;
    # deployment inference mirrors this by clamping it after each scheduler step.
    _i2v_cond = bool(
        getattr(model, "seperated_timestep", False)
        and getattr(model, "fuse_vae_embedding_in_latents", False)
    )
    _t0 = _t0_mod = None
    if _i2v_cond:
        _sin0 = sinusoidal_embedding_1d(
            model.freq_dim, torch.zeros(1, device=device, dtype=dtype)
        ).to(dtype=dtype)
        _t0 = model.time_embedding(_sin0)  # [1, dim]
        _t0_mod = model.time_projection(_t0).unflatten(1, (6, model.dim))  # [1,6,dim]

    if _per_seg_video_ts:
        # One t / t_mod per segment now; expanded to per-token after
        # patchify (the token count needs f, h, w). t / t_mod stay None
        # until then so any accidental early use fails loudly.
        _ts_seg = video_timestep_per_segment.to(device=device, dtype=torch.float32)
        _sin_t_seg = sinusoidal_embedding_1d(model.freq_dim, _ts_seg).to(dtype=dtype)
        t_per_seg = model.time_embedding(_sin_t_seg)  # [num_segs, dim]
        t_mod_per_seg = model.time_projection(t_per_seg).unflatten(
            1, (6, model.dim)
        )  # [num_segs, 6, dim]
        t = None
        t_mod = None
    else:
        sin_t = sinusoidal_embedding_1d(model.freq_dim, timestep).to(dtype=dtype)
        t = model.time_embedding(sin_t)
        t_mod = model.time_projection(t).unflatten(1, (6, model.dim))

    # ═══════ 2. Patchify (concat y for I2V) ═══════
    img_seq_len = 257
    if model.has_image_input and y is not None:
        x = torch.cat([x, y], dim=1)
    x = model.patchify(x)
    f, h, w = x.shape[2], x.shape[3], x.shape[4]
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

    # Expand per-segment t / t_mod to per-token tensors now that the
    # patchified grid (f, h, w) is known. Token order is (f h w) flattened
    # and segment_latent_boundaries partition the f axis contiguously, so
    # segment s occupies tokens [start*h*w, end*h*w). Result:
    #   t_mod : [1, f*h*w, 6, dim]   (4-D → seg_block_forward per-token adaLN)
    #   t     : [1, f*h*w, dim]      (3-D → Head per-token modulation)
    # Both broadcast over the BV (multi-view) batch dimension.
    if _i2v_cond:
        # Per-token t / t_mod where each segment's FIRST latent frame is embedded
        # at timestep 0 (the clean image anchor) and the remaining frames at the
        # segment's own t (PSVT) or the single global t. Frames are contiguous in
        # the (f h w) token order, so segment s's frame k occupies the token block
        # [(s_start+k)*hw, (s_start+k+1)*hw).
        _hw = h * w
        _tmod_parts: List[torch.Tensor] = []
        _t_parts: List[torch.Tensor] = []
        for _si, (_s, _e) in enumerate(segment_latent_boundaries):
            _nf = _e - _s
            if _nf <= 0:
                continue
            if _per_seg_video_ts:
                _seg_tmod = t_mod_per_seg[_si]  # [6, dim]
                _seg_t = t_per_seg[_si]  # [dim]
            else:
                _seg_tmod = t_mod[0]  # [6, dim]
                _seg_t = t[0]  # [dim]
            _fr_tmod = _seg_tmod.unsqueeze(0).expand(_nf, -1, -1).clone()  # [nf,6,dim]
            _fr_t = _seg_t.unsqueeze(0).expand(_nf, -1).clone()  # [nf, dim]
            _fr_tmod[0] = _t0_mod[0]  # first (observed) frame → timestep 0
            _fr_t[0] = _t0[0]
            _tmod_parts.append(_fr_tmod.repeat_interleave(_hw, dim=0))  # [nf*hw,6,dim]
            _t_parts.append(_fr_t.repeat_interleave(_hw, dim=0))  # [nf*hw, dim]
        t_mod = torch.cat(_tmod_parts, dim=0).unsqueeze(0).contiguous()
        t = torch.cat(_t_parts, dim=0).unsqueeze(0).contiguous()
    elif _per_seg_video_ts:
        _hw = h * w
        _tmod_parts: List[torch.Tensor] = []
        _t_parts: List[torch.Tensor] = []
        for _si, (_s, _e) in enumerate(segment_latent_boundaries):
            _ntok = (_e - _s) * _hw
            if _ntok <= 0:
                continue
            _tmod_parts.append(t_mod_per_seg[_si].unsqueeze(0).expand(_ntok, -1, -1))
            _t_parts.append(t_per_seg[_si].unsqueeze(0).expand(_ntok, -1))
        t_mod = torch.cat(_tmod_parts, dim=0).unsqueeze(0).contiguous()
        t = torch.cat(_t_parts, dim=0).unsqueeze(0).contiguous()

    # ═══════ 3. Per-segment RoPE (cos/sin format) ═══════
    freqs = build_segment_rope_cossin(
        model.freqs,
        segment_latent_boundaries,
        f,
        h,
        w,
        device,
    )

    # Build view_freqs for multi-view attention — matches 2604's
    # model_fn_wan_video (f_cos indexed by view_ids, not a separate
    # model.view_freqs). Multi-view is active iff the blocks carry view_attn.
    view_freqs = None
    _multi_view = hasattr(model.blocks[0], "view_attn")
    if _multi_view and view_ids is not None:
        (f_cos, f_sin), (h_cos, h_sin), (w_cos, w_sin) = model.freqs
        view_positions = view_ids.to(f_cos.device, dtype=torch.long)
        b = B  # B == 1 validated above
        if tuple(view_positions.shape) != (b, v):
            view_positions = view_positions.reshape(b, v)
        if int(view_positions.max()) >= f_cos.shape[0]:
            raise ValueError(
                f"[seg] view_positions OOB: max={int(view_positions.max())} "
                f">= f_cos len {f_cos.shape[0]}; view_ids={view_positions.tolist()}"
            )
        f_cos_view = f_cos[view_positions]  # [b, v, d]
        f_sin_view = f_sin[view_positions]
        view_cos = (
            torch.cat(
                [
                    f_cos_view.view(b, v, 1, 1, -1).expand(b, v, h, w, -1),
                    h_cos[:h].view(1, 1, h, 1, -1).expand(b, v, h, w, -1),
                    w_cos[:w].view(1, 1, 1, w, -1).expand(b, v, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(b, v * h * w, -1)
            .repeat_interleave(f, dim=0)
            .to(device)
        )
        view_sin = (
            torch.cat(
                [
                    f_sin_view.view(b, v, 1, 1, -1).expand(b, v, h, w, -1),
                    h_sin[:h].view(1, 1, h, 1, -1).expand(b, v, h, w, -1),
                    w_sin[:w].view(1, 1, 1, w, -1).expand(b, v, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(b, v * h * w, -1)
            .repeat_interleave(f, dim=0)
            .to(device)
        )
        view_freqs = (view_cos, view_sin)

    # ═══════ 4. cu_seqlens for self-attention ═══════
    seg_hw = [(end - start) * h * w for start, end in segment_latent_boundaries]
    cu_self, max_self = build_cu_seqlens(seg_hw, BV, device)
    # Per-view token intervals of each segment (identical for every view row);
    # used to intersect the global groups with an SP rank's token window.
    _seg_tok_bounds: List[Tuple[int, int]] = []
    _off = 0
    for _sl in seg_hw:
        _seg_tok_bounds.append((_off, _off + _sl))
        _off += _sl

    # ═══════ 5. Embed & pack per-segment context ═══════
    emb_texts = [
        model.text_embedding(st.squeeze(0).to(dtype=dtype, device=device))
        for st in text_per_segment
    ]
    text_lens = [et.shape[0] for et in emb_texts]
    packed_text = torch.cat(
        [et for _ in range(BV) for et in emb_texts],
        dim=0,
    )
    cu_k_text, max_k_text = build_cu_seqlens(text_lens, BV, device)

    packed_clip: Optional[torch.Tensor] = None
    cu_k_clip: Optional[torch.Tensor] = None
    max_k_clip: Optional[int] = None
    if model.has_image_input and clip_per_segment is not None:
        emb_clips = [
            model.img_emb(sc.to(dtype=dtype, device=device)) for sc in clip_per_segment
        ]
        img_seq_len = emb_clips[0].shape[1] if emb_clips else 257
        clip_parts: List[torch.Tensor] = []
        for vi in range(BV):
            for si in range(num_segs):
                clip_parts.append(emb_clips[si][vi % v])
        packed_clip = torch.cat(clip_parts, dim=0)
        cu_k_clip, max_k_clip = build_cu_seqlens(
            [img_seq_len] * num_segs,
            BV,
            device,
        )

    cu_cross_q, max_cross_q = cu_self, max_self

    # ═══════ 5b. Sequence parallelism (Ulysses) over the packed sequence ═══════
    # Shard x + per-token t_mod with the DIFFERENTIABLE sp_shard, gather back
    # before the head. Only pipe.dit.blocks.* end up SP-partial; every other
    # producer keeps full grads on each rank (sp_shard backward all-gathers,
    # sp_sum_grad covers replicated kv / broadcast t_mod) — the trainer's
    # sp_sharded_param_prefixes contract.
    sp = None
    if get_sp_world_size() > 1:
        _n_heads = model.blocks[0].self_attn.num_heads
        if _n_heads % get_sp_world_size() != 0:
            raise ValueError(
                f"seg+SP requires num_heads ({_n_heads}) divisible by "
                f"sp_size ({get_sp_world_size()}) for the Ulysses all-to-all"
            )
        seq_real = x.shape[1]
        x, _ = sp_shard(x)
        # 4-D per-token t_mod shards like x; 3-D broadcast t_mod + replicated kv
        # go through sp_sum_grad (see contract above).
        if t_mod is not None:
            if t_mod.dim() == 4:
                t_mod, _ = sp_shard(t_mod)
            else:
                t_mod = sp_sum_grad(t_mod)
        packed_text = sp_sum_grad(packed_text)
        if packed_clip is not None:
            packed_clip = sp_sum_grad(packed_clip)
        _chunk = x.shape[1]
        _start = get_sp_rank() * _chunk
        local_real = min(max(seq_real - _start, 0), _chunk)
        _local_lens = [
            max(0, min(_e, _start + local_real) - max(_s, _start))
            for (_s, _e) in _seg_tok_bounds
        ]
        cu_q_local, _ = build_cu_seqlens(_local_lens, BV, device)
        sp = SegSpContext(
            seq_real=seq_real,
            local_real=local_real,
            cu_q_local=cu_q_local,
            max_q_local=max(max(_local_lens), 1),
        )

    # ═══════ 6. Block loop ═══════
    block_features = [] if return_block_features else None

    # NOTE: We must route the per-block forward through ``block.__call__``
    # so that FSDP's pre-forward hook fires (all-gather + bf16 cast under
    # MixedPrecision). Reaching into ``block.norm3`` / ``block.self_attn``
    # directly bypasses FSDP entirely and would expose sharded fp32 master
    # weights — yielding both dtype mismatches and silently incorrect math.
    #
    # We monkey-patch the underlying DiTBlock's ``forward`` to a closure
    # that captures the per-call segment context and dispatches to
    # ``seg_block_forward``. The patch is left in place so that gradient
    # checkpointing recompute (which re-invokes ``block(...)`` during
    # backward) sees the same forward; each new dit forward re-patches.
    cos_f, sin_f = freqs

    # Bundle the ~16 per-forward attention fields (identical for every block)
    # into one typed context, built after the SP block so packed_text/packed_clip
    # reflect their sp_sum_grad wrapping.
    seg = SegAttnContext(
        cu_self=cu_self,
        max_self=max_self,
        packed_text=packed_text,
        packed_clip=packed_clip,
        cu_cross_q=cu_cross_q,
        cu_k_text=cu_k_text,
        cu_k_clip=cu_k_clip,
        max_cross_q=max_cross_q,
        max_k_text=max_k_text,
        max_k_clip=max_k_clip,
        view_freqs=view_freqs,
        v=v,
        f=f,
        h=h,
        w=w,
        img_seq_len=img_seq_len,
    )

    for block in model.blocks:
        # If the block is FSDP-wrapped, the original DiTBlock lives at
        # ``_fsdp_wrapped_module``. Patch the inner module's forward so
        # that FSDP.__call__ → unsharded+bf16 params → patched forward.
        inner = getattr(block, "_fsdp_wrapped_module", block)
        seg_forward_unbound = _make_seg_block_forward(seg, sp)
        inner.forward = types.MethodType(seg_forward_unbound, inner)

        if model.training and use_gradient_checkpointing:
            if use_gradient_checkpointing_offload:
                with torch.autograd.graph.save_on_cpu():
                    x = torch.utils.checkpoint.checkpoint(
                        block,
                        x,
                        t_mod,
                        cos_f,
                        sin_f,
                        use_reentrant=False,
                    )
            else:
                x = torch.utils.checkpoint.checkpoint(
                    block,
                    x,
                    t_mod,
                    cos_f,
                    sin_f,
                    use_reentrant=False,
                )
        else:
            x = block(x, t_mod, cos_f, sin_f)

        if return_block_features:
            # Features feed the (non-SP) action transformer: gather the full
            # sequence per block — same as model_fn's dense-path per-block gather.
            _xf = sp_gather(x, sp.seq_real) if sp is not None else x
            block_features.append(
                rearrange(_xf, "b (f h w) c -> b f h w c", f=f, h=h, w=w)
            )

    # ═══════ 7. Head ═══════
    if sp is not None:
        # Head + unpatchify (and the loss) run on the gathered full sequence,
        # identically on every SP rank — mirroring the dense path.
        x = sp_gather(x, sp.seq_real)
    rgb = model.head(x, t)
    rgb = model.unpatchify(rgb, (f, h, w))

    # Inference calls should not leave per-call segment closures installed on
    # the blocks; otherwise the next call can reuse stale cu_seqlens/context.
    # Keep the old behavior only for train+GC, where backward recompute still
    # needs the patched block forward after this function returns.
    if not (model.training and use_gradient_checkpointing):
        _reset_seg_block_forwards(model)

    if return_block_features:
        return {"rgb_output": rgb, "block_features": block_features}
    return rgb


def seg_state_dict_converter():
    """Checkpoint key compatibility for the segment-isolated DiT.

    Identical to ``WanModel.state_dict_converter()`` — the seg path adds no
    new parameters — so pretrained Wan checkpoints load unchanged.
    """
    return WanModelStateDictConverter()
