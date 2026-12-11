import os
import logging
import torch.nn as nn
import torch
from collections import OrderedDict
import torch.nn.functional as F
from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel,
    Qwen2_5_VLVisionBlock,
    Qwen2_5_VLPatchMerger,
)
import flash_attn_2_cuda as flash_attn_gpu
from typing import Optional, Tuple
from wall_x.model.core.ops import rope, rmsnorm

logger = logging.getLogger(__name__)


class LinearWithPreTranspose(nn.Linear):
    """nn.Linear that caches weight.t() to avoid repeated aten::t dispatch in forward.
    Cached lazily on first forward (after dtype conversions) and invalidated on dtype change.
    _c_weight/_c_bias are stored directly in __dict__ via object.__setattr__ so that
    the weight_t property and callers never trigger nn.Module.__getattr__.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._weight_t = None
        # Bypass nn.Module.__setattr__ so these land in __dict__, not _parameters.
        # They are plain references — the underlying Parameter objects are still
        # registered in _parameters for state_dict / optimizer purposes.
        object.__setattr__(self, "_c_weight", self.weight)
        object.__setattr__(self, "_c_bias", self.bias)

    @property
    def weight_t(self):
        # Use _c_weight (__dict__ lookup) instead of self.weight (_parameters lookup)
        # to avoid __getattr__ on every forward call.
        c_weight = self._c_weight
        if self._weight_t is None or self._weight_t.dtype != c_weight.dtype:
            self._weight_t = c_weight.t()
        return self._weight_t


class Qwen2_5_VLVisionFlashAttention2(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.qkv = LinearWithPreTranspose(dim, dim * 3, bias=True)
        self.proj = LinearWithPreTranspose(dim, dim, bias=True)
        # Cache submodule refs in __dict__ to eliminate __getattr__ in forward.
        object.__setattr__(self, "_c_qkv", self.qkv)
        object.__setattr__(self, "_c_proj", self.proj)


def vision_flash_attention2_forward(
    attn: "Qwen2_5_VLVisionFlashAttention2",
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: Optional[int] = None,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    seq_length = hidden_states.shape[0]
    # All accesses below hit __dict__ directly — zero __getattr__ calls.
    c_qkv = attn._c_qkv
    qkv = torch.addmm(c_qkv._c_bias, hidden_states, c_qkv.weight_t)
    cos, sin = position_embeddings
    if hasattr(flash_attn_gpu, "varlen_fwd_pack"):
        rope.pack(qkv, attn.num_heads, attn.num_heads, cos, sin)

        head_dim = qkv.shape[-1] // (attn.num_heads * 3)
        attn_output = flash_attn_gpu.varlen_fwd_pack(
            qkv,
            None,
            cu_seqlens,
            cu_seqlens,
            None,
            None,
            None,
            None,
            max_seqlen,
            max_seqlen,
            0.0,
            head_dim ** (-0.5),
            False,
            False,
            -1,
            -1,
            0.0,
            False,
            None,
            attn.num_heads,
            attn.num_heads,
        )[0].view(seq_length, -1)
    else:
        q, k, v = qkv.split(
            [
                attn.dim,
                attn.dim,
                attn.dim,
            ],
            dim=-1,
        )
        q = q.view(1, q.shape[0], attn.num_heads, -1)
        k = k.view(1, k.shape[0], attn.num_heads, -1)
        v = v.view(v.shape[0], attn.num_heads, -1)

        q, k = rope(q, k, cos, sin, inference=True)
        q = q.squeeze(0)
        k = k.squeeze(0)

        attn_output = flash_attn_gpu.varlen_fwd(
            q,
            k,
            v,
            None,
            cu_seqlens,
            cu_seqlens,
            None,
            None,
            None,
            None,
            max_seqlen,
            max_seqlen,
            0.0,
            q.shape[-1] ** (-0.5),
            False,
            False,
            -1,
            -1,
            0.0,
            False,
            None,
        )[0].view(seq_length, -1)

    attn_output = torch.addmm(
        residual + attn._c_proj._c_bias, attn_output, attn._c_proj.weight_t
    )
    return attn_output


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        # Cache weight ref in __dict__ so callers can read it without __getattr__.
        object.__setattr__(self, "_c_weight", self.weight)


class Qwen2_5_VLPatchMergerOpt(Qwen2_5_VLPatchMerger):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__(dim, context_dim, spatial_merge_size)
        self.ln_q = Qwen2RMSNorm(context_dim, eps=1e-6)
        # Cache ln_q internals and mlp ref in __dict__.
        object.__setattr__(self, "_c_ln_q_weight", self.ln_q._c_weight)
        object.__setattr__(self, "_c_ln_q_eps", self.ln_q.variance_epsilon)
        object.__setattr__(self, "_c_mlp", self.mlp)


def patch_merger_opt_forward(
    merger: "Qwen2_5_VLPatchMergerOpt",
    x: torch.Tensor,
) -> torch.Tensor:
    normed_x = rmsnorm(x, merger._c_ln_q_weight, merger._c_ln_q_eps)
    return merger._c_mlp(normed_x.view(-1, merger.hidden_size))


class Qwen2_5_VLMLPOpt(nn.Module):
    def __init__(self, config, bias=False, use_selective_recompute=False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_up_proj = LinearWithPreTranspose(
            self.hidden_size, 2 * self.intermediate_size, bias=bias
        )
        self.down_proj = LinearWithPreTranspose(
            self.intermediate_size, self.hidden_size, bias=bias
        )

        self.act_fn = torch.nn.functional.silu
        self.use_selective_recompute = use_selective_recompute
        # Cache submodule refs and their bias tensors in __dict__.
        object.__setattr__(self, "_c_gate_up_proj", self.gate_up_proj)
        object.__setattr__(self, "_c_gate_up_proj_bias", self.gate_up_proj._c_bias)
        object.__setattr__(self, "_c_down_proj", self.down_proj)
        object.__setattr__(self, "_c_down_proj_bias", self.down_proj._c_bias)


def mlp_opt_forward(
    mlp: "Qwen2_5_VLMLPOpt",
    hidden_state: torch.Tensor,
) -> torch.Tensor:
    # All attribute reads below are __dict__ lookups — zero __getattr__ calls.
    gate_up_proj = mlp._c_gate_up_proj
    gate_up_proj_bias = mlp._c_gate_up_proj_bias
    down_proj = mlp._c_down_proj
    down_proj_bias = mlp._c_down_proj_bias
    if gate_up_proj_bias is not None:
        gate_up_out = torch.addmm(
            gate_up_proj_bias, hidden_state, gate_up_proj.weight_t
        )
    else:
        gate_up_out = torch.mm(hidden_state, gate_up_proj.weight_t)
    gate_out, up_out = gate_up_out.chunk(2, dim=-1)
    out = F.silu(gate_out, inplace=True) * up_out
    if down_proj_bias is not None:
        return torch.addmm(down_proj_bias, out, down_proj.weight_t)
    return torch.mm(out, down_proj.weight_t)


class Qwen2_5_VLVisionBlockOpt(Qwen2_5_VLVisionBlock):
    def __init__(
        self,
        config,
        attn_implementation: str = "sdpa",
        use_selective_recompute: bool = False,
    ):
        super().__init__(config, attn_implementation, use_selective_recompute)

        self.norm1 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)

        self.attn = Qwen2_5_VLVisionFlashAttention2(
            config.hidden_size, num_heads=config.num_heads
        )
        self.mlp = Qwen2_5_VLMLPOpt(
            config, bias=True, use_selective_recompute=use_selective_recompute
        )
        # Flatten all hot-path attributes into __dict__ so vision_block_opt_forward
        # never triggers __getattr__ at all.
        object.__setattr__(self, "_c_norm1_weight", self.norm1._c_weight)
        object.__setattr__(self, "_c_norm1_eps", self.norm1.variance_epsilon)
        object.__setattr__(self, "_c_norm2_weight", self.norm2._c_weight)
        object.__setattr__(self, "_c_norm2_eps", self.norm2.variance_epsilon)
        object.__setattr__(self, "_c_attn", self.attn)
        object.__setattr__(self, "_c_mlp", self.mlp)


def vision_block_opt_forward(
    blk: "Qwen2_5_VLVisionBlockOpt",
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: Optional[int] = None,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    # Every attribute access below is a __dict__ lookup — __getattr__ is never called.
    normed_hidden_states = rmsnorm(
        hidden_states,
        blk._c_norm1_weight,
        blk._c_norm1_eps,
    )

    hidden_states = vision_flash_attention2_forward(
        blk._c_attn,
        normed_hidden_states,
        hidden_states,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        rotary_pos_emb=rotary_pos_emb,
        position_embeddings=position_embeddings,
    )

    normed_hidden_states = rmsnorm(
        hidden_states,
        blk._c_norm2_weight,
        blk._c_norm2_eps,
    )

    hidden_states = hidden_states + mlp_opt_forward(blk._c_mlp, normed_hidden_states)

    return hidden_states


ENABLE_VIT_CUDA_GRAPH = (
    os.environ.get("ENABLE_VIT_CUDA_GRAPH", "False").lower() == "true"
)


class _VitGraphEntry:
    """Holds a captured CUDA graph and its static I/O buffers for ViT."""

    __slots__ = ["graph", "input_static", "output_static", "grid_cached_ref"]

    def __init__(self, graph, input_static, output_static, grid_cached_ref):
        self.graph = graph
        self.input_static = input_static
        self.output_static = output_static
        # Keep a strong ref to grid_cached dict so cu_seqlens etc. are not GC'd
        self.grid_cached_ref = grid_cached_ref


class Qwen2_5_VisionTransformerPretrainedModelOpt(
    Qwen2_5_VisionTransformerPretrainedModel
):

    def __init__(
        self, config, use_selective_recompute=False, *inputs, **kwargs
    ) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.blocks = nn.ModuleList(
            [
                Qwen2_5_VLVisionBlockOpt(
                    config, config._attn_implementation, use_selective_recompute
                )
                for _ in range(config.depth)
            ]
        )
        self.merger = Qwen2_5_VLPatchMergerOpt(
            dim=config.out_hidden_size,
            context_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
        )
        self.max_seqlen = 2048
        self.rotary_pos_emb_full = self.rotary_pos_emb(self.max_seqlen).cuda()
        self.gradient_checkpointing = False
        self._grid_cache: OrderedDict = OrderedDict()
        self._grid_cache_maxsize = 10
        # Cache submodule refs in __dict__ to eliminate __getattr__ in forward.
        object.__setattr__(self, "_c_patch_embed", self.patch_embed)
        object.__setattr__(self, "_c_blocks", self.blocks)
        object.__setattr__(self, "_c_merger", self.merger)

        # ViT CUDA Graph support (grid_thw exact-match + LRU cache)
        self._enable_vit_cuda_graph = ENABLE_VIT_CUDA_GRAPH
        self._vit_graph_cache: OrderedDict = OrderedDict()  # key -> _VitGraphEntry
        self._vit_graph_cache_maxsize = 8
        self._vit_graph_pool = None
        self._vit_graph_logged = False

    def _forward_blocks(
        self, hidden_states: torch.Tensor, cached: dict
    ) -> torch.Tensor:
        """Core ViT forward: transformer blocks + merger + reverse reindex.

        This is the portion captured by CUDA graph. Input hidden_states is
        AFTER patch_embed and window reindexing.
        """
        for layer_num, blk in enumerate(self._c_blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cached["cu_seqlens"]
                max_seqlen_now = cached["max_seqlen_full"]
            else:
                cu_seqlens_now = cached["cu_window_seqlens"]
                max_seqlen_now = cached["max_seqlen_window"]

            hidden_states = vision_block_opt_forward(
                blk,
                hidden_states,
                cu_seqlens=cu_seqlens_now,
                max_seqlen=max_seqlen_now,
                position_embeddings=cached["position_embeddings"],
            )

        hidden_states = patch_merger_opt_forward(self._c_merger, hidden_states)
        hidden_states = hidden_states[cached["reverse_indices"], :]
        return hidden_states

    def _prepare_hidden_states(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ):
        """Patch embed + grid cache lookup + window reindex. Returns (hidden_states, cached, cache_key)."""
        hidden_states = self._c_patch_embed(hidden_states)
        max_grid_size = int(grid_thw[:, 1:].max().item())
        if max_grid_size >= self.max_seqlen:
            rotary_pos_emb_module = self.rotary_pos_emb
            inv_freq = rotary_pos_emb_module.inv_freq
            seq_new = torch.arange(
                self.max_seqlen,
                max_grid_size,
                device=inv_freq.device,
                dtype=inv_freq.dtype,
            )
            new_rows = torch.outer(seq_new, inv_freq).to(
                self.rotary_pos_emb_full.device
            )
            self.rotary_pos_emb_full = torch.cat(
                [self.rotary_pos_emb_full, new_rows], dim=0
            )
            self.max_seqlen = max_grid_size

        cache_key = tuple(grid_thw.reshape(-1).tolist())
        if cache_key in self._grid_cache:
            self._grid_cache.move_to_end(cache_key)
        else:
            self._grid_cache[cache_key] = self._build_grid_cache(grid_thw)
            if len(self._grid_cache) > self._grid_cache_maxsize:
                self._grid_cache.popitem(last=False)
        cached = self._grid_cache[cache_key]

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.view(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )
        hidden_states = hidden_states[cached["window_index"], :, :]
        hidden_states = hidden_states.view(seq_len, -1)
        return hidden_states, cached, cache_key

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states, cached, cache_key = self._prepare_hidden_states(
            hidden_states, grid_thw
        )

        # --- Eager path (no graph) ---
        if not self._enable_vit_cuda_graph:
            return self._forward_blocks(hidden_states, cached)

        # --- CUDA Graph: Replay ---
        if cache_key in self._vit_graph_cache:
            entry = self._vit_graph_cache[cache_key]
            self._vit_graph_cache.move_to_end(cache_key)
            if not self._vit_graph_logged:
                logger.info(f"[ViT CUDAGraph] Replay enabled, key={cache_key}")
                self._vit_graph_logged = True
            entry.input_static.copy_(hidden_states)
            entry.graph.replay()
            return entry.output_static.clone()

        # --- CUDA Graph: Capture ---
        try:
            input_static = hidden_states.clone()

            # Side-stream warmup with static buffer (PyTorch recommended pattern)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._forward_blocks(input_static, cached)
            torch.cuda.current_stream().wait_stream(s)

            # Capture on default stream
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._vit_graph_pool):
                output_static = self._forward_blocks(input_static, cached)
            if self._vit_graph_pool is None:
                self._vit_graph_pool = graph.pool()
            torch.cuda.synchronize()

            # LRU eviction
            if len(self._vit_graph_cache) >= self._vit_graph_cache_maxsize:
                self._vit_graph_cache.popitem(last=False)

            entry = _VitGraphEntry(graph, input_static, output_static, cached)
            self._vit_graph_cache[cache_key] = entry
            logger.info(f"[ViT CUDAGraph] Captured graph for grid_thw key={cache_key}")

            # First replay with actual data
            input_static.copy_(hidden_states)
            graph.replay()
            return output_static.clone()

        except Exception as e:
            logger.warning(f"[ViT CUDAGraph] Capture failed for key={cache_key}: {e}")

            return self._forward_blocks(hidden_states, cached)

    def _build_grid_cache(self, grid_thw) -> dict:
        pos_ids = self._compute_pos_ids(grid_thw)
        window_index, cu_window_seqlens = self._compute_window_index(
            grid_thw.to(torch.int32)
        )
        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0).cuda()
        reverse_indices = torch.argsort(window_index)

        max_seqlen_full = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        max_seqlen_window = int(
            (cu_window_seqlens[1:] - cu_window_seqlens[:-1]).max().item()
        )

        seq_len = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
        rotary_pos_emb = self.rotary_pos_emb_full[pos_ids].flatten(1)
        rotary_pos_emb = rotary_pos_emb.view(
            seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
        )
        rotary_pos_emb = rotary_pos_emb[window_index, :, :].view(seq_len, -1)
        position_embeddings = (
            rotary_pos_emb.cos().unsqueeze(0).float().contiguous(),
            rotary_pos_emb.sin().unsqueeze(0).float().contiguous(),
        )

        return {
            "window_index": window_index,
            "cu_window_seqlens": cu_window_seqlens,
            "cu_seqlens": cu_seqlens,
            "reverse_indices": reverse_indices,
            "max_seqlen_full": max_seqlen_full,
            "max_seqlen_window": max_seqlen_window,
            "position_embeddings": position_embeddings,
        }

    def _compute_pos_ids(self, grid_thw) -> torch.Tensor:
        pos_ids = []
        for t, h, w in grid_thw:
            t, h, w = int(t), int(h), int(w)
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = (
                hpos_ids.reshape(
                    h // self.spatial_merge_size,
                    self.spatial_merge_size,
                    w // self.spatial_merge_size,
                    self.spatial_merge_size,
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = (
                wpos_ids.reshape(
                    h // self.spatial_merge_size,
                    self.spatial_merge_size,
                    w // self.spatial_merge_size,
                    self.spatial_merge_size,
                )
                .permute(0, 2, 1, 3)
                .flatten()
            )
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0).cuda()
        return pos_ids

    def _compute_window_index(self, grid_thw):
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        vit_merger_window_size = (
            self.window_size // self.spatial_merge_size // self.patch_size
        )

        for grid_t, grid_h, grid_w in grid_thw:
            llm_grid_h, llm_grid_w = (
                grid_h // self.spatial_merge_size,
                grid_w // self.spatial_merge_size,
            )
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(
                grid_t, llm_grid_h, llm_grid_w
            )
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(
                grid_t,
                num_windows_h,
                vit_merger_window_size,
                num_windows_w,
                vit_merger_window_size,
            )
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
                grid_t,
                num_windows_h * num_windows_w,
                vit_merger_window_size,
                vit_merger_window_size,
            )
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = (
                seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            )
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
        window_index = torch.cat(window_index, dim=0).cuda()
        cu_window_seqlens = torch.tensor(cu_window_seqlens, dtype=torch.int32).cuda()
        return window_index, cu_window_seqlens
