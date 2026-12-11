import os
import torch.nn as nn
import torch
from typing import Optional
import flash_attn_2_cuda as flash_attn_gpu
from flash_attn import (
    flash_attn_with_kvcache,
)

from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl_act import (
    Qwen2_5_VLPreTrainedModel,
    ActionModelMixMin,
    Qwen2_5_VLConfig,
    Qwen2RMSNorm,
)
import flashinfer
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from wall_x.model.core.ops import m_rope

DUMP_PATH = "/path/to/dump/"
ENABLE_BITWISE_ALIGN = os.environ.get("ENABLE_BITWISE_ALIGN", "False").lower() == "true"
# Direct ATen/C bindings — bypass Python wrappers' has_torch_function checks.
# Each public torch.xxx function checks has_torch_function before dispatching;
# binding the underlying C function directly eliminates that per-call overhead.
_aten_matmul = torch._C._VariableFunctions.matmul
_aten_zeros = torch._C._VariableFunctions.zeros
_aten_max = torch._C._VariableFunctions.max
_aten_silu = torch._C._nn.silu

# use green
GREEN = "\033[92m"
RESET = "\033[0m"


class LinearWithPreTranspose(nn.Linear):
    """nn.Linear that pre-transposes weight to eliminate aten::t at runtime.
    weight_t (buffer) is computed in to_bfloat16_for_selected_params after dtype conversion.
    _c_weight and _c_bias are stored directly in __dict__ via object.__setattr__ so that
    lazy-init paths never trigger nn.Module.__getattr__.
    _c_weight_t mirrors weight_t but lives in __dict__; populated by
    to_bfloat16_for_selected_params alongside weight_t so forward code is __getattr__-free.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("weight_t", None, persistent=False)
        # Cache weight and bias refs in __dict__ (bypass nn.Module.__setattr__ so they
        # are not re-registered in _parameters; original registrations are untouched).
        object.__setattr__(self, "_c_weight", self.weight)
        object.__setattr__(self, "_c_bias", self.bias)
        # Populated by to_bfloat16_for_selected_params; None until then.
        object.__setattr__(self, "_c_weight_t", None)


class QKV_Merged_Linear(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, expert_index: int):
        super().__init__()
        self.config = config
        self.expert_index = expert_index
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.vocab_size = config.vocab_size
        if config.attention_moe:
            self.qkv_proj = LinearWithPreTranspose(
                config.dim_inputs[expert_index],
                config.hidden_size + self.num_kv_heads * self.head_dim * 2,
                bias=True,
            )
        else:
            self.qkv_proj = LinearWithPreTranspose(
                config.hidden_size,
                config.hidden_size + self.num_kv_heads * self.head_dim * 2,
                bias=True,
            )
        object.__setattr__(self, "_c_qkv_proj", self.qkv_proj)
        object.__setattr__(self, "_c_attention_moe", bool(config.attention_moe))
        object.__setattr__(self, "_c_expert_dim", config.dim_inputs[expert_index])


def qkv_merged_linear_forward(
    qkv_proj: "QKV_Merged_Linear",
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if qkv_proj._c_attention_moe:
        hidden_states = hidden_states[:, : qkv_proj._c_expert_dim]
    inner = qkv_proj._c_qkv_proj
    qkv = torch.addmm(inner._c_bias, hidden_states, inner._c_weight_t)
    return qkv


class OutProjection(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, expert_index: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.expert_index = expert_index
        if config.attention_moe:
            self.o_proj = LinearWithPreTranspose(
                config.hidden_size, config.dim_inputs[expert_index], bias=False
            )
        else:
            self.o_proj = LinearWithPreTranspose(
                config.hidden_size, config.hidden_size, bias=False
            )
        object.__setattr__(self, "_c_o_proj", self.o_proj)
        object.__setattr__(self, "_c_attention_moe", bool(config.attention_moe))
        object.__setattr__(self, "_c_expert_dim", config.dim_inputs[expert_index])


def out_projection_forward(
    o_proj: "OutProjection",
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    # return gemm(hidden_states, self.o_proj.weight)
    inner = o_proj._c_o_proj
    if o_proj._c_attention_moe:
        out = _aten_zeros(
            hidden_states.shape[0],
            hidden_states.shape[1],
            o_proj.hidden_size,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        out[:, :, : o_proj._c_expert_dim] = _aten_matmul(
            hidden_states, inner._c_weight_t
        )
    else:
        out = _aten_matmul(hidden_states, inner._c_weight_t)
    return out


class Qwen2_5_Attention(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_idx: int, expert_index: int):
        super().__init__()
        self.config = config
        self.expert_index = expert_index
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.rope_scaling = config.rope_scaling
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.qkv_proj = QKV_Merged_Linear(config, expert_index)
        self.o_proj = OutProjection(config, expert_index)
        self.layer_idx = layer_idx
        object.__setattr__(self, "_c_qkv_proj", self.qkv_proj)
        object.__setattr__(self, "_c_o_proj", self.o_proj)
        object.__setattr__(self, "_c_attention_moe", bool(config.attention_moe))
        object.__setattr__(self, "_c_expert_dim", config.dim_inputs[expert_index])
        object.__setattr__(
            self, "_c_mrope_section", config.rope_scaling["mrope_section"]
        )
        object.__setattr__(
            self,
            "_c_is_causal",
            bool(getattr(config, "causal_action_attention_mask", True)),
        )


def qwen2_5_attention_forward(
    attn: "Qwen2_5_Attention",
    hidden_states: torch.Tensor,
    position_embeddings: torch.Tensor,
    kvcache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_leftpad: Optional[torch.Tensor],
    attention_mask: torch.Tensor,
    causal_override: Optional[bool] = None,
) -> torch.Tensor:
    is_causal = (
        bool(attn._c_is_causal) if causal_override is None else bool(causal_override)
    )
    bz, seq_len, _ = hidden_states.shape
    inner_qkv = attn._c_qkv_proj._c_qkv_proj
    qkv = torch.addmm(
        inner_qkv._c_bias,
        hidden_states.view(-1, hidden_states.shape[-1]),
        inner_qkv._c_weight_t,
    )
    # qkv = qkv_merged_linear_forward(attn.qkv_proj, hidden_states)
    cos, sin = position_embeddings
    if hasattr(flash_attn_gpu, "fwd_kvcache_pack"):
        q_num_heads = attn.hidden_size // attn.head_dim
        m_rope.pack(
            qkv.view(bz, seq_len, -1),
            q_num_heads,
            attn.num_kv_heads,
            cos,
            sin,
            attn._c_mrope_section,
        )

        # TODO: optimize attn with kvcache system
        # 1. use remove padding logic(varlen) in vlm phase
        # 2. use block wise kvcache system in flow phase
        out_attn = flash_attn_gpu.fwd_kvcache_pack(
            qkv,
            kvcache[0],
            kvcache[1],
            cache_seqlens,
            None,
            None,
            None,
            cache_leftpad,
            None,
            None,
            None,
            attn.head_dim ** (-0.5),
            is_causal,
            -1,
            -1,
            0.0,
            False,
            1,
            bz,
            seq_len,
            q_num_heads,
            attn.num_kv_heads,
        )[0]
    else:
        q, k, v = qkv.split(
            [
                attn.hidden_size,
                attn.num_kv_heads * attn.head_dim,
                attn.num_kv_heads * attn.head_dim,
            ],
            dim=-1,
        )

        q = q.view(bz, seq_len, -1, attn.head_dim)
        k = k.view(bz, seq_len, -1, attn.head_dim)
        v = v.view(bz, seq_len, -1, attn.head_dim)

        q, k = m_rope(q, k, cos, sin, attn._c_mrope_section, inference=True)
        out_attn = flash_attn_with_kvcache(
            q,
            kvcache[0],
            kvcache[1],
            k,
            v,
            rotary_cos=None,
            rotary_sin=None,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=None,
            cache_leftpad=cache_leftpad,
            block_table=None,
            causal=is_causal,
            window_size=(-1, -1),
            rotary_interleaved=False,
            alibi_slopes=None,
            num_splits=1,
        )

    out_attn = out_attn.reshape(bz, seq_len, -1)
    output = out_projection_forward(attn._c_o_proj, out_attn)
    return output


class Qwen2_5_ACT_Expert_MLP(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_idx: int, expert_index: int):
        # TODO: unify vlm phase and dcd phase
        super().__init__()
        self.config = config
        self.expert_index = expert_index
        config = config.experts[expert_index]
        self.hidden_size = config["hidden_size"]
        self.intermediate_size = config["intermediate_size"]
        self.hidden_act = config["hidden_act"]
        self.gate_up_proj = LinearWithPreTranspose(
            self.hidden_size, 2 * self.intermediate_size, bias=False
        )
        self.down_proj = LinearWithPreTranspose(
            self.intermediate_size, self.hidden_size, bias=False
        )
        self.act_fn = torch.nn.functional.silu
        self.layer_idx = layer_idx
        object.__setattr__(self, "_c_gate_up_proj", self.gate_up_proj)
        object.__setattr__(self, "_c_down_proj", self.down_proj)
        object.__setattr__(self, "_c_config_hidden_size", self.config.hidden_size)
        object.__setattr__(
            self, "_c_expert_dim", self.config.dim_inputs[self.expert_index]
        )


def qwen2_5_act_expert_mlp_forward(
    mlp: "Qwen2_5_ACT_Expert_MLP",
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    # TODO: fix merge gate up proj kernel
    gate_up = _aten_matmul(hidden_states, mlp._c_gate_up_proj._c_weight_t)
    # gate, up = gate_up.split([mlp.intermediate_size, mlp.intermediate_size], dim=-1)

    gate, up = gate_up.chunk(2, dim=-1)
    act = _aten_silu(gate) * up
    output = _aten_matmul(act, mlp._c_down_proj._c_weight_t)
    out_buffer = _aten_zeros(
        act.size(0),
        act.size(1),
        mlp._c_config_hidden_size,
        dtype=act.dtype,
        device=act.device,
    )
    out_buffer[:, :, : mlp._c_expert_dim] = output
    return out_buffer


class Qwen2_5_VL_ACT_DecodeLayer(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_idx: int, expert_index: int):
        super().__init__()
        self.config = config
        self.expert_index = expert_index
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.layer_idx = layer_idx

        if config.norm_moe:
            self.input_layernorm = Qwen2RMSNorm(
                config.dim_inputs[expert_index], eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = Qwen2RMSNorm(
                config.dim_inputs[expert_index], eps=config.rms_norm_eps
            )
        else:
            self.input_layernorm = Qwen2RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = Qwen2RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

        self.self_attn = Qwen2_5_Attention(config, layer_idx, expert_index)
        self.act_expert_mlp = Qwen2_5_ACT_Expert_MLP(config, layer_idx, expert_index)
        # Cache layernorm tensors and submodule refs directly in __dict__.
        object.__setattr__(
            self, "_c_input_layernorm_weight", self.input_layernorm.weight
        )
        object.__setattr__(
            self, "_c_input_layernorm_eps", self.input_layernorm.variance_epsilon
        )
        object.__setattr__(
            self,
            "_c_post_attention_layernorm_weight",
            self.post_attention_layernorm.weight,
        )
        object.__setattr__(self, "_c_self_attn", self.self_attn)
        object.__setattr__(self, "_c_act_expert_mlp", self.act_expert_mlp)
        object.__setattr__(self, "_c_norm_moe", bool(config.norm_moe))
        object.__setattr__(self, "_c_expert_dim", config.dim_inputs[expert_index])


def qwen2_5_vl_act_decode_layer_forward(
    layer: "Qwen2_5_VL_ACT_DecodeLayer",
    hidden_states: torch.Tensor,
    position_embeddings: torch.Tensor,
    kvcache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_leftpad: Optional[torch.Tensor],
    attention_mask: torch.Tensor,
    causal_override: Optional[bool] = None,
) -> torch.Tensor:
    residual = hidden_states
    # TODO: Add qwen2 rmsnorm kernel
    if layer._c_norm_moe:
        hidden_states = hidden_states[:, :, : layer._c_expert_dim]
    hidden_states = flashinfer.norm.rmsnorm(
        hidden_states,
        layer._c_input_layernorm_weight,
        layer._c_input_layernorm_eps,
    )
    hidden_states = qwen2_5_attention_forward(
        layer._c_self_attn,
        hidden_states,
        position_embeddings,
        kvcache,
        cache_seqlens,
        cache_leftpad,
        attention_mask,
        causal_override=causal_override,
    )
    # TODO: fuse residual add kernel to last gemm
    hidden_states = residual + hidden_states

    residual = hidden_states
    # TODO: Add qwen2 rmsnorm kernel 此处不融合性能更高
    if layer._c_norm_moe:
        hidden_states = hidden_states[:, :, : layer._c_expert_dim]
    hidden_states = flashinfer.norm.rmsnorm(
        hidden_states,
        layer._c_post_attention_layernorm_weight,
        layer._c_input_layernorm_eps,
    )
    hidden_states = qwen2_5_act_expert_mlp_forward(
        layer._c_act_expert_mlp, hidden_states
    )
    # TODO: fuse residual add kernel to last gemm
    hidden_states = residual + hidden_states
    return hidden_states


class Qwen2_5_VLRotaryEmbedding_Decode(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get(
                "rope_type", config.rope_scaling.get("type", "default")
            )
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        if self.rope_type == "default":
            self.rope_init_fn = self._compute_default_rope_parameters
        elif self.rope_type not in ROPE_INIT_FUNCTIONS:
            raise ValueError(f"Unsupported rope_type: {self.rope_type}")
        else:
            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @staticmethod
    def _compute_default_rope_parameters(config, device=None, **_kwargs):
        """Initialize unscaled RoPE across Transformers config versions."""
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        base = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0))
        dim = getattr(config, "head_dim", None)
        if dim is None:
            dim = config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64, device=device).float()
                / dim
            )
        )
        return inv_freq, 1.0

    def _dynamic_frequency_update(self, position_ids, device):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = _aten_max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(
                self.config, device, seq_len=seq_len, **self.rope_kwargs
            )
            self.register_buffer(
                "inv_freq", inv_freq, persistent=False
            )  # TODO joao: may break with compilation
            self.max_seq_len_cached = seq_len

        if (
            seq_len < self.original_max_seq_len
            and self.max_seq_len_cached > self.original_max_seq_len
        ):  # reset
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        # Core RoPE block. In contrast to other models, Qwen2_5_VL has different position ids for thw grids
        # So we expand the inv_freq to shape (3, ...)
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None]
            .float()
            .expand(3, position_ids.shape[1], -1, 1)
        )
        position_ids_expanded = position_ids[
            :, :, None, :
        ].float()  # shape (3, bs, 1, positions)
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = (
            device_type
            if isinstance(device_type, str) and device_type != "mps"
            else "cpu"
        )
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (
                inv_freq_expanded.float() @ position_ids_expanded.float()
            ).transpose(2, 3)
            cos = freqs.cos()
            sin = freqs.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos.float().contiguous(), sin.float().contiguous()


class Qwen2_5_VL_ACT_Decode(Qwen2_5_VLPreTrainedModel, ActionModelMixMin):
    def __init__(
        self, config: Qwen2_5_VLConfig, expert_index: int, kvcache: torch.Tensor
    ):
        super().__init__(config)
        self.config = config
        self.expert_index = expert_index
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.layers = nn.ModuleList(
            [
                Qwen2_5_VL_ACT_DecodeLayer(config, layer_idx, expert_index)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.rotary_emb = Qwen2_5_VLRotaryEmbedding_Decode(config=config)
        if config.norm_moe:
            self.norm = Qwen2RMSNorm(
                config.dim_inputs[expert_index], eps=config.rms_norm_eps
            )
        else:
            self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.max_cache_len = config.max_position_embeddings
        self.kvcache = kvcache
        self.kv_len = 0
        self.attention_mask = None
        # Cache submodule refs and norm tensors in __dict__ to eliminate __getattr__
        # in the forward hot path.
        object.__setattr__(self, "_c_rotary_emb", self.rotary_emb)
        object.__setattr__(self, "_c_layers", self.layers)
        object.__setattr__(self, "_c_norm_weight", self.norm.weight)
        object.__setattr__(self, "_c_norm_eps", self.norm.variance_epsilon)
        object.__setattr__(self, "_c_norm_moe", bool(config.norm_moe))
        object.__setattr__(self, "_c_expert_dim", config.dim_inputs[expert_index])

    def forward(
        self,
        input_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cache_leftpad: Optional[torch.Tensor],
        attention_mask: torch.Tensor = None,
        causal_override: Optional[bool] = None,
    ):
        hidden_states = input_embeds
        # TODO: support cache
        position_embeddings = self._c_rotary_emb(hidden_states, position_ids)

        for layer_idx, layer in enumerate(self._c_layers):
            # TODO: optimize kvcache system
            hidden_states = qwen2_5_vl_act_decode_layer_forward(
                layer,
                hidden_states,
                position_embeddings,
                self.kvcache[:, layer_idx, :],
                cache_seqlens,
                cache_leftpad,
                self.attention_mask,
                causal_override=causal_override,
            )
        if self._c_norm_moe:
            hidden_states = hidden_states[:, :, : self._c_expert_dim]
        hidden_states = flashinfer.norm.rmsnorm(
            hidden_states, self._c_norm_weight, self._c_norm_eps
        )
        return hidden_states

    def preprocess_kvcache(self, seq_len: int):
        self.kv_len = seq_len

    def preprocess_attn_mask(self, attn_mask: torch.Tensor):
        bz, pred_horizon, seq_len = attn_mask.shape
        need_alloc = (
            not hasattr(self, "attention_mask_tensor")
            or self.attention_mask_tensor.shape[0] != bz
            or self.attention_mask_tensor.shape[1] != pred_horizon
            or self.attention_mask_tensor.shape[2] < seq_len
        )
        if need_alloc:
            cap_len = max(self.max_cache_len, seq_len)
            self.attention_mask_tensor = torch.ones(
                (bz, pred_horizon, cap_len),
                device=attn_mask.device,
                dtype=attn_mask.dtype,
            ).contiguous()
        self.attention_mask = self.attention_mask_tensor[:bz, :, :seq_len]
        self.attention_mask.copy_(attn_mask)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def to_bfloat16_for_selected_params(self):
        self.to(dtype=torch.float32)

        params_to_keep_float32 = []

        # for name, param in self.named_parameters():
        #     if (
        #         "input_layernorm" in name
        #         or "post_attention_layernorm" in name
        #         or "norm" in name
        #     ):
        #         params_to_keep_float32.append(name)
        #     if "action_preprocessor" in name:
        #         params_to_keep_float32.append(name)

        for name, param in self.named_parameters():
            if name not in params_to_keep_float32:
                param.data = param.data.to(torch.bfloat16)

        for module in self.modules():
            if isinstance(module, LinearWithPreTranspose):
                # Compute once, write to both the registered buffer (weight_t) and
                # the __dict__ cache (_c_weight_t) so forward is __getattr__-free.
                wt = module._c_weight.t()
                module.weight_t = wt
                object.__setattr__(module, "_c_weight_t", wt)
