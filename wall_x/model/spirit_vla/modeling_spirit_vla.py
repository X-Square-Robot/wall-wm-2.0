# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""
SpiritVLA — reference implementation.

Developed by Spirit AI Team.
See the `LICENSE` for details.
"""

import json
import os
from dataclasses import dataclass, field, fields
from typing import Any, List, Optional, Tuple
import re

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from PIL import Image
from safetensors.torch import load_file as safe_load_file
from torch import Tensor, nn
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PretrainedConfig,
)
from transformers.modeling_outputs import (
    ModelOutput,
)
from wall_x.model.spirit_vla.utils import (
    FeatureType,
    NormalizationMode,
    PolicyFeature,
    get_rope_index_3,
    pad_and_cat,
    preprocess_qwen_visual,
    sample_noise,
    sample_time,
)
from torch.distributions import Beta

try:
    # transformers >= 4.57.0
    from transformers import Qwen3VLForConditionalGeneration
except ImportError as e:
    raise ImportError(
        "Qwen3VLForConditionalGeneration is not available in your transformers version. "
        "Please upgrade transformers to >=4.57.0."
    ) from e

# ----------------------------------------------------------------------------------------------------------------------
# Public constants (batch keys)
# ----------------------------------------------------------------------------------------------------------------------

OBS_ROBOT = "observation.state"
ACTION = "action"


@dataclass
class Qwen2_5_VLACausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    flow_loss: Optional[torch.FloatTensor] = None
    cross_entropy_loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None

    channel_loss_dict: Optional[dict[torch.FloatTensor]] = None
    channel_loss_count_dict: Optional[dict[torch.FloatTensor]] = None


# ----------------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class SpiritVLAConfig:
    backbone: str = "Qwen/Qwen3-VL-4B-Instruct"
    attention_implementation: str = "eager"
    dit_hidden_size: int = 1024
    dit_num_heads: int = 8
    dit_num_layers: int = 18
    dit_interleave_self_attention: bool = False
    dit_cross_attention_dim: Optional[int] = None
    num_noise_per_sample: int = 1
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )
    input_features: dict[str, PolicyFeature] = field(default_factory=dict)
    output_features: dict[str, PolicyFeature] = field(default_factory=dict)
    device: str = "cuda"
    chunk_size: int = 50
    n_action_steps: int = 50
    max_state_dim: int = 32
    max_action_dim: int = 32
    proj_width: int = 1024
    num_steps: int = 10

    @classmethod
    def from_pretrained(cls, ckpt_path: str):
        if os.path.isdir(ckpt_path):
            config_path = os.path.join(ckpt_path, "config.json")
        else:
            config_path = ckpt_path

        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                cfg_dict = json.load(f)
        else:
            raise FileNotFoundError(f"No config file found at {config_path}")

        def _filter(cfg_cls, data):
            valid_keys = {f.name for f in fields(cfg_cls)}
            return {k: v for k, v in data.items() if k in valid_keys}

        filtered_cfg = _filter(cls, cfg_dict)
        return cls(**filtered_cfg)

    def __post_init__(self):
        self.normalization_mapping = {
            k: (v if isinstance(v, NormalizationMode) else NormalizationMode(v))
            for k, v in self.normalization_mapping.items()
        }
        self.input_features = self._convert_features(self.input_features)
        self.output_features = self._convert_features(self.output_features)
        self._ensure_default_features()

    @staticmethod
    def _convert_features(features_dict: dict[str, Any]) -> dict[str, PolicyFeature]:
        out: dict[str, PolicyFeature] = {}
        for k, v in features_dict.items():
            if isinstance(v, PolicyFeature):
                out[k] = v
            else:
                out[k] = PolicyFeature(
                    type=FeatureType(v["type"]), shape=tuple(v["shape"])
                )
        return out

    @property
    def action_feature(self):
        if "action" in self.output_features:
            shape = self.output_features["action"].shape
            return torch.zeros(shape)
        return torch.zeros((self.max_action_dim,))

    def _ensure_default_features(self) -> None:
        defaults = {
            "observation.images.cam_high": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 240, 320)
            ),
            "observation.images.cam_left_wrist": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 240, 320)
            ),
            "observation.images.cam_right_wrist": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, 240, 320)
            ),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(14,)),
        }
        for k, v in defaults.items():
            self.input_features.setdefault(k, v)
        if not self.output_features:
            self.output_features = {
                "action": PolicyFeature(
                    type=FeatureType.ACTION, shape=(self.max_action_dim,)
                )
            }


# ----------------------------------------------------------------------------------------------------------------------
# Diffusion Transformer (DiT)
# ----------------------------------------------------------------------------------------------------------------------


class BaseDiTConfig(PretrainedConfig):
    model_type = "BaseDiT"

    def __init__(
        self,
        num_attention_heads,
        attention_head_dim,
        num_layers: int = 12,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_vlm_last_embd = 1
        self.param_dict = {
            "num_attention_heads": num_attention_heads,
            "attention_head_dim": attention_head_dim,
            "num_layers": num_layers,
            "attention_bias": attention_bias,
            "activation_fn": activation_fn,
            "num_embeds_ada_norm": num_embeds_ada_norm,
            "upcast_attention": upcast_attention,
            "norm_type": norm_type,
            "norm_elementwise_affine": norm_elementwise_affine,
            "norm_eps": norm_eps,
            "max_num_positional_embeddings": max_num_positional_embeddings,
            "compute_dtype": compute_dtype,
            "positional_embeddings": positional_embeddings,
            "interleave_self_attention": interleave_self_attention,
            "cross_attention_dim": cross_attention_dim,
        }


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(
            num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1
        )
        self.timestep_embedder = TimestepEmbedding(
            in_channels=256, time_embed_dim=embedding_dim
        )

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",
        norm_eps: float = 1e-5,
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type
        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )
        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(
                dim, max_seq_length=num_positional_embeddings
            )
        else:
            self.pos_embed = None
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(
                dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps
            )
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)
        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)
        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
        )
        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states


class BaseDiT(ModelMixin, ConfigMixin):
    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        num_layers: int = 12,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
    ):
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.inner_dim = (
            self.config.num_attention_heads * self.config.attention_head_dim
        )
        self.timestep_encoder = TimestepEncoder(
            embedding_dim=self.inner_dim, compute_dtype=self.config.compute_dtype
        )
        all_blocks = []
        for idx in range(self.config.num_layers):
            use_self_attn = idx % 2 == 1 and interleave_self_attention
            curr_cross_attention_dim = (
                cross_attention_dim if not use_self_attn else None
            )
            all_blocks += [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=self.config.norm_elementwise_affine,
                    norm_eps=self.config.norm_eps,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    cross_attention_dim=curr_cross_attention_dim,
                )
            ]
        self.transformer_blocks = nn.ModuleList(all_blocks)
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_all_hidden_states: bool = False,
    ):
        temb = self.timestep_encoder(timestep)
        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        all_hidden_states = [hidden_states]
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1 and self.config.interleave_self_attention:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=temb,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=None,
                    temb=temb,
                )
            all_hidden_states.append(hidden_states)
        conditioning = temb
        shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
        hidden_states = (
            self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        )
        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states


class SpiritVLAPolicy(nn.Module):
    """High-level inference API.

    Input:
    - `batch` is a dict containing images, `robot_type`, task string, and state/action tensors.
    Output:
    - unnormalized action trajectories (shape: B x T x action_dim).
    """

    config_class = SpiritVLAConfig
    name = "spirit_vla"

    def __init__(
        self,
        config: SpiritVLAConfig,
    ):
        super().__init__()
        self.config = config
        assert self.config.backbone is not None, "Specify a backbone."
        self.language_tokenizer = AutoTokenizer.from_pretrained(
            self.config.backbone,
            add_eos_token=False,
            trust_remote_code=True,
            use_fast=False,
        )
        # Backbone + DiT head (flattened; state_dict prefix: model.*)
        self.qwen = Qwen3VLForConditionalGeneration.from_pretrained(
            config.backbone,
            attn_implementation=config.attention_implementation,
            dtype=torch.float32,
        )
        self.image_processor = AutoProcessor.from_pretrained(
            self.config.backbone
        ).image_processor

        dit_config = BaseDiTConfig(
            num_attention_heads=config.dit_num_heads,
            attention_head_dim=config.dit_hidden_size // config.dit_num_heads,
            num_layers=config.dit_num_layers,
            interleave_self_attention=config.dit_interleave_self_attention,
            cross_attention_dim=config.dit_cross_attention_dim,
        )
        self.dit = BaseDiT(**dit_config.param_dict)
        self.num_vlm_last_embd = dit_config.num_vlm_last_embd

        vlm_hidden_size = self.qwen.config.text_config.hidden_size
        self.proj_vlm_output = (
            nn.Identity()
            if vlm_hidden_size == config.dit_hidden_size
            or config.dit_cross_attention_dim is not None
            else nn.Linear(vlm_hidden_size, config.dit_hidden_size)
        )
        self.state_proj = nn.Linear(self.config.max_state_dim, config.dit_hidden_size)
        self.action_in_proj = nn.Linear(
            self.config.max_action_dim, config.dit_hidden_size
        )
        self.action_out_proj = nn.Linear(
            config.dit_hidden_size, self.config.max_action_dim
        )

        self.num_noise_per_sample = self.config.num_noise_per_sample
        self.vlm_hidden_size = vlm_hidden_size
        self.dit_hidden_size = config.dit_hidden_size
        self.config.proj_width = self.qwen.language_model.embed_tokens.embedding_dim

        self.beta_dist = Beta(1.5, 1.0)

    # ----------------------------- Backbone helpers -----------------------------
    def embed_image(self, image: torch.Tensor):
        """
        Encode images through Qwen3-VL vision tower and return (B, P, C) embeddings.

        Args:
            image: tensor in [-1, 1], shape (B, C, H, W)
        """
        bz = image.shape[0]
        device = image.device
        preprocessed_img_list, image_grid_thw_list = [], []
        for i in range(bz):
            img_torch = (image[i] + 1.0) / 2.0
            img_np = (img_torch.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img_pil = Image.fromarray(img_np)
            processed_result = self.image_processor.preprocess(
                img_pil, return_tensors="pt"
            )
            preprocessed_img_list.append(processed_result["pixel_values"].to(device))
            image_grid_thw_list.append(processed_result["image_grid_thw"].to(device))
        used_img = torch.cat(preprocessed_img_list, dim=0)
        used_img_grid = torch.cat(image_grid_thw_list, dim=0)
        img_embedding = self.qwen.visual(used_img, grid_thw=used_img_grid)
        if isinstance(img_embedding, tuple):
            img_embedding = img_embedding[0]
        mid_dim = img_embedding.shape[0] // bz
        img_embedding = img_embedding.reshape(bz, mid_dim, -1)
        return img_embedding

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.qwen.get_input_embeddings()(tokens)

    # ----------------------------- Flow matching core -----------------------------
    def _embed_suffix(self, state, noisy_actions):
        embs = []
        pad_masks = []
        att_masks = []
        # state[:, :, [2, 9]] = 0
        state_emb = self.state_proj(state)
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        nstates = state_emb.shape[1]
        device = state_emb.device
        state_mask = torch.ones(bsize, nstates, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        att_masks += [1] + [0] * (nstates - 1)
        action_emb = self.action_in_proj(noisy_actions)
        embs.append(action_emb)
        bsize, action_dim = action_emb.shape[:2]
        action_mask = torch.ones(bsize, action_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_mask)
        att_masks += [1] + ([0] * (self.config.n_action_steps - 1))
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def _denoise_step(
        self,
        state,
        vlm_last_embed,
        x_t,
        timestep,
    ):
        suffix_embs, _, _ = self._embed_suffix(state, x_t)
        suffix_out = self.dit(
            hidden_states=suffix_embs.to(self.dit.dtype),
            encoder_hidden_states=vlm_last_embed,
            timestep=timestep,
        )
        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t

    def _sample_actions_unified(
        self,
        state,
        vlm_last_embed,
        noise=None,
    ) -> Tensor:
        bsize = state.shape[0]
        device = state.device
        if noise is None:
            actions_shape = (
                bsize,
                self.config.n_action_steps,
                self.config.max_action_dim,
            )
            noise = sample_noise(actions_shape, device)
        vlm_last_embed = self.proj_vlm_output(vlm_last_embed)
        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self._denoise_step(
                state,
                vlm_last_embed,
                x_t,
                expanded_time,
            )
            x_t += dt * v_t
            time += dt
        return x_t

    # ----------------------------- Data preparation helpers -----------------------------
    def preprocess_rb_batch(self, batch):
        image_keys = [
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        ]
        num_images = len(image_keys)
        ref_key = None
        for key in image_keys:
            if key in batch:
                ref_key = key
                break
        if ref_key is None:
            raise ValueError("No images found in batch.")
        bz = batch[ref_key].shape[0]
        device = batch[ref_key].device
        ref_shape = batch[ref_key].shape
        all_images = []
        for key in image_keys:
            if key in batch:
                all_images.append(batch[key])
            else:
                placeholder = torch.zeros(
                    ref_shape[0],
                    ref_shape[1],
                    ref_shape[2],
                    ref_shape[3],
                    device=device,
                    dtype=batch[ref_key].dtype,
                )
                all_images.append(placeholder)
        pixel_values_list = []
        image_grid_thw_list = []
        input_ids_list = []
        position_ids_list = []
        merge_size = self.image_processor.merge_size
        for i in range(bz):
            sample_pixel_values = []
            sample_grid_thws = []
            for img_batch in all_images:
                img_torch = img_batch[i]
                img_np = (img_torch.permute(1, 2, 0).cpu().numpy() * 255).astype(
                    np.uint8
                )
                img_pil = Image.fromarray(img_np)
                processed_result = self.image_processor.preprocess(
                    img_pil, return_tensors="pt"
                )
                sample_pixel_values.append(
                    processed_result["pixel_values"].to(device).contiguous()
                )
                sample_grid_thws.append(
                    processed_result["image_grid_thw"][0].to(device)
                )
            sample_pixel_values_cat = torch.cat(sample_pixel_values, dim=0)
            pixel_values_list.append(sample_pixel_values_cat)
            sample_grid_thw_stacked = torch.stack(sample_grid_thws, dim=0)
            image_grid_thw_list.append(sample_grid_thw_stacked)
            grid_thw_merged = [
                thw.prod().item() // (merge_size**2) for thw in sample_grid_thws
            ]
            task = batch["task"][i]
            image_placeholders = " ".join(["<image>"] * num_images)
            robot_type = batch["robot_type"][i]
            user_prompt = f"{image_placeholders}\nThe current robot type is {robot_type}. What is the current task?"
            input_id_dict = preprocess_qwen_visual(
                [
                    [
                        {"from": "human", "value": user_prompt},
                        {"from": "gpt", "value": task},
                    ]
                ],
                self.language_tokenizer,
                grid_thw_image=grid_thw_merged,
            )
            input_ids = input_id_dict["input_ids"]
            input_ids_list.append(input_ids.squeeze(0))
            position_ids, _ = get_rope_index_3(
                merge_size,
                input_ids,
                image_grid_thw=sample_grid_thw_stacked,
            )
            position_ids_list.append(position_ids)
        return pixel_values_list, image_grid_thw_list, input_ids_list, position_ids_list

    def process_wallx_batch(self, batch):
        bz = batch["proprioception"].shape[0]
        pixel_values = batch["pixel_values"]
        image_grid_thw = batch["image_grid_thw"]

        image_i = 0
        merge_size = self.image_processor.merge_size
        position_ids_list = []
        input_ids_list = []
        for i in range(bz):
            pattern = r"Instruction: (.*?)\n"
            match = re.search(pattern, batch["prefix_text"][i])
            task = match.group(1)

            text = batch["prefix_text"][i].split("Instruction:", 1)[0]
            text += "What is the current task?<im_end>"
            text += f"\n<im_start>gpt\n{task}<im_end>"
            input_ids = self.language_tokenizer(text)["input_ids"]
            input_ids = torch.tensor(input_ids).unsqueeze(0)

            num_images = text.count("<|vision_start|>")
            sample_grid_thw_stacked = image_grid_thw[image_i : image_i + num_images]
            image_i += num_images

            position_ids, _ = get_rope_index_3(
                merge_size,
                input_ids,
                image_grid_thw=sample_grid_thw_stacked,
            )

            position_ids_list.append(position_ids)
            input_ids_list.append(input_ids.squeeze(0))

        return pixel_values, image_grid_thw, input_ids_list, position_ids_list

    def prepare_state(self, batch):
        state = batch["proprioception"]
        if state.shape[-1] < 32:
            state = torch.cat(
                [
                    state,
                    torch.zeros(
                        state.shape[0],
                        state.shape[1],
                        32 - state.shape[-1],
                        device=state.device,
                        dtype=state.dtype,
                    ),
                ],
                dim=-1,
            )
        return state

    def prepare_actions(self, batch):
        actions = batch["action_chunk"]
        dof_mask = batch["dof_mask"]
        if actions.shape[-1] < 32:
            actions = torch.cat(
                [
                    actions,
                    torch.zeros(
                        actions.shape[0],
                        actions.shape[1],
                        32 - actions.shape[-1],
                        device=actions.device,
                        dtype=actions.dtype,
                    ),
                ],
                dim=-1,
            )
            dof_mask = torch.cat(
                [
                    dof_mask,
                    torch.zeros(
                        dof_mask.shape[0],
                        dof_mask.shape[1],
                        32 - dof_mask.shape[-1],
                        device=dof_mask.device,
                        dtype=dof_mask.dtype,
                    ),
                ],
                dim=-1,
            )
        return actions, dof_mask

    # ----------------------------- Training -----------------------------
    def forward(self, batch):
        state = self.prepare_state(batch)
        actions, dof_mask = self.prepare_actions(batch)

        pixel_values, image_grid_thw, input_ids_list, position_ids_list = (
            self.process_wallx_batch(batch)
        )

        timestep = sample_time(state.shape[0], state.device)
        noise = sample_noise(actions.shape, actions.device)
        time_expanded = timestep[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        input_ids = (
            torch.nn.utils.rnn.pad_sequence(
                input_ids_list,
                batch_first=True,
                padding_value=self.language_tokenizer.pad_token_id,
            )
            .contiguous()
            .to(pixel_values.device)
        )
        model_max_length = self.language_tokenizer.model_max_length
        input_ids = input_ids[:, :model_max_length]
        position_ids = (
            pad_and_cat(position_ids_list)[:, :, :model_max_length]
            .contiguous()
            .to(pixel_values.device)
        )
        attention_mask = input_ids.ne(self.language_tokenizer.pad_token_id)
        vlm_outputs = self.qwen.forward(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_grid_thw=image_grid_thw,
            labels=None,
            output_hidden_states=True,
        )
        num_vlm_last_embd = self.num_vlm_last_embd
        num_vlm_last_embd = min(num_vlm_last_embd, len(vlm_outputs.hidden_states))
        vlm_last_embed = torch.cat(
            vlm_outputs.hidden_states[-num_vlm_last_embd:], dim=1
        )

        vlm_last_embed = self.proj_vlm_output(vlm_last_embed)

        suffix_embs, _, _ = self._embed_suffix(state, x_t)
        suffix_out = self.dit(
            hidden_states=suffix_embs,
            encoder_hidden_states=vlm_last_embed,
            timestep=timestep,
        )
        suffix_out = suffix_out[:, 1:]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)

        flow_matching_loss = F.mse_loss(u_t, v_t, reduction="none")
        flow_matching_loss = (flow_matching_loss * dof_mask).sum() / (
            dof_mask.sum() + 1e-6
        )

        return Qwen2_5_VLACausalLMOutputWithPast(
            loss=flow_matching_loss,
            flow_loss=flow_matching_loss,
        )

    # ----------------------------- Inference -----------------------------
    def select_action(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
    ) -> Tensor:
        self.eval()
        state = self.prepare_state(batch)
        state = state.to(torch.float32)

        # Use process_wallx_batch (same as forward) instead of preprocess_rb_batch
        pixel_values, image_grid_thw, input_ids_list, position_ids_list = (
            self.process_wallx_batch(batch)
        )
        pixel_values = pixel_values.to(torch.bfloat16)

        # pixel_values and image_grid_thw are already tensors from process_wallx_batch
        input_ids = (
            torch.nn.utils.rnn.pad_sequence(
                input_ids_list,
                batch_first=True,
                padding_value=self.language_tokenizer.pad_token_id,
            )
            .contiguous()
            .to(pixel_values.device)
        )
        model_max_length = self.language_tokenizer.model_max_length
        input_ids = input_ids[:, :model_max_length]
        position_ids = (
            pad_and_cat(position_ids_list)[:, :, :model_max_length]
            .contiguous()
            .to(pixel_values.device)
        )
        attention_mask = input_ids.ne(self.language_tokenizer.pad_token_id)
        vlm_outputs = self.qwen.forward(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            image_grid_thw=image_grid_thw,
            labels=None,
            output_hidden_states=True,
        )
        num_vlm_last_embd = self.num_vlm_last_embd
        num_vlm_last_embd = min(num_vlm_last_embd, len(vlm_outputs.hidden_states))
        vlm_last_embed = torch.cat(
            vlm_outputs.hidden_states[-num_vlm_last_embd:], dim=1
        )
        actions = self._sample_actions_unified(
            state,
            vlm_last_embed,
            noise=noise,
        )
        # Use dof_mask to determine action dimension if available
        # dof_mask shape: (B, T, D), where D is the action dim per timestep
        # dof_mask=1 indicates valid dimensions
        if "dof_mask" in batch:
            dof_mask = batch["dof_mask"]  # (B, T, D)
            # Get valid action dim from first batch, first timestep
            original_action_dim = int(dof_mask[0, 0].sum().item())
        else:
            original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]
        return actions

    # ------------------------------------------------------------------------------------------------------------------
    # Checkpoint loading
    # ------------------------------------------------------------------------------------------------------------------
    @classmethod
    def from_pretrained(cls, ckpt_path: str, strict: bool = True):
        config = SpiritVLAConfig.from_pretrained(ckpt_path)
        model = cls(config)
        weight_path = os.path.join(ckpt_path, "model.safetensors")
        if not os.path.exists(weight_path):
            raise FileNotFoundError(f"model.safetensors not found in {ckpt_path}")
        # If user requests CUDA and it's available, load weights directly on GPU to avoid an extra copy.
        load_device = "cpu"
        try:
            if (
                isinstance(config.device, str)
                and config.device.startswith("cuda")
                and torch.cuda.is_available()
            ):
                load_device = config.device
        except Exception:
            load_device = "cpu"
        state_dict = safe_load_file(weight_path, device=load_device)
        model.load_state_dict(state_dict, strict=strict)
        return model
