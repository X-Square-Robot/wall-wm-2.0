import torch
import torch.nn as nn
from dataclasses import dataclass
from torch.nn import CrossEntropyLoss
from typing import Optional, List
from torchdiffeq import odeint
from typing import Union
import time

from transformers.cache_utils import Cache, DynamicCache
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    ModelOutput,
)
from transformers.masking_utils import create_causal_mask
from transformers.utils.deprecation import deprecate_kwarg
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils import is_torchdynamo_compiling


from wall_x.model.core.action.processor import ActionProcessor
from wall_x.model.qact.qwen3.configuration_qwen3_vl import Qwen3VLConfig
from wall_x.model.core.vla_mixin import ActionGenerationMixin, ActionModelMixMin
from wall_x.model.core.action.moe import TokenTypeRouter, SparseMoeBlock
from wall_x.model.core.attention.selector import (
    ATTENTION_TYPES_WITH_2D_MASK,
    ATTENTION_TYPES_WITH_FLASH_MASK,
)
from wall_x.model.core.attention.joint import JOINT_QWEN_ATTENTION_CLASSES
from wall_x.model.qact.qwen3.modeling_qwen_3_vl import (
    Qwen3VLPreTrainedModel,
    Qwen3VLModelMixin,
    Qwen3VLVisionModel,
    Qwen3VLTextConfig,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLTextAttention,
    Qwen3VLTextMLP,
)


@dataclass
class Qwen3_VLACausalLMOutputWithPast(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None

    loss: Optional[torch.FloatTensor] = None
    flow_loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    cross_entropy_loss: Optional[torch.FloatTensor] = None
    channel_loss_dict: Optional[dict[torch.FloatTensor]] = None
    channel_loss_count_dict: Optional[dict[torch.FloatTensor]] = None
    flow: Optional[torch.FloatTensor] = None


class Qwen3_VLADecoderLayer(GradientCheckpointingLayer, ActionModelMixMin):
    def __init__(self, config: Qwen3VLTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        if config.attention_moe:
            self.self_attn = JOINT_QWEN_ATTENTION_CLASSES[config._attn_implementation](
                config, layer_idx
            )
        else:
            self.self_attn = Qwen3VLTextAttention(config=config, layer_idx=layer_idx)

        if config.mlp_moe:
            self.router = TokenTypeRouter(num_experts=config.num_experts)
            self.moe = SparseMoeBlock(config, num_experts=config.num_experts)
            self.mlp = None
        else:
            self.mlp = Qwen3VLTextMLP(config)

        if config.norm_moe:
            self.input_layernorms = nn.ModuleList(
                [
                    Qwen3VLTextRMSNorm(config.dim_inputs[i], eps=config.rms_norm_eps)
                    for i in range(config.num_experts)
                ]
            )
            self.post_attention_layernorms = nn.ModuleList(
                [
                    Qwen3VLTextRMSNorm(config.dim_inputs[i], eps=config.rms_norm_eps)
                    for i in range(config.num_experts)
                ]
            )
            self.input_layernorm, self.post_attention_layernorm = None, None
        else:
            self.input_layernorm = Qwen3VLTextRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_attention_layernorm = Qwen3VLTextRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.input_layernorms, self.post_attention_layernorms = None, None

        self.config = config

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        # for vla
        token_types: Optional[torch.LongTensor] = None,
        adarms_conds: Optional[List[torch.Tensor]] = [None, None],
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states

        # TODO gated residual
        hidden_states, _, _ = self._apply_norm_moe(
            hidden_states,
            token_types,
            adarms_conds,
            self.input_layernorms,
            self.input_layernorm,
        )

        # Self Attention
        if self.config.attention_moe:
            hidden_states, _, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                # for vla
                token_types=token_types,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = residual + hidden_states  # TODO: gated residual

        # Fully Connected
        residual = hidden_states

        hidden_states, _, _ = self._apply_norm_moe(
            hidden_states,
            token_types,
            adarms_conds,
            self.post_attention_layernorms,
            self.post_attention_layernorm,
        )

        hidden_states = self._apply_mlp_moe(hidden_states, token_types)

        hidden_states = residual + hidden_states  # TODO: gated residual

        return hidden_states


class Qwen3VLATextModel(Qwen3VLPreTrainedModel, ActionModelMixMin):
    config: Qwen3VLTextConfig
    _no_split_modules = ["Qwen3_VLADecoderLayer"]

    def __init__(self, config: Qwen3VLTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )
        self.layers = nn.ModuleList(
            [
                Qwen3_VLADecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # if config.use_adarms:
        #     adarms_cond_dims = [None, config.adarms_cond_dim]
        # else:
        #     adarms_cond_dims = [None, None]

        if config.norm_moe:
            self.norms = nn.ModuleList(
                [
                    Qwen3VLTextRMSNorm(config.dim_inputs[i], eps=config.rms_norm_eps)
                    for i in range(config.num_experts)
                ]
            )
            self.norm = None
        else:
            self.norm = Qwen3VLTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.norms = None

        self._attn_implementation = config._attn_implementation

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # args for deepstack
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        # for vla
        moe_token_types: Optional[torch.LongTensor] = None,
        positional_masks: Optional[dict] = None,
        **kwargs,
    ) -> Union[tuple, BaseModelOutputWithPast]:
        r"""
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            The mask of the visual positions.
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            The deepstack visual embeddings. The shape is (num_layers, visual_seqlen, embed_dim).
            The feature is extracted from the different visual encoder layers, and fed to the decoder
            hidden states. It's from the paper DeepStack(https://arxiv.org/abs/2406.04334).
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(
                3, inputs_embeds.shape[0], -1
            )
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        if self.config._attn_implementation in ATTENTION_TYPES_WITH_2D_MASK:
            if attention_mask is not None and inputs_embeds.shape[1] > 1:
                attention_mask = self._update_joint_attention_mask_2d(
                    attention_mask=attention_mask,
                    moe_token_types=moe_token_types,
                    positional_masks=positional_masks,
                )
        elif self.config._attn_implementation in ATTENTION_TYPES_WITH_FLASH_MASK:
            attention_mask = self._update_joint_attention_flash_mask(
                attention_mask=attention_mask,
                moe_token_types=moe_token_types,
                positional_masks=positional_masks,
            )
        else:
            attention_mask = create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=text_position_ids,
            )

        if self.config._attn_implementation != "flash_attention_2":
            position_ids = self._update_position_ids(
                position_ids, moe_token_types, positional_masks
            )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                use_cache=use_cache,
                # for vla
                token_types=moe_token_types,
                # adarms_conds=None, # TODO: adarms norm
                **kwargs,
            )
            hidden_states = layer_outputs

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(
                len(deepstack_visual_embeds)
            ):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states, _, _ = self._apply_norm_moe(
            hidden_states, moe_token_types, [None, None], self.norms, self.norm
        )  # TODO: adarms norm

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    def _deepstack_process(
        self,
        hidden_states: torch.Tensor,
        visual_pos_masks: torch.Tensor,
        visual_embeds: torch.Tensor,
    ):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states


class Qwen3_VLAModel(Qwen3VLPreTrainedModel, Qwen3VLModelMixin, ActionModelMixMin):
    base_model_prefix = ""
    _checkpoint_conversion_mapping = {}
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    config: Qwen3VLConfig
    _no_split_modules = ["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"]

    def __init__(
        self,
        config,
        action_preprocessor: ActionProcessor,
    ):
        super().__init__(config)
        self.visual = Qwen3VLVisionModel._from_config(config.vision_config)
        self.language_model = Qwen3VLATextModel._from_config(config.text_config)
        self.rope_deltas = None  # cache rope_deltas here
        self.action_preprocessor = action_preprocessor

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def set_decoder(self, decoder):
        self.language_model = decoder

    def get_decoder(self):
        return self.language_model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # for vla
        moe_token_types: Optional[torch.LongTensor] = None,
        positional_masks: Optional[dict] = None,
        action_chunk: Optional[torch.FloatTensor] = None,
        proprioception: Optional[torch.FloatTensor] = None,
        dataset_names: Optional[str] = None,
        dof_mask: Optional[torch.FloatTensor] = None,
        agent_pos_mask: Optional[torch.FloatTensor] = None,
        flow_loss_mask: Optional[torch.FloatTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.get_image_features(
                pixel_values, image_grid_thw
            )
            image_embeds = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.get_video_features(
                pixel_values_videos, video_grid_thw
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            # aggregate visual_pos_masks and deepstack_visual_embeds
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(
                deepstack_image_embeds, deepstack_video_embeds
            ):
                embed_joint = img_embed.new_zeros(
                    visual_pos_masks.sum(), img_embed.shape[-1]
                ).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        # Scatter proprioception embeddings into the input embeddings
        inputs_embeds = self.scatter_proprioception_embeddings(
            input_ids, inputs_embeds, proprioception, dataset_names, agent_pos_mask
        )

        # Scatter flow and action embeddings, also retrieving auxiliary outputs
        inputs_embeds, flow, adarms_cond = self.scatter_flow_action_embeddings(
            input_ids, inputs_embeds, action_chunk, dataset_names, dof_mask
        )

        if position_ids is None:
            attention_mask_tensor = (
                attention_mask
                if not isinstance(attention_mask, dict)
                else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(
                    attention_mask_tensor[:, 0], dim1=1, dim2=2
                )
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = (
                        attention_mask_tensor
                        / torch.finfo(attention_mask_tensor.dtype).min
                    )
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (
                prefill_compiled_stage or prefill_noncompiled_stage
            ) or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            # for vla
            adarms_conds=[None, adarms_cond],
            moe_token_types=moe_token_types,
            positional_masks=positional_masks,
            **kwargs,
        )

        return Qwen3_VLACausalLMOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            flow=flow,
        )


class Qwen3_VLMoEForAction(Qwen3VLPreTrainedModel, ActionGenerationMixin):
    _checkpoint_conversion_mapping = {}
    _tied_weights_keys = ["lm_head.weight"]
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    config: Qwen3VLConfig

    def __init__(
        self,
        config,
        processor=None,
        tokenizer_mixin=None,
        **kwargs,
    ):
        super().__init__(config)
        self.action_preprocessor = ActionProcessor(config)  # action处理
        self.model = Qwen3_VLAModel(config, self.action_preprocessor)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )

        self.loss_fct = CrossEntropyLoss(reduction="none")

        # 通过 tokenizer_mixin 统一管理（兼容纯 flow 模式：mixin 为 None）
        self.processor = processor
        self.tokenizer_mixin = tokenizer_mixin
        if self.tokenizer_mixin is not None:
            self.action_tokenizer_type = self.tokenizer_mixin.tokenizer_type
            self.action_tokenizer = self.tokenizer_mixin.tokenizer
            self.action_mapper = self.tokenizer_mixin.build_action_mapper(processor)
        else:
            self.action_tokenizer_type = None
            self.action_tokenizer = None
            self.action_mapper = None
        self.define_action_token_id()
        self.model.action_token_id_set = self.action_token_id_set

        self.post_init()

    # @check_model_inputs
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        # for vla
        moe_token_types: Optional[torch.LongTensor] = None,
        positional_masks: Optional[dict] = None,
        action_chunk: Optional[torch.FloatTensor] = None,
        proprioception: Optional[torch.FloatTensor] = None,
        dataset_names: Optional[str] = None,
        dof_mask: Optional[torch.FloatTensor] = None,
        agent_pos_mask: Optional[torch.FloatTensor] = None,
        flow_loss_mask: Optional[torch.FloatTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen3_VLACausalLMOutputWithPast]:

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            # for vla
            moe_token_types=moe_token_types,
            positional_masks=positional_masks,
            action_chunk=action_chunk,
            proprioception=proprioception,
            dataset_names=dataset_names,
            dof_mask=dof_mask,
            agent_pos_mask=agent_pos_mask,
            flow_loss_mask=flow_loss_mask,
            **kwargs,
        )

        hidden_states = outputs[0]
        flow = outputs.flow

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
            )

        (
            loss,
            cross_entropy_loss,
            flow_loss,
            channel_loss_dict,
            channel_loss_count_dict,
        ) = self.compute_loss(
            hidden_states=hidden_states,
            logits=logits,
            input_ids=input_ids,
            dataset_names=dataset_names,
            labels=labels,
            action_chunk=action_chunk,
            dof_mask=dof_mask,
            flow=flow,
            flow_loss_mask=flow_loss_mask,
        )

        return Qwen3_VLACausalLMOutputWithPast(
            loss=loss,
            cross_entropy_loss=(
                cross_entropy_loss.clone() if cross_entropy_loss is not None else None
            ),
            flow_loss=flow_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
            channel_loss_dict=channel_loss_dict,
            channel_loss_count_dict=channel_loss_count_dict,
        )

    @torch.no_grad()
    def generate_flow_action(
        self,
        input_ids,
        action_horizon,
        action_dim,
        init_noise: Optional[torch.Tensor] = None,
        num_inference_timesteps: int = 10,
        padding_action: Optional[torch.Tensor] = None,
        prefix_length: Optional[int] = None,  # 前缀长度
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        moe_token_types: Optional[torch.LongTensor] = None,
        positional_masks: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        action_chunk: Optional[torch.FloatTensor] = None,
        proprioception: Optional[torch.FloatTensor] = None,
        unnorm_proprioception: Optional[torch.FloatTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        dataset_names: Optional[str] = None,
        dof_mask: Optional[torch.FloatTensor] = None,
        agent_pos_mask: Optional[torch.FloatTensor] = None,
        **kwargs,
    ):
        # 开始计时
        total_start_time = time.time()
        timing_results = {}

        # assert self.config._attn_implementation == "sdpa", "generate_flow_action only support sdpa attn implementation"
        batch_size = (
            input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        )
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # 计时：输入嵌入处理
        if inputs_embeds is None:
            inputs_embeds = self.model.get_input_embeddings()(input_ids)

        image_mask = None
        video_mask = None

        if pixel_values is not None:
            image_embeds, deepstack_image_embeds = self.model.get_image_features(
                pixel_values, image_grid_thw
            )
            image_embeds = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.model.get_video_features(
                pixel_values_videos, video_grid_thw
            )
            video_embeds = torch.cat(video_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None and video_mask is not None:
            # aggregate visual_pos_masks and deepstack_visual_embeds
            image_mask = image_mask[..., 0]
            video_mask = video_mask[..., 0]
            visual_pos_masks = image_mask | video_mask
            deepstack_visual_embeds = []
            image_mask_joint = image_mask[visual_pos_masks]
            video_mask_joint = video_mask[visual_pos_masks]
            for img_embed, vid_embed in zip(
                deepstack_image_embeds, deepstack_video_embeds
            ):
                embed_joint = img_embed.new_zeros(
                    visual_pos_masks.sum(), img_embed.shape[-1]
                ).to(img_embed.device)
                embed_joint[image_mask_joint, :] = img_embed
                embed_joint[video_mask_joint, :] = vid_embed
                deepstack_visual_embeds.append(embed_joint)
        elif image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds
        elif video_mask is not None:
            video_mask = video_mask[..., 0]
            visual_pos_masks = video_mask
            deepstack_visual_embeds = deepstack_video_embeds

        # Scatter proprioception embeddings into the input embeddings
        inputs_embeds = self.model.scatter_proprioception_embeddings(
            input_ids, inputs_embeds, proprioception, dataset_names, agent_pos_mask
        )

        # Scatter flow and action embeddings, also retrieving auxiliary outputs
        inputs_embeds, flow, adarms_cond = self.model.scatter_flow_action_embeddings(
            input_ids, inputs_embeds, action_chunk, dataset_names, dof_mask
        )

        if position_ids is None:
            attention_mask_tensor = (
                attention_mask
                if not isinstance(attention_mask, dict)
                else attention_mask["full_attention"]
            )
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = torch.diagonal(
                    attention_mask_tensor[:, 0], dim1=1, dim2=2
                )
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = (
                        attention_mask_tensor
                        / torch.finfo(attention_mask_tensor.dtype).min
                    )
                    attention_mask_tensor = (1.0 - attention_mask_tensor).int()

            # Calculate RoPE index once per generation in the pre-fill stage only.
            # When compiling, we can't check tensor values thus we check only input length
            # It is safe to assume that `length!=1` means we're in pre-fill because compiled
            # models currently cannot do asssisted decoding
            prefill_compiled_stage = is_torchdynamo_compiling() and (
                (input_ids is not None and input_ids.shape[1] != 1)
                or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
            )
            prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
                (cache_position is not None and cache_position[0] == 0)
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            )
            if (
                prefill_compiled_stage or prefill_noncompiled_stage
            ) or self.model.rope_deltas is None:
                position_ids, rope_deltas = self.model.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.model.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.model.rope_deltas).to(
                        inputs_embeds.device
                    )
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        # 根据dof mask自动生成padding action
        if not dof_mask.all():
            padding_action = (
                torch.zeros((1, dof_mask.shape[-1]))
                .to(dof_mask.device)
                .to(torch.float32)
            )
            padding_action = self.action_preprocessor.normalizer_action.normalize_data(
                padding_action, dataset_names
            )
        else:
            padding_action = None

        # 计时：动作初始化
        action_init_start_time = time.time()
        if action_chunk is not None:
            action_chunk = action_chunk.to(inputs_embeds.device).to(torch.float32)

        output = {}
        if init_noise is not None:
            noisy_action = init_noise.to(
                device=inputs_embeds.device, dtype=torch.float32
            ).clone()
            assert noisy_action.shape == (batch_size, action_horizon, action_dim), (
                f"init_noise shape {tuple(noisy_action.shape)} != "
                f"{(batch_size, action_horizon, action_dim)}"
            )
        else:
            noisy_action = torch.randn(
                size=(batch_size, action_horizon, action_dim),
                dtype=torch.float32,
                device=inputs_embeds.device,
            )
        dof_mask = dof_mask.to(inputs_embeds.device).to(torch.float32)

        times = self.action_preprocessor.get_inference_times(
            num_inference_timesteps, inputs_embeds.device, torch.float32
        )
        dt = times[1] - times[0]
        time_0 = times[0].unsqueeze(0).repeat(noisy_action.shape[0])
        action_embed, adarms_cond = self.action_preprocessor.step(
            timestep=time_0, noisy_action=noisy_action, dof_mask=dof_mask
        )
        action_embed = action_embed.reshape(-1, inputs_embeds.shape[-1]).to(
            inputs_embeds.dtype
        )
        flow_action_mask = input_ids == self.action_token_id_set["action_token_id"]
        inputs_embeds[flow_action_mask] = action_embed

        timing_results["action_initialization"] = time.time() - action_init_start_time

        # 计时：预取前向计算
        prefetch_start_time = time.time()
        prefetch_output = self.model.language_model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=inputs_embeds,
            moe_token_types=moe_token_types,
            positional_masks=positional_masks,
            use_cache=True,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            adarms_conds=[None, adarms_cond],
        )
        hidden_states = prefetch_output.last_hidden_state
        prefix_kv_cache = prefetch_output.past_key_values

        action_hidden_states = hidden_states[flow_action_mask].to(torch.float32)
        action_pred = self.action_preprocessor.action_proj_back(
            action_hidden_states[:, : self.action_preprocessor.action_hidden_size]
        )

        if getattr(self.config, "use_x_pred", False):
            v_0 = action_pred - noisy_action.reshape(-1, noisy_action.shape[-1])
        else:
            v_0 = action_pred

        if padding_action is not None:
            v_padding = padding_action - noisy_action
            v_0 = (v_padding) * (1 - dof_mask) + v_0 * dof_mask

        noisy_action = noisy_action + dt * v_0.reshape(
            batch_size, action_horizon, action_dim
        )

        timing_results["prefetch_forward"] = time.time() - prefetch_start_time

        # 计时：KV缓存预处理
        cache_prep_start_time = time.time()

        if prefix_length is None:
            has_true = flow_action_mask.any(dim=1)
            prefix_length = torch.argmax(flow_action_mask.float(), dim=1, keepdim=True)
            prefix_length[~has_true] = flow_action_mask.shape[1]
            prefix_length = prefix_length[0]

        # support different transformers versions
        if hasattr(prefix_kv_cache, "key_cache"):
            for layer_i in range(len(prefix_kv_cache.key_cache)):
                prefix_kv_cache.key_cache[layer_i] = prefix_kv_cache.key_cache[layer_i][
                    :, :, :prefix_length, :
                ]
                prefix_kv_cache.value_cache[layer_i] = prefix_kv_cache.value_cache[
                    layer_i
                ][:, :, :prefix_length, :]
        else:
            for layer_i in range(len(prefix_kv_cache.layers)):
                prefix_kv_cache.layers[layer_i].keys = prefix_kv_cache.layers[
                    layer_i
                ].keys[:, :, :prefix_length, :]
                prefix_kv_cache.layers[layer_i].values = prefix_kv_cache.layers[
                    layer_i
                ].values[:, :, :prefix_length, :]

        postfix_position_ids = position_ids[:, :, prefix_length:]
        postfix_inputs_embeds = inputs_embeds[:, prefix_length:, :]
        postfix_attention_mask = attention_mask[:, prefix_length:]
        postfix_moe_token_types = moe_token_types[:, prefix_length:]
        postfix_input_ids = input_ids[:, prefix_length:]

        pad_token_id = self.processor.tokenizer.pad_token_id
        padding_mask = input_ids == pad_token_id

        # prefix_length, postfix_length = prefix_indices.shape[0], postfix_indices.shape[0]

        postfix_length = input_ids.shape[-1] - prefix_length
        _postfix_attention_mask = torch.ones(
            (batch_size, postfix_length, prefix_length + postfix_length),
            dtype=torch.bool,
            device=postfix_attention_mask.device,
        )

        # 使用padding mask将对应的行和列设置为false
        # 获取postfix部分的padding mask
        postfix_padding_mask = padding_mask[
            :, prefix_length:
        ]  # [batch_size, postfix_length]
        full_padding_mask = padding_mask  # [batch_size, prefix_length + postfix_length]

        # causal mask for postfix attention
        if self.config.causal_action_attention_mask:
            _postfix_attention_mask[:, :, prefix_length:] = torch.tril(
                torch.ones(
                    (postfix_length, postfix_length),
                    dtype=torch.bool,
                    device=postfix_attention_mask.device,
                )
            )

        # 对每个batch处理
        for batch_idx in range(padding_mask.shape[0]):
            # 将padding位置对应的行设置为False (query位置为padding)
            _postfix_attention_mask[batch_idx, postfix_padding_mask[batch_idx], :] = (
                False
            )
            # 将padding位置对应的列设置为False (key位置为padding)
            _postfix_attention_mask[batch_idx, :, full_padding_mask[batch_idx]] = False

        timing_results["cache_preprocessing"] = time.time() - cache_prep_start_time

        # 计时：ODE积分
        ode_start_time = time.time()

        def step_with_kvcache(timestep, noisy_action):
            action_mask = (
                postfix_input_ids == self.action_token_id_set["action_token_id"]
            )
            assert action_mask.any(), "No action token found in input_ids"
            timestep = timestep.unsqueeze(0).repeat(noisy_action.shape[0])
            action_embed, adarms_cond = self.action_preprocessor.step(
                timestep=timestep, noisy_action=noisy_action, dof_mask=dof_mask
            )
            action_embed = action_embed.reshape(-1, postfix_inputs_embeds.shape[-1])

            # 创建临时的inputs_embeds副本以确保线程安全
            temp_inputs_embeds = postfix_inputs_embeds.clone()
            temp_inputs_embeds[action_mask] = action_embed.to(temp_inputs_embeds.dtype)

            transformer_outputs = self.model.language_model(
                input_ids=None,
                attention_mask=_postfix_attention_mask,
                position_ids=postfix_position_ids,
                past_key_values=prefix_kv_cache,
                inputs_embeds=temp_inputs_embeds,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
                adarms_conds=[None, adarms_cond],
                moe_token_types=postfix_moe_token_types,
            )

            hidden_states = transformer_outputs.last_hidden_state

            action_hidden_states = hidden_states[action_mask].to(torch.float32)
            action_pred = self.action_preprocessor.action_proj_back(
                action_hidden_states[:, : self.action_preprocessor.action_hidden_size]
            )
            if getattr(self.config, "use_x_pred", False):
                v_t = (action_pred - noisy_action) / torch.clamp(1 - timestep, min=0.05)
            else:
                v_t = action_pred

            if padding_action is not None:
                v_t = (v_padding) * (1 - dof_mask) + v_t * dof_mask

            return v_t.reshape(batch_size, action_horizon, action_dim)

        action_trajectory = odeint(
            step_with_kvcache, noisy_action, times[1:], method="euler"
        )

        timing_results["ode_integration"] = time.time() - ode_start_time

        # 计时：后处理
        postprocess_start_time = time.time()
        predict_action_norm = action_trajectory[-1]
        output["predict_action_norm"] = predict_action_norm
        if action_chunk is not None:
            output["gt_action_norm"] = action_chunk
        predict_action = self.action_preprocessor.normalizer_action.unnormalize_data(
            predict_action_norm, dataset_names
        )
        output["predict_action"] = predict_action
        # normalize action chunk to get gt_action
        if action_chunk is not None:
            output["gt_action"] = (
                self.action_preprocessor.normalizer_action.unnormalize_data(
                    action_chunk, dataset_names
                )
            )

        timing_results["postprocessing"] = time.time() - postprocess_start_time
        timing_results["total_time"] = time.time() - total_start_time

        # 添加计时结果到输出
        output["timing_results"] = timing_results

        return output

    def rename_vlm_weights_for_vla(self, merged_weights):
        renamed_weights = {}
        # Rename weights
        for key, value in merged_weights.items():
            if (
                key.startswith("model.language_model.layers")
                and "mlp." in key
                and self.config.mlp_moe
            ):
                # Parse layer number
                layer_num = key.split(".layers.")[1].split(".mlp")[0]
                # Replace mlp with moe.experts.0
                new_key = key.replace(
                    f"layers.{layer_num}.mlp.", f"layers.{layer_num}.moe.experts.0."
                )
                renamed_weights[new_key] = value
            elif (
                key.startswith("model.language_model.layers")
                and "self_attn." in key
                and self.config.attention_moe
            ):
                layer_num = key.split(".layers.")[1].split(".self_attn")[0]
                proj_types = ["q_proj", "k_proj", "v_proj", "o_proj"]
                for proj in proj_types:
                    if proj in key:
                        new_key = key.replace(
                            f"layers.{layer_num}.self_attn.{proj}",
                            f"layers.{layer_num}.self_attn.{proj}_experts.0",
                        )
                        renamed_weights[new_key] = value
                        break

                proj_types = ["q_norm", "k_norm"]
                for proj in proj_types:
                    if proj in key:
                        new_key = key.replace(
                            f"layers.{layer_num}.self_attn.{proj}",
                            f"layers.{layer_num}.self_attn.{proj}s.0",
                        )
                        renamed_weights[new_key] = value
                        break
            elif (
                self.config.norm_moe
                and key.startswith("model.language_model")
                and ".input_layernorm." in key
            ):
                new_key = key.replace("input_layernorm", "input_layernorms.0")
                renamed_weights[new_key] = value
            elif (
                self.config.norm_moe
                and key.startswith("model.language_model")
                and ".post_attention_layernorm." in key
            ):
                new_key = key.replace(
                    "post_attention_layernorm", "post_attention_layernorms.0"
                )
                renamed_weights[new_key] = value
            elif (
                self.config.norm_moe
                and key.startswith("model.language_model")
                and ".norm." in key
            ):
                new_key = key.replace("norm", "norms.0")
                renamed_weights[new_key] = value
            else:
                # Keep other weight names unchanged
                renamed_weights[key] = value

        return renamed_weights
