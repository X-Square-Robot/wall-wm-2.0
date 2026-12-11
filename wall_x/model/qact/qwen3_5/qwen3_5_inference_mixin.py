import torch
from typing import Optional
from torchdiffeq import odeint


class Qwen3_5VLAInferenceMixin:

    @torch.no_grad()
    def generate_text(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        pixel_values_history: Optional[torch.Tensor] = None,
        image_grid_thw_history: Optional[torch.LongTensor] = None,
        history_image_mask: Optional[torch.Tensor] = None,
        proprioception: Optional[torch.FloatTensor] = None,
        dataset_names: Optional[str] = None,
        dof_mask: Optional[torch.FloatTensor] = None,
        agent_pos_mask: Optional[torch.FloatTensor] = None,
        prefix_length: Optional[int] = None,
        gt_output_ids: Optional[torch.LongTensor] = None,
        re_generate: bool = False,
        **kwargs,
    ):
        """生成文本（VQA），参考 Qwen2.5 的 generate_text 实现。"""
        # 截取 prefix 部分
        if prefix_length is not None:
            input_ids, _gt_output_ids = (
                input_ids[:, :prefix_length],
                input_ids[:, prefix_length:],
            )
            gt_output_ids = (
                gt_output_ids if gt_output_ids is not None else _gt_output_ids
            )
            attention_mask = (
                attention_mask[:, :prefix_length]
                if attention_mask is not None
                else None
            )
        else:
            prefix_length = input_ids.shape[1]

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "pixel_values_videos": pixel_values_videos,
            "image_grid_thw": image_grid_thw,
            "video_grid_thw": video_grid_thw,
            "pixel_values_history": pixel_values_history,
            "image_grid_thw_history": image_grid_thw_history,
            "history_image_mask": history_image_mask,
            "proprioception": proprioception,
            "dataset_names": dataset_names,
            "dof_mask": dof_mask,
            "agent_pos_mask": agent_pos_mask,
        }
        # 移除 None 值，避免传入不必要的参数
        batch = {k: v for k, v in batch.items() if v is not None}

        predict_output_ids = self.generate(
            **batch,
            max_new_tokens=100,
            eos_token_id=[self.processor.tokenizer.eos_token_id],
            use_cache=True,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            temperature=1.0 if not re_generate else 0.7,
            do_sample=False if not re_generate else True,
        )

        input_text = self.processor.batch_decode(
            input_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        if gt_output_ids is not None and gt_output_ids.shape[-1] != 0:
            gt_output_text = self.processor.batch_decode(
                gt_output_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=True,
            )
        else:
            gt_output_text = None
        predict_output_text = self.processor.batch_decode(
            predict_output_ids[:, prefix_length:],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=True,
        )

        return {
            "input_text": input_text,
            "gt_output_text": gt_output_text,
            "predict_output_text": predict_output_text,
            "predict_output_ids": predict_output_ids,
        }

    @torch.no_grad()
    def generate_flow_action(
        self,
        **kwargs,
    ):
        return self.generate_flow_action_no_cache(**kwargs)

    @torch.no_grad()
    def generate_flow_action_no_cache(
        self,
        input_ids,
        action_horizon,
        action_dim,
        init_noise: Optional[torch.Tensor] = None,
        # vlm
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        # for history observation
        pixel_values_history: torch.Tensor | None = None,
        image_grid_thw_history: torch.LongTensor | None = None,
        history_image_mask: torch.Tensor | None = None,
        # for vla
        num_inference_timesteps: int = 10,
        dof_mask: Optional[torch.Tensor] = None,
        proprioception: Optional[torch.FloatTensor] = None,
        agent_pos_mask: Optional[torch.Tensor] = None,
        dataset_names: Optional[str] = None,
        action_chunk: Optional[torch.FloatTensor] = None,
        **kwargs,
    ):
        batch_size = (
            input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds"
            )

        if inputs_embeds is None:
            inputs_embeds = self.model.get_input_embeddings()(input_ids)

        if pixel_values is not None:
            image_outputs = self.model.get_image_features(
                pixel_values,
                image_grid_thw,
                pixel_values_history=pixel_values_history,
                image_grid_thw_history=image_grid_thw_history,
                history_image_mask=history_image_mask,
            )
            image_embeds = image_outputs.pooler_output
            image_embeds = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_outputs = self.model.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True
            )
            video_embeds = video_outputs.pooler_output
            video_embeds = torch.cat(video_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        inputs_embeds = self.model.scatter_proprioception_embeddings(
            input_ids, inputs_embeds, proprioception, dataset_names, agent_pos_mask
        )

        if position_ids is None:
            position_ids = self.model.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                # past_key_values=past_key_values,
                # mm_token_type_ids=mm_token_type_ids,
            )

        if dof_mask is None:
            dof_mask = torch.ones(action_dim, device=inputs_embeds.device)

        # initialize action from noise (caller-provided for reproducible /
        # batch-invariant sampling, else randn)
        if init_noise is not None:
            noise = init_noise.to(device=inputs_embeds.device, dtype=torch.float32)
            assert noise.shape == (batch_size, action_horizon, action_dim), (
                f"init_noise shape {tuple(noise.shape)} != "
                f"{(batch_size, action_horizon, action_dim)}"
            )
        else:
            noise = torch.randn(
                size=(batch_size, action_horizon, action_dim),
                dtype=torch.float32,
                device=inputs_embeds.device,
            )
        noisy_action = noise.clone()
        dof_mask = dof_mask.to(inputs_embeds.device).to(torch.float32)

        times = self.action_preprocessor.get_inference_times(
            num_inference_timesteps, inputs_embeds.device, torch.float32
        )
        action_mask = input_ids == self.action_token_id_set["action_token_id"]

        # process padding action dims
        has_padding_dims = not bool(dof_mask.all().item())
        v_padding = None
        if has_padding_dims:
            padding_action = (
                torch.zeros((1, dof_mask.shape[-1]))
                .to(dof_mask.device)
                .to(torch.float32)
            )
            padding_action = self.action_preprocessor.normalizer_action.normalize_data(
                padding_action, dataset_names
            )
            v_padding = padding_action - noisy_action

        def step(timestep, noisy_action):
            timestep = timestep.unsqueeze(0).repeat(noisy_action.shape[0])
            noisy_action_embeds, adarms_cond = self.action_preprocessor.step(
                timestep=timestep,
                noisy_action=noisy_action,
                dof_mask=dof_mask,
            )
            noisy_action_embeds = noisy_action_embeds[
                :, :, : self.config.vla_config.dim_inputs[1]
            ].to(inputs_embeds.dtype)

            model_output = self.model.language_model(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                # past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                # cache_position=cache_position,
                # for vla
                action_embeds=noisy_action_embeds,
                action_mask=action_mask,
                adarms_conds=adarms_cond,
            )

            action_embeds = model_output.action_embeds
            action_embeds = action_embeds.to(torch.float32)
            action_pred = self.action_preprocessor.action_proj_back(action_embeds)

            if getattr(self.config.vla_config, "use_x_pred", False):
                # v_t = action_pred - noise.reshape(-1, noise.shape[-1])
                # view timestep to (B,1,1) so it broadcasts over (B,H,D) for
                # batch_size > 1 (bs==1 is numerically unchanged).
                v_t = (action_pred - noisy_action) / torch.clamp(
                    1 - timestep.view(batch_size, 1, 1), min=0.05
                )
            else:
                v_t = action_pred

            if has_padding_dims and v_padding is not None:
                v_t = (v_padding) * (1 - dof_mask) + v_t * dof_mask

            return v_t.reshape(batch_size, action_horizon, action_dim)

        action_trajectory = odeint(step, noisy_action, times, method="euler")

        predict_action_norm = action_trajectory[-1]
        predict_action = self.action_preprocessor.normalizer_action.unnormalize_data(
            predict_action_norm, dataset_names
        )

        output = {}
        output["predict_action_norm"] = predict_action_norm
        if action_chunk is not None:
            output["gt_action_norm"] = action_chunk
        output["predict_action"] = predict_action
        # normalize action chunk to get gt_action
        if action_chunk is not None:
            output["gt_action"] = (
                self.action_preprocessor.normalizer_action.unnormalize_data(
                    action_chunk, dataset_names
                )
            )

        return output
