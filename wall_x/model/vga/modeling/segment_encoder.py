import torch

from wall_x.model.vga.data_utils import build_prompt_from_data


class SegmentInputEncoder:
    """Encode/pack per-segment VAE, CLIP, text and action inputs.

    Extracted verbatim from ``WanTrainingModule`` for the seg-isolated
    training path. Holds exactly the dependencies the moved helpers read
    (the pipeline plus the prompt/segment config) under their original
    attribute names, so the method bodies stay byte-identical to the source.
    """

    def __init__(
        self,
        pipe,
        *,
        prompt_template=None,
        qwen25_prompt_template=None,
        prompt_priority_order=None,
        segment_mode=None,
    ):
        self.pipe = pipe
        self.prompt_template = prompt_template
        self.qwen25_prompt_template = qwen25_prompt_template
        self.prompt_priority_order = prompt_priority_order
        self.segment_mode = segment_mode

    def _encode_segment_latents(self, input_video, segment_frame_boundaries):
        """Encode each segment independently and concatenate it in pack order."""
        pipe = self.pipe
        device = pipe.device
        dtype = pipe.torch_dtype
        num_views = len(input_video)
        batch_size = input_video[0].shape[0]
        video_stacked = torch.stack(input_video, dim=1)
        video_flat = video_stacked.reshape(
            batch_size * num_views,
            *video_stacked.shape[2:],
        )
        video_bchw = (
            video_flat.permute(0, 4, 1, 2, 3).to(device=device, dtype=dtype) / 255.0
        )
        video_bchw = video_bchw * 2.0 - 1.0

        pipe.load_models_to_device(["vae"])
        segment_latents = []
        seg_latent_boundaries = []
        latent_offset = 0
        for seg_start, seg_end in segment_frame_boundaries:
            seg_video = video_bchw[:, :, seg_start:seg_end]
            with torch.no_grad():
                seg_latents = pipe.vae.encode(seg_video, device=device)
            seg_latents = seg_latents.to(dtype=dtype, device=device)
            segment_frames = seg_latents.shape[2]
            segment_latents.append(seg_latents)
            seg_latent_boundaries.append(
                (latent_offset, latent_offset + segment_frames)
            )
            latent_offset += segment_frames
        return (
            video_stacked,
            torch.cat(segment_latents, dim=2),
            seg_latent_boundaries,
        )

    @staticmethod
    def _build_segment_first_frame_condition(
        input_latents,
        seg_latent_boundaries,
    ):
        """Build the image-conditioned ``[mask, clean latent]`` tensor."""
        batch_views, channels, _, height, width = input_latents.shape
        y_parts = []
        for seg_start, seg_end in seg_latent_boundaries:
            segment_frames = seg_end - seg_start
            clean = input_latents.new_zeros(
                batch_views,
                channels,
                segment_frames,
                height,
                width,
            )
            clean[:, :, 0:1] = input_latents[:, :, seg_start : seg_start + 1]
            mask = input_latents.new_zeros(
                batch_views,
                4,
                segment_frames,
                height,
                width,
            )
            mask[:, :, 0:1] = 1.0
            y_parts.append(torch.cat([mask, clean], dim=1))
        return torch.cat(y_parts, dim=2)

    @staticmethod
    def _copy_segment_action_inputs(inputs_shared, data):
        """Copy optional action/state metadata after unwrapping the B=1 pack."""
        seg_action_bnd = data.get("segment_action_boundaries")
        if isinstance(seg_action_bnd, list) and len(seg_action_bnd) > 0:
            sample0 = (
                seg_action_bnd[0]
                if isinstance(seg_action_bnd[0], list)
                else seg_action_bnd
            )
            if sample0:
                inputs_shared["segment_action_boundaries"] = [
                    tuple(int(x) for x in pair) for pair in sample0
                ]

        # per-segment agent_pos (optional)
        aps_per_seg = data.get("agent_pos_per_segment")
        if aps_per_seg is not None and len(aps_per_seg) > 0:
            sample0_aps = aps_per_seg[0]
            if sample0_aps is not None:
                inputs_shared["agent_pos_per_segment"] = sample0_aps.unsqueeze(0)

        ah_per_seg = data.get("action_history_per_segment")
        if ah_per_seg is not None and len(ah_per_seg) > 0:
            sample0_ah = ah_per_seg[0]
            if sample0_ah is not None:
                inputs_shared["action_history_per_segment"] = sample0_ah.unsqueeze(0)

    def _resolve_segment_prompts(self, data):
        """Resolve every segment prompt exactly like the non-packed path."""
        seg_instructions = data.get("segment_instructions")
        if seg_instructions and isinstance(seg_instructions[0], list):
            seg_instructions = seg_instructions[0]
        seg_prompt_fields = data.get("segment_prompt_fields")
        if seg_prompt_fields and isinstance(seg_prompt_fields[0], list):
            seg_prompt_fields = seg_prompt_fields[0]
        if seg_prompt_fields:
            seg_prompts = [
                build_prompt_from_data(
                    f,
                    use_qwen25=getattr(self.pipe, "use_qwen25", False),
                    prompt_template=self.prompt_template,
                    qwen25_prompt_template=self.qwen25_prompt_template,
                    prompt_priority_order=getattr(self, "prompt_priority_order", None),
                )
                for f in seg_prompt_fields
            ]
            if seg_instructions:
                seg_prompts = [
                    prompt
                    or (
                        seg_instructions[index] if index < len(seg_instructions) else ""
                    )
                    for index, prompt in enumerate(seg_prompts)
                ]
        else:
            seg_prompts = list(seg_instructions) if seg_instructions else []
        return seg_prompts

    def _encode_segment_clip(self, video_stacked, segment_frame_boundaries):
        """Encode each segment's first frame for image-conditioned backbones."""
        pipe = self.pipe
        pipe.load_models_to_device(["image_encoder"])
        clip_per_segment = []
        for seg_start, _ in segment_frame_boundaries:
            obs_frame = video_stacked[0, :, seg_start]
            obs_chw = (
                obs_frame.permute(0, 3, 1, 2).to(
                    device=pipe.device,
                    dtype=pipe.torch_dtype,
                )
                / 255.0
            )
            with torch.no_grad():
                clip_feat = pipe.image_encoder.encode_image([obs_chw])
            clip_per_segment.append(clip_feat.to(dtype=pipe.torch_dtype))
        return clip_per_segment

    TEXT_ENCODE_CHUNK = 32

    def _prompter_supports_batch(self):
        prompter = self.pipe.prompter
        return not (
            getattr(prompter, "use_qwen25", False)
            or getattr(prompter, "use_qwen35", False)
        )

    def _encode_prompt_list(self, prompts):
        pipe = self.pipe
        out = []
        if self._prompter_supports_batch():
            for start in range(0, len(prompts), self.TEXT_ENCODE_CHUNK):
                chunk = prompts[start : start + self.TEXT_ENCODE_CHUNK]
                with torch.no_grad():
                    emb = pipe.prompter.encode_prompt(chunk, device=pipe.device)
                if isinstance(emb, tuple):
                    emb = emb[0]
                if emb.shape[0] != len(chunk):
                    raise RuntimeError(
                        "encode_prompt returned batch "
                        f"{emb.shape[0]} for {len(chunk)} prompts"
                    )
                emb = emb.to(dtype=pipe.torch_dtype)
                out.extend(emb[i : i + 1] for i in range(len(chunk)))
            return out
        for prompt in prompts:
            with torch.no_grad():
                emb = pipe.prompter.encode_prompt(prompt, device=pipe.device)
            if isinstance(emb, tuple):
                emb = emb[0]
            out.append(emb.to(dtype=pipe.torch_dtype))
        return out

    def _encode_segment_text(self, prompts):
        """Encode per-segment prompts without changing their pack order."""
        prompts = list(prompts)
        if not prompts:
            return []
        pipe = self.pipe
        pipe.load_models_to_device(["text_encoder"])
        unique = list(dict.fromkeys(prompts))
        encoded = dict(zip(unique, self._encode_prompt_list(unique)))
        return [encoded[p] for p in prompts]

    def _encode_global_prompt(self, inputs_shared, inputs_posi, data):
        prompt = data.get("prompt", data.get("caption", ""))
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        inputs_posi["prompt"] = prompt
        inputs_shared["context"] = None

    def encode(self, inputs_shared, inputs_posi, data, segment_frame_boundaries):
        """Build isolated latent, image, text, and action inputs for one pack."""
        pipe = self.pipe
        dit = getattr(pipe, "dit", None)
        has_image_input = bool(getattr(dit, "has_image_input", True))
        needs_clip = bool(getattr(dit, "require_clip_embedding", True)) and (
            getattr(pipe, "image_encoder", None) is not None
        )

        video_stacked, input_latents, latent_boundaries = self._encode_segment_latents(
            inputs_shared["input_video"],
            segment_frame_boundaries,
        )
        image_condition = (
            self._build_segment_first_frame_condition(
                input_latents,
                latent_boundaries,
            )
            if has_image_input
            else None
        )
        inputs_shared.update(
            {
                "input_latents": input_latents,
                "noise": torch.randn_like(input_latents),
                "y": image_condition,
                "segment_latent_boundaries": latent_boundaries,
            }
        )
        self._copy_segment_action_inputs(inputs_shared, data)

        segment_prompts = self._resolve_segment_prompts(data)
        inputs_shared["clip_per_segment"] = (
            self._encode_segment_clip(
                video_stacked,
                segment_frame_boundaries,
            )
            if needs_clip
            else None
        )
        inputs_shared["text_per_segment"] = self._encode_segment_text(segment_prompts)
        self._encode_global_prompt(inputs_shared, inputs_posi, data)
        inputs_shared["segment_mode"] = self.segment_mode
