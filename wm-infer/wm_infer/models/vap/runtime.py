"""Encode VAP observations and sample A0 or A1 with the checkpoint's action scale."""
import torch

from .acceleration.exact_input import ExactUint8Preprocessor
from .inference import FullForwardSamplingModel
from .prompt import build_prompt_from_data
from .statistics import _validate_serving_normalizer_contract


class Runtime:
    def __init__(self, cfg, model, normalizer_action, normalizer_key, device, *,
                 view_ids=(1, 0, 2), use_kv_cache=True, vae_tiled=False, fast_uint8_input=True):
        self.cfg, self.device = cfg, torch.device(device)
        self.model = FullForwardSamplingModel(model)
        self.dtype = model.torch_dtype
        self.normalizer_action, self.normalizer_key = normalizer_action, normalizer_key
        _validate_serving_normalizer_contract(cfg, normalizer_action, normalizer_key)
        self.view_ids = tuple(view_ids)
        if len(self.view_ids) != 3 or not all(0 <= i < cfg.model.max_views for i in self.view_ids):
            raise ValueError("checkpoint requires three valid camera IDs")
        self.action_steps_per_chunk = cfg.model.action_steps_per_chunk
        self.video_frames_per_chunk = cfg.model.video_frames_per_chunk
        self.vae_temporal_stride = cfg.model.vae_temporal_stride
        self.use_kv_cache, self.vae_tiled = use_kv_cache, vae_tiled
        self.fast_uint8_input = fast_uint8_input
        self._uint8_preprocessor = ExactUint8Preprocessor(direct_uint8=cfg.action_format == "mixed_local_v16a32")

    def encode_text(self, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty string")
        config = self.model.config
        prompts = build_prompt_from_data({"instruction": [instruction.strip()]}, use_qwen25=False,
                                         prompt_template=config.prompt_template,
                                         prompt_priority_order=config.prompt_priority_order)
        text = self.model.prompter.encode_prompt(prompts, device=self.device, dtype=self.dtype)
        if text.hidden_states.shape != (1, config.text_feature_seq_len, config.text_feature_hidden_dim):
            raise ValueError("text features disagree with checkpoint conditioning shape")
        return text

    @torch.no_grad()
    def encode_video(self, video):
        pixels = torch.as_tensor(video)
        expected = (self.cfg.model.height, self.cfg.model.width, 3)
        if (pixels.ndim != 5 or pixels.shape[0] != 3 or pixels.shape[1] not in (1, self.video_frames_per_chunk + 1)
                or pixels.shape[2:] != expected):
            raise ValueError(f"expected three RGB cameras, one or 17 frames, each {expected}")
        if pixels.dtype != torch.uint8:
            if not pixels.is_floating_point():
                raise TypeError("RGB must be uint8 or floating point")
            if not torch.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
                raise ValueError("float RGB must be finite in [0,1]")
        flat = self._uint8_preprocessor(pixels, device=self.device, dtype=self.dtype) if self.fast_uint8_input else None
        if flat is None:
            flat = self._uint8_preprocessor.normalize(pixels, self.device, self.dtype).permute(0, 4, 1, 2, 3)
        latent = self.model.vae.encode(flat, device=self.device, tiled=self.vae_tiled).to(self.device, self.dtype)
        if latent.shape[2] != (pixels.shape[1] - 1) // self.vae_temporal_stride + 1:
            raise RuntimeError("unexpected VAE temporal compression")
        return latent.unsqueeze(0)

    def _sample_args(self, text, seed):
        return dict(view_ids=torch.tensor([self.view_ids], device=self.device, dtype=torch.long),
                    text_context=text, generator=torch.Generator(device=self.device).manual_seed(seed),
                    use_kv_cache=self.use_kv_cache)

    def _chunk(self, sample):
        value = sample.generated_chunk.detach().float().cpu()
        if value.shape != (1, self.action_steps_per_chunk, self.cfg.action_dim):
            raise RuntimeError(f"unexpected action shape {tuple(value.shape)}")
        return value[0]

    @torch.no_grad()
    def sample_first_action(self, observation, *, text_context, seed):
        latent = self.encode_video(observation)
        if latent.shape[3] != 1:
            raise ValueError("A0 requires one current frame per camera")
        sample = self.model.sample_first_action_chunk_given_video(condition_video_latents=latent,
                                                                  **self._sample_args(text_context, seed))
        return self._chunk(sample)

    @torch.no_grad()
    def sample_next_action(self, video, previous_normalized_action, *, text_context, seed):
        latent = self.encode_video(video)
        if latent.shape[3] != 1 + self.video_frames_per_chunk // self.vae_temporal_stride:
            raise ValueError("A1 requires the anchor followed by all 16 measured frames")
        previous = self._action_tensor(previous_normalized_action).to(self.device, self.dtype)
        sample = self.model.sample_next_action_chunk_given_prefix(
            condition_video_latents=latent[:, :, :, :1], clean_prefix_video_latents=latent[:, :, :, 1:],
            clean_prefix_action=previous.unsqueeze(0), **self._sample_args(text_context, seed))
        return self._chunk(sample)

    def _action_tensor(self, values):
        values = torch.as_tensor(values, dtype=torch.float32).cpu()
        if values.shape != (self.action_steps_per_chunk, self.cfg.action_dim) or not torch.isfinite(values).all():
            raise ValueError("expected a finite 32 by 20 action chunk")
        return values

    def prepare_action_for_execution(self, values):
        normalized = self._action_tensor(values).clamp(-1.0, 1.0)
        physical = self.normalizer_action.unnormalize_data(normalized[None], dataset_names=[self.normalizer_key])[0]
        if not torch.isfinite(physical).all():
            raise ValueError("decoded action must be finite")
        return normalized.numpy(), physical.numpy()

    def normalize_action_prefix(self, values):
        physical = self._action_tensor(values)
        normalized = self.normalizer_action.normalize_data(physical[None], dataset_names=[self.normalizer_key])[0]
        if not torch.isfinite(normalized).all():
            raise ValueError("normalized action prefix must be finite")
        return normalized.numpy()
