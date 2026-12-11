"""MoT conditioning adapter for video distillation; reuses the normal tower."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
import json

import torch
from torch import nn

from wall_x.model.core.ops.execution import native_torch_ops
from wall_x.model.vga.checkpoint_layout import PackedProjectionCheckpointMixin

from ..attention import dense_video_self_attention_mask
from ..build_training_inputs import build_mot_training_inputs
from ..forward import mot_video_denoising_step
from ..rolling_context import encode_contexts
from ..video_loss_pad_mask import image_pad_to_video_latent_pad
from .config import teacher_config
from .rcm import VideoBatch

_inference_histories = ContextVar("rcm_inference_histories", default=None)


def prepare_batch(inputs):
    clean = inputs["input_latents"].detach().float()
    b, _, t, h, w = clean.shape
    prefix = inputs.get("video_clean_prefix_mask")
    prefix = (torch.zeros(b, t, device=clean.device, dtype=torch.bool)
              if prefix is None else prefix.to(device=clean.device, dtype=torch.bool).clone())
    if prefix.shape != (b, t):
        raise ValueError("clean prefix must match latent [batch, frames]")
    prefix[:, 0] = True
    pad = inputs.get("image_is_pad")
    pad = (torch.zeros_like(prefix) if pad is None else image_pad_to_video_latent_pad(
        pad.bool(), vae_temporal_downsample_factor=4, include_initial_video_step=True))
    if pad.shape != prefix.shape or pad[:, 0].any():
        raise ValueError("invalid image padding for the latent window")
    spatial = inputs.get("video_spatial_valid")
    spatial = (torch.ones(b, h, w, device=clean.device, dtype=torch.bool)
               if spatial is None else spatial.bool())
    if spatial.shape != (b, h, w):
        raise ValueError("spatial validity must match latent [batch, height, width]")
    loss_mask = (~(prefix | pad))[:, None, :, None, None] & spatial[:, None, None]
    if not loss_mask.flatten(1).any(1).all():
        raise ValueError("each rCM sample needs at least one valid future target")
    condition = {k: inputs[k] for k in (
        "context", "i2v_condition", "rolling_context_inputs", "main_video_temporal_position_ids"
    ) if k in inputs}
    condition.update(video_clean_prefix_mask=prefix, latent_pad=pad)
    return VideoBatch(clean, condition, prefix[:, None, :, None, None], loss_mask)


class MoTVideo(PackedProjectionCheckpointMixin, nn.Module):
    def __init__(self, dit, *, gradient_checkpointing=True):
        super().__init__()
        self.dit = dit
        self.gradient_checkpointing = gradient_checkpointing
        self.cache_inference_history = False

    @contextmanager
    def history_cache(self, inputs, networks):
        """Reuse only no-grad history, within one objective and fixed weights.

        Populate lazily outside JVP; forward-mode AD keeps its original math.
        Differentiable history is recomputed for every backward path.
        """
        if not self.cache_inference_history:
            yield
            return
        cache = {(id(net), id(inputs)): None for net in networks}
        token = _inference_histories.set(cache)
        try:
            yield
        finally:
            _inference_histories.reset(token)

    def forward(self, latents, timestep, inputs, *, history=None):
        # Master weights may be fp32; activations/GEMMs use bf16 on CUDA.
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if latents.is_cuda else nullcontext()
        with native_torch_ops(), amp:
            return self._forward(latents, timestep, inputs, history)

    def encode_history(self, inputs):
        """Explicit per-rollout reuse for fixed inference weights, never global."""
        pixels = inputs["rolling_context_inputs"]["planner_latents"]
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if pixels.is_cuda else nullcontext()
        with native_torch_ops(), amp:
            return self._history(inputs)

    def _history(self, inputs):
        context = inputs["context"]
        rc = inputs.get("rolling_context_inputs")
        if rc is None:
            raise ValueError("110k rCM requires the original rolling visual history")
        if rc.get("planner_actions") is not None:
            raise ValueError("this rCM adapter supports vision-only history")
        use_gc = self.gradient_checkpointing and torch.is_grad_enabled()
        # Local to this forward: never share history across networks/updates.
        return encode_contexts(
            self.dit, None, latents=rc["planner_latents"],
            valid=rc["planner_valid"], position_ids=rc["planner_position_ids"],
            observation_steps=rc.get("planner_observation_steps"), context=context,
            chunk_size=int(rc["chunk_size"]),
            steps_per_latent=int(rc.get("steps_per_latent", rc["chunk_size"])),
            action_rope_anchor=rc["action_rope_anchor"],
            use_gradient_checkpointing=use_gc,
        )

    def _forward(self, latents, timestep, inputs, history):
        cache = _inference_histories.get()
        if (history is None and cache is not None and not torch.is_grad_enabled()
                and torch.autograd.forward_ad.unpack_dual(latents).tangent is None):
            key = (id(self), id(inputs))
            if key in cache:
                if cache[key] is None:
                    cache[key] = self._history(inputs)
                history = cache[key]
        memory = self._history(inputs) if history is None else history
        use_gc = self.gradient_checkpointing and torch.is_grad_enabled()
        tokens = latents.shape[2] * memory.tokens_per_frame
        origin = torch.zeros(latents.shape[0], device=latents.device, dtype=torch.long)
        kv, mask = memory.planner_inputs(origin, tokens)
        mask[..., -tokens:] = dense_video_self_attention_mask(
            num_frames=latents.shape[2], tokens_per_frame=memory.tokens_per_frame,
            video_attention_mask_mode="first_frame_causal", device=latents.device)
        valid = (~inputs["latent_pad"]).repeat_interleave(memory.tokens_per_frame, dim=1)
        mask[..., -tokens:] &= valid[:, None, :]
        return mot_video_denoising_step(
            self.dit, latents=latents, timestep=timestep, context=inputs["context"],
            i2v_condition=inputs.get("i2v_condition"),
            video_attention_mask_mode="first_frame_causal",
            main_video_temporal_position_ids=inputs.get("main_video_temporal_position_ids"),
            history_video_kv_cache=kv, history_video_attention_mask=mask,
            video_clean_prefix_mask=inputs["video_clean_prefix_mask"],
            use_gradient_checkpointing=use_gc, return_kv_cache=False,
        )["video_output"].float()


def _video_model():
    from wall_x.model.vga.modeling.wan_dit import WanModel, precompute_freqs_cis_3d

    with torch.device("meta"):
        dit = WanModel(
            dim=3072, in_dim=48, out_dim=48, ffn_dim=14336, text_dim=4096,
            freq_dim=256, num_heads=24, num_layers=30, eps=1e-6,
            patch_size=(1, 2, 2), has_image_input=False, enable_sp=False,
            seperated_timestep=True, require_clip_embedding=False,
            require_vae_embedding=False, fuse_vae_embedding_in_latents=True,
        )
    dit.freqs = precompute_freqs_cis_3d(128)
    return MoTVideo(dit)


def load_video(checkpoint, device):
    """Strictly initialize only video weights, retaining FP32 master parameters."""
    from safetensors import safe_open

    net = _video_model()
    prefix = "pipe.dit."
    with safe_open(Path(checkpoint) / "model.safetensors", framework="pt", device="cpu") as weights:
        actual = {k[len(prefix):] for k in weights.keys() if k.startswith(prefix)}
        expected = set(net.dit.state_dict())
        if actual != expected:
            raise ValueError(f"5B video checkpoint mismatch: missing={expected-actual}, extra={actual-expected}")
        state = {key: weights.get_tensor(prefix + key).to(device=device, dtype=torch.float32)
                 for key in expected}
    net.dit.load_state_dict(state, strict=True, assign=True)
    return net


def load_student(checkpoint, device):
    """Read the standalone student and sampler without optimizers or the teacher."""
    from safetensors.torch import load_file

    root = Path(checkpoint)
    sampling = json.loads((root / "sampling.json").read_text())
    if sampling.get("method") != "trigflow" or sampling.get("steps") != 4:
        raise ValueError("Expected the four-step TrigFlow sampling configuration")
    net = _video_model()
    state = load_file(str(root / "student.safetensors"))
    if not all(key.startswith("net.") for key in state):
        raise ValueError("Unexpected standalone student parameter prefix")
    net.load_state_dict({key[4:]: value.to(device=device, dtype=torch.float32)
                         for key, value in state.items()}, strict=True, assign=True)
    return net.eval().requires_grad_(False), sampling


class FrozenInputs:
    def __init__(self, checkpoint, pretrained, device):
        from wall_x.model.vga.modeling.wan_text_encoder import WanTextEncoder
        from wall_x.model.vga.pipeline.prompter import WanPrompter
        self.config, self.device = teacher_config(checkpoint), device
        pretrained = Path(pretrained)
        with torch.device("meta"):
            encoder = WanTextEncoder()
        state = torch.load(pretrained / "models_t5_umt5-xxl-enc-bf16.pth",
                           weights_only=True, map_location="cpu", mmap=True)
        encoder.load_state_dict({k: v.to(device=device, dtype=torch.bfloat16) for k, v in state.items()},
                                strict=True, assign=True)
        encoder.eval().requires_grad_(False)
        self.prompter = WanPrompter(tokenizer_path=str(pretrained / "google/umt5-xxl"))
        self.prompter.fetch_models(text_encoder=encoder)
        self.vae = load_vae(pretrained, device)

    @torch.no_grad()
    def __call__(self, raw):
        # Match the native backend used by the JVP-compatible video recipe.
        with native_torch_ops():
            return self._encode(raw)

    def _encode(self, raw):
        m, d = self.config["model"], self.config["data"]
        return build_mot_training_inputs(
            vae=self.vae, prompter=self.prompter, device=self.device, torch_dtype=torch.bfloat16,
            data=raw, action_horizon=m["mot_action_horizon"],
            action_chunk_size=m["mot_action_chunk_size"], video_stride=d["mot_video_stride"],
            num_history_frames=m["mot_num_history_frames"],
            chunk_relative=d["mot_chunk_relative_action"], action_chunk_start_proprio=True,
            event_zero_rope=m["mot_event_zero_rope"], history_stride=m["mot_history_stride"],
            video_rope_frame_stride=m["mot_video_rope_stride"],
            action_target_space=m["mot_action_target_space"],
            rolling_context=True, context_actions=False, context_dropout=0,
            action_context_chunks=m["mot_action_context_chunks"], history_clip=m["mot_history_clip"],
            batch_video_history=m["mot_batch_video_history"], mosaic_layout=m["mot_mosaic_layout"],
        )


def load_vae(pretrained, device):
    from wall_x.model.vga.modeling.wan_vae import WanVideoVAE38
    vae = WanVideoVAE38()
    state = torch.load(Path(pretrained) / "Wan2.2_VAE.pth", weights_only=True, map_location="cpu", mmap=True)
    vae.load_state_dict(vae.state_dict_converter().from_civitai(state), strict=True)
    return vae.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
