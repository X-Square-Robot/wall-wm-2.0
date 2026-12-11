"""VGA model ownership and device lifecycle."""

import gc
import os
from pathlib import Path

import torch
import torch.nn as nn

from harrix.model_executors.vga.contract import resolve_action_prediction_type
from harrix.model_executors.vga.engines.native.core.model_io import (
    init_on_meta,
    load_state_dict,
    materialize,
)
from harrix.model_executors.vga.engines.native.core.scheduler import FlowMatchScheduler
from harrix.model_executors.vga.engines.native.models.action import ActionTransformer
from harrix.model_executors.vga.engines.native.models.attention import (
    SelfAttention,
    pack_attention_state_dict,
)
from harrix.model_executors.vga.engines.native.models.specs import (
    resolve_wan_model_spec,
)
from harrix.model_executors.vga.engines.native.models.text import (
    WanPrompter,
    WanTextEncoder,
)
from harrix.model_executors.vga.engines.native.models.video import WanModel
from harrix.model_executors.vga.engines.native.models.video_vae import (
    WanVideoVAE,
    WanVideoVAE38,
)
from harrix.model_executors import validation


def _action_mapping(value):
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("action_timestep_mapping must be a non-empty mapping")
    if any(
        isinstance(action_step, bool)
        or not isinstance(action_step, int)
        or action_step < 0
        or isinstance(video_step, bool)
        or not isinstance(video_step, int)
        or video_step < 0
        for action_step, video_step in value.items()
    ):
        raise ValueError(
            "action_timestep_mapping must contain non-negative integer steps"
        )
    return dict(value)


def actions_per_latent_frame(skip_interval: int, temporal_compression: int = 4) -> int:
    """How many action steps one latent video frame covers.

    The temporal compression is the video VAE's, so this is arithmetic about
    this stack's own encoder rather than about the family.
    """

    values = {
        "skip_interval": skip_interval,
        "temporal_compression": temporal_compression,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return skip_interval * temporal_compression


def _resolve_artifacts(model_configs):
    artifacts = []
    for config in model_configs:
        config.resolve_path()
        paths = config.path if isinstance(config.path, list) else [config.path]
        artifacts.extend(Path(path) for path in paths)
    groups = {
        "text": [path for path in artifacts if "models_t5" in path.name],
        "vae": [path for path in artifacts if "VAE" in path.name],
    }
    if len(groups["text"]) != 1 or len(groups["vae"]) != 1:
        raise ValueError(f"expected one Wan T5 and VAE artifact, got {groups}")
    return groups


def _tokenizer_path(configured=None):
    if configured is not None:
        if not isinstance(configured, str) or not configured:
            raise ValueError("tokenizer_path must be a non-empty string or None")
        return configured
    configured = os.environ.get("HARRIX_TOKENIZER_PATH")
    if configured is not None:
        if not configured:
            raise ValueError("HARRIX_TOKENIZER_PATH must not be empty")
        return configured
    model_root = os.environ.get("HARRIX_MODEL_ROOT")
    if model_root is None:
        raise FileNotFoundError(
            "Wan tokenizer not configured; set tokenizer_path, "
            "HARRIX_TOKENIZER_PATH, or HARRIX_MODEL_ROOT"
        )
    if not model_root:
        raise ValueError("HARRIX_MODEL_ROOT must not be empty")
    root = Path(model_root)
    google = root / "Wan-AI" / "Wan2.1-T2V-1.3B" / "google"
    if (google / "tokenizer_config.json").is_file():
        return str(google)
    candidates = [path for path in google.glob("*") if path.is_dir()]
    if len(candidates) == 1:
        return str(candidates[0])
    raise FileNotFoundError(
        "Wan tokenizer not found; set HARRIX_TOKENIZER_PATH to its directory"
    )


def _add_view_attention(dit, interval, dtype):
    if interval < 1:
        raise ValueError("view_attn_block_interval must be positive")
    dim = dit.dim
    for index, block in enumerate(dit.blocks):
        if index % interval:
            continue
        block.view_projector = nn.Linear(dim, dim, dtype=dtype)
        nn.init.zeros_(block.view_projector.weight)
        nn.init.zeros_(block.view_projector.bias)
        block.norm_view = nn.LayerNorm(
            dim, eps=block.norm1.eps, elementwise_affine=False
        )
        block.modulation_view = nn.Parameter(
            block.modulation[:, :3].detach().clone().to(dtype)
        )
        block.view_attn = SelfAttention(
            dim, block.self_attn.num_heads, block.self_attn.norm_q.eps
        ).to(dtype=dtype)
        block.view_attn.load_state_dict(block.self_attn.state_dict(), strict=True)


class VGAModelStack(nn.Module):
    """Owns the models and lifecycle needed by :class:`DenoiseLoop`."""

    def __init__(
        self,
        *,
        torch_dtype,
        model_configs,
        action_dim,
        action_video_block_mapping,
        tokenizer_path=None,
        enable_action=True,
        separate_flow_matching=False,
        action_timestep_mapping=None,
        action_video_condition_timestep=None,
        sync_action_denoising=False,
        num_views=3,
        skip_interval=2,
        share_state_action_encoder=True,
        local_alignment_pe=False,
        state_attn=False,
        view_as_tokens=False,
        action_pred_type="v_pred",
        action_as_condition=False,
        action_tokenizer_ckpt_path=None,
        action_transformer_dim=1536,
        view_attn_block_interval=1,
        scheduler_shift=5.0,
        use_sightcone_matching=False,
        cross_view_masking_prob=0.0,
        deployment_profile_type="teacher_ode",
    ):
        super().__init__()
        if not isinstance(torch_dtype, torch.dtype):
            raise TypeError("torch_dtype must be a torch.dtype")
        if not isinstance(model_configs, list) or not model_configs:
            raise ValueError("model_configs must be a non-empty list")
        enable_action = validation.boolean(enable_action, "enable_action")
        separate_flow_matching = validation.boolean(
            separate_flow_matching, "separate_flow_matching"
        )
        sync_action_denoising = validation.boolean(
            sync_action_denoising, "sync_action_denoising"
        )
        share_state_action_encoder = validation.boolean(
            share_state_action_encoder, "share_state_action_encoder"
        )
        local_alignment_pe = validation.boolean(
            local_alignment_pe, "local_alignment_pe"
        )
        state_attn = validation.boolean(state_attn, "state_attn")
        view_as_tokens = validation.boolean(view_as_tokens, "view_as_tokens")
        action_as_condition = validation.boolean(
            action_as_condition, "action_as_condition"
        )
        use_sightcone_matching = validation.boolean(
            use_sightcone_matching, "use_sightcone_matching"
        )
        action_dim = validation.positive_integer(action_dim, "action_dim")
        num_views = validation.positive_integer(num_views, "num_views")
        skip_interval = validation.positive_integer(skip_interval, "skip_interval")
        action_transformer_dim = validation.positive_integer(
            action_transformer_dim, "action_transformer_dim"
        )
        view_attn_block_interval = validation.positive_integer(
            view_attn_block_interval, "view_attn_block_interval"
        )
        scheduler_shift = validation.finite_number(scheduler_shift, "scheduler_shift")
        if scheduler_shift <= 0:
            raise ValueError("scheduler_shift must be positive")
        cross_view_masking_prob = validation.finite_number(
            cross_view_masking_prob, "cross_view_masking_prob"
        )
        if not 0 <= cross_view_masking_prob <= 1:
            raise ValueError("cross_view_masking_prob must be within [0, 1]")
        action_infer_pred_type = resolve_action_prediction_type(action_pred_type)
        if not isinstance(deployment_profile_type, str):
            raise TypeError("deployment_profile_type must be a string")
        if action_tokenizer_ckpt_path is not None and not isinstance(
            action_tokenizer_ckpt_path, str
        ):
            raise TypeError("action_tokenizer_ckpt_path must be a string or None")
        if action_video_condition_timestep is not None:
            action_video_condition_timestep = validation.finite_number(
                action_video_condition_timestep,
                "action_video_condition_timestep",
            )
            if not 0 <= action_video_condition_timestep <= 1000:
                raise ValueError(
                    "action_video_condition_timestep must be within [0, 1000]"
                )
        action_timestep_mapping = _action_mapping(action_timestep_mapping)
        if action_video_block_mapping is not None:
            if not isinstance(action_video_block_mapping, list) or not (
                action_video_block_mapping
            ):
                raise ValueError(
                    "action_video_block_mapping must be a non-empty list or None"
                )
            if any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0
                for index in action_video_block_mapping
            ):
                raise ValueError(
                    "action_video_block_mapping must contain non-negative integers"
                )
        if not enable_action:
            raise NotImplementedError("VGA open-loop requires enable_action=True")
        if action_as_condition or action_tokenizer_ckpt_path:
            raise NotImplementedError("action conditioning is not supported")
        if use_sightcone_matching or cross_view_masking_prob > 0:
            raise NotImplementedError("sightcone masking is not supported")
        spec = resolve_wan_model_spec(model_configs)
        artifacts = _resolve_artifacts(model_configs)
        self.torch_dtype = torch_dtype
        self.device = torch.device("cpu")
        self.conditioning = spec.conditioning
        self.action_dim = action_dim
        self.num_views = num_views
        self.scheduler_shift = scheduler_shift
        self.separate_flow_matching = separate_flow_matching
        self.action_timestep_mapping = action_timestep_mapping
        self.action_video_condition_timestep = action_video_condition_timestep
        self.sync_action_denoising = sync_action_denoising
        self.deployment_profile_type = deployment_profile_type
        if self.deployment_profile_type not in {
            "teacher_ode",
            "video_rcm_trigflow_action_ode",
            "video_rcm_trigflow_action_restart",
            "video_rcm_trigflow_action_consistency",
        }:
            raise ValueError(
                f"unsupported VGA deployment profile: {self.deployment_profile_type}"
            )
        self.time_division_factor = spec.temporal_compression
        self.time_division_remainder = 1
        self._action_infer_pred_type = action_infer_pred_type

        with init_on_meta():
            dit_kwargs = spec.dit_kwargs()
            self.dit = WanModel(**dit_kwargs)
            _add_view_attention(self.dit, view_attn_block_interval, torch_dtype)
        if self.deployment_profile_type.startswith("video_rcm_trigflow_action_"):
            with init_on_meta():
                video_teacher = WanModel(**dit_kwargs)
                _add_view_attention(
                    video_teacher, view_attn_block_interval, torch_dtype
                )
            object.__setattr__(self, "_video_teacher", video_teacher)
        else:
            object.__setattr__(self, "_video_teacher", None)

        with init_on_meta():
            self.text_encoder = WanTextEncoder()
        self.text_encoder = materialize(
            self.text_encoder,
            load_state_dict(artifacts["text"]),
            dtype=torch_dtype,
            name="Wan T5",
        )

        with init_on_meta():
            self.vae = WanVideoVAE38() if spec.vae == "2.2" else WanVideoVAE()
        vae_state = load_state_dict(artifacts["vae"])
        if "model_state" in vae_state:
            vae_state = vae_state["model_state"]
        vae_state = {f"model.{key}": value for key, value in vae_state.items()}
        self.vae = materialize(
            self.vae, vae_state, dtype=torch_dtype, name=f"Wan {spec.vae} VAE"
        )
        self.prompter = WanPrompter(_tokenizer_path(tokenizer_path), self.text_encoder)
        self.height_division_factor = (
            self.vae.upsampling_factor * dit_kwargs["patch_size"][1]
        )
        self.width_division_factor = (
            self.vae.upsampling_factor * dit_kwargs["patch_size"][2]
        )

        dit_dim = spec.dim
        head_dim = dit_dim // spec.num_heads
        action_dim_model = action_transformer_dim
        if action_dim_model % head_dim:
            raise ValueError(f"action_transformer_dim must be divisible by {head_dim}")
        block_mapping = (
            list(action_video_block_mapping)
            if action_video_block_mapping is not None
            else list(range(spec.num_layers))
        )
        if any(index < 0 or index >= spec.num_layers for index in block_mapping):
            raise ValueError(
                f"action_video_block_mapping must be within [0, {spec.num_layers})"
            )
        with init_on_meta():
            self.action_transformer = ActionTransformer(
                dim=action_dim_model,
                num_heads=action_dim_model // head_dim,
                num_layers=spec.num_layers,
                ffn_dim=max(4096, int(4096 * action_dim_model / 1536)),
                action_dim=self.action_dim,
                action_embed_dim=768,
                video_block_mapping=block_mapping,
                num_views=self.num_views,
                view_as_tokens=view_as_tokens,
                share_state_action_encoder=share_state_action_encoder,
                local_alignment_pe=local_alignment_pe,
                state_attn=state_attn,
                action_pred_type=action_pred_type,
                actions_per_latent_frame=actions_per_latent_frame(
                    skip_interval, spec.temporal_compression
                ),
                dit_dim=dit_dim if action_dim_model != dit_dim else None,
            )

        self.scheduler = FlowMatchScheduler(
            shift=self.scheduler_shift, sigma_min=0.0, extra_one_step=True
        )
        self.action_scheduler = (
            FlowMatchScheduler(
                shift=self.scheduler_shift, sigma_min=0.0, extra_one_step=True
            )
            if self.separate_flow_matching
            else self.scheduler
        )

    def load_partial_state_dict(self, paths, *, log_fn=print):
        if not isinstance(paths, (list, tuple)):
            raise TypeError("VGA checkpoint paths must be a list or tuple")
        paths = [str(part).strip() for part in paths]
        if len(paths) != 2 or not all(paths):
            raise ValueError("VGA open-loop requires video and action checkpoints")

        self.dit = self._load_video_checkpoint(
            self.dit, paths[0], "Video", log_fn=log_fn
        )
        self.action_transformer = self._load_action_checkpoint(paths[1], log_fn=log_fn)

    def load_deployment_state_dict(self, checkpoints, *, log_fn=print):
        if self.deployment_profile_type.startswith("video_rcm_trigflow_action_"):
            self.dit = self._load_video_checkpoint(
                self.dit,
                checkpoints["video_student"].path,
                "RCM Video student",
                log_fn=log_fn,
                keep_time_fp32=True,
            )
            teacher = self._load_video_checkpoint(
                self._video_teacher,
                checkpoints["video_teacher"].path,
                "Video teacher",
                log_fn=log_fn,
            )
            object.__setattr__(self, "_video_teacher", teacher)
            self.action_transformer = self._load_action_checkpoint(
                checkpoints["action"].path, log_fn=log_fn
            )
            return
        self.load_partial_state_dict(
            [checkpoints["video"].path, checkpoints["action"].path],
            log_fn=log_fn,
        )

    def _load_video_checkpoint(
        self, model, path, name, *, log_fn, keep_time_fp32=False
    ):
        video_state = load_state_dict(path)
        video_state = {
            key.removeprefix("pipe.dit."): value
            for key, value in video_state.items()
            if key.startswith("pipe.dit.")
        }
        if not video_state:
            raise RuntimeError("video checkpoint contains no pipe.dit parameters")
        pack_attention_state_dict(model, video_state)
        model.load_state_dict(video_state, strict=True, assign=True)
        if keep_time_fp32:
            for child_name, child in model.named_children():
                dtype = (
                    torch.float32
                    if child_name in {"time_embedding", "time_projection"}
                    else self.torch_dtype
                )
                child.to(dtype=dtype)
        else:
            model.to(dtype=self.torch_dtype)
        model = model.eval().requires_grad_(False)
        log_fn(f"Loaded {name} checkpoint from {path}")
        del video_state
        gc.collect()
        return model

    def _load_action_checkpoint(self, path, *, log_fn):
        action_state = load_state_dict(path)
        prefixed_state = {
            key.removeprefix("pipe.action_transformer."): value
            for key, value in action_state.items()
            if key.startswith("pipe.action_transformer.")
        }
        if prefixed_state:
            action_state = prefixed_state
        pack_attention_state_dict(self.action_transformer, action_state)
        self.action_transformer.load_state_dict(action_state, strict=True, assign=True)
        self.action_transformer = (
            self.action_transformer.to(dtype=self.torch_dtype)
            .eval()
            .requires_grad_(False)
        )
        log_fn(f"Loaded Action checkpoint from {path}")
        del action_state
        gc.collect()
        return self.action_transformer

    def activate_video_student(self):
        return self.dit

    def activate_video_teacher(self):
        if self._video_teacher is None:
            return self.dit
        return self._video_teacher

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        if self._video_teacher is not None:
            self._video_teacher.to(*args, **kwargs)
        parameter = next(self.parameters())
        self.device = parameter.device
        self.torch_dtype = parameter.dtype
        self.dit.move_rope_frequencies(self.device)
        if self._video_teacher is not None:
            self._video_teacher.move_rope_frequencies(self.device)
        return result
