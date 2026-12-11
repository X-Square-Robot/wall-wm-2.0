"""Load the joint video/action checkpoint and its paired Qwen encoder."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import yaml

from .base.model import VAPTokenModel
from .base.qwen35_online import Qwen35OnlinePrompter, model_identity
from .contract import checkpoint_action_format
from .model import VAPJointTokenModel
from .runtime import Runtime
from .statistics import (_build_action_normalizer, _load_matching_normalizer_state,
                         _resolve_checkpoint_file)
from .text import JointTextProjector
from .vae import WanVideoVAE38
from .wan_layers import Head, RMSNorm


class JointPolicy(nn.Module):
    def __init__(self, config, core, vae):
        super().__init__()
        self.config = config
        self.core = core
        self.vae = vae
        self.prompter = Qwen35OnlinePrompter(config)
        self.torch_dtype = torch.bfloat16


def build_core(cfg, action_dim):
    """Construct checkpoint-shaped modules on meta without loading initialization weights."""
    dim, ffn, patch = 3072, 14336, (1, 2, 2)
    with torch.device("meta"):
        base = VAPTokenModel(
            video_dim=dim, action_dim=cfg.action_expert_dim, action_input_dim=action_dim,
            video_output_dim=192, num_layers=30, num_heads=cfg.joint_num_heads,
            head_dim=cfg.joint_head_dim, video_ffn_dim=ffn,
            action_ffn_dim=round(ffn * cfg.action_expert_dim / dim),
            num_chunks=cfg.num_interleave_chunks, rope_axes_dim=cfg.rope_axes_dim,
            max_views=cfg.max_views, frequency_dim=256, attention_backend=cfg.attention_backend,
        )
        base.video_patch_size = patch
        base.video_patch_embedding = nn.Conv3d(48, dim, kernel_size=patch, stride=patch)
        base.video_head = Head(dim, 48, patch, 1e-6)
        # Both video and text projections inherit Wan's implementation of RMSNorm.
        # The action stream uses the VAP implementation and its original rounding.
        for block in base.blocks:
            block.attention.video_norm_q = RMSNorm(dim, eps=1e-6)
            block.attention.video_norm_k = RMSNorm(dim, eps=1e-6)
        core = VAPJointTokenModel.from_existing(base)
        core.text_input_projector = JointTextProjector(cfg.text_feature_hidden_dim, cfg.text_projector_output_dim)
    return core.to(dtype=torch.bfloat16)


def checkpoint_config(checkpoint):
    path = checkpoint.parent / "config.yml"
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    cfg = SimpleNamespace(model_type=raw["model_type"], model=SimpleNamespace(**raw["model"]),
                          data=SimpleNamespace(**raw["data"]), task=SimpleNamespace(**raw["task"]))
    cfg.action_dim = sum(cfg.task.dof_config.values())
    cfg.propri_dim = sum(cfg.task.agent_pos_config.values())
    cfg.action_format = checkpoint_action_format(cfg)
    if (not cfg.data.action_chunks_already_local or cfg.model.qwen35_truncation != "head"
            or cfg.model.history_offsets or cfg.data.dataset_type not in ("x2robot_v2", cfg.action_format)):
        raise ValueError("checkpoint requires a different action or text conditioning recipe")
    return cfg


def load_runtime(recipe):
    from wm_infer.wan.loading import assign_safetensors

    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu")
                          if recipe.device == "auto" else recipe.device)
    if recipe.engine != "off" and device.type != "cuda":
        raise ValueError(f"VAP engine={recipe.engine} requires a CUDA device")
    checkpoint = _resolve_checkpoint_file(recipe.weights)
    cfg = checkpoint_config(checkpoint)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    qwen_dir = checkpoint.parent / Path(recipe.qwen_dir or cfg.model.qwen35_model_path).expanduser()
    identity, width = model_identity(qwen_dir)
    if (identity, width) != (cfg.model.qwen35_model_id, cfg.model.text_feature_hidden_dim):
        raise ValueError("Qwen identity or hidden width differs from the checkpoint")
    cfg.model.qwen35_model_path = str(qwen_dir)
    cfg.model.action_flow = dict(cfg.model.action_flow, inference_steps=recipe.steps)
    stats_config = cfg.data.normalizer_config
    stats = recipe.stats_file or stats_config["customized_action_statistic_dof"]
    cfg.data.normalizer_config = dict(
        stats_config, customized_action_statistic_dof=str(checkpoint.parent / Path(stats).expanduser())
    )
    normalizer, key = _build_action_normalizer(cfg, recipe.normalizer_key)
    saved = checkpoint.parent / "normalizer_action.pth"
    _load_matching_normalizer_state(normalizer, saved, label=saved.name)
    # The VAE's fixed scale is an ordinary tensor list initialized on CPU.
    core = build_core(cfg.model, cfg.action_dim)
    model = JointPolicy(cfg.model, core, WanVideoVAE38().to(dtype=torch.bfloat16))
    assign_safetensors(model, checkpoint, device=device)
    model.eval().requires_grad_(False)
    return Runtime(cfg=cfg, model=model, normalizer_action=normalizer,
                   normalizer_key=key, device=device, view_ids=(1, 0, 2), vae_tiled=recipe.tiled,
                   use_kv_cache=recipe.use_kv_cache, fast_uint8_input=recipe.engine == "exact")
