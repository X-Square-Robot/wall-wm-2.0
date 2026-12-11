"""Load the teacher once and share its frozen modules across episode policies."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import yaml

from wm_infer.wan import DEFAULT_ASSET_DIR
from wm_infer.wan.loading import assign_safetensors, read_weights
from wm_infer.wan.scheduler import WanContinuousFlowMatchScheduler
from wm_infer.wan.umt5 import WanTextEncoder
from .checkpoint import verify_ema_recipe
from .modeling.wan_dit import WanModel, precompute_freqs_cis, precompute_freqs_cis_3d
from .modeling.wan_vae import WanVideoVAE38
from .mot.action_tower import ActionBranchEmbedding, ActionTower
from .mot.inference_runtime import MotInferenceRuntime
from .mot.policy import MotChunkARPolicy
from .mot.rcm_inference import load_rcm_planner
from .prompter import WanPrompter


def load_models(recipe):
    checkpoint = Path(recipe.weights)
    weights = checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint
    assets = Path(recipe.asset_dir or DEFAULT_ASSET_DIR).resolve()
    device = torch.device(("cuda:0" if torch.cuda.is_available() else "cpu")
                          if recipe.device == "auto" else recipe.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    elif recipe.mode == "rcm":
        raise ValueError("VGA rCM inference requires a CUDA device")
    with (weights.parent / "config.yml").open() as stream:
        train_cfg = yaml.safe_load(stream)
    cfg = train_cfg["model"]
    video_stride = train_cfg["data"]["mot_video_stride"]
    if cfg.get("mot_text_tower_enabled", False):
        raise ValueError("VGA inference requires a checkpoint with the event-caption tower disabled")
    if (cfg["mot_action_rope"] != "content_memory"
            or not cfg["mot_rolling_context"] or cfg["mot_context_actions"]
            or cfg["mot_proprio_route"] != "token_add"):
        raise ValueError("this recipe requires a rolling-vision MoT teacher with content memory and token-add proprioception")
    ema = verify_ema_recipe(recipe) if recipe.mode == "rcm" else None
    dtype = torch.bfloat16
    with torch.device("meta"):
        dit = WanModel(dim=3072, in_dim=48, out_dim=48, ffn_dim=14336, text_dim=4096, freq_dim=256,
                       num_heads=24, num_layers=30, eps=1e-6, patch_size=(1, 2, 2), has_image_input=False,
                       enable_sp=False, seperated_timestep=True, require_clip_embedding=False,
                       require_vae_embedding=False, fuse_vae_embedding_in_latents=True)
        tower = ActionTower(hidden_dim=cfg["mot_action_hidden_dim"], action_dim=20,
                            ffn_dim=cfg["mot_action_ffn_dim"], text_dim=4096, freq_dim=256, eps=1e-6,
                            num_heads=24, attn_head_dim=128, num_layers=30, obs_patch_dim=192,
                            action_chunk_size=cfg["mot_action_chunk_size"], has_cross_attn=False,
                            rope_mode="content_memory", rope_unit_steps=cfg["mot_video_rope_stride"])
        components = nn.ModuleDict(dict(dit=dit, mot_action_tower=tower,
                                        mot_action_branch_embedding=ActionBranchEmbedding(cfg["mot_action_hidden_dim"]),
                                        mot_proprio_encoder=nn.Linear(20, cfg["mot_action_hidden_dim"])))
        teacher = nn.ModuleDict({"pipe": components}).to(dtype=dtype)
        encoder = WanTextEncoder(cpu_offload=recipe.cpu_offload).to(dtype=dtype)
    assign_safetensors(teacher, weights, device=device)
    teacher.eval().requires_grad_(False)
    dit.freqs = precompute_freqs_cis_3d(128)
    tower.freqs = precompute_freqs_cis(128)
    state = read_weights(assets / "models_t5_umt5-xxl-enc-bf16.pth", mmap=True)
    text_device = "cpu" if recipe.cpu_offload else device
    encoder.load_state_dict({k: v.to(device=text_device, dtype=dtype) for k, v in state.items()}, strict=True, assign=True)
    encoder.eval().requires_grad_(False)
    del state
    vae = WanVideoVAE38()
    state = read_weights(assets / "Wan2.2_VAE.pth", mmap=True)
    vae.load_state_dict(vae.state_dict_converter().from_civitai(state), strict=True)
    vae.to(device=device, dtype=dtype).eval().requires_grad_(False)
    prompter = WanPrompter(assets / "google/umt5-xxl", encoder)
    if recipe.engine == "auto":
        runtime = MotInferenceRuntime.for_model(dit, tower)
    elif recipe.engine == "eager":
        runtime = None
    else:
        runtime = MotInferenceRuntime(dit, tower, flash_attention4=recipe.engine == "fa4",
                                      cuda_graph=device.type == "cuda")
        if recipe.engine == "fa4" and runtime.attention.name != "fa4":
            raise RuntimeError("requested FlashAttention 4 backend is unavailable")
    planner = None
    if ema is not None:
        planner = load_rcm_planner(dit, tower, ema, teacher_checkpoint=weights,
                                   teacher_runtime=runtime, kv_source=recipe.kv_source,
                                   kv_reads=recipe.kv_reads, action_steps=recipe.steps)
    return SimpleNamespace(dit=dit, tower=tower, branch=components.mot_action_branch_embedding.embedding,
                           proprio=components.mot_proprio_encoder, vae=vae, prompter=prompter,
                           cfg=cfg, video_stride=video_stride, device=device, runtime=runtime, planner=planner)


def _inference_shift(cfg, tower):
    override = cfg.get(f"mot_{tower}_inference_shift")
    return float(override if override is not None else cfg[f"mot_{tower}_train_shift"])


def make_policy(m, recipe):
    c = m.cfg
    policy = MotChunkARPolicy(
        m.dit, m.tower, m.vae, m.prompter,
        WanContinuousFlowMatchScheduler(shift=_inference_shift(c, "video")),
        WanContinuousFlowMatchScheduler(shift=_inference_shift(c, "action")), m.branch,
        chunks_per_prefill=recipe.chunks_per_plan, action_chunk_size=c["mot_action_chunk_size"], action_horizon=c["mot_action_horizon"],
        video_stride=m.video_stride, num_history_frames=c["mot_num_history_frames"], num_inference_steps=recipe.steps,
        video_attention_mask_mode=c["mot_video_attention_mask_mode"], proprio_encoder=m.proprio,
        proprio_route=c["mot_proprio_route"], event_zero_rope=c["mot_event_zero_rope"], history_stride=c["mot_history_stride"],
        video_rope_frame_stride=c["mot_video_rope_stride"], action_chunk_causal=c["mot_action_chunk_causal"],
        history_clip=c["mot_history_clip"], rolling_context=True, context_actions=False,
        action_context_chunks=c["mot_action_context_chunks"], inference_runtime=m.runtime if m.runtime else False,
        video_planner=m.planner.new_session() if m.planner else None, cpu_offload=recipe.cpu_offload,
    )
    policy.configure_execution(execution_steps=recipe.execution_steps, chunks_per_plan=recipe.chunks_per_plan)
    return policy
