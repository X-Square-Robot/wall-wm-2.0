"""Warm start of the action expert from the video DiT with its stage A adapters.

Action block i is resized from video block i of ``W + strength * B @ A``
(fp32, CPU) with the VAP rules; the input MLP gets a seeded default Linear
init and the output head and embodiment table start at zero.
"""

import hashlib
import math

import torch
from safetensors import safe_open

from wall_x.model.vap.runtime.initialization import resize_matrix, resize_vector
from wm_infer.models.vga_35b.loading import is_action

INIT_VERSION = "vap_warmstart_from_video_v1"
ADAPTED = (".attn.qkv_proj.weight", ".attn.out_proj.weight", ".mlp.fc1.weight", ".mlp.fc2.weight")


def _linear_init(name, shape, fan_in, seed):
    digest = hashlib.sha256(f"{INIT_VERSION}|{int(seed)}|{name}".encode()).digest()
    g = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "big") & ((1 << 63) - 1))
    return (torch.rand(tuple(shape), generator=g, dtype=torch.float32) * 2.0 - 1.0) * (1.0 / math.sqrt(fan_in))


def _block_rule(leaf, src, get, spec):
    d, ffn, te = spec.action_hidden, spec.action_ffn, spec.action_time_dim
    inner = spec.heads * spec.head_dim
    if leaf in ("norm1.weight", "norm2.weight"):
        return resize_vector(get(src + leaf), d)
    if leaf in ("q_norm.weight", "k_norm.weight"):
        return get(src + "attn." + leaf).clone()
    if leaf == "qkv_proj.weight":
        # Rows stay in the [heads, q/k/v, head_dim] order; only the input axis is resized.
        return resize_matrix(get(src + "attn.qkv_proj.weight"), 3 * inner, d)
    if leaf == "out_proj.weight":
        return resize_matrix(get(src + "attn.out_proj.weight"), d, inner)
    if leaf == "mlp.fc1.weight":
        w = get(src + leaf)
        return torch.cat([resize_matrix(w[:spec.ffn], ffn, d), resize_matrix(w[spec.ffn:], ffn, d)], dim=0)
    if leaf == "mlp.fc2.weight":
        return resize_matrix(get(src + leaf), d, ffn)
    # AdaLN: the six groups of the video modality only.
    if leaf == "adaln_proj.linear.weight":
        groups = get(src + leaf).reshape(-1, 6, spec.dim, spec.time_dim)[0]
        return torch.cat([resize_matrix(g, d, te) for g in groups], dim=0)
    groups = get(src + leaf).reshape(-1, 6, spec.dim)[0]
    return torch.cat([resize_vector(g, d) for g in groups], dim=0)


def _root_rule(name, get, spec, seed):
    d, te, adim = spec.action_hidden, spec.action_time_dim, spec.action_dim
    if name.startswith("action_in."):
        index, kind = name.split(".")[1:]
        fan_in, out = (adim, d) if index == "0" else (d, d)
        return _linear_init(name, (out, fan_in) if kind == "weight" else (out,), fan_in, seed)
    if name == "action_time.proj_in.weight":
        return resize_matrix(get("time_embedder.proj_in.weight"), d, 256)
    if name == "action_time.proj_in.bias":
        return resize_vector(get("time_embedder.proj_in.bias"), d)
    if name == "action_time.proj_out.weight":
        return resize_matrix(get("time_embedder.proj_out.weight"), te, d)
    if name == "action_time.proj_out.bias":
        return resize_vector(get("time_embedder.proj_out.bias"), te)
    if name == "action_final.norm.weight":
        return resize_vector(get("final_layer.norm.weight"), d)
    if name == "action_final.adaln_proj.linear.weight":
        w = get("final_layer.adaln_proj.linear.weight").reshape(2, spec.dim, spec.time_dim)
        return torch.cat([resize_matrix(w[j], d, te) for j in range(2)], dim=0)
    if name == "action_final.adaln_proj.linear.bias":
        b = get("final_layer.adaln_proj.linear.bias").reshape(2, spec.dim)
        return torch.cat([resize_vector(b[j], d) for j in range(2)], dim=0)
    return None


@torch.no_grad()
def warm_start(model, lora_path, strength, seed):
    """Write every action parameter of ``model`` (unsharded) from the merged video weights."""
    spec = model.spec
    params = dict(model.named_parameters())
    with safe_open(lora_path, framework="pt", device="cpu") as lora:

        def get(name):
            w = params[name].detach().to(device="cpu", dtype=torch.float32)
            if not (name.startswith("stages.") and name.endswith(ADAPTED)):
                return w
            module = name[:-len(".weight")]
            if name.endswith(".qkv_proj.weight"):
                parts = [strength * (lora.get_tensor(f"{module}.lora_B_{p}").float()
                                     @ lora.get_tensor(f"{module}.lora_A_{p}").float()) for p in "qkv"]
                delta = torch.stack([part.reshape(spec.heads, spec.head_dim, -1) for part in parts], dim=1)
                delta = delta.reshape(w.shape)
            else:
                delta = strength * (lora.get_tensor(f"{module}.lora_B").float()
                                    @ lora.get_tensor(f"{module}.lora_A").float())
            return w + delta

        for name, param in params.items():
            if not is_action(name):
                continue
            if ".action." in name:
                stage, leaf = name.split(".action.")
                value = _block_rule(leaf, f"{stage}.video.", get, spec)
            else:
                value = _root_rule(name, get, spec, seed)
            param.copy_(torch.zeros_like(param) if value is None else value)
