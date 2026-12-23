# Adapted from DiffSynth-Studio for standalone inference. See THIRD_PARTY_NOTICES.md.
"""Load the MiniMax-H3 FL2VA components and the VGA-35B adapters."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from .model import FP32_MODULES, H3Spec, LoRALinear, VGA35BModel, inject_lora, set_lora_scale
from .text import TEXT_LAYERS, H3TextEncoder

if TYPE_CHECKING:
    from .vae import H3VideoVAE

_BLOCK = re.compile(r"^blocks\.(\d+)\.")


def is_action(name):
    return name.startswith("action_") or ".action." in name


def _tensors(folder: Path, device="cpu"):
    files = sorted(set(json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"].values()))
    for file in files:
        with safe_open(folder / file, framework="pt", device=str(device)) as source:
            for key in source.keys():
                yield key, source.get_tensor(key)


def base_tensors(asset_dir: Path):
    """DiT checkpoint tensors under the parameter names of ``VGA35BModel``."""
    for key, tensor in _tensors(Path(asset_dir) / "transformer"):
        if key != "rope.inv_freq":
            yield _BLOCK.sub(r"stages.\1.video.", key), tensor


@contextmanager
def _parameters_on_meta():
    """Create parameters on the meta device while buffers stay real."""
    register = torch.nn.Module.register_parameter

    def on_meta(module, name, param):
        register(module, name, param)
        if param is not None:
            module._parameters[name] = torch.nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)

    torch.nn.Module.register_parameter = on_meta
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def _assign(module, state, device):
    module.load_state_dict(state, strict=True, assign=True)
    return module.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)


def _text_key(key):
    if key == "lm_head.weight" or key.startswith("model.language_model.norm."):
        return False
    layer = re.match(r"model\.language_model\.layers\.(\d+)\.", key)
    return layer is None or int(layer.group(1)) < TEXT_LAYERS


def load_base(asset_dir: Path, device, *, action_expert: bool,
              decoder: bool) -> tuple[VGA35BModel, H3TextEncoder, H3VideoVAE]:
    """``asset_dir`` is the FL2VA folder. The DiT is stored in bf16 except ``FP32_MODULES``."""
    from transformers import AutoProcessor, Qwen3VLConfig

    from .vae import H3VideoVAE

    asset_dir = Path(asset_dir)
    with torch.device("meta"):
        model = VGA35BModel(H3Spec(), action_expert=action_expert).to(torch.bfloat16)
    for name in FP32_MODULES:
        model.get_submodule(name).float()
    model = model.to_empty(device=device).eval().requires_grad_(False)
    params = dict(model.named_parameters())
    loaded = set()
    with torch.no_grad():
        for name, tensor in base_tensors(asset_dir):
            params[name].copy_(tensor)
            loaded.add(name)
    _check_keys(asset_dir / "transformer", loaded, [n for n in params if not is_action(n)])

    processor = AutoProcessor.from_pretrained(asset_dir / "processor", local_files_only=True)
    with _parameters_on_meta():
        text = H3TextEncoder(Qwen3VLConfig.from_pretrained(asset_dir / "text_encoder"), processor)
    state = {key: tensor.to(torch.bfloat16) for key, tensor in _tensors(asset_dir / "text_encoder", device)
             if _text_key(key)}
    # The whole text encoder runs in bf16, including the rotary ``inv_freq`` buffer.
    text = _assign(text, state, device)

    with _parameters_on_meta():
        vae = H3VideoVAE()
    skip = ("decoder.mask_token",)
    if not decoder:
        vae.decoder = vae.post_quant_conv = None
        skip = ("decoder.", "post_quant_conv.")
    vae_file = asset_dir / "video_vae" / "source" / "model.safetensors"
    with safe_open(vae_file, framework="pt", device=str(device)) as source:
        state = {key: source.get_tensor(key).to(torch.bfloat16)
                 for key in source.keys() if not key.startswith(skip)}
    return model, text, _assign(vae, state, device)


def _check_keys(path, keys, names):
    if keys != set(names):
        raise ValueError(f"{path}: missing {sorted(set(names) - keys)[:4]}, "
                         f"unexpected {sorted(keys - set(names))[:4]}")


def _copy(model, path, names):
    params = dict(model.named_parameters())
    with safe_open(path, framework="pt", device="cpu") as source:
        keys = set(source.keys())
        _check_keys(path, keys, names)
        with torch.no_grad():
            for key in keys:
                params[key].copy_(source.get_tensor(key))


def load_lora(model: VGA35BModel, path: Path, scale: float) -> None:
    """Load bypass adapters (injected here when absent); ``scale`` multiplies every B @ A."""
    if not any(isinstance(m, LoRALinear) for m in model.modules()):
        with safe_open(path, framework="pt", device="cpu") as source:
            rank = source.get_slice(next(k for k in source.keys() if k.endswith(".lora_A"))).get_shape()[0]
        inject_lora(model, rank, rank)
    _copy(model, path, [n for n, _ in model.named_parameters() if ".lora_" in n])
    set_lora_scale(model, scale)


def load_action_expert(model: VGA35BModel, path: Path) -> None:
    _copy(model, path, [n for n, _ in model.named_parameters() if is_action(n)])


def read_silence(path: Path) -> dict[int, torch.Tensor]:
    """Silent-audio latents ``[2, 32, A]`` keyed by A."""
    prefix = "silence_bf16_t"
    with safe_open(path, framework="pt", device="cpu") as source:
        return {int(key[len(prefix):]): source.get_tensor(key) for key in source.keys() if key.startswith(prefix)}
