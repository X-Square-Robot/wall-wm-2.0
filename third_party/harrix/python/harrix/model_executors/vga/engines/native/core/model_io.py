"""VGA model weight loading helpers."""

from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors


def load_state_dict(paths, *, device="cpu"):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    elif not isinstance(paths, (list, tuple)):
        raise TypeError("model paths must be a path, list, or tuple")
    if not paths:
        raise ValueError("model paths must not be empty")
    state_dict = {}
    for raw_path in paths:
        if not isinstance(raw_path, (str, Path)) or not str(raw_path):
            raise TypeError("each model path must be a non-empty path string")
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"model file not found: {path}")
        if path.suffix == ".safetensors":
            loaded = load_safetensors(str(path), device=str(device))
        else:
            loaded = torch.load(path, map_location=device, weights_only=True)
        if not isinstance(loaded, dict):
            raise TypeError(f"model file must contain a state dict: {path}")
        duplicate_keys = sorted(set(state_dict).intersection(loaded))
        if duplicate_keys:
            raise ValueError(
                f"model shards contain duplicate parameter keys: {duplicate_keys[:5]}"
            )
        state_dict.update(loaded)
    return state_dict


@contextmanager
def init_on_meta():
    """Construct large modules without allocating their initial parameters."""
    register_parameter = torch.nn.Module.register_parameter

    def register_meta(module, name, parameter):
        register_parameter(module, name, parameter)
        if parameter is not None:
            current = module._parameters[name]
            module._parameters[name] = type(current)(
                current.to("meta"), requires_grad=current.requires_grad
            )

    try:
        torch.nn.Module.register_parameter = register_meta
        yield
    finally:
        torch.nn.Module.register_parameter = register_parameter


def materialize(module, state_dict, *, dtype=torch.bfloat16, name="model"):
    result = module.load_state_dict(state_dict, strict=False, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"{name} checkpoint mismatch: missing={len(result.missing_keys)}, "
            f"unexpected={len(result.unexpected_keys)}"
        )
    return module.to(dtype=dtype).eval().requires_grad_(False)
