"""Strict streaming loads for complete checkpoints."""
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open


def assign_safetensors(module, checkpoint: Path, *, device):
    """Preserve module dtypes while materializing meta or CPU parameters on the target."""
    expected = module.state_dict()
    state = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as source:
        actual = set(source.keys())
        missing, unexpected = set(expected) - actual, actual - set(expected)
        if missing or unexpected:
            raise ValueError(f"checkpoint parameters differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name, target in expected.items():
            value = source.get_tensor(name)
            if value.shape != target.shape:
                raise ValueError(f"{name}: checkpoint {value.shape} differs from expected {target.shape}")
            if value.dtype != target.dtype and not (value.is_floating_point() and target.is_floating_point()):
                raise ValueError(f"{name}: incompatible dtypes {value.dtype} and {target.dtype}")
            state[name] = value.to(device=device, dtype=target.dtype)
    module.load_state_dict(state, strict=True, assign=True)

def convert_state_dict_keys_to_single_str(state_dict, with_shape=True):
    """Convert state_dict keys to a single string for hashing."""
    keys = []
    for key, value in state_dict.items():
        if isinstance(key, str):
            if isinstance(value, torch.Tensor):
                if with_shape:
                    shape = "_".join(map(str, list(value.shape)))
                    keys.append(key + ":" + shape)
                keys.append(key)
            elif isinstance(value, dict):
                keys.append(
                    key
                    + "|"
                    + convert_state_dict_keys_to_single_str(
                        value, with_shape=with_shape
                    )
                )
    keys.sort()
    return ",".join(keys)


def hash_state_dict_keys(state_dict, with_shape=True):
    """Calculate MD5 hash of state_dict keys to identify model configuration."""
    keys_str = convert_state_dict_keys_to_single_str(state_dict, with_shape=with_shape)
    return hashlib.md5(keys_str.encode("UTF-8")).hexdigest()


def read_weights(paths, torch_dtype=None, device="cpu", *, unwrap=(), mmap=False):
    """Load component shards in caller order. The last occurrence of a key wins."""
    paths = paths if isinstance(paths, (tuple, list)) else (paths,)
    weights = {}
    for path in paths:
        if Path(path).suffix == ".safetensors":
            with safe_open(path, framework="pt", device=str(device)) as source:
                for key in source.keys():
                    tensor = source.get_tensor(key)
                    weights[key] = tensor if torch_dtype is None else tensor.to(torch_dtype)
        else:
            state = torch.load(path, map_location=device, weights_only=True, mmap=mmap)
            if len(state) == 1:
                key = next(iter(state))
                if key in unwrap:
                    state = state[key]
            for key, value in state.items():
                weights[key] = value.to(torch_dtype) if torch_dtype is not None and isinstance(value, torch.Tensor) else value
    return weights
