"""Engine-track-neutral helpers shared by the Qwen-VLAct lineage.

The fused-weight conversion is hasattr-guarded: qwen2_5's MoE classes carry
is_fused/convert_to_fused, other lineage families may not.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import torch
from safetensors.torch import load_file


def load_checkpoint_state_dict(checkpoint_path):
    fsdp_path = os.path.join(checkpoint_path, "pytorch_model_fsdp.bin")
    safetensor_path = os.path.join(checkpoint_path, "model.safetensors")
    if os.path.exists(fsdp_path):
        state_dict = torch.load(fsdp_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
    elif os.path.exists(safetensor_path):
        state_dict = load_file(safetensor_path, device="cpu")
    else:
        raise FileNotFoundError(
            f"No checkpoint found under {checkpoint_path}; expected "
            "pytorch_model_fsdp.bin or model.safetensors"
        )
    return state_dict


def finalize_model(model, model_class, state_dict, *, normalizers, device, logger):
    if hasattr(model_class, "is_fused") and not model_class.is_fused(state_dict):
        state_dict = model_class.convert_to_fused(state_dict)
    message = model.load_state_dict(state_dict, strict=False)
    model.set_normalizer(
        copy.deepcopy(normalizers.action),
        copy.deepcopy(normalizers.proprio),
    )
    logger.info("load_state_dict result: %s", message)
    model.eval().to(device)
    model.to_bfloat16_for_selected_params()
    if hasattr(model, "load_optimized_weights"):
        model.load_optimized_weights(state_dict)


def compute_padding_action(normalizers, model_input):
    dataset_names = model_input["dataset_names"]
    padding = torch.cat(
        [
            torch.zeros_like(normalizers.action.delta[name]).unsqueeze(0).cpu()
            for name in dataset_names
        ],
        dim=0,
    )
    return normalizers.action.normalize_data(
        padding,
        dataset_names,
    ).to(model_input["input_ids"].device)


#: Batched action tensors, split per request rather than handed to every one.
_PER_REQUEST_ACTIONS = ("predict_action", "predict_action_norm")


def unpack_model_outputs(model_output, count):
    """One dict per request, with each action tensor sliced to its own row.

    Both action keys are split when present, not just the one a given track
    happens to produce: the wallx track returns wall_x's checkpoint-unit
    action alongside the normalized one, the harrix-owned track returns only
    the normalized one, and which of them the answer comes from is the
    engine's declared action_space -- not a guess made here.
    """

    split = {}
    for key in _PER_REQUEST_ACTIONS:
        value = model_output.get(key)
        if value is None:
            continue
        if hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        split[key] = np.asarray(value, dtype=np.float32)
    outputs = []
    for index in range(count):
        output = {
            key: value
            for key, value in model_output.items()
            if key not in split
        }
        output.update((key, value[index]) for key, value in split.items())
        outputs.append(output)
    return outputs


__all__ = [
    "compute_padding_action",
    "finalize_model",
    "load_checkpoint_state_dict",
    "unpack_model_outputs",
]
