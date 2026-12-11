"""Explicit config-only removal of the optional text module, without torch/HF.

Apply BEFORE constructing the model/optimizer. Removing a trained module is an
ablation, not an assurance of unchanged predictions. Do not resume its optimizer
after removing parameters; use a weights-only warm start.
"""
from copy import deepcopy
from dataclasses import fields


def without_text_tower(config):
    from wall_x.model.vga.config import VGAModelConfig
    result = deepcopy(config)
    model = result["model"]
    for field in fields(VGAModelConfig):
        if field.name.startswith("mot_text_"):
            model[field.name] = deepcopy(field.default)
    if isinstance(model.get("trainable_models"), list):
        model["trainable_models"] = [n for n in model["trainable_models"] if n != "mot_text_tower"]
    elif isinstance(model.get("trainable_models"), str):
        model["trainable_models"] = ",".join(n for n in model["trainable_models"].split(",") if n.strip() != "mot_text_tower")
    optimizer = result.get("hyperparams", {}).get("optimizer", {})
    groups = []
    for group in optimizer.get("lr_groups") or []:
        group["include"] = [k for k in group["include"] if "mot_text_tower" not in k]
        if group["include"]:
            groups.append(group)
    if "lr_groups" in optimizer:
        optimizer["lr_groups"] = groups
    return result
