"""Portable checkpoint layout for VGA's packed attention projections."""

from __future__ import annotations

import torch


def _packed_layouts(module):
    """Return packed-to-legacy projections owned by one real VGA DiT block."""
    parameters = dict(module.named_parameters())
    layouts = []
    if "self_attn.qkv.weight" in parameters:
        layouts.append(("self_attn.qkv", ("self_attn.q", "self_attn.k", "self_attn.v")))
    if "cross_attn.kv.weight" in parameters:
        layouts.append(("cross_attn.kv", ("cross_attn.k", "cross_attn.v")))
        if "cross_attn.kv_img.weight" in parameters:
            layouts.append(
                ("cross_attn.kv_img", ("cross_attn.k_img", "cross_attn.v_img"))
            )
    return layouts


class PackedProjectionCheckpointMixin:
    """Validate a VGA subtree before its own parameters or children are loaded."""

    def load_state_dict(self, state_dict, *args, **kwargs):
        validate_packed_projection_inputs(state_dict, self)
        return super().load_state_dict(state_dict, *args, **kwargs)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        validate_packed_projection_inputs(state_dict, self, prefix=prefix)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )


def validate_packed_projection_inputs(state_dict, model, *, prefix=""):
    """Validate recognized packed modules across a complete recursive input."""
    for name, module in model.named_modules():
        full_prefix = f"{prefix}{name}." if name else prefix
        for packed, components in _packed_layouts(module):
            packed_keys = {
                f"{full_prefix}{packed}.{kind}" for kind in ("weight", "bias")
            }
            legacy_keys = {
                f"{full_prefix}{component}.{kind}"
                for component in components for kind in ("weight", "bias")
            }
            supplied_packed = packed_keys & state_dict.keys()
            supplied_legacy = legacy_keys & state_dict.keys()
            if supplied_packed and supplied_legacy:
                raise ValueError(
                    f"both packed and legacy VGA projections supplied: {full_prefix}{packed}"
                )
            if supplied_packed and supplied_packed != packed_keys:
                raise KeyError(
                    f"incomplete packed VGA projection: {full_prefix}{packed}"
                )
            if supplied_legacy and supplied_legacy != legacy_keys:
                raise KeyError(
                    f"incomplete legacy VGA projection: {full_prefix}{packed}"
                )


def _split_projection(result, prefix, packed, components):
    weight_key = f"{prefix}{packed}.weight"
    bias_key = f"{prefix}{packed}.bias"
    legacy_keys = [
        f"{prefix}{component}.{kind}"
        for component in components
        for kind in ("weight", "bias")
    ]
    if any(key in result for key in (weight_key, bias_key)) and any(
        key in result for key in legacy_keys
    ):
        raise ValueError(
            f"both packed and legacy VGA projections supplied: {prefix}{packed}"
        )
    if weight_key not in result:
        return
    weight = result.pop(weight_key)
    if weight.shape[0] % len(components):
        raise ValueError(f"invalid packed VGA projection shape: {weight_key}")
    bias_key = f"{prefix}{packed}.bias"
    if bias_key not in result:
        raise KeyError(f"incomplete packed VGA projection: {prefix}{packed}")
    bias = result.pop(bias_key)
    for index, component in enumerate(components):
        start = index * weight.shape[0] // len(components)
        end = (index + 1) * weight.shape[0] // len(components)
        result[f"{prefix}{component}.weight"] = weight[start:end]
        result[f"{prefix}{component}.bias"] = bias[start:end]


def unpack_state_dict(state_dict, model):
    """Split packed VGA projections into their portable legacy layout."""
    result = dict(state_dict)
    for name, module in model.named_modules():
        prefix = f"{name}." if name else ""
        for packed, components in _packed_layouts(module):
            _split_projection(result, prefix, packed, components)
    return result


def _portable_projection_map(module):
    """Map real packed parameter names, without materializing legacy views."""
    mapping = {}
    for packed, components in _packed_layouts(module):
        for kind in ("weight", "bias"):
            mapping[f"{packed}.{kind}"] = [
                f"{component}.{kind}" for component in components
            ]
    return mapping


def portable_parameter_names(model):
    """Return required trainable FQNs in the portable checkpoint namespace."""
    mappings = {
        id(parameter): [
            f"{prefix}{mapped}" for mapped in mapping[name]
        ]
        for module_name, module in model.named_modules()
        for prefix, mapping in [
            (f"{module_name}." if module_name else "", _portable_projection_map(module))
        ]
        for name, parameter in module.named_parameters()
        if name in mapping
    }
    return {
        mapped
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        for mapped in mappings.get(id(parameter), [name])
    }


def pack_state_dict(state_dict, model, *, require_all=True):
    """Pack legacy VGA projections, rejecting ambiguous or partial inputs."""
    result = dict(state_dict)
    for name, module in model.named_modules():
        prefix = f"{name}." if name else ""
        for packed, names in _packed_layouts(module):
            weight_key = f"{prefix}{packed}.weight"
            bias_key = f"{prefix}{packed}.bias"
            legacy_keys = [f"{prefix}{component}.weight" for component in names]
            legacy_bias_keys = [f"{prefix}{component}.bias" for component in names]
            supplied = [weight_key, bias_key, *legacy_keys, *legacy_bias_keys]
            if not any(key in result for key in supplied):
                if not require_all:
                    continue
                parameter = dict(module.named_parameters())[f"{packed}.weight"]
                if not parameter.requires_grad:
                    continue
                raise KeyError(f"missing packed VGA projection: {weight_key}")
            if weight_key in result:
                legacy_present = legacy_keys + legacy_bias_keys
                if any(key in result for key in legacy_present):
                    raise ValueError(
                        f"both packed and legacy VGA projections supplied: {prefix}{packed}"
                    )
                if bias_key not in result:
                    raise KeyError(f"incomplete packed VGA projection: {prefix}{packed}")
                continue
            present = [key in result for key in legacy_keys]
            if not all(present) or not all(key in result for key in legacy_bias_keys):
                raise KeyError(f"incomplete legacy VGA projection: {prefix}{packed}")
            result[weight_key] = torch.cat(
                [result.pop(key) for key in legacy_keys], dim=0
            )
            result[bias_key] = torch.cat(
                [result.pop(key) for key in legacy_bias_keys], dim=0
            )
    return result
