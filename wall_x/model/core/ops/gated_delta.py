"""GatedDeltaNet post-conv qkv pack / preprocess using public PyTorch ops.

The bundled reference path defers the query/key L2 norm to the downstream
delta-rule kernel and reports ``use_qk_l2norm_in_kernel=True``.
"""

import torch
import torch.nn.functional as F


def gated_delta_pack_available(reference_tensor: torch.Tensor) -> bool:
    """The public distribution provides the reference implementation only."""
    del reference_tensor
    return False


def gated_delta_preprocess_available(reference_tensor: torch.Tensor) -> bool:
    """The public distribution provides the reference implementation only."""
    del reference_tensor
    return False


def pack_gated_delta_qkv_pytorch(
    module,
    mixed_qkv: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch split of post-conv mixed_qkv into per-head q/k/v."""
    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [
            module.key_dim,
            module.key_dim,
            module.value_dim,
        ],
        dim=-1,
    )

    query = query.reshape(batch_size, seq_len, -1, module.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, module.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, module.head_v_dim)
    if module.num_v_heads // module.num_k_heads > 1:
        query = query.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
        key = key.repeat_interleave(module.num_v_heads // module.num_k_heads, dim=2)
    return query, key, value


def preprocess_gated_delta_inputs_pytorch(
    module,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Pure-PyTorch pack + beta/g gates; defers qk L2 norm (returns ``True``)."""
    query, key, value = pack_gated_delta_qkv_pytorch(
        module, mixed_qkv, batch_size, seq_len
    )
    beta = b.sigmoid()
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    return query, key, value, beta, g, True


def pack_gated_delta_qkv(
    module,
    mixed_qkv: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split post-conv mixed_qkv into per-head q/k/v with public PyTorch ops."""
    return pack_gated_delta_qkv_pytorch(module, mixed_qkv, batch_size, seq_len)


def preprocess_gated_delta_inputs(
    module,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    batch_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Pack q/k/v and compute beta/g gates with the public implementation.

    ``use_qk_l2norm_in_kernel=True`` leaves q/k normalization to the downstream
    delta-rule kernel.
    """
    return preprocess_gated_delta_inputs_pytorch(
        module, mixed_qkv, b, a, batch_size, seq_len
    )
