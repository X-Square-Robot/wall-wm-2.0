"""RTC prefix normalization shared by the Qwen-VLAct lineage.

Both lineage families hard-pin the RTC prefix in normalized model space, so
the encoding lives here once: a wrong or lossy encoding silently corrupts the
pinned steps rather than failing, which is exactly the class of bug a single
shared implementation prevents.
"""

from __future__ import annotations

import torch

from harrix.model_executors.rtc import PreparedActionPrefix, RtcBatch


def normalize_action_prefix(prefix, normalizers, dataset_name, device):
    """Encode one raw prefix into model space (min/delta, unclamped)."""

    prefix = torch.as_tensor(prefix, dtype=torch.float32).unsqueeze(0)
    prefix_len = prefix.shape[1]
    norm_min = normalizers.action.min[dataset_name]
    if norm_min.dim() == 2 and prefix_len > norm_min.shape[0]:
        # Padding below would ask for a negative number of rows and die inside
        # torch.zeros, naming neither quantity. The prefix comes from the
        # client's previous chunk, so a mismatch here means the client and the
        # checkpoint disagree about the horizon -- worth saying outright.
        raise ValueError(
            "RTC prefix length exceeds the per-step normalizer horizon: "
            f"prefix={prefix_len}, horizon={norm_min.shape[0]}"
        )
    if norm_min.dim() == 2 and prefix_len < norm_min.shape[0]:
        padding = torch.zeros(
            (1, norm_min.shape[0] - prefix_len, prefix.shape[2]),
            dtype=prefix.dtype,
        )
        prefix = torch.cat([prefix, padding], dim=1)
    # RTC hard pinning must be losslessly invertible. The training data
    # path uses unclamped prefix actions even when the online proprio
    # normalizer keeps its checkpoint-default clamp policy.
    prefix = (prefix - norm_min) / normalizers.action.delta[dataset_name]
    prefix = (prefix * 2 - 1)[:, :prefix_len]
    return prefix.to(device)


def prepare_action_prefix_batch(
    batch: RtcBatch,
    *,
    normalizers,
    dataset_names,
    device,
) -> PreparedActionPrefix:
    """Encode one validated RTC batch into a single model-space prefix."""

    delay = batch.contexts[0].inference_delay
    prefix_actions = torch.cat(
        [
            normalize_action_prefix(
                context.action_prefix[:delay],
                normalizers,
                dataset_name,
                device,
            )
            for context, dataset_name in zip(batch.contexts, dataset_names)
        ],
        dim=0,
    )
    return PreparedActionPrefix(prefix_actions, delay, batch.num_steps)


__all__ = ["normalize_action_prefix", "prepare_action_prefix_batch"]
