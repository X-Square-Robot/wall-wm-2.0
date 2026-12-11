"""Opt-in packed logging only; never used for loss/backward or gradient clipping."""

from __future__ import annotations

import torch
import os


def output_metrics_level() -> str:
    level = os.environ.get("VAP_OUTPUT_METRICS", "full")
    if level not in {"full", "minimal"}:
        raise ValueError("VAP_OUTPUT_METRICS must be full or minimal")
    return level


def output_metric_keys(num_chunks: int, *, level: str = "full") -> tuple[str, ...]:
    """Fixed schema on all ranks, including optional/disabled metrics."""
    if level not in {"full", "minimal"}:
        raise ValueError("VAP_OUTPUT_METRICS must be full or minimal")
    if level == "minimal":
        keys = {"video_loss", "action_loss", "video_sigma", "action_sigma",
                "action_prefix_noise_fraction", "action_prefix_noise_rms"}
        for chunk in range(num_chunks):
            keys.update({f"video_sigma_v{chunk}", f"ar_stage_a{chunk}_loss",
                         f"ar_stage_v{chunk}_loss"})
        return tuple(sorted(keys))
    keys = {
        "video_loss", "action_loss", "action_optimized_loss",
        "action_xm_best_of_k", "action_xm_candidate0_loss",
        "action_xm_selected_loss", "action_xm_improvement",
        "action_xm_nonzero_winner_fraction", "video_sigma", "action_sigma",
        "action_prefix_noise_fraction", "action_prefix_noise_rms",
        "action_prefix_embedding_dropout_sample_fraction",
        "action_prefix_embedding_dropout_channel_fraction",
        "action_soar_active", "action_soar_weight", "action_soar_correction_loss",
        "action_soar_a0_loss", "action_soar_a1_loss", "action_soar_aux_sigma",
        "action_soar_rollout_rms",
    }
    for chunk in range(num_chunks):
        keys.update({
            f"video_sigma_v{chunk}", f"ar_stage_a{chunk}_loss",
            f"ar_stage_v{chunk}_loss", f"ar_stage_a{chunk}_fraction",
            f"ar_stage_v{chunk}_fraction",
        })
    return tuple(sorted(keys))


@torch.no_grad()
def reduce_vap_output_metrics(outputs, *, num_chunks, reduce_tensor_fn, level="full"):
    """One mean reduction of detached FP32 [metrics, value/present/invalid].

    The supplied trainer reducer owns the process group and averages ranks,
    exactly as for the old per-scalar path. One CPU copy follows the reduction.
    All-rank-absent metrics stay absent. Partial presence/invalid scalar data
    fail on every rank AFTER the same collective, not via mismatched shapes.
    Existing VAP output metrics are FP32; low-precision inputs are promoted for
    logging only. Nonfinite values propagate; training safety checks are elsewhere.
    """
    keys = output_metric_keys(int(num_chunks), level=level)
    reference = outputs["total_loss"]
    zero = torch.zeros((), device=reference.device, dtype=torch.float32)
    values, present, invalid = [], [], []
    for key in keys:
        value = outputs.get(key)
        present.append(float(value is not None))
        bad = value is not None and (
            not isinstance(value, torch.Tensor)
            or value.numel() != 1
            or not value.is_floating_point()
            or value.device != reference.device
        )
        invalid.append(float(bad))
        values.append(
            zero if value is None or bad else value.detach().reshape(()).float()
        )
    flags = torch.tensor([present, invalid], device=zero.device, dtype=torch.float32).T
    packet = torch.cat((torch.stack(values)[:, None], flags), dim=1)
    rows = reduce_tensor_fn(packet).detach().cpu().tolist()
    result, errors = {}, []
    for key, (value, presence, bad) in zip(keys, rows):
        if bad > 0:
            errors.append(f"{key}: expected floating scalar on loss device")
        elif presence not in (0.0, 1.0):
            errors.append(f"{key}: present on only a subset of ranks")
        elif presence == 1.0:
            result[key] = value
    if errors:
        raise ValueError("Packed VAP metrics contract mismatch: " + "; ".join(errors))
    return result
