"""Openloop validation: infer each window and stitch pred/GT on a frame axis."""

from __future__ import annotations

import os
import time
from collections import OrderedDict

import numpy as np
import torch
import wandb

from wall_x.model.core.action.normalizer import resolve_normalizer_dataset_names
from wall_x.model.vga.openloop_visualization import plot_action_comparison
from wall_x.trainer.adapters.vga_validation.fsdp_safe_call import (
    first_action_sequence_for_plot,
    maybe_move_pipe_to_device,
    run_pipe_inference,
)
from wall_x.trainer.adapters.vga_validation.vga_val import (
    add_segment_aware_inference_kwargs,
    printf,
)
from wall_x.utils.constant import PHYSICAL_VIEW_IDS


def _action_dim_names(dof_config, action_dim):
    if not dof_config:
        return [f"Action_Dim_{i}" for i in range(action_dim)]
    names = []
    for key, dim in dof_config.items():
        names.extend([key] if dim == 1 else [f"{key}_{i}" for i in range(dim)])
    return names


def _time_axis(seq_len, frame_indices=None, event_bounds=None, fallback_start=0):
    if seq_len <= 0:
        return []
    if frame_indices:
        first = int(frame_indices[0])
        return list(range(first + 1, first + 1 + seq_len))
    if event_bounds is not None:
        start, end = int(event_bounds[0]), int(event_bounds[1])
        if seq_len == 1 or end <= start + 1:
            return [start] * seq_len
        return np.linspace(start, end - 1, seq_len).astype(int).tolist()
    start = 0 if fallback_start is None else int(fallback_start)
    return list(range(start, start + seq_len))


def _first_text(*values):
    for value in values:
        if value is None:
            continue
        return value[0] if isinstance(value, (list, tuple)) else value
    return None


def _pipe_actions(model, val_data, inference_args, physical_view_ids, accelerator):
    """One pipe call; return ``(pred_actions, prompt)`` or ``(None, prompt)``."""
    preprocessed = model.forward_preprocess(val_data, unit_process=False)
    prompt = _first_text(val_data.get("prompt"), val_data.get("caption"))
    gt_video = val_data.get("video")
    maybe_move_pipe_to_device(model, accelerator.device)

    inference_kwargs = {}
    extra_inputs = getattr(model, "extra_inputs", [])
    if "input_image" in extra_inputs and gt_video:
        if "input_image" in preprocessed:
            inference_kwargs["input_image"] = [
                img[:1] for img in preprocessed["input_image"]
            ]
        else:
            inference_kwargs["input_image"] = [
                gt_video[i][0, 0] for i in range(len(gt_video))
            ]
    if "camera_names" not in val_data:
        raise ValueError("Missing required 'camera_names' in openloop batch")
    camera_names = val_data["camera_names"][0]
    if gt_video is not None and len(camera_names) != len(gt_video):
        raise ValueError(f"camera_names={len(camera_names)} != views={len(gt_video)}")
    view_ids = []
    for cam_name in camera_names:
        if cam_name not in physical_view_ids:
            raise ValueError(f"Missing camera name '{cam_name}' in physical_view_ids")
        view_ids.append(physical_view_ids[cam_name])
    inference_kwargs["view_ids"] = torch.tensor([view_ids], dtype=torch.long)
    add_segment_aware_inference_kwargs(
        model, val_data, inference_args, inference_kwargs, accelerator
    )

    res = run_pipe_inference(
        model,
        prompt=prompt,
        negative_prompt=inference_args.negative_prompt,
        num_frames=preprocessed.get("num_frames", inference_args.num_frames),
        height=inference_args.height,
        width=inference_args.width,
        num_views=len(gt_video) if gt_video is not None else 1,
        seed=inference_args.seed,
        tiled=True,
        actions=val_data.get("action"),
        agent_pos=preprocessed.get(
            "agent_pos", (val_data.get("obs") or {}).get("agent_pos")
        ),
        action_history=preprocessed.get(
            "action_history", val_data.get("action_history")
        ),
        cfg_scale=inference_args.cfg_scale,
        num_inference_steps=inference_args.num_inference_steps,
        **inference_kwargs,
    )
    pred = res[1] if isinstance(res, tuple) and len(res) == 2 else None
    return pred, prompt


def validate_and_log_openloop(
    model,
    dataset,
    accelerator,
    wandb_run,
    global_step,
    inference_args=None,
    output_path=None,
    normalizer_action=None,
    dof_config=None,
    mode="event",
    interval=40,
    max_windows=0,
):
    """Infer each configured episode openloop and log stitched pred/GT plots.

    ``mode=event``: one pipe call per annotated event.
    ``mode=frame``: slide tagged frames by ``interval-1``.
    ``max_windows`` applies per episode.
    """
    model.eval()
    physical_view_ids = getattr(inference_args, "physical_view_ids", None)
    if physical_view_ids is None:
        physical_view_ids = PHYSICAL_VIEW_IDS

    try:
        windows = list(
            dataset.iter_windows(
                mode=mode,
                interval=interval,
                max_windows=max_windows,
            )
        )
    except (IndexError, RuntimeError) as exc:
        printf(accelerator, f"[openloop] skip: {exc}")
        return
    if not windows:
        printf(accelerator, "[openloop] no windows; skip")
        return

    n_eps = len({w.episode_id or "episode" for w in windows})
    printf(
        accelerator,
        f"\n=== Openloop validation (step {global_step}): "
        f"{n_eps} episodes, {len(windows)} windows, mode={mode} ===",
    )

    dof_config = dof_config or {}
    buckets = OrderedDict()

    with torch.no_grad():
        for window in windows:
            val_data = window.batch
            if val_data.get("action") is None:
                printf(accelerator, f"[openloop] skip {window.tag} (no action)")
                continue
            tik = time.time()
            try:
                pred_actions, prompt = _pipe_actions(
                    model, val_data, inference_args, physical_view_ids, accelerator
                )
            except Exception as exc:
                printf(accelerator, f"[openloop] skip {window.tag}: {exc}")
                continue
            printf(
                accelerator,
                f"[openloop] {window.tag} infer={time.time() - tik:.2f}s prompt={prompt}",
            )
            gt_actions = val_data.get("action")
            if pred_actions is None or gt_actions is None:
                continue

            pred = pred_actions.float().cpu()
            gt = gt_actions.float().cpu()
            names = resolve_normalizer_dataset_names(
                val_data.get("dataset_name"),
                normalizer_action,
                pred.shape[0],
                source="openloop batch dataset_name",
            )
            pred_u = normalizer_action.unnormalize_data(pred, dataset_names=names)
            gt_u = normalizer_action.unnormalize_data(gt, dataset_names=names)
            pred_plot = first_action_sequence_for_plot(pred_u)
            ep_id = window.episode_id or "episode"
            bucket = buckets.setdefault(
                ep_id,
                {"pred": [], "gt": [], "times": [], "l1": 0.0, "l2": 0.0, "n": 0},
            )
            bucket["l1"] += torch.nn.functional.l1_loss(pred_u, gt_u).item()
            bucket["l2"] += torch.nn.functional.mse_loss(pred_u, gt_u).item()
            bucket["n"] += 1
            bucket["pred"].append(pred_plot.numpy())
            bucket["gt"].append(first_action_sequence_for_plot(gt_u).numpy())
            bucket["times"].append(
                _time_axis(
                    int(pred_plot.shape[0]),
                    val_data.get("_event_frame_indices"),
                    window.event_bounds,
                    window.fallback_start,
                )
            )

    if not any(b["pred"] for b in buckets.values()):
        printf(accelerator, "[openloop] no action windows evaluated")
        return

    plot_root = os.path.join(output_path or ".", "val_openloop")
    logs = {}
    total_l1 = total_l2 = 0.0
    n_eval = 0
    for ep_id, bucket in buckets.items():
        if not bucket["pred"]:
            continue
        action_dim = bucket["pred"][0].shape[-1]
        plot_dir = os.path.join(plot_root, ep_id)
        plot_action_comparison(
            bucket["pred"],
            bucket["gt"],
            bucket["times"],
            _action_dim_names(dof_config, action_dim),
            interval=1,
            output_dir=plot_dir,
            global_step=global_step,
            timestamp_vis=False,
            action_dim=action_dim,
            dof_config=dof_config,
        )
        ep_l1 = bucket["l1"] / max(bucket["n"], 1)
        ep_l2 = bucket["l2"] / max(bucket["n"], 1)
        total_l1 += bucket["l1"]
        total_l2 += bucket["l2"]
        n_eval += bucket["n"]
        logs[f"val_openloop/{ep_id}/action_l1_loss"] = ep_l1
        logs[f"val_openloop/{ep_id}/action_l2_loss"] = ep_l2
        logs[f"val_openloop/{ep_id}/num_windows"] = bucket["n"]
        plot_path = os.path.join(
            plot_dir, f"action_detailed_comparison_{global_step}.png"
        )
        if os.path.exists(plot_path):
            logs[f"val_openloop/{ep_id}/detailed_action_comparison"] = wandb.Image(
                plot_path,
                caption=f"Openloop ({mode}) {ep_id} - step {global_step}",
            )
        printf(
            accelerator,
            f"[openloop] {ep_id}: {bucket['n']} windows, L1={ep_l1:.6f}, L2={ep_l2:.6f}",
        )

    avg_l1 = total_l1 / max(n_eval, 1)
    avg_l2 = total_l2 / max(n_eval, 1)
    logs["val_openloop/action_l1_loss"] = avg_l1
    logs["val_openloop/action_l2_loss"] = avg_l2
    logs["val_openloop/num_windows"] = n_eval
    if len(buckets) == 1:
        only = next(iter(buckets))
        img_key = f"val_openloop/{only}/detailed_action_comparison"
        if img_key in logs:
            logs["val_openloop/detailed_action_comparison"] = logs[img_key]
    if accelerator.is_main_process and wandb_run is not None:
        wandb_run.log(logs, step=global_step)
    printf(
        accelerator,
        f"Openloop done: {len(buckets)} episodes, {n_eval} windows, "
        f"L1={avg_l1:.6f}, L2={avg_l2:.6f}",
    )
