"""Validation utilities for VGA training."""

import logging
import os
import time
import torch
import numpy as np
import cv2
import wandb
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from wall_x.utils.io import save_video
from wall_x.model.vga.openloop_visualization import plot_action_comparison
from wall_x.model.core.action.normalizer import resolve_normalizer_dataset_names
from wall_x.utils.constant import PHYSICAL_VIEW_IDS
from wall_x.trainer.adapters.vga_validation.fsdp_safe_call import (
    first_action_sequence_for_plot,
    maybe_move_pipe_to_device,
    run_pipe_inference,
)

logger = logging.getLogger(__name__)


def printf(accelerator, *args, **kwargs):
    """Log only on main process."""
    if accelerator.is_main_process:
        sep = kwargs.pop("sep", " ")
        kwargs.pop("end", None)
        kwargs.pop("flush", None)
        if kwargs:
            logger.info("%s %s", sep.join(str(arg) for arg in args), kwargs)
        else:
            logger.info("%s", sep.join(str(arg) for arg in args))


def put_chinese_text(img, text, position, font_size=20, color=(255, 0, 0)):
    """Draw Chinese text on image."""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    try:
        font_paths = [
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "C:/Windows/Fonts/msyh.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        font = None
        for font_path in font_paths:
            if os.path.exists(font_path):
                font = ImageFont.truetype(font_path, font_size)
                break
        if font is None:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    color_rgb = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=color_rgb)
    img_with_text = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return img_with_text


def generated_visual_frame(final_gen, final_gt, frame_idx):
    """Use the GT first frame for saved I2V visualization only."""
    if final_gt is not None and frame_idx == 0 and len(final_gt) > 0:
        return final_gt[0]
    return final_gen[frame_idx]


def add_segment_aware_inference_kwargs(
    model,
    val_data,
    inference_args,
    inference_kwargs,
    accelerator,
):
    """Attach per-segment metadata for diagnostic seg_wan_forward inference."""
    if not getattr(inference_args, "segment_aware_inference", False):
        return

    seg_boundaries = val_data.get("segment_frame_boundaries")
    if not isinstance(seg_boundaries, list) or not seg_boundaries:
        printf(
            accelerator,
            "[Val][segment-aware] requested but batch has no segment boundaries; "
            "using standard inference.",
        )
        return

    raw_boundaries = (
        seg_boundaries[0] if isinstance(seg_boundaries[0], list) else seg_boundaries
    )
    if not raw_boundaries:
        printf(
            accelerator,
            "[Val][segment-aware] empty segment boundaries; using standard inference.",
        )
        return

    segment_inputs = model.forward_preprocess(val_data, unit_process=True)
    latent_boundaries = segment_inputs.get("segment_latent_boundaries")
    text_per_segment = segment_inputs.get("text_per_segment")
    if not latent_boundaries or not text_per_segment:
        printf(
            accelerator,
            "[Val][segment-aware] failed to build per-segment latents/text; "
            "using standard inference.",
        )
        return

    inference_kwargs["segment_latent_boundaries"] = latent_boundaries
    inference_kwargs["segment_action_boundaries"] = segment_inputs.get(
        "segment_action_boundaries"
    )
    inference_kwargs["agent_pos_per_segment"] = segment_inputs.get(
        "agent_pos_per_segment"
    )
    inference_kwargs["action_history_per_segment"] = segment_inputs.get(
        "action_history_per_segment"
    )
    inference_kwargs["clip_per_segment"] = segment_inputs.get("clip_per_segment")
    inference_kwargs["text_per_segment"] = text_per_segment
    inference_kwargs["segment_mode"] = segment_inputs.get(
        "segment_mode", "segment_isolated"
    )
    input_video = segment_inputs.get("input_video")
    if input_video:
        segment_first_images = []
        for view_video in input_video:
            if not torch.is_tensor(view_video):
                segment_first_images = []
                break
            frames = [
                view_video[:, int(start) : int(start) + 1]
                for start, _end in raw_boundaries
            ]
            segment_first_images.append(torch.cat(frames, dim=1))
        if segment_first_images:
            inference_kwargs["segment_first_images"] = segment_first_images

    action_boundaries = inference_kwargs.get("segment_action_boundaries")
    printf(
        accelerator,
        "[Val][segment-aware] enabled: "
        f"frame_boundaries={raw_boundaries}, latent_boundaries={latent_boundaries}, "
        f"action_boundaries={action_boundaries}, text_segments={len(text_per_segment)}",
    )


def ensure_video_format_openloop(video_array):
    """Ensure video array format is correct for W&B logging."""
    if video_array is None:
        return None

    if not isinstance(video_array, np.ndarray):
        video_array = np.array(video_array)

    if video_array.dtype != np.uint8:
        if video_array.max() <= 1.0:
            video_array = (video_array * 255).astype(np.uint8)
        else:
            video_array = video_array.astype(np.uint8)

    video_array = np.clip(video_array, 0, 255)

    if len(video_array.shape) == 3:
        video_array = np.stack([video_array] * 3, axis=-1)
    elif len(video_array.shape) == 4 and video_array.shape[-1] == 1:
        video_array = np.concatenate([video_array] * 3, axis=-1)

    return video_array


def validate_and_log(
    model,
    dataloader_val,
    dataset_val_openloop,
    accelerator,
    wandb_run,
    global_step,
    num_samples=4,
    inference_args=None,
    output_path=None,
    normalizer_action=None,
    interval=10000000,
    enable_view_freq=False,
    dof_config=None,
    agent_pos_config=None,
):
    """Run validation inference and log results to wandb."""
    model.eval()
    physical_view_ids = getattr(inference_args, "physical_view_ids", None)
    if physical_view_ids is None:
        physical_view_ids = PHYSICAL_VIEW_IDS

    def _to_uint8(array):
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255)
            array = array.astype(np.uint8)
        return array

    if accelerator.is_main_process:
        printf(
            accelerator, f"\n=== Running validation inference (step {global_step}) ==="
        )

    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Validation",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    total_action_l1_loss = 0.0
    total_action_l2_loss = 0.0
    total_inference_time = 0.0
    inference_times = []

    dof_l1_losses = {}
    dof_names = dof_config.keys()
    for dof_name in dof_names:
        dof_l1_losses[dof_name] = 0.0

    with torch.no_grad():
        all_pred_actions = []
        all_gt_actions = []
        all_time_indices = []
        all_comb_frames = []

        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            printf(accelerator, f"[val_idx]: {val_idx}, num_samples: {num_samples}")
            if val_data.get("action") is None:
                # Video-only sample (e.g. non-action_num_views source): no
                # action to validate; video coverage comes from the video
                # validators. Without this skip the pipe call builds
                # torch.tensor(None) and validation dies.
                printf(accelerator, f"[VAL] skip video-only sample {val_idx}")
                continue

            if hasattr(model, "pipe"):
                preprocessed = model.forward_preprocess(val_data, unit_process=False)
                prompt = val_data.get("prompt")
                # Inference uses batch_size=1; take only the first sample if batched
                if isinstance(prompt, (list, tuple)):
                    prompt = prompt[0]
                printf(accelerator, f"Built prompt: {prompt}")

                gt_video = val_data.get("video")

                maybe_move_pipe_to_device(model, accelerator.device)

                inference_kwargs = {}
                if (
                    "input_image" in model.extra_inputs
                    and gt_video is not None
                    and len(gt_video) > 0
                ):
                    # Use preprocessed input_image (multi-frame history) if available
                    if "input_image" in preprocessed:
                        inference_kwargs["input_image"] = [
                            img[:1] for img in preprocessed["input_image"]
                        ]
                    else:
                        inference_kwargs["input_image"] = [
                            gt_video[i][0, 0] for i in range(len(gt_video))
                        ]
                if "camera_names" not in val_data:
                    raise ValueError(
                        "Missing required 'camera_names' in validation batch"
                    )
                camera_names = val_data["camera_names"][0]
                if len(camera_names) != len(gt_video):
                    raise ValueError(
                        f"camera_names length mismatch: len(camera_names)={len(camera_names)} "
                        f"!= num_views={len(gt_video)}"
                    )
                view_ids = []
                for cam_name in camera_names:
                    if cam_name not in physical_view_ids:
                        raise ValueError(
                            f"Missing camera name '{cam_name}' in physical_view_ids"
                        )
                    view_ids.append(physical_view_ids[cam_name])
                inference_kwargs["view_ids"] = torch.tensor(
                    [view_ids], dtype=torch.long
                )
                add_segment_aware_inference_kwargs(
                    model,
                    val_data,
                    inference_args,
                    inference_kwargs,
                    accelerator,
                )

                tik = time.time()

                res_pipe = run_pipe_inference(
                    model,
                    prompt=prompt,
                    negative_prompt=inference_args.negative_prompt,
                    num_frames=preprocessed.get(
                        "num_frames", inference_args.num_frames
                    ),
                    height=inference_args.height,
                    width=inference_args.width,
                    num_views=len(gt_video),
                    seed=inference_args.seed,
                    tiled=True,
                    actions=val_data.get("action"),
                    agent_pos=preprocessed.get(
                        "agent_pos", val_data["obs"].get("agent_pos")
                    ),
                    action_history=preprocessed.get(
                        "action_history", val_data.get("action_history")
                    ),
                    cfg_scale=inference_args.cfg_scale,
                    num_inference_steps=inference_args.num_inference_steps,
                    **inference_kwargs,
                )

                tok = time.time()
                inference_time = tok - tik
                total_inference_time += inference_time
                inference_times.append(inference_time)

                printf(accelerator, f"[VAL] Inference time: {inference_time:.3f}s")

                generated_video = res_pipe
                generated_actions = None

                if isinstance(res_pipe, tuple) and len(res_pipe) == 2:
                    generated_video, generated_actions = res_pipe

                if generated_actions is not None:
                    gt_actions = val_data.get("action", None)
                    if gt_actions is not None:
                        pred_actions = generated_actions.float().cpu()
                        gt_actions_tensor = gt_actions.float().cpu()
                        dataset_names = resolve_normalizer_dataset_names(
                            val_data.get("dataset_name"),
                            normalizer_action,
                            pred_actions.shape[0],
                            source="validation batch dataset_name",
                        )

                        pred_actions_unnorm = normalizer_action.unnormalize_data(
                            pred_actions, dataset_names=dataset_names
                        )
                        gt_actions_unnorm = normalizer_action.unnormalize_data(
                            gt_actions_tensor, dataset_names=dataset_names
                        )

                        action_l1_loss = torch.nn.functional.l1_loss(
                            pred_actions_unnorm, gt_actions_unnorm
                        )
                        action_l2_loss = torch.nn.functional.mse_loss(
                            pred_actions_unnorm, gt_actions_unnorm
                        )
                        printf(
                            accelerator,
                            f"[VAL] action_l1_loss: {action_l1_loss}, action_l2_loss: {action_l2_loss}",
                        )

                        pred_actions_plot = first_action_sequence_for_plot(
                            pred_actions_unnorm
                        )
                        gt_actions_plot = first_action_sequence_for_plot(
                            gt_actions_unnorm
                        )

                        seq_len = pred_actions_plot.shape[0]
                        time_indices = list(
                            range(
                                val_idx * (interval - 1),
                                val_idx * (interval - 1) + seq_len,
                            )
                        )

                        all_pred_actions.append(pred_actions_plot.numpy())
                        all_gt_actions.append(gt_actions_plot.numpy())
                        all_time_indices.append(time_indices)

                        total_action_l1_loss += action_l1_loss.item()
                        total_action_l2_loss += action_l2_loss.item()

                        start_idx = 0
                        for dof_name, dof_dim in dof_config.items():
                            end_idx = start_idx + dof_dim
                            pred_dof = pred_actions[:, :, start_idx:end_idx]
                            gt_dof = gt_actions_tensor[:, :, start_idx:end_idx]
                            dof_l1 = torch.nn.functional.l1_loss(pred_dof, gt_dof)
                            dof_l1_losses[dof_name] += dof_l1.item()
                            start_idx = end_idx

                all_view_np = []
                for view in generated_video:
                    gen_video_np = np.array([np.array(frame) for frame in view])
                    all_view_np.append(gen_video_np)
                final_gen = np.concatenate(all_view_np, axis=2)

                gt_video_np = None
                final_gt = None
                if gt_video is not None:
                    all_gt_np = []
                    for gt_view in gt_video:
                        gt_video_np = np.array(
                            [np.array(frame.cpu()) for frame in gt_view[0]]
                        )
                        all_gt_np.append(gt_video_np)
                    final_gt = np.concatenate(all_gt_np, axis=2)

                num_compare_frames = (
                    min(len(final_gen), len(final_gt))
                    if final_gt is not None
                    else len(final_gen)
                )
                if final_gt is not None and len(final_gen) != len(final_gt):
                    printf(
                        accelerator,
                        "[Val] Frame count mismatch: "
                        f"generated={len(final_gen)}, gt={len(final_gt)}; "
                        f"saving first {num_compare_frames} comparison frames",
                    )
                if final_gt is not None and num_compare_frames > 0:
                    printf(
                        accelerator,
                        "[Val] Generated visualization uses GT frame 0 as the I2V "
                        "conditioning frame; subsequent frames are model outputs.",
                    )

                comparison_frames = []
                for i in range(num_compare_frames):
                    gt_frame = (
                        cv2.resize(
                            final_gt[i],
                            (inference_args.width * 3, inference_args.height),
                        )
                        if final_gt is not None
                        else np.zeros(
                            (
                                inference_args.height,
                                inference_args.width * 3,
                                3,
                            ),
                            dtype=np.uint8,
                        )
                    )
                    gen_frame = cv2.resize(
                        generated_visual_frame(final_gen, final_gt, i),
                        (inference_args.width * 3, inference_args.height),
                    )

                    gt_frame = cv2.putText(
                        gt_frame.copy(),
                        "GT",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                    gen_frame = cv2.putText(
                        gen_frame.copy(),
                        "Generated",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                    text_to_display = prompt
                    if (
                        hasattr(model.pipe, "prompter")
                        and hasattr(model.pipe.prompter, "qwen25_cascade_t5")
                        and model.pipe.prompter.qwen25_cascade_t5
                    ):
                        if "\nassistant\n" in prompt:
                            text_to_display = prompt.split("\nassistant\n", 1)[
                                -1
                            ].strip()

                    short_prompt = (
                        text_to_display[:500] + "..."
                        if len(text_to_display) > 500
                        else text_to_display
                    )
                    prompt_lines = [
                        short_prompt[j : j + 50]
                        for j in range(0, len(short_prompt), 50)
                    ]

                    for j, line in enumerate(prompt_lines):
                        y_position = 60 + j * 25
                        gt_frame = put_chinese_text(
                            gt_frame,
                            line,
                            (10, y_position),
                            font_size=18,
                            color=(255, 0, 0),
                        )

                    comparison_frame = np.concatenate([gt_frame, gen_frame], axis=1)

                    comparison_frames.append(comparison_frame)

                comparison_video = np.array(comparison_frames)

                # output_path already includes a per-rank suffix, so each rank saves to its own directory
                save_root = os.path.join(output_path, "val_videos")
                os.makedirs(save_root, exist_ok=True)
                local_path = os.path.join(
                    save_root, f"step_{global_step}_sample_{val_idx}.mp4"
                )
                save_video(comparison_video, local_path, fps=8)
                # Only the main process uploads to wandb
                if (
                    accelerator.is_main_process
                    and wandb_run is not None
                    and val_idx < 3
                ):
                    wandb_video = wandb.Video(local_path, fps=8, format="mp4")
                    wandb_run.log(
                        {f"val/video_sample_{val_idx}": wandb_video},
                        step=global_step,
                    )
                printf(accelerator, f"[Val] Saved validation video: {local_path}")

            if val_pbar is not None:
                val_pbar.update(1)

        # Visualization
        action_dim = all_pred_actions[0].shape[-1] if len(all_pred_actions) > 0 else 14

        if dof_config is not None:
            action_dim_names = []
            for key, dim in dof_config.items():
                if dim == 1:
                    action_dim_names.append(key)
                else:
                    for i in range(dim):
                        action_dim_names.append(f"{key}_{i}")
        elif action_dim == 14:
            action_dim_names = [
                "Left_X",
                "Left_Y",
                "Left_Z",
                "Left_RX",
                "Left_RY",
                "Left_RZ",
                "Left_Gripper",
                "Right_X",
                "Right_Y",
                "Right_Z",
                "Right_RX",
                "Right_RY",
                "Right_RZ",
                "Right_Gripper",
            ]
        else:
            action_dim_names = [f"Action_Dim_{i}" for i in range(action_dim)]

        plot_action_comparison(
            all_pred_actions,
            all_gt_actions,
            all_time_indices,
            action_dim_names,
            interval,
            all_comb_frames=all_comb_frames,
            output_dir=output_path + "/val_eval",
            global_step=global_step,
            timestamp_vis=False,
            action_dim=action_dim,
            dof_config=dof_config,
        )

        if accelerator.is_main_process and wandb_run is not None:
            detailed_plot_path = os.path.join(
                output_path + "/val_eval",
                f"action_detailed_comparison_{global_step}.png",
            )
            trajectory_3d_path = os.path.join(
                output_path + "/val_eval", f"action_3d_trajectory_{global_step}.png"
            )
            if os.path.exists(detailed_plot_path):
                detailed_image = wandb.Image(
                    detailed_plot_path,
                    caption=f"Action Detailed Comparison - Step {global_step}",
                )
                wandb_run.log(
                    {"val/detailed_action_comparison": detailed_image}, step=global_step
                )
            if os.path.exists(trajectory_3d_path):
                trajectory_image = wandb.Image(
                    trajectory_3d_path, caption=f"3D Trajectory - Step {global_step}"
                )
                wandb_run.log({"val/3d_trajectory": trajectory_image}, step=global_step)

    if val_pbar is not None:
        val_pbar.close()

    avg_action_l1_loss = total_action_l1_loss / num_samples
    avg_action_l2_loss = total_action_l2_loss / num_samples

    avg_dof_l1_losses = {}
    for dof_name in dof_names:
        avg_dof_l1_losses[dof_name] = dof_l1_losses[dof_name] / num_samples

    if wandb_run is not None:
        step_log = {
            "val_val/action_l1_loss": avg_action_l1_loss,
            "val_val/action_l2_loss": avg_action_l2_loss,
            "val_val/num_samples": num_samples,
        }

        for dof_name in dof_names:
            step_log[f"val_val/{dof_name}"] = avg_dof_l1_losses[dof_name]

        wandb_run.log(step_log, step=global_step)
        printf(
            accelerator,
            f"Validation done: Action L1 = {avg_action_l1_loss:.6f}, Action L2 = {avg_action_l2_loss:.6f}",
        )

    if hasattr(model, "pipe") and hasattr(model.pipe, "scheduler"):
        model.pipe.scheduler.set_timesteps(1000, training=True)
        if (
            hasattr(model.pipe, "separate_flow_matching")
            and model.pipe.separate_flow_matching
        ):
            model.pipe.action_scheduler.set_timesteps(1000, training=True)


def validate_video(
    model,
    dataloader_val,
    dataset_val_openloop,
    accelerator,
    wandb_run,
    global_step,
    num_samples=4,
    inference_args=None,
    output_path=None,
    normalizer_action=None,
    interval=10000000,
    event_level=False,
):
    """Run video validation inference and log results to wandb."""
    model.eval()
    physical_view_ids = getattr(inference_args, "physical_view_ids", None)
    if physical_view_ids is None:
        physical_view_ids = PHYSICAL_VIEW_IDS

    if accelerator.is_main_process:
        printf(
            accelerator, f"\n=== Running validation inference (step {global_step}) ==="
        )

    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Validation",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    rank = accelerator.process_index
    save_root = (
        os.path.join(output_path, "val_videos") if output_path is not None else None
    )
    meta_path = (
        os.path.join(save_root, f"val_samples_rank{rank}_step{global_step}.txt")
        if save_root is not None
        else None
    )
    _paths_file_first_write = True

    def _flush_sample_paths(batch_paths: list[str], sample_idx: int) -> None:
        """Append each sample's path as soon as it finishes, instead of flushing only at the end."""
        nonlocal _paths_file_first_write
        if not meta_path or not batch_paths:
            return
        try:
            os.makedirs(save_root, exist_ok=True)
            mode = "w" if _paths_file_first_write else "a"
            with open(meta_path, mode, encoding="utf-8") as f:
                for p in batch_paths:
                    f.write(f"sample_{sample_idx}	{p}\n")
            _paths_file_first_write = False
        except Exception as e:
            printf(accelerator, f"[Val] Failed to append val sample paths: {e}")

    with torch.no_grad():
        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            printf(accelerator, f"[val_idx]: {val_idx}, num_samples: {num_samples}")
            if val_data.get("action") is None:
                # Video-only sample (e.g. non-action_num_views source): no
                # action to validate; video coverage comes from the video
                # validators. Without this skip the pipe call builds
                # torch.tensor(None) and validation dies.
                printf(accelerator, f"[VAL] skip video-only sample {val_idx}")
                continue

            # Paths for this batch: only record samples actually validated (the first in the batch)
            batch_paths: list[str] = []
            sample_path = val_data.get("path", None)
            if sample_path is not None:
                if isinstance(sample_path, (list, tuple)):
                    if len(sample_path) > 0:
                        batch_paths = [str(sample_path[0])]
                else:
                    batch_paths = [str(sample_path)]

            if hasattr(model, "pipe"):
                preprocessed = model.forward_preprocess(val_data, unit_process=False)
                prompt = val_data.get("prompt")
                # Inference uses batch_size=1; take only the first sample if batched
                if isinstance(prompt, (list, tuple)):
                    prompt = prompt[0]
                printf(accelerator, f"Built prompt: {prompt}")

                gt_video = val_data.get("video")
                maybe_move_pipe_to_device(model, accelerator.device)

                inference_kwargs = {}
                if (
                    "input_image" in model.extra_inputs
                    and gt_video is not None
                    and len(gt_video) > 0
                ):
                    inference_kwargs["input_image"] = [
                        gt_video[i][0, 0] for i in range(len(gt_video))
                    ]
                    # if "input_image" in preprocessed:
                    #     inference_kwargs["input_image"] = preprocessed["input_image"]
                    # else:
                    #     inference_kwargs["input_image"] = [
                    #         gt_video[i][0, 0] for i in range(len(gt_video))
                    #     ]
                if "camera_names" not in val_data:
                    raise ValueError(
                        "Missing required 'camera_names' in validation batch"
                    )
                camera_names = val_data["camera_names"][0]
                if len(camera_names) != len(gt_video):
                    raise ValueError(
                        f"camera_names length mismatch: len(camera_names)={len(camera_names)} "
                        f"!= num_views={len(gt_video)}"
                    )
                view_ids = []
                for cam_name in camera_names:
                    if cam_name not in physical_view_ids:
                        raise ValueError(
                            f"Missing camera name '{cam_name}' in physical_view_ids"
                        )
                    view_ids.append(physical_view_ids[cam_name])
                inference_kwargs["view_ids"] = torch.tensor(
                    [view_ids], dtype=torch.long
                )
                add_segment_aware_inference_kwargs(
                    model,
                    val_data,
                    inference_args,
                    inference_kwargs,
                    accelerator,
                )

                if event_level:
                    img0 = inference_kwargs["input_image"][0]
                    if isinstance(img0, torch.Tensor):
                        # tensor: (H,W,C) or (C,H,W)
                        hw = img0.shape
                        if len(hw) == 3 and hw[0] == 3:
                            inference_height, inference_width = int(hw[1]), int(hw[2])
                        else:
                            inference_height, inference_width = int(hw[0]), int(hw[1])
                    else:
                        # PIL: .size is (width, height)
                        inference_height, inference_width = img0.size[1], img0.size[0]
                    logger.info(
                        "dataset_name: %s num_frames: %s num_views: %s",
                        val_data["dataset_name"],
                        len(gt_video[0][0]),
                        len(gt_video),
                    )
                    # "cfg_ratio:",
                    # val_data["cfg_ratio"],
                    # "is_train:",
                    # val_data["is_train"],
                    # )
                    res_pipe = run_pipe_inference(
                        model,
                        prompt=prompt,
                        negative_prompt=inference_args.negative_prompt,
                        num_frames=preprocessed.get("num_frames", len(gt_video[0][0])),
                        height=inference_height,
                        width=inference_width,
                        num_views=len(gt_video),
                        seed=inference_args.seed,
                        tiled=True,
                        actions=val_data.get("action"),
                        agent_pos=preprocessed.get(
                            "agent_pos", val_data["obs"].get("agent_pos")
                        ),
                        action_history=preprocessed.get(
                            "action_history", val_data.get("action_history")
                        ),
                        cfg_scale=inference_args.cfg_scale,
                        num_inference_steps=inference_args.num_inference_steps,
                        **inference_kwargs,
                    )
                else:
                    res_pipe = run_pipe_inference(
                        model,
                        prompt=prompt,
                        negative_prompt=inference_args.negative_prompt,
                        num_frames=preprocessed.get("num_frames", len(gt_video[0][0])),
                        height=inference_args.height,
                        width=inference_args.width,
                        num_views=len(gt_video),
                        seed=inference_args.seed,
                        tiled=True,
                        actions=val_data.get("action"),
                        agent_pos=preprocessed.get(
                            "agent_pos", val_data["obs"].get("agent_pos")
                        ),
                        action_history=preprocessed.get(
                            "action_history", val_data.get("action_history")
                        ),
                        cfg_scale=inference_args.cfg_scale,
                        num_inference_steps=inference_args.num_inference_steps,
                        **inference_kwargs,
                    )

                generated_video = res_pipe

                all_view_np = []
                for view in generated_video:
                    gen_video_np = np.array([np.array(frame) for frame in view])
                    all_view_np.append(gen_video_np)
                final_gen = np.concatenate(all_view_np, axis=2)
                printf(accelerator, f"[Val] Generated video shape: {final_gen.shape}")

                final_gt = None
                if gt_video is not None:
                    all_gt_np = []
                    for gt_view in gt_video:
                        gt_video_np = np.array(
                            [np.array(frame.cpu()) for frame in gt_view[0]]
                        )
                        all_gt_np.append(gt_video_np)
                    final_gt = np.concatenate(all_gt_np, axis=2)
                    printf(accelerator, f"[Val] GT video shape: {final_gt.shape}")

                num_views_for_video = (
                    len(gt_video) if gt_video is not None else len(generated_video)
                )
                target_width = (
                    inference_args.width if not event_level else inference_width
                )
                target_height = (
                    inference_args.height if not event_level else inference_height
                )
                num_compare_frames = (
                    min(len(final_gen), len(final_gt))
                    if final_gt is not None
                    else len(final_gen)
                )
                if final_gt is not None and len(final_gen) != len(final_gt):
                    printf(
                        accelerator,
                        "[Val] Frame count mismatch: "
                        f"generated={len(final_gen)}, gt={len(final_gt)}; "
                        f"saving first {num_compare_frames} comparison frames",
                    )
                if final_gt is not None and num_compare_frames > 0:
                    printf(
                        accelerator,
                        "[Val] Generated visualization uses GT frame 0 as the I2V "
                        "conditioning frame; subsequent frames are model outputs.",
                    )

                comparison_frames = []
                for i in range(num_compare_frames):
                    gt_frame = (
                        cv2.resize(
                            final_gt[i],
                            (target_width * num_views_for_video, target_height),
                        )
                        if final_gt is not None
                        else np.zeros(
                            (
                                target_height,
                                target_width * num_views_for_video,
                                3,
                            ),
                            dtype=np.uint8,
                        )
                    )
                    gen_frame = cv2.resize(
                        generated_visual_frame(final_gen, final_gt, i),
                        (target_width * num_views_for_video, target_height),
                    )

                    gt_frame = cv2.putText(
                        gt_frame.copy(),
                        "GT",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                    gen_frame = cv2.putText(
                        gen_frame.copy(),
                        "Generated",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                    text_to_display = prompt
                    if (
                        hasattr(model.pipe, "prompter")
                        and hasattr(model.pipe.prompter, "qwen25_cascade_t5")
                        and model.pipe.prompter.qwen25_cascade_t5
                    ):
                        if "\nassistant\n" in prompt:
                            text_to_display = prompt.split("\nassistant\n", 1)[
                                -1
                            ].strip()

                    short_prompt = (
                        text_to_display[:500] + "..."
                        if len(text_to_display) > 500
                        else text_to_display
                    )
                    prompt_lines = [
                        short_prompt[j : j + 50]
                        for j in range(0, len(short_prompt), 50)
                    ]
                    for j, line in enumerate(prompt_lines):
                        y_position = 60 + j * 25
                        gt_frame = cv2.putText(
                            gt_frame.copy(),
                            line,
                            (10, y_position),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 0, 0),
                            1,
                        )

                    comparison_frame = np.concatenate([gt_frame, gen_frame], axis=1)
                    comparison_frames.append(comparison_frame)

                comparison_video = np.array(comparison_frames)

                _video_root = os.path.join(output_path, "val_videos")
                os.makedirs(_video_root, exist_ok=True)
                local_path = os.path.join(
                    _video_root,
                    f"step_{global_step}_sample_{val_idx}_rank{rank}.mp4",
                )
                save_video(comparison_video, local_path, fps=8)
                # Only the main process uploads to wandb
                if (
                    accelerator.is_main_process
                    and wandb_run is not None
                    and val_idx < 3
                ):
                    wandb_video = wandb.Video(local_path, fps=8, format="mp4")
                    wandb_run.log(
                        {f"val_video/video_sample_{val_idx}": wandb_video},
                        step=global_step,
                    )
                printf(accelerator, f"[Val] Saved validation video: {local_path}")

            # Write each sample's path right after processing (same order as video saving)
            _flush_sample_paths(batch_paths, val_idx)

            if val_pbar is not None:
                val_pbar.update(1)

    if val_pbar is not None:
        val_pbar.close()

    if hasattr(model, "pipe") and hasattr(model.pipe, "scheduler"):
        model.pipe.scheduler.set_timesteps(1000, training=True)
        if (
            hasattr(model.pipe, "separate_flow_matching")
            and model.pipe.separate_flow_matching
        ):
            model.pipe.action_scheduler.set_timesteps(1000, training=True)
