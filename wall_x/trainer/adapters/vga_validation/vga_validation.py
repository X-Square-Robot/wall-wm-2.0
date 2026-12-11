"""Unified validation utilities for VGA training.

Refactored from utils_val.py, utils_openloop.py, utils_validate_action.py,
and utils_video_action.py. Extracts reusable building blocks and provides
clean validation entry points.

NOTE: The original files are NOT modified — this module is a drop-in
replacement that can be imported instead.
"""

import io
import logging
import os
import time

import cv2
import numpy as np
import torch
import wandb
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from wall_x.utils.io import save_video
from wall_x.model.vga.openloop_visualization import plot_action_comparison
from wall_x.model.core.action.normalizer import resolve_normalizer_dataset_names
from wall_x.utils.constant import PHYSICAL_VIEW_IDS
from wall_x.model.vga.scheduler_mode import reset_scheduler
from wall_x.trainer.adapters.vga_validation.fsdp_safe_call import (
    first_action_sequence_for_plot,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_VAL_VIDEO_FPS = 10
_AXIS_LEN_FRACTION = 0.3
_NEGATIVE_PROMPT = (
    "\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05\uff0c\u5b57\u5e55\uff0c\u98ce\u683c\uff0c\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759\u6b62\uff0c\u6574\u4f53\u53d1\u7070\uff0c\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0c"
    "JPEG\u538b\u7f29\u6b8b\u7559\uff0c\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c\u591a\u4f59\u7684\u624b\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c"
    "\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c\u624b\u6307\u878d\u5408\uff0c\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c\u6742\u4e71\u7684\u80cc\u666f\uff0c\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70"
)
logger = logging.getLogger(__name__)

# ============================================================================
# Section 1: General Utility Functions
# ============================================================================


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


def put_text_on_frame(img, text, position, font_size=20, color=(255, 0, 0)):
    """Draw text (including CJK) on a BGR image. Returns BGR uint8."""
    if not isinstance(text, str):
        text = str(text)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    font = None
    try:
        font_paths = [
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "C:/Windows/Fonts/msyh.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for fp in font_paths:
            if os.path.exists(fp):
                font = ImageFont.truetype(fp, font_size)
                break
        if font is None:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    color_rgb = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def ensure_video_format(video_array):
    """Ensure video array is uint8 with 3 channels for logging / saving."""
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


def prompt_as_str(prompt):
    """Normalise prompt to a plain Python string."""
    if prompt is None:
        return ""
    if isinstance(prompt, (list, tuple)):
        if len(prompt) == 0:
            return ""
        prompt = prompt[0]
    if isinstance(prompt, bytes):
        return prompt.decode("utf-8", errors="replace")
    return str(prompt)


def tensor_to_numpy_float(x):
    """Convert tensor / ndarray to float32 numpy; squeeze batch dim if 1."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    else:
        x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    return x


def take_first_batch_item(data):
    """Slice index-0 from collated val batches (batch_size may be > 1)."""
    if data is None:
        return None
    if isinstance(data, torch.Tensor):
        return data[0:1].contiguous() if data.shape[0] > 1 else data
    if isinstance(data, np.ndarray):
        if data.ndim >= 1 and data.shape[0] > 1:
            return np.ascontiguousarray(data[0:1])
        return data
    if isinstance(data, dict):
        return {k: take_first_batch_item(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return type(data)()
        if len(data) > 1 and all(
            isinstance(x, (str, bool, int, float, dict, list)) for x in data
        ):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        mapped = [take_first_batch_item(x) for x in data]
        return type(data)(mapped) if isinstance(data, tuple) else mapped
    return data


# ============================================================================
# Section 2: Video Processing Functions
# ============================================================================


def generated_views_to_numpy(generated_video):
    """Convert generated multi-view video to concatenated numpy (T, H, nW, C)."""
    all_view_np = []
    for view in generated_video:
        gen_video_np = np.array([np.array(frame) for frame in view])
        all_view_np.append(gen_video_np)
    return np.concatenate(all_view_np, axis=2)


def gt_views_to_numpy(gt_video):
    """Convert GT multi-view video tensor to concatenated numpy (T, H, nW, C)."""
    if gt_video is None:
        return None
    all_gt_np = []
    for gt_view in gt_video:
        gt_video_np = np.array([np.array(frame.cpu()) for frame in gt_view[0]])
        all_gt_np.append(gt_video_np)
    return np.concatenate(all_gt_np, axis=2)


def _extract_display_prompt(prompt, model):
    """Extract the display-friendly prompt text, handling qwen cascade."""
    text = prompt_as_str(prompt)
    if (
        hasattr(model, "pipe")
        and hasattr(model.pipe, "prompter")
        and hasattr(model.pipe.prompter, "qwen25_cascade_t5")
        and model.pipe.prompter.qwen25_cascade_t5
    ):
        if "\nassistant\n" in text:
            text = text.split("\nassistant\n", 1)[-1].strip()
    return text


def _annotate_frame_with_label_and_prompt(
    frame, label, label_color, prompt_text, use_chinese_text=False
):
    """Add label + prompt lines to a video frame."""
    frame = cv2.putText(
        frame.copy(), label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, label_color, 2
    )
    if prompt_text:
        short_prompt = (
            prompt_text[:500] + "..." if len(prompt_text) > 500 else prompt_text
        )
        prompt_lines = [
            short_prompt[j : j + 50] for j in range(0, len(short_prompt), 50)
        ]
        for j, line in enumerate(prompt_lines):
            y_pos = 60 + j * 25
            if use_chinese_text:
                frame = put_text_on_frame(
                    frame, line, (10, y_pos), font_size=18, color=(255, 0, 0)
                )
            else:
                frame = cv2.putText(
                    frame.copy(),
                    str(line),
                    (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    1,
                )
    return frame


def build_comparison_frames(
    final_gt,
    final_gen,
    prompt_text,
    target_width,
    target_height,
    num_views=1,
    use_chinese_text=False,
    bottom_panel_fn=None,
):
    """Build GT vs Generated comparison video frames.

    Args:
        final_gt: (T, H, nW, C) numpy — ground truth video.
        final_gen: (T, H, nW, C) numpy — generated video.
        prompt_text: Display prompt string.
        target_width: Per-view target width.
        target_height: Target height.
        num_views: Number of views concatenated in width.
        use_chinese_text: Whether to use PIL-based CJK text rendering.
        bottom_panel_fn: Optional callable(frame_idx) -> BGR ndarray to append below.

    Returns:
        List of comparison frames (each is a BGR ndarray).
    """
    single_view = num_views == 1
    comparison_frames = []

    for i in range(len(final_gen)):
        # Resize GT and Gen frames
        if single_view:
            gt_frame = (
                cv2.resize(final_gt[i], (target_width, target_height))
                if final_gt is not None
                else np.zeros((target_height, target_width, 3), dtype=np.uint8)
            )
            gen_frame = cv2.resize(final_gen[i], (target_width, target_height))
        else:
            full_w = target_width * num_views
            gt_frame = (
                cv2.resize(final_gt[i], (full_w, target_height))
                if final_gt is not None
                else np.zeros((target_height, full_w, 3), dtype=np.uint8)
            )
            gen_frame = cv2.resize(final_gen[i], (full_w, target_height))

        # Annotate
        gt_frame = _annotate_frame_with_label_and_prompt(
            gt_frame,
            "GT",
            (0, 255, 0),
            prompt_text if i == 0 or True else None,
            use_chinese_text=use_chinese_text,
        )
        gen_frame = _annotate_frame_with_label_and_prompt(
            gen_frame, "Generated", (0, 0, 255), None
        )

        # Combine GT and Gen
        if single_view:
            combined = np.concatenate([gt_frame, gen_frame], axis=1)
        else:
            combined = np.concatenate([gt_frame, gen_frame], axis=0)

        # Bottom panel
        if bottom_panel_fn is not None:
            panel = bottom_panel_fn(i)
            if panel is not None:
                # Ensure width matches
                if panel.shape[1] != combined.shape[1]:
                    panel = cv2.resize(panel, (combined.shape[1], panel.shape[0]))
                combined = np.concatenate([combined, panel], axis=0)

        comparison_frames.append(combined)

    return comparison_frames


# ============================================================================
# Section 3: Inference Helper Functions
# ============================================================================


def build_inference_kwargs(model, val_data, physical_view_ids=None):
    """Build common inference keyword arguments from validation data.

    Returns:
        dict of inference kwargs (input_image, view_ids, etc.)
    """
    if physical_view_ids is None:
        physical_view_ids = PHYSICAL_VIEW_IDS

    gt_video = val_data.get("video")
    inference_kwargs = {}

    if (
        "input_image" in model.extra_inputs
        and gt_video is not None
        and len(gt_video) > 0
    ):
        inference_kwargs["input_image"] = [
            gt_video[i][0, 0] for i in range(len(gt_video))
        ]

    if "camera_names" in val_data:
        camera_names = val_data["camera_names"][0]
        used_view_keys = val_data.get("used_view_keys", None)
        if used_view_keys is not None:
            slot_indices = [int(slot[4:]) - 1 for slot in used_view_keys]
            selected_cameras = [camera_names[i] for i in slot_indices]
        else:
            selected_cameras = camera_names
        if len(selected_cameras) != len(gt_video):
            raise ValueError(
                f"camera_names length mismatch: {len(selected_cameras)} != {len(gt_video)}"
            )
        view_ids = []
        for cam_name in selected_cameras:
            if cam_name not in physical_view_ids:
                raise ValueError(
                    f"Missing camera name '{cam_name}' in physical_view_ids"
                )
            view_ids.append(physical_view_ids[cam_name])
        inference_kwargs["view_ids"] = view_ids

    return inference_kwargs


def run_pipe_inference(
    model,
    val_data,
    inference_args,
    accelerator,
    physical_view_ids=None,
    actions=None,
    agent_pos=None,
    event_level=False,
    negative_prompt=None,
):
    """Run model.pipe inference with unified parameter handling.

    Returns:
        Raw pipeline result (may be video, or tuple of (video, actions)).
    """
    pipe = model.module.pipe if hasattr(model, "module") else model.pipe
    pipe.to(accelerator.device)

    gt_video = val_data.get("video")
    prompt = val_data.get("prompt")
    if isinstance(prompt, (list, tuple)):
        prompt = prompt[0]

    inference_kwargs = build_inference_kwargs(model, val_data, physical_view_ids)

    if actions is None:
        actions = val_data.get("action")
    if agent_pos is None:
        obs = val_data.get("obs")
        if obs is not None:
            agent_pos = obs.get("agent_pos")

    neg_prompt = negative_prompt if negative_prompt is not None else _NEGATIVE_PROMPT

    # Determine frame count and resolution
    if event_level and "input_image" in inference_kwargs:
        img0 = inference_kwargs["input_image"][0]
        if isinstance(img0, torch.Tensor):
            hw = img0.shape
            if len(hw) == 3 and hw[0] == 3:
                h, w = int(hw[1]), int(hw[2])
            else:
                h, w = int(hw[0]), int(hw[1])
        else:
            h, w = img0.size[1], img0.size[0]
        num_frames = len(gt_video[0][0])
    else:
        h = inference_args.height
        w = inference_args.width
        num_frames = getattr(inference_args, "num_frames", len(gt_video[0][0]))

    res = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        num_frames=num_frames,
        height=h,
        width=w,
        num_views=len(gt_video),
        seed=inference_args.seed,
        tiled=True,
        actions=actions,
        agent_pos=agent_pos,
        cfg_scale=inference_args.cfg_scale,
        num_inference_steps=inference_args.num_inference_steps,
        **inference_kwargs,
    )
    return res


def parse_pipe_result(res_pipe):
    """Parse pipeline result into (generated_video, generated_actions).

    ``generated_actions`` may be None when the pipeline returns video only.
    """
    generated_video = res_pipe
    generated_actions = None

    if isinstance(res_pipe, tuple) and len(res_pipe) == 2:
        generated_video, generated_actions = res_pipe

    return generated_video, generated_actions


# ============================================================================
# Section 4: Action Processing Functions
# ============================================================================


def arm_dof_keys_and_dim(dof_config):
    """Extract first contiguous arm keys/dims from dof_config (stops before chassis DOFs)."""
    if not dof_config:
        return [], 0
    stop_keys = {
        "velocity_decomposed",
        "height",
        "head_actions",
        "head_rotation",
        "car_pose",
    }
    keys, dim = [], 0
    for k, v in dof_config.items():
        if k in stop_keys:
            break
        keys.append(k)
        dim += int(v)
    return keys, dim


def sixd_to_rotmat(six):
    """6D rotation (first two rows of rotation matrix) -> 3x3 rotation matrix."""
    r = np.asarray(six, dtype=np.float64).reshape(6)
    m = np.zeros((3, 3), dtype=np.float64)
    m[0, :] = r[:3]
    m[1, :] = r[3:6]
    m[2, :] = np.cross(r[:3], r[3:6])
    return m


def relative_arm20_to_abs14(ref20, arm_rel20):
    """Convert relative 20-dim arm actions to absolute 14-dim.

    Layout of ref20 / arm_rel20 (per row):
      [left_pos(3), left_rot6d(6), left_gripper(1),
       right_pos(3), right_rot6d(6), right_gripper(1)]

    Returns (T, 14): [left_xyz(3), left_euler(3), left_grip(1),
                       right_xyz(3), right_euler(3), right_grip(1)]
    """
    ref20 = np.asarray(ref20, dtype=np.float64).reshape(20)
    arm_rel20 = np.asarray(arm_rel20, dtype=np.float64)
    if arm_rel20.ndim == 1:
        arm_rel20 = arm_rel20[np.newaxis, :]
    T = arm_rel20.shape[0]

    r_ref_l = sixd_to_rotmat(ref20[3:9])
    r_ref_r = sixd_to_rotmat(ref20[13:19])

    out = np.zeros((T, 14), dtype=np.float32)
    for i in range(T):
        row = arm_rel20[i]
        # Left arm
        out[i, 0:3] = ref20[0:3] + row[0:3]
        r_abs_l = sixd_to_rotmat(row[3:9]) @ r_ref_l
        out[i, 3:6] = Rotation.from_matrix(r_abs_l).as_euler("ZYX")[::-1]
        out[i, 6] = row[9]
        # Right arm
        out[i, 7:10] = ref20[10:13] + row[10:13]
        r_abs_r = sixd_to_rotmat(row[13:19]) @ r_ref_r
        out[i, 10:13] = Rotation.from_matrix(r_abs_r).as_euler("ZYX")[::-1]
        out[i, 13] = row[19]
    return out


def build_abs14(actions_np, agent_pos_np, dof_config):
    """Build absolute 14-dim trajectories from relative actions + agent_pos.

    Returns (T, 14) float32, or None.
    """
    if actions_np is None or dof_config is None:
        return None

    arm_keys, arm_dim = arm_dof_keys_and_dim(dof_config)
    if arm_dim < 14 or not arm_keys:
        return None

    use_rel = any("relative" in k for k in arm_keys)
    actions_np = np.asarray(actions_np, dtype=np.float64)
    if actions_np.ndim == 1:
        actions_np = actions_np[np.newaxis, :]
    if actions_np.shape[1] < arm_dim:
        return None

    # Legacy absolute 14-dim
    if not use_rel and arm_dim == 14:
        return actions_np[:, :14].astype(np.float32)

    if agent_pos_np is None or not use_rel:
        return None

    agent_pos_np = np.asarray(agent_pos_np, dtype=np.float64)
    if agent_pos_np.ndim == 3:
        agent_pos_np = agent_pos_np[0]
    if agent_pos_np.ndim == 1:
        agent_pos_np = agent_pos_np[np.newaxis, :]
    ref = agent_pos_np[-1, :arm_dim]

    if arm_dim == 20 and any("6D" in k for k in arm_keys):
        return relative_arm20_to_abs14(ref, actions_np[:, :arm_dim])

    return None


# ============================================================================
# Section 5: 3D Visualization Functions
# ============================================================================


def compute_3d_view(
    vis_idx,
    num_frames,
    base_elev=20.0,
    base_azim=-160.0,
    azim_span=30.0,
    elev_span=10.0,
):
    """Smooth oscillating 3D viewpoint for animation."""
    n = max(num_frames - 1, 1)
    phase = 2 * np.pi * (vis_idx / n)
    azim = base_azim + (azim_span / 2) * np.sin(phase)
    elev = base_elev + (elev_span / 2) * np.sin(phase)
    return float(elev), float(azim)


def set_3d_limits(ax, positions, pad_frac=0.1):
    """Set uniform 3D axis limits centered on trajectory. Returns half-extent."""
    if len(positions) == 0:
        return 0.1
    arr = np.array(positions)
    p_min, p_max = arr.min(axis=0), arr.max(axis=0)
    range_size = max(float(np.max(p_max - p_min)), 0.05)
    half = range_size / 2 + range_size * pad_frac + 0.05
    cx, cy, cz = (p_min + p_max) / 2
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_zlim(cz - half, cz + half)
    return half


def draw_rotation_axes(ax, pos, euler, axis_len, colors, labels):
    """Draw prominent RGB rotation basis vectors (gripper frame) at a position."""
    try:
        rot = Rotation.from_euler("xyz", euler, degrees=False).as_matrix()
        basis = rot @ (np.eye(3) * axis_len)
        for vec, c, lb in zip(basis.T, colors, labels):
            end = pos + vec
            ax.plot(
                [pos[0], end[0]],
                [pos[1], end[1]],
                [pos[2], end[2]],
                c,
                linewidth=3,
                alpha=0.9,
            )
            ax.text(end[0], end[1], end[2], lb, color=c, fontsize=9, weight="bold")
    except (ValueError, RuntimeError):
        pass


def render_3d_trajectory_with_rotation(
    abs14, t_idx, out_w, out_h, dpi=80, title_prefix=""
):
    """Render dual-arm 3D trajectory with rotation axes, return BGR uint8.

    abs14: (T, 14) [left_xyz(3), left_euler(3), grip(1),
                     right_xyz(3), right_euler(3), grip(1)]
    """
    if abs14 is None or abs14.shape[0] == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    t_idx = int(np.clip(t_idx, 0, abs14.shape[0] - 1))
    lp = abs14[:, 0:3].astype(np.float64)
    rp = abs14[:, 7:10].astype(np.float64)

    fig_w = max(out_w / dpi, 2.0)
    fig_h = max(out_h / dpi, 2.0)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax_l = fig.add_subplot(1, 2, 1, projection="3d")
    ax_r = fig.add_subplot(1, 2, 2, projection="3d")

    elev, azim = compute_3d_view(t_idx, abs14.shape[0])

    for ax, pts, title, euler_slice in [
        (ax_l, lp, f"{title_prefix}Left Gripper 3D", slice(3, 6)),
        (ax_r, rp, f"{title_prefix}Right Gripper 3D", slice(10, 13)),
    ]:
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("X", fontsize=8)
        ax.set_ylabel("Y", fontsize=8)
        ax.set_zlabel("Z", fontsize=8)
        ax.view_init(elev=elev, azim=azim)
        set_3d_limits(ax, pts)

        # Full trajectory in light gray
        if pts.shape[0] >= 2:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                color="lightgray",
                linewidth=0.8,
                alpha=0.5,
            )
        # Trajectory up to t_idx
        seg = pts[: t_idx + 1]
        if seg.shape[0] >= 2:
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color="tab:blue", linewidth=1.5)
        # Start / end / current markers
        ax.scatter(
            [pts[0, 0]],
            [pts[0, 1]],
            [pts[0, 2]],
            color="green",
            s=40,
            marker="o",
            zorder=5,
        )
        ax.scatter(
            [pts[-1, 0]],
            [pts[-1, 1]],
            [pts[-1, 2]],
            color="red",
            s=40,
            marker="x",
            zorder=5,
        )
        ax.scatter(
            [pts[t_idx, 0]],
            [pts[t_idx, 1]],
            [pts[t_idx, 2]],
            color="orange",
            s=60,
            marker="D",
            zorder=6,
        )

    # Rotation axes
    left_half = set_3d_limits(ax_l, lp)
    right_half = set_3d_limits(ax_r, rp)
    draw_rotation_axes(
        ax_l,
        abs14[t_idx, 0:3],
        abs14[t_idx, 3:6],
        left_half * _AXIS_LEN_FRACTION,
        ["r", "g", "b"],
        ["L_X", "L_Y", "L_Z"],
    )
    draw_rotation_axes(
        ax_r,
        abs14[t_idx, 7:10],
        abs14[t_idx, 10:13],
        right_half * _AXIS_LEN_FRACTION,
        ["m", "c", "y"],
        ["R_X", "R_Y", "R_Z"],
    )

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    return cv2.resize(img, (out_w, out_h))


# ============================================================================
# Section 6: Action Metrics
# ============================================================================


def compute_action_metrics(
    pred_actions,
    gt_actions,
    normalizer_action,
    dof_config,
    dataset_names,
):
    """Compute action L1/L2 loss and per-DOF L1 losses.

    Args:
        pred_actions: tensor (B, T, D) or (T, D)
        gt_actions: tensor (B, T, D) or (T, D)
        normalizer_action: Normalizer with unnormalize_data method.
        dof_config: OrderedDict of {dof_name: dim}.

    Returns:
        dict with keys: l1, l2, per_dof (dict), pred_unnorm, gt_unnorm
    """
    pred = pred_actions.float().cpu()
    gt = gt_actions.float().cpu()

    validated_names = resolve_normalizer_dataset_names(
        dataset_names,
        normalizer_action,
        pred.shape[0],
        source="validation batch dataset_name",
    )

    pred_unnorm = normalizer_action.unnormalize_data(
        pred, dataset_names=validated_names
    )
    gt_unnorm = normalizer_action.unnormalize_data(gt, dataset_names=validated_names)

    l1 = torch.nn.functional.l1_loss(pred_unnorm, gt_unnorm).item()
    l2 = torch.nn.functional.mse_loss(pred_unnorm, gt_unnorm).item()

    per_dof = {}
    if dof_config:
        start_idx = 0
        for dof_name, dof_dim in dof_config.items():
            end_idx = start_idx + dof_dim
            dof_l1 = torch.nn.functional.l1_loss(
                (
                    pred[:, :, start_idx:end_idx]
                    if pred.dim() == 3
                    else pred[:, start_idx:end_idx]
                ),
                (
                    gt[:, :, start_idx:end_idx]
                    if gt.dim() == 3
                    else gt[:, start_idx:end_idx]
                ),
            ).item()
            per_dof[dof_name] = dof_l1
            start_idx = end_idx

    return {
        "l1": l1,
        "l2": l2,
        "per_dof": per_dof,
        "pred_unnorm": pred_unnorm,
        "gt_unnorm": gt_unnorm,
    }


def build_action_dim_names(dof_config, action_dim=14):
    """Build list of action dimension names from dof_config."""
    if dof_config:
        names = []
        for key, dim in dof_config.items():
            if dim == 1:
                names.append(key)
            else:
                for i in range(dim):
                    names.append(f"{key}_{i}")
        return names

    if action_dim == 14:
        return [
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

    return [f"Action_Dim_{i}" for i in range(action_dim)]


# ============================================================================
# Section 7: Save / Log Helpers
# ============================================================================


def save_and_log_video(
    comparison_video,
    output_path,
    global_step,
    val_idx,
    accelerator,
    wandb_run,
    wandb_key="val/video_sample",
    fps=8,
    suffix="",
    rank=None,
    max_wandb_samples=3,
):
    """Save comparison video to disk and optionally log to wandb."""
    save_root = os.path.join(output_path, "val_videos")
    os.makedirs(save_root, exist_ok=True)
    rank_str = f"_rank{rank}" if rank is not None else ""
    local_path = os.path.join(
        save_root, f"step_{global_step}_sample_{val_idx}{suffix}{rank_str}.mp4"
    )
    save_video(np.array(comparison_video), local_path, fps=fps)

    if (
        accelerator.is_main_process
        and wandb_run is not None
        and val_idx < max_wandb_samples
    ):
        wandb_video = wandb.Video(local_path, fps=fps, format="mp4")
        wandb_run.log({f"{wandb_key}_{val_idx}": wandb_video}, step=global_step)
    printf(accelerator, f"[Val] Saved validation video: {local_path}")
    return local_path


def log_action_plots(
    all_pred_actions,
    all_gt_actions,
    all_time_indices,
    action_dim_names,
    interval,
    output_path,
    global_step,
    accelerator,
    wandb_run,
    wandb_prefix="val",
    action_dim=14,
):
    """Save action comparison plots and 3D trajectory, optionally log to wandb.

    Returns:
        (mae, mse) or (None, None) if no data.
    """
    result = plot_action_comparison(
        all_pred_actions,
        all_gt_actions,
        all_time_indices,
        action_dim_names,
        interval,
        all_comb_frames=[],
        output_dir=output_path,
        global_step=global_step,
        timestamp_vis=False,
        action_dim=action_dim,
    )

    if accelerator.is_main_process and wandb_run is not None:
        detailed_path = os.path.join(
            output_path, f"action_detailed_comparison_{global_step}.png"
        )
        traj_path = os.path.join(output_path, f"action_3d_trajectory_{global_step}.png")
        if os.path.exists(detailed_path):
            wandb_run.log(
                {
                    f"{wandb_prefix}/detailed_action_comparison": wandb.Image(
                        detailed_path
                    )
                },
                step=global_step,
            )
        if os.path.exists(traj_path):
            wandb_run.log(
                {f"{wandb_prefix}/3d_trajectory": wandb.Image(traj_path)},
                step=global_step,
            )

    return result if result is not None else (None, None)


# ============================================================================
# Section 8: Action Perturbation Functions
# ============================================================================


def perturb_action_negate(action):
    """Negate all action values: action = -action.

    Args:
        action: tensor (B, T, D) or (T, D), or numpy array.
    Returns:
        Perturbed action (same type as input).
    """
    if isinstance(action, torch.Tensor):
        return -action.clone()
    return -np.array(action, copy=True)


def perturb_action_zero(action):
    """Zero out all action values: action = 0.

    Args:
        action: tensor (B, T, D) or (T, D), or numpy array.
    Returns:
        Perturbed action (same type as input).
    """
    if isinstance(action, torch.Tensor):
        return torch.zeros_like(action)
    return np.zeros_like(action)


def perturb_action_double_middle(action, start_ratio=0.3, end_ratio=0.7):
    """Double the values in the middle segment of the action sequence.

    Args:
        action: tensor (B, T, D) or (T, D), or numpy array.
        start_ratio: Start of middle segment as fraction of T.
        end_ratio: End of middle segment as fraction of T.
    Returns:
        Perturbed action (same type as input).
    """
    if isinstance(action, torch.Tensor):
        out = action.clone()
        if out.dim() == 3:
            T = out.shape[1]
            s, e = int(T * start_ratio), int(T * end_ratio)
            out[:, s:e, :] *= 2
        elif out.dim() == 2:
            T = out.shape[0]
            s, e = int(T * start_ratio), int(T * end_ratio)
            out[s:e, :] *= 2
        return out
    out = np.array(action, copy=True)
    if out.ndim == 3:
        T = out.shape[1]
        s, e = int(T * start_ratio), int(T * end_ratio)
        out[:, s:e, :] *= 2
    elif out.ndim == 2:
        T = out.shape[0]
        s, e = int(T * start_ratio), int(T * end_ratio)
        out[s:e, :] *= 2
    return out


PERTURBATION_REGISTRY = {
    "negate": perturb_action_negate,
    "zero": perturb_action_zero,
    "double_middle": perturb_action_double_middle,
}


# ============================================================================
# Section 9: Unified Validation Entry Points
# ============================================================================


def validate_and_log_unified(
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
    """Unified validate_and_log — replaces utils_val.validate_and_log."""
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

    total_l1, total_l2 = 0.0, 0.0
    total_inference_time = 0.0
    inference_times = []
    dof_l1_losses = {name: 0.0 for name in (dof_config or {}).keys()}

    with torch.no_grad():
        all_pred_actions, all_gt_actions, all_time_indices = [], [], []

        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            printf(accelerator, f"[val_idx]: {val_idx}, num_samples: {num_samples}")

            if hasattr(model, "pipe"):
                model.forward_preprocess(val_data, unit_process=False)
                prompt = val_data.get("prompt")
                if isinstance(prompt, (list, tuple)):
                    prompt = prompt[0]
                printf(accelerator, f"Built prompt: {prompt}")

                gt_video = val_data.get("video")

                tik = time.time()
                res_pipe = run_pipe_inference(
                    model,
                    val_data,
                    inference_args,
                    accelerator,
                    physical_view_ids=physical_view_ids,
                )
                tok = time.time()
                inf_time = tok - tik
                total_inference_time += inf_time
                inference_times.append(inf_time)
                printf(accelerator, f"[VAL] Inference time: {inf_time:.3f}s")

                generated_video, generated_actions = parse_pipe_result(res_pipe)

                # Action metrics
                if generated_actions is not None:
                    gt_actions = val_data.get("action")
                    if gt_actions is not None:
                        metrics = compute_action_metrics(
                            generated_actions,
                            gt_actions,
                            normalizer_action,
                            dof_config,
                            val_data.get("dataset_name"),
                        )
                        total_l1 += metrics["l1"]
                        total_l2 += metrics["l2"]
                        for name, val in metrics["per_dof"].items():
                            dof_l1_losses[name] = dof_l1_losses.get(name, 0.0) + val

                        pred_unnorm = metrics["pred_unnorm"]
                        gt_unnorm = metrics["gt_unnorm"]
                        pred_plot = first_action_sequence_for_plot(pred_unnorm)
                        gt_plot = first_action_sequence_for_plot(gt_unnorm)

                        seq_len = pred_plot.shape[0]
                        time_indices = list(
                            range(
                                val_idx * (interval - 1),
                                val_idx * (interval - 1) + seq_len,
                            )
                        )
                        all_pred_actions.append(pred_plot.numpy())
                        all_gt_actions.append(gt_plot.numpy())
                        all_time_indices.append(time_indices)

                        printf(
                            accelerator,
                            f"[VAL] action_l1: {metrics['l1']:.6f}, l2: {metrics['l2']:.6f}",
                        )

                # Video comparison
                final_gen = generated_views_to_numpy(generated_video)
                final_gt = gt_views_to_numpy(gt_video)

                prompt_text = _extract_display_prompt(prompt, model)
                num_views = len(gt_video) if gt_video is not None else 1
                comp_frames = build_comparison_frames(
                    final_gt,
                    final_gen,
                    prompt_text,
                    inference_args.width,
                    inference_args.height,
                    num_views=num_views,
                    use_chinese_text=True,
                )

                save_and_log_video(
                    comp_frames,
                    output_path,
                    global_step,
                    val_idx,
                    accelerator,
                    wandb_run,
                    wandb_key="val/video_sample",
                )

            if val_pbar is not None:
                val_pbar.update(1)

        # Action plots
        action_dim = all_pred_actions[0].shape[-1] if all_pred_actions else 14
        dim_names = build_action_dim_names(dof_config, action_dim)
        log_action_plots(
            all_pred_actions,
            all_gt_actions,
            all_time_indices,
            dim_names,
            interval,
            os.path.join(output_path, "val_eval"),
            global_step,
            accelerator,
            wandb_run,
            wandb_prefix="val",
            action_dim=action_dim,
        )

    if val_pbar is not None:
        val_pbar.close()

    # Log aggregate metrics
    if num_samples > 0 and wandb_run is not None:
        step_log = {
            "val_val/action_l1_loss": total_l1 / num_samples,
            "val_val/action_l2_loss": total_l2 / num_samples,
            "val_val/num_samples": num_samples,
        }
        for name in dof_l1_losses:
            step_log[f"val_val/{name}"] = dof_l1_losses[name] / num_samples
        wandb_run.log(step_log, step=global_step)
        printf(
            accelerator,
            f"Validation done: L1={total_l1/num_samples:.6f}, L2={total_l2/num_samples:.6f}",
        )

    reset_scheduler(model)


def validate_and_log_openloop_unified(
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
    """Unified openloop validation — replaces utils_openloop.validate_and_log_openloop."""
    model.eval()
    physical_view_ids = getattr(inference_args, "physical_view_ids", None)
    if physical_view_ids is None:
        physical_view_ids = PHYSICAL_VIEW_IDS

    if accelerator.is_main_process:
        printf(
            accelerator, f"\n=== Running openloop validation (step {global_step}) ==="
        )

    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Openloop Validation",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    total_l1, total_l2 = 0.0, 0.0
    total_inference_time = 0.0
    inference_times = []
    dof_l1_losses = {name: 0.0 for name in (dof_config or {}).keys()}
    num_eval_samples = 0

    with torch.no_grad():
        all_pred_actions, all_gt_actions, all_time_indices = [], [], []

        for ind in range(len(dataset_val_openloop) // interval + 1):
            val_idx = ind * (interval - 1)
            val_data = dataset_val_openloop[val_idx]

            if hasattr(model, "pipe"):
                model.forward_preprocess(val_data, unit_process=False)
                prompt = val_data.get("prompt")
                printf(
                    accelerator,
                    f"[openloop] ind: {ind}, val_idx: {val_idx}, prompt: {prompt}",
                )

                gt_video = val_data.get("video")

                tik = time.time()
                res_pipe = run_pipe_inference(
                    model,
                    val_data,
                    inference_args,
                    accelerator,
                    physical_view_ids=physical_view_ids,
                )
                tok = time.time()
                inf_time = tok - tik
                total_inference_time += inf_time
                inference_times.append(inf_time)
                printf(accelerator, f"[Openloop] Inference time: {inf_time:.3f}s")

                generated_video, generated_actions = parse_pipe_result(res_pipe)

                # Action metrics
                if generated_actions is not None:
                    gt_actions = val_data.get("action")
                    if gt_actions is not None:
                        metrics = compute_action_metrics(
                            generated_actions,
                            gt_actions,
                            normalizer_action,
                            dof_config,
                            val_data.get("dataset_name"),
                        )
                        total_l1 += metrics["l1"]
                        total_l2 += metrics["l2"]
                        num_eval_samples += 1
                        for name, val in metrics["per_dof"].items():
                            dof_l1_losses[name] = dof_l1_losses.get(name, 0.0) + val

                        pred_unnorm = metrics["pred_unnorm"]
                        gt_unnorm = metrics["gt_unnorm"]
                        pred_plot = first_action_sequence_for_plot(pred_unnorm)
                        gt_plot = first_action_sequence_for_plot(gt_unnorm)

                        seq_len = pred_plot.shape[0]
                        time_indices = list(range(val_idx, val_idx + seq_len))
                        all_pred_actions.append(pred_plot.numpy())
                        all_gt_actions.append(gt_plot.numpy())
                        all_time_indices.append(time_indices)

                # Video comparison
                final_gen = generated_views_to_numpy(generated_video)
                final_gt = gt_views_to_numpy(gt_video)

                prompt_text = _extract_display_prompt(prompt, model)
                num_views = len(gt_video) if gt_video is not None else 1
                comp_frames = build_comparison_frames(
                    final_gt,
                    final_gen,
                    prompt_text,
                    inference_args.width,
                    inference_args.height,
                    num_views=num_views,
                    use_chinese_text=True,
                )

                save_and_log_video(
                    comp_frames,
                    output_path,
                    global_step,
                    val_idx,
                    accelerator,
                    wandb_run,
                    wandb_key="val_openloop/video_sample",
                    suffix="_ol",
                )

            if val_pbar is not None:
                val_pbar.update(1)

        # Action plots
        action_dim = all_pred_actions[0].shape[-1] if all_pred_actions else 14
        dim_names = build_action_dim_names(dof_config, action_dim)
        mae, mse = log_action_plots(
            all_pred_actions,
            all_gt_actions,
            all_time_indices,
            dim_names,
            interval,
            os.path.join(output_path, "openloop_eval"),
            global_step,
            accelerator,
            wandb_run,
            wandb_prefix="val_openloop",
            action_dim=action_dim,
        )

    if val_pbar is not None:
        val_pbar.close()

    # Log aggregate metrics
    if num_eval_samples > 0 and wandb_run is not None:
        avg_inf = total_inference_time / max(num_eval_samples, 1)
        step_log = {
            "val_openloop/action_l1_loss": total_l1 / num_eval_samples,
            "val_openloop/action_l2_loss": total_l2 / num_eval_samples,
            "val_openloop/mae": mae if mae is not None else 0.0,
            "val_openloop/mse": mse if mse is not None else 0.0,
            "val_openloop/num_samples": num_samples,
            "val_openloop/inference_time_avg": avg_inf,
            "val_openloop/inference_time_min": (
                min(inference_times) if inference_times else 0.0
            ),
            "val_openloop/inference_time_max": (
                max(inference_times) if inference_times else 0.0
            ),
        }
        for name in dof_l1_losses:
            step_log[f"val_openloop_l1/{name}"] = dof_l1_losses[name] / num_eval_samples
        wandb_run.log(step_log, step=global_step)

    reset_scheduler(model)


def validate_video_unified(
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
    """Unified video-only validation — replaces utils_val.validate_video."""
    model.eval()
    physical_view_ids = getattr(inference_args, "physical_view_ids", None)
    if physical_view_ids is None:
        physical_view_ids = PHYSICAL_VIEW_IDS

    if accelerator.is_main_process:
        printf(accelerator, f"\n=== Running video validation (step {global_step}) ===")

    rank = accelerator.process_index
    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Video Validation",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    with torch.no_grad():
        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            printf(accelerator, f"[val_idx]: {val_idx}, num_samples: {num_samples}")

            if hasattr(model, "pipe"):
                model.forward_preprocess(val_data, unit_process=False)
                prompt = val_data.get("prompt")
                if isinstance(prompt, (list, tuple)):
                    prompt = prompt[0]

                gt_video = val_data.get("video")

                res_pipe = run_pipe_inference(
                    model,
                    val_data,
                    inference_args,
                    accelerator,
                    physical_view_ids=physical_view_ids,
                    event_level=event_level,
                )
                generated_video = res_pipe  # video-only mode: result is just the video

                final_gen = generated_views_to_numpy(generated_video)
                final_gt = gt_views_to_numpy(gt_video)

                if event_level and "input_image" in build_inference_kwargs(
                    model, val_data
                ):
                    img0 = gt_video[0][0, 0] if gt_video else None
                    if img0 is not None:
                        if isinstance(img0, torch.Tensor):
                            hw = img0.shape
                            tw = (
                                int(hw[2])
                                if len(hw) == 3 and hw[0] == 3
                                else int(hw[1])
                            )
                            th = (
                                int(hw[1])
                                if len(hw) == 3 and hw[0] == 3
                                else int(hw[0])
                            )
                        else:
                            tw, th = img0.size[0], img0.size[1]
                    else:
                        tw, th = inference_args.width, inference_args.height
                else:
                    tw, th = inference_args.width, inference_args.height

                prompt_text = _extract_display_prompt(prompt, model)
                num_views = len(gt_video) if gt_video is not None else 1
                comp_frames = build_comparison_frames(
                    final_gt,
                    final_gen,
                    prompt_text,
                    tw,
                    th,
                    num_views=num_views,
                )

                save_and_log_video(
                    comp_frames,
                    output_path,
                    global_step,
                    val_idx,
                    accelerator,
                    wandb_run,
                    wandb_key="val_video/video_sample",
                    rank=rank,
                )

            if val_pbar is not None:
                val_pbar.update(1)

    if val_pbar is not None:
        val_pbar.close()

    reset_scheduler(model)


def validate_action_unified(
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
    dof_config=None,
    agent_pos_config=None,
):
    """Unified action validation with 3D trajectory visualization.

    Replaces utils_validate_action.validate_action.
    """
    model.eval()

    if accelerator.is_main_process:
        printf(accelerator, f"\n=== Running action validation (step {global_step}) ===")

    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Validation (action 3D)",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    with torch.no_grad():
        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            val_data = take_first_batch_item(val_data)
            printf(accelerator, f"[val_idx]: {val_idx}, num_samples: {num_samples}")

            pipe = (
                model.module.pipe
                if hasattr(model, "module")
                else (model.pipe if hasattr(model, "pipe") else None)
            )
            if pipe is None:
                printf(accelerator, "Model has no 'pipe', skipping.")
                continue

            model.forward_preprocess(val_data, unit_process=False)
            prompt = val_data.get("prompt")
            gt_video = val_data.get("video")
            actions = val_data.get("action")

            res_pipe = run_pipe_inference(
                model,
                val_data,
                inference_args,
                accelerator,
                actions=actions,
            )
            generated_video = res_pipe

            final_gen = generated_views_to_numpy(generated_video)
            final_gt = gt_views_to_numpy(gt_video)

            base_w = inference_args.width
            base_h = inference_args.height
            num_views = len(gt_video) if gt_video is not None else len(generated_video)
            single_view = num_views == 1
            video_row_width = base_w * (2 if single_view else num_views)

            # Build abs14 for 3D trajectory
            actions_np = tensor_to_numpy_float(actions)
            agent_pos_np = None
            obs = val_data.get("obs")
            if obs is not None and obs.get("agent_pos") is not None:
                agent_pos_np = tensor_to_numpy_float(obs["agent_pos"])
            abs14 = build_abs14(actions_np, agent_pos_np, dof_config)

            if abs14 is not None:
                printf(accelerator, f"[Val-Action] abs14 shape={abs14.shape}")
            else:
                printf(accelerator, "[Val-Action] abs14 is None")

            # Compute action panel size
            action_panel_h = max(64, base_h)
            num_frames = len(final_gen)
            t_act = abs14.shape[0] if abs14 is not None else 0

            def _bottom_panel(frame_idx):
                if abs14 is None or t_act == 0:
                    return None
                act_t = min((frame_idx * t_act) // max(num_frames, 1), t_act - 1)
                return render_3d_trajectory_with_rotation(
                    abs14, act_t, video_row_width, action_panel_h
                )

            prompt_text = _extract_display_prompt(prompt, model)
            comp_frames = build_comparison_frames(
                final_gt,
                final_gen,
                prompt_text,
                base_w,
                base_h,
                num_views=num_views,
                bottom_panel_fn=_bottom_panel,
            )

            if accelerator.is_main_process:
                save_root = os.path.join(
                    output_path, "val_action", f"rank_{accelerator.process_index}"
                )
                os.makedirs(save_root, exist_ok=True)
                local_path = os.path.join(
                    save_root, f"step_{global_step}_sample_{val_idx}.mp4"
                )
                save_video(np.array(comp_frames), local_path, fps=_VAL_VIDEO_FPS)
                if wandb_run is not None and val_idx < 3:
                    wandb_run.log(
                        {
                            f"val_action/video_sample_{val_idx}": wandb.Video(
                                local_path, fps=_VAL_VIDEO_FPS, format="mp4"
                            )
                        },
                        step=global_step,
                    )
                printf(accelerator, f"[Val-Action] Saved: {local_path}")

            if accelerator.is_main_process and val_pbar is not None:
                val_pbar.update(1)

    if val_pbar is not None:
        val_pbar.close()

    reset_scheduler(model)


# ============================================================================
# Section 10: Perturbation Validation
# ============================================================================


def validate_action_with_perturbation(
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
    dof_config=None,
    agent_pos_config=None,
    perturbation_types=None,
):
    """Validate action conditioning by comparing normal vs perturbed action generation.

    For each sample:
      1. Generate video with original (GT) action
      2. For each perturbation type, generate video with perturbed action
      3. Compose a single video showing all results side by side with 3D trajectories

    Layout (single view, 3 perturbation types):
      Row 0: [GT video (H,W)] [Normal gen (H,W)] [Perturbed gen (H,W)]   -> (H, 3W)
      Row 1: [GT action 3D traj (H',W')] [Perturbed action 3D traj (H',W')]  -> (H', 2W')
      ... (one row per perturbation type)

    Layout (multi-view, n views):
      Row 0: GT video (H, nW)
      Row 1: Normal gen (H, nW)
      Row 2: Perturbed gen (H, nW)
      Row 3: [GT traj] [Perturbed traj]
      ...
    """
    if perturbation_types is None:
        perturbation_types = list(PERTURBATION_REGISTRY.keys())

    model.eval()

    if accelerator.is_main_process:
        printf(
            accelerator,
            f"\n=== Running perturbation validation (step {global_step}) ===",
        )
        printf(accelerator, f"  Perturbation types: {perturbation_types}")

    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Perturbation Validation",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    with torch.no_grad():
        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            val_data = take_first_batch_item(val_data)
            printf(accelerator, f"[perturb val_idx]: {val_idx}")

            pipe = (
                model.module.pipe
                if hasattr(model, "module")
                else (model.pipe if hasattr(model, "pipe") else None)
            )
            if pipe is None:
                continue

            model.forward_preprocess(val_data, unit_process=False)
            prompt = val_data.get("prompt")
            gt_video = val_data.get("video")
            actions = val_data.get("action")

            base_w = inference_args.width
            base_h = inference_args.height
            num_views = len(gt_video) if gt_video is not None else 1
            single_view = num_views == 1

            # ---- Step 1: Generate with normal action ----
            printf(accelerator, "  [1/N] Generating with normal action...")
            res_normal = run_pipe_inference(
                model,
                val_data,
                inference_args,
                accelerator,
                actions=actions,
            )
            gen_normal = generated_views_to_numpy(res_normal)

            # ---- Step 2: Generate with each perturbation ----
            perturbed_results = []  # list of (name, gen_video_np, perturbed_actions)
            for p_name in perturbation_types:
                p_fn = PERTURBATION_REGISTRY.get(p_name)
                if p_fn is None:
                    printf(accelerator, f"  Unknown perturbation: {p_name}, skipping.")
                    continue
                printf(accelerator, f"  Generating with perturbation '{p_name}'...")
                p_actions = p_fn(actions)

                # Need to re-preprocess since pipe may have internal state
                model.forward_preprocess(val_data, unit_process=False)
                res_perturbed = run_pipe_inference(
                    model,
                    val_data,
                    inference_args,
                    accelerator,
                    actions=p_actions,
                )
                gen_perturbed = generated_views_to_numpy(res_perturbed)
                perturbed_results.append((p_name, gen_perturbed, p_actions))

            # ---- Step 3: Build GT video ----
            final_gt = gt_views_to_numpy(gt_video)

            # ---- Step 4: Build abs14 trajectories ----
            actions_np = tensor_to_numpy_float(actions)
            agent_pos_np = None
            obs = val_data.get("obs")
            if obs is not None and obs.get("agent_pos") is not None:
                agent_pos_np = tensor_to_numpy_float(obs["agent_pos"])
            abs14_gt = build_abs14(actions_np, agent_pos_np, dof_config)

            # ---- Step 5: Compose final video ----
            num_frames = len(gen_normal)

            # Auto-compute panel sizes
            total_video_w = base_w * 3 if single_view else base_w * num_views
            # For trajectory panels: W' = total_video_w // 2, so 2W' = total_video_w
            traj_panel_w = total_video_w // 2
            # H' ~ aspect ratio of 3D panel (width:height ~ 2:1 is reasonable)
            traj_panel_h = max(int(traj_panel_w * 0.5), 120)

            comparison_frames = []
            t_act = abs14_gt.shape[0] if abs14_gt is not None else 0

            for fi in range(num_frames):
                act_t = (
                    min((fi * t_act) // max(num_frames, 1), t_act - 1)
                    if t_act > 0
                    else 0
                )

                if single_view:
                    # Top row: [GT | Normal | first_perturbed] -> (H, 3W)
                    gt_frame = (
                        cv2.resize(final_gt[fi], (base_w, base_h))
                        if final_gt is not None
                        else np.zeros((base_h, base_w, 3), dtype=np.uint8)
                    )
                    normal_frame = cv2.resize(gen_normal[fi], (base_w, base_h))

                    gt_frame = cv2.putText(
                        gt_frame.copy(),
                        "GT",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                    normal_frame = cv2.putText(
                        normal_frame.copy(),
                        "Normal Gen",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    # Add prompt on GT frame
                    prompt_text = _extract_display_prompt(prompt, model)
                    if fi == 0 and prompt_text:
                        short = (
                            prompt_text[:200] + "..."
                            if len(prompt_text) > 200
                            else prompt_text
                        )
                        lines = [short[j : j + 30] for j in range(0, len(short), 30)]
                        for j, line in enumerate(lines[:3]):
                            gt_frame = cv2.putText(
                                gt_frame.copy(),
                                str(line),
                                (10, 55 + j * 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (255, 0, 0),
                                1,
                            )

                    # For single-view with multiple perturbations, we show one
                    # perturbation per composite frame row. Use first perturbation
                    # in the top video row; others get trajectory-only rows below.
                    if perturbed_results:
                        first_p_name, first_p_gen, _ = perturbed_results[0]
                        first_p_frame = cv2.resize(first_p_gen[fi], (base_w, base_h))
                        first_p_frame = cv2.putText(
                            first_p_frame.copy(),
                            f"Perturbed ({first_p_name})",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 0, 255),
                            2,
                        )
                    else:
                        first_p_frame = np.zeros((base_h, base_w, 3), dtype=np.uint8)

                    top_row = np.concatenate(
                        [gt_frame, normal_frame, first_p_frame], axis=1
                    )
                    frame = top_row

                else:
                    # Multi-view: stack GT / Normal / first_perturbed vertically
                    full_w = base_w * num_views
                    gt_frame = (
                        cv2.resize(final_gt[fi], (full_w, base_h))
                        if final_gt is not None
                        else np.zeros((base_h, full_w, 3), dtype=np.uint8)
                    )
                    normal_frame = cv2.resize(gen_normal[fi], (full_w, base_h))

                    gt_frame = cv2.putText(
                        gt_frame.copy(),
                        "GT",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                    normal_frame = cv2.putText(
                        normal_frame.copy(),
                        "Normal Gen",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )

                    rows = [gt_frame, normal_frame]
                    if perturbed_results:
                        first_p_name, first_p_gen, _ = perturbed_results[0]
                        first_p_frame = cv2.resize(first_p_gen[fi], (full_w, base_h))
                        first_p_frame = cv2.putText(
                            first_p_frame.copy(),
                            f"Perturbed ({first_p_name})",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 0, 255),
                            2,
                        )
                        rows.append(first_p_frame)
                    frame = np.concatenate(rows, axis=0)

                # ---- Trajectory panels for each perturbation ----
                for p_name, _, p_actions in perturbed_results:
                    p_actions_np = tensor_to_numpy_float(p_actions)
                    abs14_p = build_abs14(p_actions_np, agent_pos_np, dof_config)

                    # Render GT trajectory panel
                    if abs14_gt is not None and t_act > 0:
                        gt_traj_panel = render_3d_trajectory_with_rotation(
                            abs14_gt,
                            act_t,
                            traj_panel_w,
                            traj_panel_h,
                            title_prefix="GT ",
                        )
                    else:
                        gt_traj_panel = np.zeros(
                            (traj_panel_h, traj_panel_w, 3), dtype=np.uint8
                        )

                    # Render perturbed trajectory panel
                    if abs14_p is not None and abs14_p.shape[0] > 0:
                        p_act_t = min(act_t, abs14_p.shape[0] - 1)
                        p_traj_panel = render_3d_trajectory_with_rotation(
                            abs14_p,
                            p_act_t,
                            traj_panel_w,
                            traj_panel_h,
                            title_prefix=f"{p_name} ",
                        )
                    else:
                        p_traj_panel = np.zeros(
                            (traj_panel_h, traj_panel_w, 3), dtype=np.uint8
                        )

                    # Combine: [GT traj | Perturbed traj] -> (H', 2W')
                    traj_row = np.concatenate([gt_traj_panel, p_traj_panel], axis=1)

                    # Add perturbation name label
                    traj_row = cv2.putText(
                        traj_row.copy(),
                        f"Action: {p_name}",
                        (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        1,
                    )

                    # Ensure width matches top part
                    if traj_row.shape[1] != frame.shape[1]:
                        traj_row = cv2.resize(traj_row, (frame.shape[1], traj_panel_h))

                    frame = np.concatenate([frame, traj_row], axis=0)

                comparison_frames.append(frame)

            # ---- Save ----
            if accelerator.is_main_process:
                save_root = os.path.join(
                    output_path, "val_perturbation", f"rank_{accelerator.process_index}"
                )
                os.makedirs(save_root, exist_ok=True)
                p_names_str = "_".join(perturbation_types[:3])
                local_path = os.path.join(
                    save_root, f"step_{global_step}_sample_{val_idx}_{p_names_str}.mp4"
                )
                save_video(np.array(comparison_frames), local_path, fps=_VAL_VIDEO_FPS)
                if wandb_run is not None and val_idx < 3:
                    wandb_run.log(
                        {
                            f"val_perturbation/video_{val_idx}": wandb.Video(
                                local_path, fps=_VAL_VIDEO_FPS, format="mp4"
                            )
                        },
                        step=global_step,
                    )
                printf(accelerator, f"[Val-Perturbation] Saved: {local_path}")

            if val_pbar is not None:
                val_pbar.update(1)

    if val_pbar is not None:
        val_pbar.close()

    reset_scheduler(model)
