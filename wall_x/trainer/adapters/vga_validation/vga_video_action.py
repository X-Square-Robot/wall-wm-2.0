"""Video + action validation for action conditioned world model training."""

import io
import os
from types import SimpleNamespace

import torch
import numpy as np
import cv2
import wandb
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from wall_x.utils.io import save_video
from wall_x.utils.constant import PHYSICAL_VIEW_IDS
from wall_x.trainer.adapters.vga_validation.fsdp_safe_call import (
    maybe_move_pipe_to_device,
    run_pipe_inference,
)


def _printf(accelerator, *args, **kwargs):
    """Defer import so `vga_val` can re-export `validate_video_action` without cycles."""
    from wall_x.trainer.adapters.vga_validation import vga_val as _uv

    _uv.printf(accelerator, *args, **kwargs)


# Video is typically 10 FPS; policy / flow actions are often 20 Hz (2 steps per frame).
_VAL_VIDEO_FPS = 10


def _take_first_batch_item_for_validation(data):
    """
    Collated val batches may have batch_size > 1. Validation inference and viz
    always use only index 0 (single-sample batch), independent of train batch size.
    """
    if data is None:
        return None
    if isinstance(data, torch.Tensor):
        if data.shape[0] > 1:
            return data[0:1].contiguous()
        return data
    if isinstance(data, np.ndarray):
        if data.ndim >= 1 and data.shape[0] > 1:
            return np.ascontiguousarray(data[0:1])
        return data
    if isinstance(data, dict):
        return {k: _take_first_batch_item_for_validation(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return type(data)()
        # Collate: list of length B for str / int / float / bool (per-sample scalars)
        if len(data) > 1 and all(isinstance(x, str) for x in data):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        if len(data) > 1 and all(isinstance(x, bool) for x in data):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        if len(data) > 1 and all(isinstance(x, int) for x in data):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        if len(data) > 1 and all(isinstance(x, float) for x in data):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        # Collate: one dict / inner list per sample (e.g. camera_names, message)
        if len(data) > 1 and all(isinstance(x, dict) for x in data):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        if len(data) > 1 and all(isinstance(x, list) for x in data):
            out = [data[0]]
            return type(data)(out) if isinstance(data, tuple) else out
        # Parallel structure: e.g. one tensor per view
        mapped = [_take_first_batch_item_for_validation(x) for x in data]
        return type(data)(mapped) if isinstance(data, tuple) else mapped
    return data


def _prompt_as_str(prompt):
    """
    Collated batches often pass prompt as a one-element list [str].
    Slicing a list in the overlay path yields sub-lists, which cv2.putText rejects.
    """
    if prompt is None:
        return ""
    if isinstance(prompt, (list, tuple)):
        if len(prompt) == 0:
            return ""
        prompt = prompt[0]
    if isinstance(prompt, bytes):
        return prompt.decode("utf-8", errors="replace")
    if hasattr(prompt, "item") and getattr(prompt, "shape", None) == ():
        try:
            return str(prompt.item())
        except Exception:
            pass
    return str(prompt)


def _tensor_to_numpy_float(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    else:
        x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    return x


def _arm_dof_keys_and_dim(dof_config):
    """First contiguous arm keys in dof_config (stops before base / chassis DOFs)."""
    if not dof_config:
        return [], 0
    stop_keys = {
        "velocity_decomposed",
        "height",
        "head_actions",
        "head_rotation",
        "car_pose",
    }
    keys = []
    dim = 0
    for k, v in dof_config.items():
        if k in stop_keys:
            break
        keys.append(k)
        dim += int(v)
    return keys, dim


def _make_data_config_stub(dof_config):
    use_6d = any("6D" in k for k in (dof_config or {}))
    return SimpleNamespace(use_6D_rotation=use_6d, one_by_one_relative=False)


def _sixd_to_rotmat_np(six):
    """6D rotation (two columns) -> 3x3 rotation matrix (same construction as data_utils.convert_6D_to_euler)."""
    r = np.asarray(six, dtype=np.float64).reshape(6)
    m = np.zeros((3, 3), dtype=np.float64)
    m[:, 0] = r[:3]
    m[:, 1] = r[3:6]
    m[:, 2] = np.cross(m[:, 0], m[:, 1])
    return m


def _wallx_relative_arm20_to_abs14(ref20, arm_rel20):
    """
    Invert wallx_processor stacking deltas (see wallx_processor ~1138–1154):

    - Cartesian ``*_relative``: ``delta = abs_future - obs[-1]``  -> ``abs = ref + delta``
    - Rotation ``*_rotation_*_relative``: ``R_rel = R_abs @ R_ref.T`` (``compute_delta_from_state_and_abs_rot``)
      -> ``R_abs = R_rel @ R_ref``
    - ``*_gripper`` keys without ``relative``: stored **absolute** in the chunk.

    ``ref20`` / rows of ``arm_rel20`` follow the first 20 dims of ``dof_config`` (arm only).
    """
    ref20 = np.asarray(ref20, dtype=np.float64).reshape(20)
    arm_rel20 = np.asarray(arm_rel20, dtype=np.float64)
    if arm_rel20.ndim == 1:
        arm_rel20 = arm_rel20[np.newaxis, :]
    t = arm_rel20.shape[0]
    r_ref_l = _sixd_to_rotmat_np(ref20[3:9])
    r_ref_r = _sixd_to_rotmat_np(ref20[13:19])
    out = np.zeros((t, 14), dtype=np.float32)
    for i in range(t):
        row = arm_rel20[i]
        out[i, 0:3] = ref20[0:3] + row[0:3]
        r_dl = _sixd_to_rotmat_np(row[3:9])
        r_abs_l = r_dl @ r_ref_l
        out[i, 3:6] = Rotation.from_matrix(r_abs_l).as_euler("xyz")
        out[i, 6] = row[9]
        out[i, 7:10] = ref20[10:13] + row[10:13]
        r_dr = _sixd_to_rotmat_np(row[13:19])
        r_abs_r = r_dr @ r_ref_r
        out[i, 10:13] = Rotation.from_matrix(r_abs_r).as_euler("xyz")
        out[i, 13] = row[19]
    return out


def _print_action_vis_diagnostics(
    accelerator,
    val_idx,
    global_step,
    actions_vis_np,
    agent_pos_np,
    abs14,
    arm_dim,
    arm_keys,
    reason_no_abs,
):
    """One-shot stats for data vs viz (main process, first sample only)."""
    if not accelerator.is_main_process:
        return
    print(
        f"\n[Val-Action][debug] step={global_step} sample={val_idx} "
        f"arm_keys_dim={arm_dim} keys={arm_keys}"
    )
    if actions_vis_np is not None:
        a = np.asarray(actions_vis_np, dtype=np.float64)
        if a.ndim >= 2 and a.shape[1] >= 3:
            left_xyz = a[:, :3]
            dpos = np.diff(left_xyz, axis=0)
            t_warn = (
                " [WARN: T<2, batch may still be (B,T,D) — check squeeze]"
                if a.shape[0] < 2
                else ""
            )
            print(
                f"  actions (batch, viz — no normalizer) shape={a.shape} "
                f"left_xyz std={left_xyz.std(axis=0)} "
                f"| step-to-step L2 mean={np.linalg.norm(dpos, axis=1).mean() if len(dpos) else 0:.6f} "
                f"max={np.linalg.norm(dpos, axis=1).max() if len(dpos) else 0:.6f}"
                f"{t_warn}"
            )
    if agent_pos_np is not None:
        p = np.asarray(agent_pos_np, dtype=np.float64)
        if p.ndim == 3:
            p = p[0]
        if p.ndim == 2 and p.shape[1] >= 3:
            ap_warn = (
                " [WARN: T_obs=1, time std is 0 by definition]"
                if p.shape[0] < 2
                else ""
            )
            print(
                f"  agent_pos shape={p.shape} last_row left_xyz={p[-1, :3]} "
                f"std(first3, time)={p[:, :3].std(axis=0)}{ap_warn}"
            )
    if abs14 is not None:
        lp = abs14[:, 0:3]
        d = np.diff(lp, axis=0)
        # NumPy 2.0: ndarray.ptp removed; use np.ptp
        ptp_xyz = np.ptp(lp, axis=0) if lp.shape[0] else np.zeros(3)
        print(
            f"  abs14 (viz) left_xyz ptp={ptp_xyz} "
            f"step L2 mean={np.linalg.norm(d, axis=1).mean() if len(d) else 0:.6f}"
        )
    else:
        print(f"  abs14 is None -> {reason_no_abs}")


def _absolute_arm_trajectory_for_vis(
    actions_np,
    agent_pos_np,
    dof_config,
    one_by_one_relative=False,
):
    """
    Build absolute end-effector trajectories in world frame for visualization.

    In Wall-X data the relative action is **inconsistent** with ``relative_pose_to_absolute_pose``
    (SE(3) chaining): the processor uses ``abs_future - obs[-1]`` and ``R_rel = R_abs @ R_ref.T``
    (see ``wallx_processor``). Here we reconstruct to 14-dim (xyz+euler+gripper) per that convention.

    Returns (T, 14) float32, or None.
    """
    del one_by_one_relative  # wallx: each step in the window is relative to the same obs[-1]; no chaining flag

    if actions_np is None or dof_config is None:
        return None

    if hasattr(actions_np, "detach"):
        actions_np = _tensor_to_numpy_float(actions_np)
    if agent_pos_np is not None and hasattr(agent_pos_np, "detach"):
        agent_pos_np = _tensor_to_numpy_float(agent_pos_np)

    arm_keys, arm_dim = _arm_dof_keys_and_dim(dof_config)
    if arm_dim < 14 or not arm_keys:
        return None

    actions_np = np.asarray(actions_np, dtype=np.float64)
    if actions_np.ndim == 1:
        actions_np = actions_np[np.newaxis, :]
    if actions_np.shape[1] < arm_dim:
        return None

    arm_rel = np.asarray(actions_np[:, :arm_dim], dtype=np.float64)
    use_rel = any("relative" in k for k in arm_keys)

    # Legacy: already absolute 14-dim (euler) layout
    if not use_rel and arm_dim == 14:
        return actions_np[:, :14].astype(np.float32)

    if agent_pos_np is None or not use_rel:
        return None

    agent_pos_np = np.asarray(agent_pos_np, dtype=np.float64)
    if agent_pos_np.ndim == 3:
        agent_pos_np = agent_pos_np[0]
    if agent_pos_np.ndim == 1:
        agent_pos_np = agent_pos_np[np.newaxis, :]
    ref = np.asarray(agent_pos_np[-1, :arm_dim], dtype=np.float64)

    dc = _make_data_config_stub(dof_config)

    # 20-dim dual-arm + 6D: inverse transform matching wallx_processor
    if arm_dim == 20 and dc.use_6D_rotation:
        return _wallx_relative_arm20_to_abs14(ref, arm_rel)

    # Other layouts can be added here; the old SE(3) chaining is incompatible with current data and was removed
    return None


def _render_dual_ee_3d_panel_bgr(abs14, t_idx, out_w, out_h, dpi=100):
    """
    Render left/right EE position trajectories in 3D (matplotlib), return BGR uint8.
    abs14: (T, 14); t_idx: current time index into abs14.
    """
    if abs14 is None or abs14.shape[0] == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    t_idx = int(np.clip(t_idx, 0, abs14.shape[0] - 1))
    left = abs14[:, :7]
    right = abs14[:, 7:14]
    lp = left[:, :3].astype(np.float64)
    rp = right[:, :3].astype(np.float64)

    def _limits(pts):
        if pts.size == 0:
            return -0.3, 0.3, -0.3, 0.3, -0.3, 0.3
        pmin = pts.min(axis=0)
        pmax = pts.max(axis=0)
        span = np.maximum(pmax - pmin, 0.05)
        c = (pmin + pmax) / 2
        half = span.max() / 2 + 0.05
        return (
            c[0] - half,
            c[0] + half,
            c[1] - half,
            c[1] + half,
            c[2] - half,
            c[2] + half,
        )

    lim_l = _limits(lp)
    lim_r = _limits(rp)

    fig_w = max(out_w / dpi, 1.0)
    fig_h = max(out_h / dpi, 1.0)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax_l = fig.add_subplot(1, 2, 1, projection="3d")
    ax_r = fig.add_subplot(1, 2, 2, projection="3d")

    for ax, pts, lim, title in (
        (ax_l, lp, lim_l, "Left EE (world)"),
        (ax_r, rp, lim_r, "Right EE (world)"),
    ):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_zlim(lim[4], lim[5])
        seg = pts[: t_idx + 1]
        if seg.shape[0] >= 2:
            ax.plot(
                seg[:, 0],
                seg[:, 1],
                seg[:, 2],
                color="tab:blue",
                linewidth=1.5,
            )
        ax.scatter(
            [pts[t_idx, 0]],
            [pts[t_idx, 1]],
            [pts[t_idx, 2]],
            color="red",
            s=25,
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


def _build_action_strip_from_sequence(
    actions,
    h,
    base_width,
    left_slice=(0, 7),
    right_slice=(7, 14),
    normalize=True,
    layout="3_segments",
):
    """
    Build an action strip image for the whole sequence.

    Args:
        actions: (T, D) tensor/ndarray.
        h: output strip height.
        base_width: per-hand region width W (not total width).
        left_slice, right_slice: dim ranges for left/right hand.
        layout:
            - "3_segments": [left | padding | right] -> (h, 3W)
            - "2_segments": [left | right]           -> (h, 2W)
    """
    if actions is None:
        return None

    if hasattr(actions, "detach"):
        actions = actions.detach().cpu().float().numpy()
    else:
        actions = np.asarray(actions, dtype=np.float32)

    T, D = actions.shape[0], actions.shape[1]
    # Map 20 video frames to 40 action steps: use two action steps per frame
    num_bars = 20
    idxs = np.linspace(0, max(T - 1, 0), num_bars * 2, dtype=int)

    def _make_side_strip(start, end):
        dim = min(max(end - start, 1), D - start)
        vals = (
            actions[idxs, start : start + dim]
            if D > start
            else np.zeros((len(idxs), 1), dtype=np.float32)
        )
        if normalize:
            vmin = vals.min()
            vmax = vals.max()
            if vmax > vmin:
                vals = (vals - vmin) / (vmax - vmin)
            else:
                vals = np.zeros_like(vals)
        vals = np.tile(vals.mean(axis=1, keepdims=True), (1, dim))
        # Resize to (h, base_width) as heatmap: time along width
        side_img = cv2.resize(vals, (base_width, h), interpolation=cv2.INTER_NEAREST)
        # Ensure proper dtype and shape for applyColorMap (expects 8UC1)
        side_img = np.clip(side_img, 0.0, 1.0)
        side_img = (side_img * 255).astype(np.uint8)
        if side_img.ndim == 3:
            # If accidentally got (H,W,1) or (H,W,3), collapse to single channel
            side_img = side_img[..., 0]
        side_img = cv2.applyColorMap(side_img, cv2.COLORMAP_TURBO)
        return side_img

    left_img = _make_side_strip(*left_slice)
    right_img = _make_side_strip(*right_slice)

    if layout == "2_segments":
        # (h, 2W, 3): [left | right]
        strip = np.concatenate([left_img, right_img], axis=1)
    else:
        # Default: "3_segments" -> (h, 3W, 3): [left | padding | right]
        padding = np.zeros_like(left_img)
        strip = np.concatenate([left_img, padding, right_img], axis=1)

    return strip


def validate_video_action(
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
    event_level_weighted_sampling=False,
    dof_config=None,
    agent_pos_config=None,
    one_by_one_relative=False,
):
    """
    Validate video like `validate_video`, and visualize actions under the video row.

    ``normalizer_action`` is unused (kept for call-site compatibility).

    Action / agent_pos for plotting use the **batch tensors as-is** (typically
    normalized to [-1, 1]) — we do **not** unnormalize, so the logged trajectory
    matches training-scale variation (unnormalize was zeroing values for some runs).

    Relative arms: invert wallx-style deltas with ``_wallx_relative_arm20_to_abs14``.

    If the dataloader yields a batch with ``batch_size > 1``, only the **first**
    sample is used (see ``_take_first_batch_item_for_validation``).

    Layout per video frame:
        - GT row / generated row (same as ``validate_video``)
        - Bottom: 3D dual-EE panel or action strip, width aligned with the video row
    """
    model.eval()

    if accelerator.is_main_process:
        _printf(
            accelerator,
            f"\n=== Running validation inference with actions (step {global_step}) ===",
        )

    val_pbar = (
        tqdm(
            total=num_samples,
            desc="Validation (video+action)",
            disable=not accelerator.is_main_process,
        )
        if accelerator.is_main_process
        else None
    )

    with torch.no_grad():
        for val_idx, val_data in enumerate(dataloader_val):
            if val_idx >= num_samples:
                break
            val_data = _take_first_batch_item_for_validation(val_data)
            _printf(accelerator, f"[val_idx]: {val_idx}, num_samples: {num_samples}")
            if val_data.get("action") is None:
                # Video-only sample (e.g. non-action_num_views source): no
                # action to validate; video coverage comes from the video
                # validators. Without this skip the pipe call builds
                # torch.tensor(None) and validation dies.
                _printf(accelerator, f"[VAL] skip video-only sample {val_idx}")
                continue

            if not hasattr(model, "pipe"):
                continue

            model.forward_preprocess(val_data, unit_process=False)
            prompt = val_data.get("prompt")
            _printf(accelerator, f"Built prompt: {prompt}")

            gt_video = val_data.get("video")
            actions = val_data.get("action")  # (40, D)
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

            if "camera_names" in val_data:
                camera_names = val_data["camera_names"][0]
                used_view_keys = val_data.get("used_view_keys", None)
                if used_view_keys is not None:
                    # Only use the cameras that forward_preprocess selected
                    slot_indices = []
                    for slot in used_view_keys:
                        slot_idx = int(slot[4:]) - 1  # "view1" -> 0
                        slot_indices.append(slot_idx)
                    selected_cameras = [camera_names[i] for i in slot_indices]
                else:
                    selected_cameras = camera_names
                view_ids = []
                for cam_name in selected_cameras:
                    if cam_name not in PHYSICAL_VIEW_IDS:
                        raise ValueError(
                            f"Missing camera name '{cam_name}' in PHYSICAL_VIEW_IDS"
                        )
                    view_ids.append(PHYSICAL_VIEW_IDS[cam_name])
                inference_kwargs["view_ids"] = view_ids

            if event_level_weighted_sampling:
                img0 = inference_kwargs["input_image"][0]
                if isinstance(img0, torch.Tensor):
                    hw = img0.shape
                    if len(hw) == 3 and hw[0] == 3:
                        inference_height, inference_width = int(hw[1]), int(hw[2])
                    else:
                        inference_height, inference_width = int(hw[0]), int(hw[1])
                else:
                    inference_height, inference_width = img0.size[1], img0.size[0]

                print(
                    "dataset_name:",
                    val_data["dataset_name"],
                    "num_frames:",
                    len(gt_video[0][0]),
                    "num_views:",
                    len(gt_video),
                )
                res_pipe = run_pipe_inference(
                    model,
                    prompt=prompt,
                    negative_prompt=inference_args.negative_prompt,
                    num_frames=len(gt_video[0][0]),
                    height=inference_height,
                    width=inference_width,
                    num_views=len(gt_video),
                    seed=inference_args.seed,
                    tiled=True,
                    actions=actions,
                    agent_pos=val_data["obs"].get("agent_pos"),
                    cfg_scale=inference_args.cfg_scale,
                    num_inference_steps=inference_args.num_inference_steps,
                    **inference_kwargs,
                )
            else:
                res_pipe = run_pipe_inference(
                    model,
                    prompt=prompt,
                    negative_prompt=inference_args.negative_prompt,
                    num_frames=inference_args.num_frames,
                    height=inference_args.height,
                    width=inference_args.width,
                    num_views=len(gt_video),
                    seed=inference_args.seed,
                    tiled=True,
                    actions=actions,
                    agent_pos=val_data["obs"].get("agent_pos"),
                    cfg_scale=inference_args.cfg_scale,
                    num_inference_steps=inference_args.num_inference_steps,
                    **inference_kwargs,
                )

            generated_video = res_pipe

            all_view_np = []
            for view in generated_video:
                gen_video_np = np.array([np.array(frame) for frame in view])
                all_view_np.append(gen_video_np)
            final_gen = np.concatenate(all_view_np, axis=2)  # (T, H, 3W, C)

            final_gt = None
            if gt_video is not None:
                all_gt_np = []
                for gt_view in gt_video:
                    gt_video_np = np.array(
                        [np.array(frame.cpu()) for frame in gt_view[0]]
                    )
                    all_gt_np.append(gt_video_np)
                final_gt = np.concatenate(all_gt_np, axis=2)  # (T, H, 3W, C)

            # Determine per-view base size and number of views
            if event_level_weighted_sampling:
                base_width = inference_width
                base_height = inference_height
            else:
                base_width = inference_args.width
                base_height = inference_args.height

            num_views = len(gt_video) if gt_video is not None else len(all_view_np)
            single_view = num_views == 1

            # For single-view:
            #   - Video: [GT | Generated] -> (H, 2W)
            #   - Action strip: [left | right] -> (h, 2W)
            # For multi-view (e.g. 3 views):
            #   - Video row width: num_views * W  (3W)
            #   - Stack GT / Generated vertically -> (2H, 3W)
            #   - Action strip: [left | padding | right] -> (h, 3W)
            if single_view:
                video_row_width = base_width * 2
                action_strip_layout = "2_segments"
                action_strip_width = base_width  # per-hand region width
            else:
                video_row_width = base_width * num_views
                action_strip_layout = "3_segments"
                action_strip_width = base_width  # per-hand region width

            action_strip_h = max(64, base_height)

            # Same tensor space as training (usually normalized); no unnormalize —
            # it can zero out values and is unnecessary for trend-only visualization.
            actions_vis_np = _tensor_to_numpy_float(actions)
            agent_pos_np = None
            obs = val_data.get("obs")
            if obs is not None and obs.get("agent_pos") is not None:
                agent_pos_np = _tensor_to_numpy_float(obs["agent_pos"])

            arm_keys, arm_dim = _arm_dof_keys_and_dim(dof_config or {})
            abs14 = _absolute_arm_trajectory_for_vis(
                actions_vis_np,
                agent_pos_np,
                dof_config,
                one_by_one_relative=one_by_one_relative,
            )

            if abs14 is None:
                if dof_config is None:
                    _reason = "dof_config is None"
                elif actions_vis_np is None:
                    _reason = "actions_vis_np is None"
                elif arm_dim < 14:
                    _reason = f"arm_dim={arm_dim}<14"
                elif not arm_keys:
                    _reason = "empty arm_keys"
                elif not any("relative" in k for k in arm_keys):
                    _reason = "no relative keys (not wallx-style delta)"
                elif agent_pos_np is None:
                    _reason = "agent_pos missing"
                elif arm_dim != 20:
                    _reason = f"arm_dim={arm_dim} (only 20+6D wallx path implemented)"
                else:
                    _reason = "failed (check arm slice / ref shape)"
            else:
                _reason = "ok"

            _print_action_vis_diagnostics(
                accelerator,
                val_idx,
                global_step,
                actions_vis_np,
                agent_pos_np,
                abs14,
                arm_dim,
                arm_keys,
                _reason,
            )

            strip_for_fallback = abs14 if abs14 is not None else actions_vis_np
            action_strip_static = None
            if strip_for_fallback is not None and strip_for_fallback.shape[1] >= 14:
                action_strip_static = _build_action_strip_from_sequence(
                    strip_for_fallback,
                    h=action_strip_h,
                    base_width=action_strip_width,
                    layout=action_strip_layout,
                )

            comparison_frames = []
            num_frames = len(final_gen)
            t_act = (
                int(actions_vis_np.shape[0])
                if actions_vis_np is not None and actions_vis_np.ndim >= 1
                else 0
            )
            for i in range(num_frames):
                if single_view:
                    # Resize each to (H, W), then concat horizontally -> (H, 2W)
                    if final_gt is not None:
                        gt_frame_single = cv2.resize(
                            final_gt[i],
                            (base_width, base_height),
                        )
                    else:
                        gt_frame_single = np.zeros(
                            (base_height, base_width, 3), dtype=np.uint8
                        )

                    gen_frame_single = cv2.resize(
                        final_gen[i],
                        (base_width, base_height),
                    )
                else:
                    # Multi-view: each already width ~ num_views * W, just resize to target
                    if final_gt is not None:
                        gt_frame_single = cv2.resize(
                            final_gt[i],
                            (video_row_width, base_height),
                        )
                    else:
                        gt_frame_single = np.zeros(
                            (base_height, video_row_width, 3), dtype=np.uint8
                        )

                    gen_frame_single = cv2.resize(
                        final_gen[i],
                        (video_row_width, base_height),
                    )

                gt_frame = cv2.putText(
                    gt_frame_single.copy(),
                    "GT",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                gen_frame = cv2.putText(
                    gen_frame_single.copy(),
                    "Generated",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
                text_to_display = _prompt_as_str(prompt)
                if (
                    hasattr(model.pipe, "prompter")
                    and hasattr(model.pipe.prompter, "qwen25_cascade_t5")
                    and model.pipe.prompter.qwen25_cascade_t5
                ):
                    if "\nassistant\n" in text_to_display:
                        text_to_display = text_to_display.split("\nassistant\n", 1)[
                            -1
                        ].strip()

                short_prompt = (
                    text_to_display[:500] + "..."
                    if len(text_to_display) > 500
                    else text_to_display
                )
                prompt_lines = [
                    short_prompt[j : j + 50] for j in range(0, len(short_prompt), 50)
                ]
                for j, line in enumerate(prompt_lines):
                    y_position = 60 + j * 25
                    gt_frame = cv2.putText(
                        gt_frame.copy(),
                        str(line),
                        (10, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 0, 0),
                        1,
                    )

                if single_view:
                    # (H, 2W) video row
                    top = np.concatenate([gt_frame, gen_frame], axis=1)
                else:
                    # (2H, 3W) video block
                    top = np.concatenate([gt_frame, gen_frame], axis=0)

                if t_act > 0:
                    action_t_idx = min(
                        (i * t_act) // max(num_frames, 1),
                        t_act - 1,
                    )
                else:
                    action_t_idx = 0

                bottom_panel = None
                if abs14 is not None:
                    bottom_panel = _render_dual_ee_3d_panel_bgr(
                        abs14,
                        action_t_idx,
                        video_row_width,
                        action_strip_h,
                    )
                elif action_strip_static is not None:
                    bottom_panel = action_strip_static

                if bottom_panel is not None:
                    frame = np.concatenate([top, bottom_panel], axis=0)
                else:
                    frame = top
                comparison_frames.append(frame)

            comparison_video = np.array(comparison_frames)

            if accelerator.is_main_process:
                save_root = os.path.join(
                    output_path,
                    "val_videos_action",
                    f"rank_{accelerator.process_index}",
                )
                os.makedirs(save_root, exist_ok=True)
                local_path = os.path.join(
                    save_root, f"step_{global_step}_sample_{val_idx}.mp4"
                )
                save_video(comparison_video, local_path, fps=_VAL_VIDEO_FPS)
                _printf(
                    accelerator,
                    f"[val_video] step {global_step} sample {val_idx} uid={val_data.get('uid')} episode_path={val_data.get('episode_path')}",
                )
                if wandb_run is not None and val_idx < 3:
                    wandb_video = wandb.Video(
                        local_path, fps=_VAL_VIDEO_FPS, format="mp4"
                    )
                    wandb_run.log(
                        {f"val_video_action/video_sample_{val_idx}": wandb_video},
                        step=global_step,
                    )
                _printf(
                    accelerator,
                    f"[Val-Action] Saved validation video (video+action): {local_path}",
                )

            if accelerator.is_main_process and val_pbar is not None:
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
