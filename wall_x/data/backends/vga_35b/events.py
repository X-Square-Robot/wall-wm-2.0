"""Single-event materialization for the VGA-35B event manifest backend.

An event is cut from its kept-frame list, its caption is drawn from the
pool, its frames are decoded and tiled into the layout canvas.  Stage B events also get
end-effector-frame action slots normalized with the per-embodiment slot statistics.
"""

import bisect
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from wm_infer.models.vga_35b.packing import audio_latents_of, latents_of, legal_frames
from wm_infer.models.vga_35b.processing import EMBODIMENTS, rot6d_to_matrix
from x2robot_dataset_v2.processors.action.wallx_rotation_kernels import euler_to_rotation_6d
from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder

# Columns of the 20-D action layout that are min-max normalized; the two gripper columns
# (9 and 19) carry the open ratio 2 r - 1 instead.
NORM_COLUMNS = np.array([True] * 9 + [False] + [True] * 9 + [False])
GRIPPER_COLUMNS = (9, 19)
TOKENS_PER_LATENT = 288  # 576 x 512 canvas: 18 x 16 DiT tokens per latent frame


class FrameDecoder(X2RobotFrameDecoder):
    """With ``av``, frame i is the i-th frame in presentation order, also for videos with
    unevenly spaced timestamps."""

    def _decode_av(self, video_path, frame_indices):
        import av

        with av.open(video_path) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "SLICE"
            stream.codec_context.thread_count = 1
            pts = sorted(p.pts for p in container.demux(stream) if p.pts is not None)
            frame_indices = self._clamp_oob_indices(frame_indices, len(pts), video_path)
            wanted = {pts[i]: i for i in frame_indices}
            container.seek(pts[min(frame_indices)], stream=stream, backward=True)
            frames = {}
            for frame in container.decode(stream):
                if frame.pts in wanted:
                    frames[wanted[frame.pts]] = frame.reformat(format="rgb24").to_ndarray()
                    if len(frames) == len(wanted):
                        break
        return [frames[i] for i in frame_indices]


def event_tokens(frames: int, text_tokens: int) -> int:
    """Packing cost of an event: text budget, C block and video tokens, and the audio latents."""
    return text_tokens + TOKENS_PER_LATENT * (1 + latents_of(frames)) + 2 * audio_latents_of(frames)


def _blank_probability(sampled: int, skip: int, max_frames: int) -> float:
    """Blank probability of a cropped event (sampled > max_frames): half cosine from r_max to 1.25 r_max."""
    raw, rmax = float(sampled) * skip, float(skip * (max_frames - 1) + 1)
    if raw >= 1.25 * rmax:
        return 1.0
    u = (raw - rmax) / (0.25 * rmax)
    return 0.5 * (1.0 - math.cos(math.pi * u))


def sample_clip(
    bounds: Sequence[int],
    kept: Sequence[int],
    rng,
    *,
    skip: int,
    min_frames: int,
    max_frames: int,
    lag: int,
) -> Tuple[List[int], int, bool, float]:
    """Frame indices of one event clip.

    ``kept`` is the ascending kept-frame list of the event range.  The clip takes every
    ``skip``-th kept frame; a negative av-sync lag first drops up to two leading frames.
    Clips longer than ``max_frames`` are cropped at a random start, shorter ones are padded
    with their last frame up to the next legal length.

    Returns (indices, real frame count, cropped, blank probability).
    """
    lo = bisect.bisect_left(kept, bounds[0])
    hi = bisect.bisect_left(kept, bounds[1])
    sampled = list(kept[lo:hi:skip])
    if lag < 0 and sampled and sampled[0] + lag < 0:
        lead = next((d for d in (1, 2) if d < len(sampled) and sampled[d] + lag >= 0), None)
        if lead is None or len(sampled) - lead < min_frames:
            raise ValueError(f"event {list(bounds)} cannot be lead-trimmed by lag {lag}")
        sampled = sampled[lead:]
    n = len(sampled)
    if n > max_frames:
        start = rng.randrange(n - max_frames + 1)
        return sampled[start:start + max_frames], max_frames, True, _blank_probability(n, skip, max_frames)
    if n < min_frames:
        raise ValueError(f"event {list(bounds)} has {n} sampled frames < {min_frames}")
    frames = legal_frames(n)
    return sampled + [sampled[-1]] * (frames - n), n, False, 0.0


def draw_text(pool: Sequence[str], original_in_pool: bool, rng, cropped: bool, blank_p: float):
    """Uniform draw from the caption pool (original first); cropped events may be blanked."""
    idx = rng.randrange(len(pool))
    text = pool[idx]
    pick = "orig" if original_in_pool and idx == 0 else "aug"
    if cropped and rng.random() < blank_p:
        return "", "blank"
    return text, pick


def compose_mosaic(views: Mapping[str, np.ndarray], layout: Mapping[str, Any]) -> torch.Tensor:
    """{view: [T, h, w, 3] uint8} -> [T, H, W, 3] uint8 canvas; each view is resized into its tile."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    height, width = layout["canvas"]
    canvas = torch.empty((len(next(iter(views.values()))), height, width, 3), dtype=torch.uint8)
    for view, (y, x, h, w) in layout["tiles"].items():
        chunk = torch.from_numpy(np.ascontiguousarray(views[view])).permute(0, 3, 1, 2)
        if chunk.shape[-2:] != (h, w):
            chunk = TF.resize(chunk, [h, w], interpolation=InterpolationMode.BILINEAR, antialias=True)
        canvas[:, y:y + h, x:x + w] = chunk.permute(0, 2, 3, 1)
    return canvas


def euler_to_rot6d(e: np.ndarray) -> np.ndarray:
    """[..., 3] Euler (roll, pitch, yaw) -> [..., 6] first two rows of R = Rz Ry Rx (float64)."""
    e = np.asarray(e, dtype=np.float64)
    return euler_to_rotation_6d(e.reshape(-1, 3)).reshape(e.shape[:-1] + (6,))


def ee_relative(p_a, R_a, p, R) -> Tuple[np.ndarray, np.ndarray]:
    """Targets (p [S, 3], R [S, 3, 3]) in the anchor end-effector frame (p_a, R_a):
    dp = R_a^T (p - p_a), dR = R_a^T R."""
    p_a = np.asarray(p_a, dtype=np.float64).reshape(3)
    R_a = np.asarray(R_a, dtype=np.float64).reshape(3, 3)
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    dp = (p - p_a) @ R_a
    dR = np.einsum("ji,njk->nik", R_a, R)
    return dp, dR


def action_slots(row: Mapping[str, Any], clip: Sequence[int], n_real: int, kept: Sequence[int],
                 arrays: Mapping[str, np.ndarray], stats: Mapping[str, Any]):
    """Stage B targets of one event: values [S, 20] float32 and valid [S, 20] bool, S = 2 (F - 1).

    Slot s targets the kept frame r + 1 + s (r = position of the clip start in ``kept``), read at
    action row frame + av_sync_lag.  Padded tail frames repeat the last real slot.  Position and
    row-6D are expressed in the anchor end-effector frame, normalized per slot, and grippers
    map the open ratio to 2 r - 1.  An event whose slots leave the action trajectory has no
    targets (None).
    """
    k, lag = int(row["skip"]), int(row["av_sync_lag"])
    if k != 2:
        raise ValueError(f"stage B events need skip 2, the frame step of inference; received {k}")
    s_real = k * (n_real - 1)
    r = bisect.bisect_left(kept, clip[0])
    ords = np.arange(r + 1, r + 1 + s_real)
    if len(clip) > n_real:
        ords = np.concatenate([ords, np.full(k * (len(clip) - n_real), ords[-1])])
    slots = len(ords)
    acts = np.asarray(kept, dtype=np.int64)[ords] + lag
    in_traj = (acts >= 0) & (acts < len(arrays["master_left_pos"]))
    if not in_traj.all():
        return None
    anchor = clip[0] + lag
    cols = []
    for hand in ("left", "right"):
        lo, hi = row["gripper_range"][hand]
        p_a = arrays[f"follow_{hand}_pos"][anchor]
        R_a = rot6d_to_matrix(euler_to_rot6d(arrays[f"follow_{hand}_euler"][anchor]))
        p = arrays[f"master_{hand}_pos"][acts].astype(np.float64)
        rot6d = euler_to_rot6d(arrays[f"master_{hand}_euler"][acts]).astype(np.float64)
        grip = arrays[f"master_{hand}_gripper"][acts].astype(np.float64)[:, None]
        dp, dR = ee_relative(p_a, R_a, p, rot6d_to_matrix(rot6d))
        cols += [dp, dR[:, :2].reshape(-1, 6), np.clip((grip - lo) / (hi - lo), 0.0, 1.0)]
    raw = np.concatenate(cols, axis=1)
    finite = np.isfinite(raw)
    clean = np.where(finite, raw, 0.0)
    mn, de = stats["min"][:slots], stats["delta"][:slots]
    norm = np.clip(np.where(NORM_COLUMNS, 2.0 * (clean - mn) / de - 1.0, clean), -1.0, 1.0)
    norm[:, list(GRIPPER_COLUMNS)] = 2.0 * clean[:, list(GRIPPER_COLUMNS)] - 1.0
    return np.where(finite, norm, 0.0).astype(np.float32), finite


def load_action_stats(path: str) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-embodiment slot statistics: {name: {"min", "delta"}} with arrays [slots, 20] (float64)."""
    with open(path, encoding="utf-8") as f:
        table = json.load(f)
    if not all(np.all(np.asarray(entry["delta"]) > 0) for entry in table["embodiments"].values()):
        raise ValueError(f"{path}: every delta must be positive")
    return {
        name: {key: np.asarray(entry[key], dtype=np.float64) for key in ("min", "delta")}
        for name, entry in table["embodiments"].items()
    }


def _layout_of(views: Sequence[str], layouts: Mapping[str, Mapping[str, Any]]) -> str:
    names = [n for n, layout in layouts.items() if set(layout["tiles"]) == set(views)]
    if len(names) != 1:
        raise ValueError(f"no layout configured for views {sorted(views)}")
    return names[0]


def materialize(plan: Mapping[str, Any], row: Mapping[str, Any], *, decoder, video_root: str,
                layouts: Mapping[str, Mapping[str, Any]], stats: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """One event of the batch contract: decoded mosaic, caption, identity, region fields, actions."""
    indices = plan["indices"]
    views = {}
    for cam in row["cameras"]:
        frames = decoder.decode_frames(os.path.join(video_root, cam["video"]), indices)
        views[cam["view"]] = np.stack(frames)
    layout_name = _layout_of(list(views), layouts)
    layout = layouts[layout_name]
    video = compose_mosaic(views, layout)
    actions = None
    if stats is not None:
        with np.load(os.path.join(video_root, row["actions"])) as z:
            arrays = {key: z[key] for key in z.files}
        slots = action_slots(row, indices, plan["n_real"], row["kept_frames"], arrays,
                             stats[row["embodiment"]])
        if slots is not None:
            actions = {
                "values": torch.from_numpy(slots[0]),
                "valid": torch.from_numpy(slots[1]),
                "dof_mask": torch.ones(slots[0].shape[1]),
                "embodiment": EMBODIMENTS.index(row["embodiment"]),
            }
    height, width = layout["canvas"]
    return {
        "video": video,
        "text": plan["text"],
        "text_pick": plan["pick"],
        "identity": {
            "uid": row["uid"],
            "event_bounds": (indices[0], indices[-1] + 1),
            "frame_indices": list(indices),
            "tagged_idx": plan["tagged_idx"],
            "group": row.get("group"),
        },
        "skip": int(row["skip"]),
        "episode_type": row["episode_type"],
        "layout": layout_name,
        "canvas_hw": (height, width),
        "tiles": {view: list(tile) for view, tile in layout["tiles"].items()},
        "topic": row["topic"],
        "camera_raw_names": [cam["raw"] for cam in row["cameras"]],
        "actions": actions,
    }
