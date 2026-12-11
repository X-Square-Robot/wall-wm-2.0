"""Turn one ``vga_mot``-epilogue batch (raw pixel video/history/action) into
the already-built tensors ``wall_x.model.vga.mot.loss.mot_training_loss``
needs -- VAE-encoding the main window/history/per-chunk visual-obs frames
and text-encoding the prompt. This is the "MoT data pipeline"
``WanTrainingModule.forward``'s own comment names as not-yet-built ("this
branch is dead until one exists").

Runs at train time, in the training process, with the model's own
VAE/prompter (GPU-resident) -- not inside a CPU DataLoader worker. The
caller (``mot_forward_preprocess`` on ``WanTrainingModule``) is the seam
that supplies ``vae``/``prompter`` from ``self.pipe``.

Video-history RoPE convention: ``mot_history_and_window_position_ids`` below
selects between two conventions: the default ``arange`` scheme (plain
sequential token order -- ``history_temporal_position_ids =
arange(num_history_frames)``, one SHARED ``[num_history_frames]`` set --
``main_video_temporal_position_ids = arange(num_history_frames,
num_history_frames + f)``, i.e. each history frame and each main-window
LATENT frame gets exactly one sequential RoPE slot regardless of how many
raw frames or how much wall-clock time it represents), or ``event_zero_rope``
(``wall_x.model.vga.mot.rope_anchor``'s constant-anchor, rebased-history
scheme -- see that module's and this function's own docstrings for why RoPE
spacing under ``arange`` is wrong: consecutive history frames are
``history_stride`` real env steps apart, consecutive main-window latents
are much closer, and ``arange`` gives both a spacing of 1). Under
``event_zero_rope``, ``history_temporal_position_ids`` is genuinely PER-ROW
(``[B, num_history_frames]`` -- a row sampled near its own episode start
rebases to a different position pattern than one sampled later, not merely
a different mask; ``forward.py``'s ``build_video_window_rope_freqs`` and
``loss.py``'s history K/V prefix both carry that batch dimension through),
while ``main_video_temporal_position_ids`` stays the SAME shared
``[num_video_frames]`` set as the ``arange`` scheme (the constant anchor
from ``derive_event_zero_rope_anchor`` is a recipe-level constant, not a
per-row quantity). Both schemes are always non-negative by construction,
which matters concretely: ``dit.freqs``' tables are indexed by plain
Python/torch indexing, and a negative position would silently wrap to the
END of the table instead of raising (``build_video_window_rope_freqs``
asserts this).

Each sparse history frame is VAE-encoded on its OWN (a standalone 1-frame
clip per slot), not as one continuous multi-frame clip: the main window
gets ``WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR``-causal-grouped latents on
purpose (the window's own temporal continuity), but history's slots are
independent, widely-and-irregularly-spaced samples, and grouping them
through that same causal encoder would silently produce FEWER latent
frames than ``num_history_frames`` -- exactly the shape
``history.py``'s mask/valid-length machinery assumes it never has to
handle. Per-chunk visual-obs latents are built the same way, one frame at a
time, for the identical reason.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from wall_x.model.vga.modeling.base import WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR

from .action_chunk_geometry import compute_chunk_obs_video_indices
from .history_clip import (
    assemble_clip,
    clip_history_position_ids,
    clip_observation_steps,
    clip_raw_frames,
    clip_valid_latents,
    edge_fill_history,
)
from .rope_anchor import derive_event_zero_rope_anchor, rebase_history_frame_indices

#: Logical camera order the mosaic tiles in: face on top, wrists on the
#: bottom (left, right). Required by the ``multi_view_mode="mosaic"`` gate (``mot_mode.require_mot_single_view_no_
#: segments``) -- MoT's video tower is single-view, and mosaicing three
#: logical cameras into one frame is how a 3-camera x2robot_v2 sample
#: becomes that single view.
_CAMERA_ORDER = ("face_view", "left_wrist_view", "right_wrist_view")

#: ``model.mot_action_target_space`` -> the batch key x2robot_dataset_v2's
#: ``ChunkRelativeEE20ActionProcessor`` emits for that space (its own
#: ``MOT_CHUNK_RELATIVE_ACTION_KEY`` / ``MOT_ABSOLUTE_ACTION_KEY``; the
#: processor emits exactly one of the two, per its ``target_space``).
_ACTION_TARGET_KEYS = {
    "chunk_relative": "mot_chunk_relative_action",
    "absolute": "mot_absolute_action",
}
_MOSAIC_TOP_HW = (256, 320)
_MOSAIC_BOTTOM_HW = (128, 160)


def _camera_views(
    section: Dict[str, torch.Tensor], camera_names: Sequence[Sequence[str]]
) -> Dict[str, torch.Tensor]:
    """``{logical camera: [B, T, H, W, C]}`` for ``_CAMERA_ORDER`` from a
    ``viewN``-slotted section (``obs`` / ``next_obs`` / ``video_history_obs``)
    and the per-row ``camera_names`` (``[B][slot]``). Rows may order the
    slots differently -- the VGA epilogue orders slots by the RAW camera
    file name, so a rig whose missing view was black-filled by
    ``video_required_views`` (raw name ``<black:...>``) sorts differently
    from a full rig in the same batch -- so each camera is gathered per row.
    The common all-rows-identical case takes the slot tensor as is."""
    rows = [list(r) for r in camera_names]
    if not rows:
        raise ValueError("build_mot_training_inputs requires camera_names")
    num_slots = sum(1 for key in section if str(key).startswith("view"))
    for row in rows:
        missing = set(_CAMERA_ORDER) - set(row)
        if missing or len(row) != num_slots:
            raise ValueError(
                "build_mot_training_inputs: every row must name the logical cameras "
                f"{list(_CAMERA_ORDER)} once per view slot, got {row} for "
                f"{num_slots} view slots ({sorted(section)})"
            )
    slot_of = lambda name: f"view{name + 1}"  # noqa: E731
    if all(row == rows[0] for row in rows[1:]):
        return {
            camera: section[slot_of(rows[0].index(camera))] for camera in _CAMERA_ORDER
        }
    stacked = torch.stack(
        [section[slot_of(i)] for i in range(len(rows[0]))], dim=1
    )  # [B, S, T, H, W, C]
    batch_index = torch.arange(stacked.shape[0], device=stacked.device)
    out = {}
    for camera in _CAMERA_ORDER:
        slot_index = torch.tensor(
            [row.index(camera) for row in rows], device=stacked.device
        )
        out[camera] = stacked[batch_index, slot_index]
    return out


def _mosaic(frames: Sequence[torch.Tensor], layout: str = "top_320x384") -> torch.Tensor:
    """Three ``[B, T, H, W, C]`` uint8/float camera clips -> one
    ``[B, C, T, 384, 320]`` float clip in ``[-1, 1]`` (face tiled on top at
    256x320, both wrists tiled on the bottom at 128x160 each) -- the pixel
    space ``vae.encode`` expects, matching ``BasePipeline.preprocess_video``'s
    own ``/255*2-1`` convention. ``top_384x480`` instead concatenates final
    320x384 / 160x192 tiles, already resized once by the data processor."""
    if len(frames) != 3:
        raise ValueError(f"mosaic requires three camera tensors, got {len(frames)}")
    if layout not in ("top_320x384", "top_384x480", "left_640x384"):
        raise ValueError(f"Unknown mosaic layout: {layout}")
    side = layout == "left_640x384"
    sizes = ((384, 416), (192, 224), (192, 224)) if side else (
        _MOSAIC_TOP_HW, _MOSAIC_BOTTOM_HW, _MOSAIC_BOTTOM_HW)
    if layout == "top_384x480":
        sizes = ((320, 384), (160, 192), (160, 192))
        # Data workers resize native frames once; never hide a wrong data recipe.
        for tensor, size in zip(frames, sizes):
            if tuple(tensor.shape[2:4]) != size:
                raise ValueError(f"top_384x480 requires pre-resized camera tiles {sizes}; got {tuple(tensor.shape)}")
    if int(frames[0].shape[1]) == 0:
        return frames[0].new_zeros(
            (int(frames[0].shape[0]), 3, 0, 480 if layout == "top_384x480" else 384,
             384 if layout == "top_384x480" else (640 if side else 320)), dtype=torch.float32
        )
    resized = []
    for tensor, size in zip(
        frames, sizes
    ):
        value = tensor.float().permute(0, 1, 4, 2, 3)
        batch, time, channels, height, width = value.shape
        if (height, width) == size:
            resized.append(value)
            continue
        value = F.interpolate(
            value.reshape(batch * time, channels, height, width),
            size=size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).reshape(batch, time, channels, *size)
        resized.append(value)
    bottom = torch.cat((resized[1], resized[2]), dim=-2 if side else -1)
    mosaic = torch.cat((resized[0], bottom), dim=-1 if side else -2)
    return (mosaic / 255.0 * 2.0 - 1.0).permute(0, 2, 1, 3, 4).contiguous()


def camera_valid_mask_tensor(value: Any, device: torch.device) -> torch.Tensor:
    """``batch["camera_valid_mask"]`` -> ``[B, 3]`` bool. The data side emits
    one Python list of three bools per sample; the default collate turns
    that into a list of three ``[B]`` tensors (one per view), which is the
    form seen here -- an already-stacked ``[B, 3]`` tensor passes through."""
    if isinstance(value, (list, tuple)):
        value = torch.stack([torch.as_tensor(v) for v in value], dim=1)
    return torch.as_tensor(value).to(device=device, dtype=torch.bool)


def build_mosaic_view_valid_mask(
    camera_valid_mask: torch.Tensor, latent_hw: Tuple[int, int], layout: str = "top_320x384"
) -> Optional[torch.Tensor]:
    """``[B, 3]`` per-view validity (``video_required_views``'s
    ``camera_valid_mask`` in ``_CAMERA_ORDER``: face, left wrist, right
    wrist) -> ``[B, H_lat, W_lat]`` bool over the VAE latent grid of the
    mosaic (``_mosaic``'s layout: face on top, both wrists on the bottom
    row, left then right), True where the tile is real content. ``None``
    when every view of every row is valid (the plain video loss)."""
    if camera_valid_mask.ndim != 2 or camera_valid_mask.shape[1] != len(_CAMERA_ORDER):
        raise ValueError(
            f"`camera_valid_mask` must be [B, {len(_CAMERA_ORDER)}], got "
            f"{tuple(camera_valid_mask.shape)}."
        )
    valid = camera_valid_mask.bool()
    if bool(valid.all()):
        return None
    lat_h, lat_w = int(latent_hw[0]), int(latent_hw[1])
    if layout == "left_640x384":
        mask = torch.zeros((valid.shape[0], lat_h, lat_w), dtype=torch.bool, device=valid.device)
        split = round(lat_w * 416 / 640)
        mask[:, :, :split] = valid[:, 0, None, None]
        mask[:, :lat_h // 2, split:] = valid[:, 1, None, None]
        mask[:, lat_h // 2:, split:] = valid[:, 2, None, None]
        return mask
    if layout not in ("top_320x384", "top_384x480"):
        raise ValueError(f"Unknown mosaic layout: {layout}")
    mosaic_h = _MOSAIC_TOP_HW[0] + _MOSAIC_BOTTOM_HW[0]
    top = round(lat_h * _MOSAIC_TOP_HW[0] / mosaic_h)
    half = lat_w // 2
    mask = torch.ones(
        (valid.shape[0], lat_h, lat_w), dtype=torch.bool, device=valid.device
    )
    mask[:, :top, :] &= valid[:, 0, None, None]
    mask[:, top:, :half] &= valid[:, 1, None, None]
    mask[:, top:, half:] &= valid[:, 2, None, None]
    return mask


def _pad_steps(
    tensor: torch.Tensor, length: int, *, value: float = 0.0
) -> torch.Tensor:
    """Right-pad dim-1 (time) to ``length``; slices when already longer --
    defensive alignment matching ``fixed_window``'s own declared length, in
    case a window strategy edge case shortchanges it by one step."""
    if tensor.shape[1] >= length:
        return tensor[:, :length]
    pad_shape = (tensor.shape[0], length - tensor.shape[1], *tensor.shape[2:])
    pad = tensor.new_full(pad_shape, value)
    return torch.cat((tensor, pad), dim=1)


def _sampled_window(
    clip: torch.Tensor, *, action_horizon: int, video_stride: int
) -> torch.Tensor:
    """The ``1 + action_horizon // video_stride`` raw frames the VAE encodes,
    from a ``[B, T, H, W, C]`` clip (``obs`` + ``next_obs``) that is either

    - **per-step** (``T == action_horizon + 1``, ``window.future_interval:
      1``): sub-sampled here at ``video_stride`` (a clip one step short is
      right-padded first, matching ``fixed_window``'s own declared length);
    - **pre-strided** (``T == 1 + action_horizon // video_stride``,
      ``window.future_interval == video_stride`` -- the dataset already
      delivered exactly these frames, 4x less decode/transfer): used as is.

    Any other length is a data/model geometry mismatch and raises; the
    zero-padding a silent fallback would feed the VAE is exactly the
    failure ``validate_mot_window_action_horizon`` exists to stop upstream.
    """
    num_steps = int(clip.shape[1])
    strided_steps = action_horizon // video_stride + 1
    per_step_steps = action_horizon + 1
    if num_steps == strided_steps:
        return clip
    if num_steps >= per_step_steps - 1:
        clip = _pad_steps(clip, per_step_steps)
        return clip[:, :per_step_steps:video_stride]
    raise ValueError(
        f"build_mot_training_inputs: obs + next_obs has {num_steps} frames, "
        f"expected {per_step_steps} (window.future_interval: 1) or "
        f"{strided_steps} (window.future_interval == mot_video_stride="
        f"{video_stride}) for action_horizon={action_horizon}."
    )


def _left_pad_history(history: torch.Tensor, length: int) -> torch.Tensor:
    if history.shape[2] > length:
        history = history[:, :, -length:]
    missing = length - int(history.shape[2])
    if missing <= 0:
        return history
    padding = history.new_zeros(
        history.shape[0], history.shape[1], missing, history.shape[3], history.shape[4]
    )
    return torch.cat((padding, history), dim=2)


def mot_history_and_window_position_ids(
    *,
    num_history_frames: int,
    num_video_frames: int,
    device: torch.device,
    event_zero_rope: bool = False,
    history_stride: Optional[int] = None,
    video_rope_frame_stride: Optional[int] = None,
    action_horizon: Optional[int] = None,
    current_frame_index: Any = None,
    history_frame_indices: Any = None,
    video_history_valid_len: Any = None,
    history_clip: bool = False,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """``(history_temporal_position_ids, main_video_temporal_position_ids
    [num_video_frames])`` -- the ONE call site both ``build_mot_training_
    inputs`` (training) and ``MotChunkARPolicy`` (serving) use, selecting
    between two conventions via ``event_zero_rope``; neither scheme is
    reimplemented inline anywhere else.

    ``event_zero_rope=False`` (default): plain sequential token order, see
    this module's own docstring. ``history_stride``/``video_rope_frame_stride``/``action_horizon``/
    ``current_frame_index``/``history_frame_indices``/``video_history_
    valid_len`` must all be omitted (``None``) -- they have no meaning under
    this scheme. ``history_temporal_position_ids`` is 1D ``[num_history_
    frames]``.

    ``event_zero_rope=True``: ``wall_x.model.vga.mot.rope_anchor``'s
    constant-anchor, rebased-history scheme. ``history_stride``/
    ``video_rope_frame_stride``/``action_horizon`` are required (fed
    straight to ``derive_event_zero_rope_anchor``).
    ``main_video_temporal_position_ids`` is always ``anchor +
    arange(num_video_frames)`` -- a recipe-level constant, identical on
    every prefill / every training row, so it never needs
    ``current_frame_index``/``history_frame_indices``/``video_history_
    valid_len``.
    ``history_temporal_position_ids`` DOES depend on real elapsed time (a
    different quantity every prefill / every training row): pass
    ``current_frame_index``/``history_frame_indices`` (real per-row lattice
    indices -- e.g. ``x2robot_dataset_v2``'s own epilogue-emitted
    ``video_current_frame_index``/``video_history_frame_indices``, or a
    single-row equivalent a serving policy derives from its own episode-step
    bookkeeping) AND ``video_history_valid_len`` (each row's own count of
    real history slots -- ``rope_anchor.rebase_history_frame_indices``
    needs it to tell a padded/pinned slot from a genuine history frame that
    happens to land on the same lattice index, see that function's own
    docstring) to compute it; omit ``current_frame_index``/``history_frame_
    indices`` (leave both ``None``) to get ONLY ``main_video_temporal_
    position_ids`` back (``history_temporal_position_ids`` is ``None``) --
    used by ``MotChunkARPolicy.__init__`` to fix the (per-instance-constant)
    window ids once, ahead of any real episode state existing.

    ``history_temporal_position_ids`` is genuinely per-row here: ``[B,
    num_history_frames]``, ``B`` matching ``current_frame_index``/
    ``history_frame_indices``'s own row count (1 for a serving policy's
    single lockstepped episode-time state, the real training batch size for
    ``build_mot_training_inputs``) -- ``forward.py``'s
    ``build_video_window_rope_freqs`` and ``loss.py``'s history K/V prefix
    both carry that batch dimension through end to end, so a ragged batch
    (rows at different real elapsed history depth) works like any other."""
    if not event_zero_rope:
        if any(
            value is not None
            for value in (
                history_stride,
                video_rope_frame_stride,
                action_horizon,
                current_frame_index,
                history_frame_indices,
                video_history_valid_len,
            )
        ):
            raise ValueError(
                "mot_history_and_window_position_ids: history_stride/"
                "video_rope_frame_stride/action_horizon/current_frame_index/"
                "history_frame_indices/video_history_valid_len only apply "
                "when event_zero_rope=True."
            )
        history_ids = torch.arange(num_history_frames, device=device)
        window_ids = torch.arange(
            num_history_frames, num_history_frames + num_video_frames, device=device
        )
        return history_ids, window_ids

    if (
        history_stride is None
        or video_rope_frame_stride is None
        or action_horizon is None
    ):
        raise ValueError(
            "mot_history_and_window_position_ids: event_zero_rope=True "
            "requires history_stride, video_rope_frame_stride, and "
            "action_horizon (derive_event_zero_rope_anchor's own inputs)."
        )
    anchor = derive_event_zero_rope_anchor(
        num_history_frames=num_history_frames,
        history_stride=history_stride,
        video_rope_frame_stride=video_rope_frame_stride,
        action_horizon=action_horizon,
    )
    window_ids = anchor + torch.arange(num_video_frames, device=device)

    if history_clip:
        # model.mot_history_clip: the clip is always exactly the previous
        # window, so every latent sits at a fixed offset behind the anchor
        # (history_clip.py) -- no per-row lattice rebase, nothing to leak.
        history_ids = clip_history_position_ids(
            anchor=anchor,
            num_latents=num_history_frames,
            latent_steps=WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR * int(history_stride),
            rope_stride=int(video_rope_frame_stride),
            device=device,
        )
        return history_ids, window_ids
    if current_frame_index is None or history_frame_indices is None:
        return None, window_ids

    if video_history_valid_len is None:
        raise ValueError(
            "mot_history_and_window_position_ids: event_zero_rope=True with "
            "current_frame_index/history_frame_indices also requires "
            "video_history_valid_len -- rebase_history_frame_indices needs "
            "each row's own valid length to tell a padded/pinned slot from a "
            "genuine history frame that happens to land on the same lattice "
            "index (see rope_anchor.py's own docstring)."
        )

    rebased = rebase_history_frame_indices(
        current_frame_index=current_frame_index,
        history_frame_indices=history_frame_indices,
        event_zero_rope_offset=anchor,
        valid_history_len=video_history_valid_len,
    )
    if rebased.shape[0] == 0:
        raise ValueError(
            "mot_history_and_window_position_ids: history_frame_indices has "
            "zero rows."
        )
    history_ids = rebased.to(device=device)
    return history_ids, window_ids


def _encode_frames_independently(
    vae, pixels: torch.Tensor, *, device: torch.device
) -> torch.Tensor:
    """VAE-encode each of ``pixels``' ``[B, C, N, H, W]`` frames as its own
    standalone 1-frame clip (see module docstring), returning
    ``[B, z_dim, N, H', W']`` -- exactly ``N`` latent frames, never fewer."""
    batch, channels, num_frames, height, width = pixels.shape
    flat = pixels.transpose(1, 2).reshape(
        batch * num_frames, channels, 1, height, width
    )
    encoded = vae.encode(flat, device=device)
    z_dim = encoded.shape[1]
    return (
        encoded.reshape(batch, num_frames, z_dim, encoded.shape[3], encoded.shape[4])
        .transpose(1, 2)
        .contiguous()
    )


def _encode_chunk_obs_latents(
    vae,
    video: torch.Tensor,
    chunk_indices: torch.Tensor,
    *,
    device: torch.device,
    torch_dtype: torch.dtype,
) -> torch.Tensor:
    """Per-chunk visual-obs K/V latents, encoded to match SERVING's own
    cold-cache convention (``MotChunkARPolicy.step``'s own
    ``_encode_frames_independently`` call on a single live frame) instead of
    slicing the main window's causal ``input_latents``.

    The WAN VAE is temporally causal (``wan_vae.py::VideoVAE_.encode``):
    ``clear_cache()`` runs once per ``vae.encode`` call and ``feat_cache``/
    ``feat_idx`` persist across the whole window, so a slice of
    ``input_latents`` at latent index k>0 is warmed by every earlier frame
    in the window -- state serving cannot reproduce, since its own
    observation frame is encoded standalone, cold (latent 0 is identical
    between the two conventions, nothing warms an empty cache; later
    latents differ).

    ``chunk_indices``: latent-frame indices into the window
    (``compute_chunk_obs_video_indices``'s own return, values in
    ``[0, num_video_frames)``). Each maps to the LAST raw pixel frame of
    that latent step's own causal group -- ``WAN_VAE_TEMPORAL_DOWNSAMPLE_
    FACTOR * chunk_indices`` is exact for the WAN VAE's own ``1 + 4*(i-1) :
    1 + 4*i`` grouping (``i==0`` groups only raw frame 0, matching the
    formula too). ``video``: ``[B, C, num_rgb_frames, H, W]`` RAW PIXEL
    clip (this function's own caller's ``_mosaic`` output, pre-``vae.
    encode``) -- NOT ``input_latents``, so this never touches the main
    window's own causal encoding the video tower is trained against.

    Returns ``[B, N, z_dim, H', W']`` (chunk-major, matching the previous
    ``input_latents.index_select(2, chunk_indices).transpose(1, 2)`` shape)."""
    raw_frame_indices = chunk_indices * WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR
    obs_pixels = video.index_select(2, raw_frame_indices)
    return (
        _encode_frames_independently(vae, obs_pixels, device=device)
        .to(dtype=torch_dtype)
        .transpose(1, 2)
        .contiguous()
    )


def build_mot_training_inputs(
    *,
    vae,
    prompter,
    device: torch.device,
    torch_dtype: torch.dtype,
    data: Dict[str, Any],
    action_horizon: int,
    action_chunk_size: int,
    video_stride: int,
    num_history_frames: int = 0,
    chunk_relative: bool = False,
    action_chunk_start_proprio: bool = False,
    event_zero_rope: bool = False,
    history_stride: Optional[int] = None,
    video_rope_frame_stride: Optional[int] = None,
    text_caption_key: Optional[str] = None,
    action_target_space: str = "chunk_relative",
    joint_history_chunks: int = 0,
    rolling_context: bool = False,
    context_actions: bool = False,
    context_dropout: float = 0.0,
    action_context_chunks: Optional[int] = None,
    history_clip: bool = False,
    batch_video_history: bool = False,
    mosaic_layout: str = "top_320x384",
    image_encoder=None,
) -> Dict[str, torch.Tensor]:
    """Build the ``mot_training_loss`` input dict from one raw
    ``vga_mot``-epilogue batch (already on ``device``, e.g. via
    ``move_batch_to_device`` -- this function does not itself move tensors
    onto ``device``, only creates new ones there).

    ``chunk_relative``: when True, discards ``data["action"]`` (x2robot_
    dataset_v2's own t0-window-relative z-scored target) and reads
    ``data["mot_chunk_relative_action"]`` instead -- an ALREADY chunk-start-
    anchored, ALREADY z-scored target x2robot_dataset_v2's own
    ``ChunkRelativeEE20ActionProcessor`` computes at row-assembly time (from
    that row's own ``unnorm_proprioception``/``unnorm_action``, normalized
    with stats resolved per-row from ``episode.episode_type``). Set
    ``processors.action.params.chunk_relative_targets`` in the data yml to
    produce it (see that processor's own docstring,
    ``x2robot_dataset_v2/processors/action/
    chunk_relative_ee20_action_processor.py``) -- this function does not
    re-derive or re-normalize anything itself, it only reads the key.

    ``action_target_space`` (only under ``chunk_relative=True``): which of
    that processor's two target keys to read -- ``"chunk_relative"``
    (``data["mot_chunk_relative_action"]``) or ``"absolute"``
    (``data["mot_absolute_action"]``, the absolute pose each step moves to,
    z-scored with the absolute-state stats; the processor's own
    ``chunk_relative_targets.target_space``). The processor emits exactly
    one of the two, so a data/model disagreement is a missing key here.

    ``action_chunk_start_proprio``: when True, reads ``data["mot_proprio_
    chunk_start"]`` (``[B, num_chunks, 20]``, one z-scored absolute ee state
    per chunk, same processor/config knob as above) for
    ``WanVideoPipeline._mot_training_loss``'s ``mot_proprio_encoder`` to
    consume. No raw-units fallback: a missing key must raise, not silently
    feed unnormalized units to a proprio encoder that only ever sees
    z-scored inputs.

    ``event_zero_rope``/``history_stride``/``video_rope_frame_stride``: see
    ``mot_history_and_window_position_ids``'s own docstring -- forwarded
    verbatim (only meaningful when ``num_history_frames > 0``; the no-
    history branch below never computes position ids at all).
    """
    obs_views = _camera_views(data["obs"], data["camera_names"])
    next_views = _camera_views(data["next_obs"], data["camera_names"])

    clip_views = []
    for camera in _CAMERA_ORDER:
        clip = torch.cat((obs_views[camera], next_views[camera]), dim=1)
        clip_views.append(
            _sampled_window(
                clip, action_horizon=action_horizon, video_stride=video_stride
            )
        )
    video = _mosaic(clip_views, mosaic_layout).to(dtype=torch_dtype)
    num_rgb_frames = int(video.shape[2])
    batched_history_raw = None
    planner_latents = None
    if batch_video_history:
        if not (rolling_context and history_clip and event_zero_rope and num_history_frames > 0):
            raise ValueError("batch_video_history requires rolling history clips and event-zero RoPE")
        from .rolling_context import rolling_clips

        history_source = data.get("video_history_obs")
        valid_len = data.get("video_history_valid_len")
        if history_source is None or valid_len is None:
            raise ValueError("batch_video_history requires history pixels and validity")
        history_by_camera = _camera_views(history_source, data["camera_names"])
        batched_history_raw = _mosaic([history_by_camera[c] for c in _CAMERA_ORDER], mosaic_layout).to(dtype=torch_dtype)
        planner_pixels, _ = rolling_clips(
            batched_history_raw, valid_len, video, num_chunks=1,
        )
        if planner_pixels[:, 0].shape != video.shape:
            raise ValueError("batch_video_history requires equal window/history pixel shapes")
        both = vae.encode(torch.cat((video, planner_pixels[:, 0]), dim=0), device=device).to(dtype=torch_dtype)
        input_latents, planner_latents = both.chunk(2, dim=0)
    else:
        input_latents = vae.encode(video, device=device).to(dtype=torch_dtype)
    num_video_frames = int(input_latents.shape[2])

    valid = data.get("action_valid_mask")
    if valid is None:
        valid = data["dof_mask"].bool().any(dim=-1)
        valid = _pad_steps(valid.to(torch.float32), action_horizon).bool()
    else:
        valid = _pad_steps(valid.to(torch.float32), action_horizon).bool()
        valid = valid & _pad_steps(
            data["dof_mask"].to(torch.float32), action_horizon
        ).bool().any(dim=-1)

    # image_is_pad is RAW-SAMPLED-FRAME granularity (matching `video.shape[2]`,
    # BEFORE VAE encoding) -- compute_video_loss_per_sample's own
    # image_pad_to_video_latent_pad does the causal-VAE frame->latent
    # folding, mirroring how the causal VAE itself groups frames.
    # Master-only lag can invalidate an action at either boundary without
    # invalidating the real video frame on the unshifted observation timeline.
    observation_valid = data.get("observation_valid_mask")
    if observation_valid is None:
        observation_valid = valid
    else:
        observation_valid = _pad_steps(observation_valid.float(), action_horizon).bool()
    image_valid = torch.ones(
        (valid.shape[0], num_rgb_frames), dtype=torch.bool, device=valid.device
    )
    for video_index in range(1, num_rgb_frames):
        image_valid[:, video_index] = observation_valid[
            :, video_index * video_stride - 1
        ]

    if chunk_relative:
        if action_target_space not in _ACTION_TARGET_KEYS:
            raise ValueError(
                f"action_target_space must be one of {sorted(_ACTION_TARGET_KEYS)}, "
                f"got {action_target_space!r}"
            )
        target_key = _ACTION_TARGET_KEYS[action_target_space]
        mot_action_target = data.get(target_key)
        if mot_action_target is None:
            raise ValueError(
                f"chunk_relative=True with action_target_space={action_target_space!r} "
                f"requires data[{target_key!r}] -- set processors.action.params."
                f"chunk_relative_targets (target_space: {action_target_space}) in the "
                "data yml (x2robot_dataset_v2.processors.action."
                "chunk_relative_ee20_action_processor.ChunkRelativeEE20ActionProcessor)."
            )
        action = _pad_steps(mot_action_target, action_horizon).to(dtype=torch_dtype)
    else:
        action = _pad_steps(data["action"], action_horizon).to(dtype=torch_dtype)

    proprio_chunk_start = None
    proprio_chunk_start_mask = None
    if action_chunk_start_proprio:
        mot_proprio_chunk_start = data.get("mot_proprio_chunk_start")
        if mot_proprio_chunk_start is None:
            raise ValueError(
                "action_chunk_start_proprio=True requires "
                "data['mot_proprio_chunk_start'] -- set processors.action.params."
                "chunk_relative_targets in the data yml (x2robot_dataset_v2."
                "processors.action.chunk_relative_ee20_action_processor."
                "ChunkRelativeEE20ActionProcessor)."
            )
        proprio_chunk_start = mot_proprio_chunk_start.to(dtype=torch_dtype)
        proprio_chunk_start_mask = data.get("mot_proprio_chunk_start_mask")

    prompts = data.get("instruction") or data.get("caption")
    if not prompts:
        raise ValueError("build_mot_training_inputs requires instruction/caption text")
    # No explicit no_grad(): matches wall_x/model/vga/pipeline/units.py's own
    # pipe.vae.encode/pipe.prompter.encode_prompt call sites, which don't
    # wrap either -- both are frozen at construction, so nothing here would
    # accumulate gradients regardless.
    context = prompter.encode_prompt(list(prompts), device=device).to(dtype=torch_dtype)

    # Per-DOF target validity [B, T, D] (`action_loss_per_token`): the
    # chunk-relative processor's own target mask when it emits one
    # (`missing_dof: mask` -- chunk-start validity folded in), else the raw
    # dof_mask; a pad step masks every dim.
    dof_mask = data.get("mot_action_dof_mask")
    if dof_mask is None:
        dof_mask = data["dof_mask"]
    action_dof_mask = (
        _pad_steps(dof_mask.to(torch.float32), action_horizon).bool()
        & valid[:, :, None]
    )
    # Loss supervision must never erase the real clean action/visual prefix.
    action_supervised = data.get("action_supervision_mask")
    if action_supervised is not None:
        action_supervised = _pad_steps(action_supervised.float(), action_horizon).bool()
        valid = valid & action_supervised
        action_dof_mask = action_dof_mask & action_supervised[:, :, None]
    video_supervised = data.get("observation_supervision_mask")
    if video_supervised is not None:
        video_supervised = _pad_steps(video_supervised.float(), action_horizon).bool()
        for video_index in range(1, num_rgb_frames):
            image_valid[:, video_index] &= video_supervised[
                :, video_index * video_stride - 1
            ]
    inputs: Dict[str, torch.Tensor] = {
        "input_latents": input_latents,
        "context": context,
        "action": action,
        "action_is_pad": ~valid,
        "normalize_action_supervision": "action_supervised" in data,
        "action_dof_mask": action_dof_mask,
        "image_is_pad": ~image_valid,
    }
    if image_encoder is not None:
        from .i2v_conditioning import build_i2v_condition, encode_clip_image
        inputs["i2v_condition"] = build_i2v_condition(
            vae, image_encoder, video[:, :, 0], num_video_frames,
            device=device, dtype=torch_dtype,
        )
        if num_history_frames and not (rolling_context and history_clip):
            raise ValueError("I2V history currently requires rolling_context and history_clip")
    if "takeover_prefix_steps" in data:
        from .recovery_prefix import clean_video_prefix_mask

        inputs["video_clean_prefix_mask"] = clean_video_prefix_mask(
            data["takeover_prefix_steps"],
            batch_size=action.shape[0],
            num_frames=num_video_frames,
            steps_per_latent=action_horizon // (num_video_frames - 1),
            device=input_latents.device,
        )
    camera_valid_mask = data.get("camera_valid_mask")
    if camera_valid_mask is not None:
        # A rig missing a required view got that tile black-filled upstream
        # (video_required_views): keep it out of the video targets.
        video_spatial_valid = build_mosaic_view_valid_mask(
            camera_valid_mask_tensor(camera_valid_mask, device),
            (int(input_latents.shape[3]), int(input_latents.shape[4])),
            layout=mosaic_layout,
        )
        if video_spatial_valid is not None:
            inputs["video_spatial_valid"] = video_spatial_valid
    if proprio_chunk_start is not None:
        inputs["mot_proprio_chunk_start"] = proprio_chunk_start
        if proprio_chunk_start_mask is not None:
            # [B, chunks, D], 0 = this row/dim has no proprioception (missing DOF,
            # or the data yml's `proprio_drop_domains`); read by the token_add route.
            inputs["mot_proprio_chunk_start_mask"] = proprio_chunk_start_mask

    if text_caption_key is not None:
        # Event-caption text tower (wall_x/model/vga/mot/text_tower.py):
        # pass the raw per-row caption strings through; rows without one
        # (missing key, None, or blank) become None -- a caption-less row
        # still runs through the text tower (all-[MASK] canvas, no CE).
        # A plain list of str/None: the frozen-input prefetch's tensor walk
        # ignores non-tensor leaves, so this rides along untouched.
        batch_size = int(input_latents.shape[0])
        if text_caption_key not in data:
            # Fail loudly: a key the batch never carries would silently make
            # every row caption-less (CE 0 forever) -- point at the config.
            raise ValueError(
                f"model.mot_text_caption_key={text_caption_key!r} is not a key of "
                f"this batch (keys: {sorted(data)}); with today's x2robot_dataset_v2 "
                "text processors the resolved caption lands in 'instruction'."
            )
        raw_captions = data[text_caption_key]
        if raw_captions is None:
            raw_captions = [None] * batch_size
        if len(raw_captions) != batch_size:
            raise ValueError(
                f"data[{text_caption_key!r}] has {len(raw_captions)} entries for a "
                f"batch of {batch_size}."
            )
        inputs["mot_event_caption"] = [
            None if c is None or not str(c).strip() else str(c) for c in raw_captions
        ]
        # The task instruction (the same text the T5 prompt is rendered from)
        # goes into the text tower's chat prompt.
        inputs["mot_task_instruction"] = [str(p) for p in prompts]
        if "task_state_phase" in data:
            inputs["mot_task_state_targets"] = {
                name: data.get("task_state_" + name)
                for name in ("phase", "boundary", "current_caption", "next_caption")
            }

    rolling_raw = None
    if num_history_frames > 0:
        history_source = data.get("video_history_obs")
        valid_len = data.get("video_history_valid_len")
        if history_source is None or valid_len is None:
            raise ValueError(
                "num_history_frames > 0 requires data['video_history_obs']/"
                "['video_history_valid_len'] -- is the data yml's "
                "processors.epilogue.type 'vga_mot' with num_history_frames > 0?"
            )
        history_by_camera = _camera_views(history_source, data["camera_names"])
        history_views = [history_by_camera[camera] for camera in _CAMERA_ORDER]
        current_frame_index = None
        history_frame_indices = None
        if history_clip:
            if not event_zero_rope:
                raise ValueError("history_clip=True requires event_zero_rope=True")
            raw_frames = clip_raw_frames(num_history_frames)
            history_raw = (batched_history_raw if batched_history_raw is not None
                           else _mosaic(history_views, mosaic_layout).to(dtype=torch_dtype))
            if int(history_raw.shape[2]) != raw_frames:
                raise ValueError(
                    "history_clip=True: the data yml must deliver exactly "
                    f"{raw_frames} raw history frames (= (mot_num_history_frames - 1) x "
                    f"{WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR}) for {num_history_frames} "
                    f"history latents, got {int(history_raw.shape[2])}."
                )
            raw_valid_len = valid_len.to(device=history_raw.device).clamp(0, raw_frames)
            rolling_raw = (history_raw, raw_valid_len)
            current_frame = video[:, :, 0]
            if rolling_context:
                # The rolling context encodes the planner's clip itself
                # (build_rolling_context_inputs, below) and the loss reads only
                # that; encoding the same 65-frame clip here as well was one
                # whole VAE pass per sample thrown away. The legacy joint-history
                # path still needs it.
                history_latents = None
            else:
                history_pixels = assemble_clip(
                    edge_fill_history(history_raw, raw_valid_len, current_frame),
                    current_frame,
                )
                history_latents = vae.encode(history_pixels, device=device).to(
                    dtype=torch_dtype
                )
                if int(history_latents.shape[2]) != num_history_frames:
                    raise ValueError(
                        "history_clip=True: the VAE returned "
                        f"{int(history_latents.shape[2])} history latents for a "
                        f"{raw_frames + 1}-frame clip, expected {num_history_frames}."
                    )
            clamped_valid_len = clip_valid_latents(raw_valid_len, raw_frames)
            bounds = data.get("mot_action_chunk_bounds")
            current_step = (
                bounds[:, 0, 0].long()
                if bounds is not None
                else torch.zeros(
                    history_raw.shape[0],
                    dtype=torch.long,
                    device=history_raw.device,
                )
            )
            inputs["history_observation_steps"] = clip_observation_steps(
                current_step.to(history_raw.device),
                num_latents=num_history_frames,
                latent_steps=WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR * int(history_stride),
            )
            inputs["history_observation_valid"] = torch.arange(
                num_history_frames, device=history_raw.device
            )[None, :] >= (num_history_frames - clamped_valid_len)[:, None].to(
                history_raw.device
            )
        else:
            history_pixels = _left_pad_history(
                _mosaic(history_views, mosaic_layout), num_history_frames
            ).to(dtype=torch_dtype)
            history_latents = _encode_frames_independently(
                vae, history_pixels, device=device
            ).to(dtype=torch_dtype)
            clamped_valid_len = valid_len.clamp(max=num_history_frames)
        if event_zero_rope and not history_clip:
            current_frame_index = data.get("video_current_frame_index")
            history_frame_indices = data.get("video_history_frame_indices")
            if current_frame_index is None or history_frame_indices is None:
                raise ValueError(
                    "event_zero_rope=True requires data['video_current_frame_index']/"
                    "['video_history_frame_indices'] -- these come from "
                    "x2robot_dataset_v2's MotHistoryEpilogueProcessor (processors."
                    "epilogue.type 'vga_mot') and are emitted whenever "
                    "num_history_frames > 0, independent of this flag."
                )
        history_ids, window_ids = mot_history_and_window_position_ids(
            num_history_frames=num_history_frames,
            num_video_frames=num_video_frames,
            device=input_latents.device,
            event_zero_rope=event_zero_rope,
            history_stride=history_stride if event_zero_rope else None,
            video_rope_frame_stride=(
                video_rope_frame_stride if event_zero_rope else None
            ),
            action_horizon=action_horizon if event_zero_rope else None,
            current_frame_index=current_frame_index,
            history_frame_indices=history_frame_indices,
            # Same `clamped_valid_len` fed into `inputs["video_history_
            # valid_len"]` below -- the rebase and the mask machinery must
            # agree on which slots are real for the same reason they must
            # agree on positions at all.
            video_history_valid_len=clamped_valid_len if event_zero_rope else None,
            history_clip=history_clip,
        )
        chunk_indices = compute_chunk_obs_video_indices(
            action_horizon=action_horizon,
            action_chunk_size=action_chunk_size,
            num_video_frames=num_video_frames,
        ).to(device=input_latents.device)
        inputs.update(
            {
                "history_latents": history_latents,
                "history_temporal_position_ids": history_ids,
                "main_video_temporal_position_ids": window_ids,
                "video_history_valid_len": clamped_valid_len,
            }
        )
        if not rolling_context:
            # (the rolling context replaces the chunk-start stills with per-chunk
            # clips below, so their VAE encode is skipped)
            inputs["action_obs_kv_raw_latents"] = _encode_chunk_obs_latents(
                vae, video, chunk_indices, device=device, torch_dtype=torch_dtype
            )
            inputs["action_obs_kv_latent_frame_indices"] = window_ids[chunk_indices]
    else:
        # No-history recipes still get the unconditional visual-obs K/V
        # route -- it is not gated on history being enabled (see forward.py's
        # module docstring: "applied whenever action_obs_latents_raw is
        # given, unconditionally"). Frame indices use the plain 0:F window
        # numbering (no history to continue from).
        chunk_indices = compute_chunk_obs_video_indices(
            action_horizon=action_horizon,
            action_chunk_size=action_chunk_size,
            num_video_frames=num_video_frames,
        ).to(device=input_latents.device)
        inputs["action_obs_kv_raw_latents"] = _encode_chunk_obs_latents(
            vae, video, chunk_indices, device=device, torch_dtype=torch_dtype
        )
        inputs["action_obs_kv_latent_frame_indices"] = chunk_indices

    if rolling_context and not history_clip:
        from .rolling_context import sparse_image_context_inputs

        batch_size = int(input_latents.shape[0])
        if context_actions or context_dropout or action_context_chunks != 1:
            raise ValueError("sparse rolling images require vision-only context_chunks=1/dropout=0")
        observations = _encode_chunk_obs_latents(
            vae, video, chunk_indices, device=device, torch_dtype=torch_dtype
        )
        chunk_ids = inputs["main_video_temporal_position_ids"][chunk_indices]
        inputs["rolling_context_inputs"] = sparse_image_context_inputs(
            history_latents=history_latents,
            history_valid_len=clamped_valid_len,
            chunk_observations=observations.transpose(1, 2),
            chunk_position_ids=chunk_ids[None].expand(batch_size, -1),
            chunk_size=action_chunk_size,
            video_rope_stride=video_rope_frame_stride,
        )

    if rolling_context and history_clip:
        from .rolling_context import build_rolling_context_inputs

        if rolling_raw is None:
            raise ValueError(
                "model.mot_rolling_context needs the previous-window clip history "
                "(model.mot_history_clip=True, mot_num_history_frames > 0)"
            )
        if joint_history_chunks:
            raise ValueError("rolling context replaces the joint history memory")
        history_raw, raw_valid_len = rolling_raw
        action_args = {}
        if context_actions:
            missing = [
                k for k in ("mot_history_action", "mot_history_action_valid") if k not in data
            ]
            if missing:
                raise ValueError(
                    f"model.mot_context_actions needs {missing} from the data side "
                    "(processors.action.params.history_chunks = the context length)"
                )
            action_args = dict(
                past_actions=data["mot_history_action"].to(inputs["action"]),
                past_action_valid=data["mot_history_action_valid"],
                window_actions=inputs["action"],
                window_action_valid=data["action_valid_mask"],
            )
        inputs["rolling_context_inputs"] = build_rolling_context_inputs(
            vae,
            planner_latents=planner_latents,
            image_encoder=image_encoder,
            history_raw=history_raw,
            raw_valid_len=raw_valid_len,
            window_raw=video,
            history_position_ids=inputs["history_temporal_position_ids"],
            action_rope_anchor=int(
                torch.as_tensor(inputs["main_video_temporal_position_ids"])
                .reshape(-1)[0]
                .item()
            ),
            num_chunks=action_horizon // action_chunk_size,
            chunk_size=action_chunk_size,
            device=device,
            torch_dtype=torch_dtype,
            dropout=float(context_dropout),
            drop_mask=data.get("_mot_context_drop_mask"),
            # one chunk = chunk_size / (VAE factor x video stride) clip latents
            latents_per_chunk=action_chunk_size
            // (WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR * int(video_stride)),
            action_context_chunks=action_context_chunks,
            **action_args,
        )

    if joint_history_chunks:
        from .joint_history_inputs import build_joint_history_inputs

        inputs["joint_history_inputs"] = build_joint_history_inputs(
            data,
            inputs,
            chunk_size=action_chunk_size,
            history_chunks=joint_history_chunks,
        )
    return inputs


__all__ = ["build_mot_training_inputs", "mot_history_and_window_position_ids"]
