"""Stateful synchronous chunk-AR inference policy for MoT.

``MotChunkARPolicy.step()`` denoises exactly one action chunk per call. It
video-prefills (history re-encode + a joint video+action synchronous
denoise of chunk 0) once every ``chunks_per_prefill`` calls, and serves the
window's remaining chunks by REPLAYING the prefill's own per-step video K/V
-- chunk k's denoising step ``i`` reads the SAME step ``i``'s video K/V the
prefill computed, never a fixed (e.g. terminal/fully-denoised) snapshot --
never re-running the video tower, and never persisting K/V across prefills
(history is kept server-side as RAW PIXELS and re-encoded fresh at every
prefill; see ``reset()`` for exactly what episode state means here).
Synchronous denoising ties the two towers' STEP INDEX, not a single fixed
noise level (``inference.py``'s own docstring); serving a later chunk the
prefill's terminal K/V instead of its OWN step's K/V would collapse that
per-step state to one persisted value. See ``_WindowState``'s own
docstring and the guard at this window's one read site in ``step()``.

Built entirely on ``inference.py``'s three primitives
(``mot_video_denoising_step`` / ``mot_action_denoising_step`` /
``mot_synchronous_denoising_step``) -- this module never reimplements their
per-layer math. Synchronous arm only (``mot_synchronous_denoising=True``);
no non-synchronous incremental-KV path, no chunk-KV editor. Three
conditioning routes reach the action tower; one of them is genuinely
optional at training time (gated on whether ``mot_proprio_dim`` is
configured, see ``wan_video.py::_mot_training_loss``'s ``if self.
mot_proprio_encoder is not None:``) and this module mirrors that same
optionality rather than always wiring it, unlike the other two, which are
NOT optional and this module DOES always wire:

- The visual-obs K/V route (``action_obs_kv_raw_latents``/
  ``action_obs_kv_latent_frame_indices``) is unconditional at training
  (``_mot_training_loss`` always passes both, and ``build_mot_training_
  inputs`` always populates them, history or not). At training time each
  chunk's latent is an INDEPENDENT cold-cache VAE encode of that chunk's own
  raw pixel frame (``build_training_inputs._encode_chunk_obs_latents``, the
  same ``_encode_frames_independently`` primitive this module calls below)
  -- NOT a slice of the main window's causal ``input_latents``: the WAN VAE
  is temporally causal (``feat_cache``/``feat_idx`` persist across one
  ``vae.encode`` call), so a slice at latent index k>0 is warmed by every
  earlier frame in the window, a state serving cannot reproduce (it encodes
  its own live observation standalone, cold). Training and serving share
  the cold-cache convention; which raw frame each side reads (a ground-
  truth future frame at training vs. the live camera frame at serving)
  remains a training/serving asymmetry.
- ``action_branch_embedding`` (``pipe.mot_action_branch_embedding.
  embedding``) is unconditional and un-gated at training
  (``_mot_training_loss`` passes it with no None-check) -- a required
  constructor dependency here, not an optional extra.
- Proprioception (``ActionTower.chunk_folded_proprio_cross_attention``, fed
  via ``action_proprio_context``/``action_proprio_mask``) is OPTIONAL,
  matching training exactly: construct with ``proprio_encoder`` (the pipe's
  own ``mot_proprio_encoder`` Linear; ``None``, the default, is the
  no-proprio path) to wire it. Serving has no ground truth for a window
  still being denoised, so every chunk THIS call denoises -- the prefill's
  chunk 0 or a later chunk replaying the prefill's video K/V -- reuses THIS
  call's own ``agent_pos`` as that chunk's conditioning proprio; there is
  no rollout/prediction scheme for a chunk the caller hasn't executed yet.
  ``agent_pos`` must already
  be in the SAME z-scored convention training's ``mot_proprio_chunk_start``
  fed ``mot_proprio_encoder`` -- this class performs no normalization of
  its own (see ``step()``'s own docstring for why that is a caller
  obligation, not something invented here).

Position ids come from exactly one call site,
``build_training_inputs.mot_history_and_window_position_ids`` -- the same
function ``build_mot_training_inputs`` calls -- so neither scheme is ever
reimplemented inline in this file. Under the default ``arange`` scheme
(``event_zero_rope=False``) both outputs are computed once at construction
(the geometry is a pure function of this policy's own static config, not of
anything that changes per episode or per prefill). Under
``event_zero_rope=True`` (``wall_x.model.vga.mot.rope_anchor``'s
constant-anchor, rebased-history scheme), ``window_temporal_position_ids``
is STILL static
(the anchor is a recipe-level constant) and stays construction-time, but
``history_temporal_position_ids`` genuinely depends on real elapsed episode
time and is instead recomputed by the SAME function on every prefill inside
``step()`` -- see ``__init__``'s and ``step()``'s own comments at their
respective call sites.

Camera-mosaic composition is the caller's job: ``step()`` takes an
already-mosaic'd ``[B, 3, H, W]`` pixel tensor in the ``[-1, 1]`` convention
``build_training_inputs.py::_mosaic`` produces for one frame, not a raw
multi-camera dict.

FSDP2: every block (video and action) is its own FSDP2 unit and every step
here runs through that block's own ``__call__`` (``inference.py`` ->
``forward.py``'s ``_run_video_block``/``_run_action_block``), so the
between-prefill action-only branch unshards exactly the action blocks it
uses, like any dense forward -- no layer-group coupling to the video block
remains (see ``forward.py``'s module docstring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Any, Dict, List, Optional, Tuple

import torch

from wall_x.model.vga.modeling.base import WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR

_VAE_F = WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR
_UNSET = object()   # "use the policy's own default" for keyword arguments where None is a value
from wall_x.model.vga.modeling.wan_dit import WanModel

from .action_chunk_geometry import compute_chunk_obs_video_indices
from .action_tower import ActionTower
from .action_video_kv_window import resolve_action_video_kv_window
from .attention import dense_video_self_attention_mask
from .build_training_inputs import (
    _encode_frames_independently,
    _left_pad_history,
    mot_history_and_window_position_ids,
)
from .forward import prefill_clean_obs_kv_cache, prefill_video_history_kv_cache
from .history_clip import (
    ClipFrameBuffer,
    assemble_clip,
    clip_observation_steps,
    clip_raw_frames,
    clip_valid_latents,
)
from .history import (
    build_history_video_frame_mask,
    build_main_video_history_prefix_mask,
    expand_frame_mask_to_token_mask,
)
from .inference import (
    mot_action_denoising_step,
    mot_synchronous_denoising_step,
    mot_video_denoising_step,
)
from .loss import _video_tokens_per_frame
from .text_tower import DecodeSchedule, MotTextTower, video_progress


def mot_num_video_latent_frames(
    *,
    action_horizon: int,
    video_stride: int,
    vae_temporal_downsample_factor: int = WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR,
) -> int:
    """The main window's own latent frame count for a serving-time window
    of ``action_horizon`` raw env steps sampled every ``video_stride`` --
    there is no real future-frame pixel data to VAE-encode at serving time
    (that is exactly what the video tower generates), so this must be
    derived, not measured off a real ``vae.encode`` call.

    ``image_is_pad`` is the RAW SAMPLED (pre-VAE) frame count this
    function's own ``num_rgb_frames`` computes as an intermediate, not what
    it returns; the causal VAE fold (``t_out = 1 + (t - 1) // 4``) is what
    this function reproduces.
    """
    if video_stride <= 0:
        raise ValueError(f"video_stride must be > 0, got {video_stride}")
    if vae_temporal_downsample_factor <= 0:
        raise ValueError(
            f"vae_temporal_downsample_factor must be > 0, got {vae_temporal_downsample_factor}"
        )
    num_rgb_frames = action_horizon // video_stride + 1
    if (num_rgb_frames - 1) % vae_temporal_downsample_factor != 0:
        raise ValueError(
            f"action_horizon={action_horizon} video_stride={video_stride} gives "
            f"num_rgb_frames={num_rgb_frames}, not a legal "
            f"{vae_temporal_downsample_factor}n+1 VAE input."
        )
    return 1 + (num_rgb_frames - 1) // vae_temporal_downsample_factor


def _build_history_kv_and_mask(
    dit: WanModel,
    *,
    history_pixels: Optional[torch.Tensor] = None,
    history_latents: Optional[torch.Tensor] = None,
    history_temporal_position_ids: torch.Tensor,
    context: torch.Tensor,
    valid_history_len: torch.Tensor,
    num_history_frames: int,
    num_video_frames: int,
    tokens_per_frame: int,
    video_attention_mask_mode: str,
    vae: Any,
    device: torch.device,
    torch_dtype: torch.dtype,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
    """Mirrors ``mot_training_loss``'s (``loss.py``) history K/V + main-
    window prefix-mask construction.

    Deliberately does NOT replicate that function's ``eff_hist``-based
    trimming (``history_latents[:, :, -eff_hist:]``): every slot that
    trimming would drop is excluded from every consumer's attention anyway
    (``build_history_video_frame_mask``'s own ``valid_frames_k``/
    ``valid_frames_q`` gating, ``build_main_video_history_prefix_mask``'s
    ``valid_frame_mask``), so processing the full right-zero-padded
    ``num_history_frames`` buffer is numerically equivalent for every
    position that is actually read, and simpler here where one small window
    is built per call rather than a batch-optimized training step.
    """
    if history_latents is None:
        if history_pixels is None:
            raise ValueError("either history_pixels or history_latents is required")
        history_latents = _encode_frames_independently(
            vae, history_pixels, device=device
        ).to(dtype=torch_dtype)
    frame_mask = build_history_video_frame_mask(
        num_history_frames=num_history_frames,
        valid_history_len=valid_history_len,
        device=device,
    )
    history_self_mask = expand_frame_mask_to_token_mask(frame_mask, tokens_per_frame)
    history_kv_cache = prefill_video_history_kv_cache(
        dit,
        history_latents=history_latents,
        history_temporal_position_ids=history_temporal_position_ids,
        context=context,
        history_self_attention_mask=history_self_mask,
    )
    video_seq_len_q = num_video_frames * tokens_per_frame
    prefix_mask = build_main_video_history_prefix_mask(
        valid_history_len=valid_history_len,
        num_history_frames=num_history_frames,
        video_tokens_per_frame=tokens_per_frame,
        video_seq_len_q=video_seq_len_q,
        device=device,
    )
    window_self_mask = (
        dense_video_self_attention_mask(
            num_frames=num_video_frames,
            tokens_per_frame=tokens_per_frame,
            video_attention_mask_mode=video_attention_mask_mode,
            device=device,
        )
        .unsqueeze(0)
        .expand(valid_history_len.shape[0], -1, -1)
    )
    history_attention_mask = torch.cat([prefix_mask, window_self_mask], dim=2)
    return history_kv_cache, history_attention_mask


def describe_unusable_video_step_cache(
    cache: Any,
    *,
    num_inference_steps: Optional[int] = None,
    num_layers: Optional[int] = None,
) -> Optional[str]:
    """Why ``_WindowState.video_kv_cache`` cannot be replayed step-by-step,
    or ``None`` if it can: one entry per denoising step (index ``i`` is
    step ``i``'s own video K/V, at that step's own noise level), each a
    sequence of ``num_layers`` ``(k, v)`` tuples, with the step count equal
    to ``num_inference_steps``.

    ``action_video_kv_window="full_window"`` requires a well-defined video
    K/V at EVERY action denoising step, so a chunk-1+ call must refuse a
    cache whose shape it cannot trust rather than silently reuse whatever
    is at hand (e.g. index out of range, or a stale/short cache left over
    from a differently-configured run). K/V is a plain ``(k, v)`` tuple per
    layer.
    """
    if cache is None:
        return "absent"
    if not isinstance(cache, (list, tuple)):
        return f"not a sequence of per-step entries (got {type(cache).__name__})"
    if len(cache) == 0:
        return "empty -- no denoising step was cached"
    if num_inference_steps is not None and len(cache) != int(num_inference_steps):
        return (
            f"built for {len(cache)} denoising steps, but this call asks for "
            f"{int(num_inference_steps)} -- the video prefill's step schedule "
            "and this chunk's own step schedule must match 1:1"
        )
    for index, step_entry in enumerate(cache):
        if not isinstance(step_entry, (list, tuple)):
            return (
                f"step {index} is {type(step_entry).__name__}, not a sequence "
                "of per-layer (k, v) entries"
            )
        if not step_entry:
            return f"step {index} carries no layers"
        if num_layers is not None and len(step_entry) != int(num_layers):
            return (
                f"step {index} carries {len(step_entry)} layers, but the "
                f"action tower has {int(num_layers)}"
            )
        for layer in step_entry:
            if not isinstance(layer, (tuple, list)) or len(layer) != 2:
                return f"step {index} has a layer entry that is not a (k, v) pair"
            k, v = layer
            if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
                return f"step {index} has a layer whose k/v is not a tensor"
    return None


@dataclass
class _WindowState:
    """Retained across ``step()`` calls within ONE prefill window; a fresh
    prefill overwrites it wholesale. Not touched by ``reset()`` directly --
    ``reset()`` drops the reference (see its own docstring).

    ``video_kv_cache``: under synchronous denoising, action step ``i`` must
    read video step ``i``'s OWN K/V (see ``describe_unusable_video_step_
    cache``'s own docstring for why) -- so this is the FULL per-step list
    the prefill's denoising loop built (index ``i`` == that step's video
    K/V), never collapsed to the terminal (fully-denoised) snapshot. Kept
    only when a later chunk of this window will actually read it
    (``chunks_per_prefill > 1``); ``None`` otherwise -- retaining
    ``num_inference_steps`` full video-K/V snapshots instead of one is not
    free (see ``step()``'s own comment at the append site)."""

    video_kv_cache: Optional[List[List[Tuple[torch.Tensor, torch.Tensor]]]]
    video_tokens_per_frame: int
    action_text_context: torch.Tensor
    next_chunk_index: int
    # Chunk-causal action tower only: the raw obs latent each decoded chunk
    # started from (`[B, 1, C, H, W]` per chunk) and each chunk's decoded
    # normalized actions (`[B, chunk_size, action_dim]`), in chunk order --
    # chunk n's obs blocks 0..n and clean prefix 0..n-1.
    obs_latents: Optional[List[torch.Tensor]] = None
    decoded_chunks: Optional[List[torch.Tensor]] = None
    #: The event caption the text tower decoded for this window (one string
    #: per batch row), ``None`` when the policy runs without a text tower.
    caption: Optional[List[str]] = None


class MotChunkARPolicy:
    """Synchronous MoT chunk-AR closed-loop policy. See this module's own
    docstring for scope and the FSDP2 note. Construct with the model's
    real ``dit``/``mot_action_tower``/``vae``/``prompter``/MoT schedulers/
    ``mot_action_branch_embedding.embedding`` -- this class does no
    checkpoint loading or config resolution of its own.

    ``action_horizon`` and ``chunks_per_prefill`` are deliberately two
    independent constructor arguments, not one derived from the other:
    ``action_horizon`` is a fixed property of the checkpoint (its own
    ``model.mot_action_horizon``, the window span training built this
    architecture's RoPE/chunk-obs geometry from), while ``chunks_per_
    prefill`` is a serving-cadence choice (how many of that window's
    chunks to execute before regenerating a fresh one) -- a caller is free
    to replan more often than the trained window's own chunk count, never
    to ask for more chunks than it holds (enforced in ``__init__``).

    ``enable_visual_obs_kv`` (default ``True``): the visual-obs K/V route
    (this module's own docstring above) is built and passed. Set ``False``
    only to serve a
    checkpoint whose action tower was trained with that route absent (e.g.
    no ``action_obs_kv_proj`` in the checkpoint) -- ``forward.py``/
    ``inference.py`` already gate the whole route on
    ``action_obs_latents_raw is not None`` (omits it, not zeros), so this
    flag only controls whether this class ever supplies it.

    ``clean_obs_context`` (default ``False``, ``model.mot_clean_obs_context``):
    the obs blocks observed so far in the window (chunks ``0..n``) go through
    the video tower once per chunk at timestep 0, frame-causal
    (``forward.prefill_clean_obs_kv_cache``), and reach both call sites as
    ``obs_kv_cache`` in place of the raw latents; the tower reads them with
    ``visual_obs_causal`` (chunk n sees blocks <= n). The window's cached
    video K/V stay valid: the noisy window never reads these blocks.

    ``proprio_encoder`` (default ``None``) mirrors training's own
    optionality for the proprio cross-attention route (this module's own
    docstring above): pass the pipe's own ``mot_proprio_encoder`` (a
    ``nn.Linear(mot_proprio_dim, text_dim)``, ``None`` when the checkpoint
    was trained without ``mot_proprio_dim`` configured) to condition every
    chunk on ``step()``'s own ``agent_pos`` argument. With ``None`` (the
    default) neither ``action_proprio_context`` nor ``action_proprio_mask``
    is ever built or passed, matching a checkpoint trained without this
    route.

    ``event_zero_rope`` (default ``False``) selects the video RoPE position
    convention -- see this module's own docstring and ``build_training_
    inputs.mot_history_and_window_position_ids``'s docstring for the full
    scheme. ``False`` is plain ``arange`` positions. ``True`` requires both
    ``history_stride``
    and ``video_rope_frame_stride`` (below); this MUST match the value the
    checkpoint was actually trained under (``model.mot_event_zero_rope``,
    checkpoint-carried config) -- serving a checkpoint under the wrong
    convention is silently, catastrophically wrong (RoPE positions the
    weights were never trained to interpret), so this is never something to
    infer or default-guess at a call site.

    ``history_stride`` (default ``None``) is the raw env-step spacing
    between consecutive history frames (``model.mot_history_stride``, the
    checkpoint's data yml ``processors.epilogue.params.history_stride``).
    This policy captures one live frame into its history buffer every
    ``history_stride`` env steps -- at chunk boundaries, so it must be a
    multiple of ``action_chunk_size`` -- independent of the prefill cadence
    (``chunks_per_prefill * action_chunk_size <= action_horizon``, at most
    one window per prefill). With no stride given (deployments that predate the
    parameter) one frame is captured per prefill.

    ``video_rope_frame_stride`` (default ``None``) is the raw-env-step-to-
    RoPE-unit divisor ``event_zero_rope``'s anchor/rebase math uses
    (``model.mot_video_rope_stride``). Only meaningful under
    ``event_zero_rope=True``; passing it without ``event_zero_rope=True``
    raises.
    """

    def __init__(
        self,
        dit: WanModel,
        action_tower: ActionTower,
        vae: Any,
        prompter: Any,
        video_scheduler: Any,
        action_scheduler: Any,
        action_branch_embedding: torch.Tensor,
        *,
        chunks_per_prefill: int,
        action_chunk_size: int,
        action_horizon: int,
        video_stride: int,
        num_history_frames: int = 0,
        num_inference_steps: int = 50,
        video_attention_mask_mode: str = "bidirectional",
        enable_visual_obs_kv: bool = True,
        proprio_encoder: Optional[torch.nn.Module] = None,
        proprio_route: str = "cross_attn",
        video_infer_shift_override: Optional[float] = None,
        action_infer_shift_override: Optional[float] = None,
        event_zero_rope: bool = False,
        history_stride: Optional[int] = None,
        video_rope_frame_stride: Optional[int] = None,
        text_tower: Optional[MotTextTower] = None,
        text_edge_step: Optional[int] = None,
        text_decode_mode: str = "allmask",
        text_decode_threshold: float = 0.9,
        text_decode_min_commit: int = 1,
        text_decode_extra_steps: int = 4,
        text_decode_remask_budget: int = 0,
        text_decode_remask_threshold: float = 0.5,
        text_decode_remask_end: float = 0.9,
        action_chunk_causal: bool = False,
        clean_obs_context: bool = False,
        joint_history_chunks: int = 0,
        history_clip: bool = False,
        action_reads: str = "memory",
        rolling_context: bool = False,
        context_actions: bool = False,
        action_context_chunks: Optional[int] = None,
        image_encoder=None,
    ):
        self.joint_history_chunks = int(joint_history_chunks)
        self.image_encoder = image_encoder
        if dit.has_image_input:
            if image_encoder is None:
                raise ValueError("Wan2.1 I2V policy requires the checkpoint's CLIP encoder")
            if not (rolling_context and history_clip) or clean_obs_context or joint_history_chunks:
                raise ValueError("I2V policy supports rolling clip history without clean_obs_context/joint_history")
        self.history_clip = bool(history_clip)
        # model.mot_rolling_context / mot_context_actions / mot_action_context_chunks
        # (mot/rolling_context.py): every chunk's past is the clip ending at that
        # chunk, rebuilt per call, `action_context_chunks` chunks long (None = the
        # whole window, like the planner's) -- checkpoint-carried facts, never a
        # serving-side choice.
        self.rolling_context = bool(rolling_context)
        self.context_actions = bool(context_actions)
        self.action_context_chunks = (
            None if action_context_chunks is None else int(action_context_chunks)
        )
        if self.context_actions and not self.rolling_context:
            raise ValueError("context_actions needs rolling_context=True")
        if self.action_context_chunks is not None and not self.rolling_context:
            raise ValueError("action_context_chunks needs rolling_context=True")
        if self.rolling_context and (
            self.joint_history_chunks
            or clean_obs_context
            or not action_chunk_causal
            or not event_zero_rope
            or num_history_frames < 2
            or (proprio_encoder is not None and proprio_route != "token_add")
        ):
            raise ValueError(
                "rolling_context requires history_clip, event-zero RoPE and a "
                "chunk-causal tower, and excludes joint_history_chunks, "
                "clean_obs_context and the proprio cross-attention route"
            )
        if self.rolling_context and not self.history_clip:
            if (self.context_actions or self.action_context_chunks != 1
                    or int(history_stride or 0) != int(action_chunk_size)
                    or int(num_history_frames) * int(action_chunk_size) != int(action_horizon)):
                raise ValueError("sparse rolling context requires one still per chunk and action_context_chunks=1")
        # the modes in which the past reaches the action tower as a memory prefix
        # instead of obs blocks / a clean action prefix
        self._memory_mode = bool(self.joint_history_chunks) or self.rolling_context
        if action_reads not in ("memory", "own_obs"):
            raise ValueError(
                f"action_reads must be 'memory' or 'own_obs', got {action_reads!r}"
            )
        if action_reads != "memory" and not self.joint_history_chunks:
            raise ValueError("action_reads needs joint_history_chunks > 0")
        self.action_reads = str(action_reads)
        if self.joint_history_chunks < 0:
            raise ValueError("joint_history_chunks must be nonnegative")
        if proprio_route not in ("cross_attn", "token_add"):
            raise ValueError(f"proprio_route must be cross_attn or token_add, got {proprio_route!r}")
        # model.mot_proprio_route: "token_add" adds the encoded chunk-start
        # proprio to the noisy action tokens (works with joint history);
        # "cross_attn" is the original cross-attention route (does not).
        self.proprio_route = proprio_route
        if self.joint_history_chunks and (
            not action_chunk_causal
            or not event_zero_rope
            or num_history_frames < 1
            or (proprio_encoder is not None and proprio_route != "token_add")
            or text_tower is not None
        ):
            raise ValueError(
                "joint history requires chunk-causal event-zero history without a text "
                "tower, and proprio only through proprio_route='token_add'"
            )
        # Event-caption text tower (wall_x/model/vga/mot/text_tower.py),
        # optional: when given, every prefill runs the caption canvas in
        # lockstep with the video denoising -- all-[MASK] at the first step,
        # committed by confidence over the steps (`MotTextTower.decode_
        # update`) -- and the window's caption is returned by `step()`.
        # `text_edge_step` is the CHECKPOINT's own global step (its
        # global_step.pth), so the text->video bias is exactly the one the
        # weights were trained under at that step; never a guess.
        if text_tower is not None and text_edge_step is None:
            raise ValueError(
                "MotChunkARPolicy: text_tower requires text_edge_step (the checkpoint's "
                "own global step, from its global_step.pth)."
            )
        # `text_decode_mode` (text_tower.py v2 decoder, `MotTextTower.decode_
        # step`): "lockstep" commits canvas tokens WHILE they condition the
        # video, on the checkpoint's own commit window over the video's
        # progress 1 - sigma (the same map training bounded its masks with),
        # by confidence (`text_decode_threshold`, at least `text_decode_min_
        # commit` per step) inside the leftmost unfinished block, `<|im_end|>`
        # pinning the tail to pad; "allmask" keeps the whole
        # canvas [MASK] at every video step (the trained "no caption" state,
        # the video is never influenced by the text). Both modes then run
        # `text_decode_extra_steps` text passes on the finished video to fill
        # whatever is still masked -- never a one-shot completion.
        if text_decode_mode not in TEXT_DECODE_MODES:
            raise ValueError(
                f"MotChunkARPolicy: text_decode_mode must be one of {TEXT_DECODE_MODES}, "
                f"got {text_decode_mode!r}."
            )
        self.text_decode_mode = text_decode_mode
        # v3 revise (`text_decode_remask_*`, text_tower.DecodeSchedule): up to
        # `remask_budget` committed caption tokens per step (fewer as the video
        # cleans up, none from progress `remask_end`) whose current prediction
        # disagrees with them or falls under `remask_threshold` are re-masked and
        # re-decoded at the next step from the cleaner video. 0 = never revise.
        self.text_decode = DecodeSchedule(
            threshold=float(text_decode_threshold),
            min_commit=int(text_decode_min_commit),
            extra_steps=int(text_decode_extra_steps),
            remask_budget=int(text_decode_remask_budget),
            remask_threshold=float(text_decode_remask_threshold),
            remask_end=float(text_decode_remask_end),
        )
        # Chunk-causal action tower (model.mot_action_chunk_causal): chunk n's
        # action tokens read the obs blocks of chunks <= n and the decoded chunks
        # < n of the same window (see step()).
        self.action_chunk_causal = bool(action_chunk_causal)
        self.text_tower = text_tower
        self.text_edge_step = None if text_edge_step is None else int(text_edge_step)
        if chunks_per_prefill < 1:
            raise ValueError(
                f"chunks_per_prefill must be >= 1, got {chunks_per_prefill}"
            )
        if num_inference_steps < 1:
            raise ValueError(
                f"num_inference_steps must be >= 1, got {num_inference_steps}"
            )
        if num_history_frames < 0:
            raise ValueError(
                f"num_history_frames must be >= 0, got {num_history_frames}"
            )
        if action_horizon < 1:
            raise ValueError(f"action_horizon must be >= 1, got {action_horizon}")
        if int(chunks_per_prefill) * int(action_chunk_size) > int(action_horizon):
            # Fail-close, not reshape-around: `action_horizon` is the video
            # window span the checkpoint was trained on (its own
            # `model.mot_action_horizon`); one prefill generates one window
            # and the chunks replayed from it cannot exceed it. A shorter
            # cadence (re-prefill before the window ends) is allowed.
            raise ValueError(
                f"chunks_per_prefill ({chunks_per_prefill}) * action_chunk_size "
                f"({action_chunk_size}) = {int(chunks_per_prefill) * int(action_chunk_size)} "
                f"exceeds action_horizon ({action_horizon}), the checkpoint's own "
                "video window span (model.mot_action_horizon)."
            )
        if tuple(action_branch_embedding.shape) != (2, action_tower.hidden_dim):
            raise ValueError(
                "action_branch_embedding must be [2, action_tower.hidden_dim] = "
                f"(2, {action_tower.hidden_dim}), got {tuple(action_branch_embedding.shape)}."
            )
        if not event_zero_rope and video_rope_frame_stride is not None:
            raise ValueError(
                "video_rope_frame_stride has no effect unless event_zero_rope=True."
            )
        if event_zero_rope:
            if history_stride is None or video_rope_frame_stride is None:
                raise ValueError(
                    "event_zero_rope=True requires both history_stride and "
                    "video_rope_frame_stride (rope_anchor.derive_event_zero_rope_"
                    "anchor's own inputs, both checkpoint-carried config -- see "
                    "model.mot_history_stride/model.mot_video_rope_stride)."
                )
            if num_history_frames <= 0:
                raise ValueError(
                    "event_zero_rope=True requires num_history_frames > 0 -- "
                    "rope_anchor.py's constant-anchor scheme has nothing to "
                    "rebase without history."
                )
        if self.history_clip:
            # model.mot_history_clip: history_stride is the clip's raw frame
            # spacing (frames arrive every history_stride env steps via
            # step(recent_frames=...)) and num_history_frames counts latents.
            if (
                not event_zero_rope
                or history_stride is None
                or int(num_history_frames) < 2
            ):
                raise ValueError(
                    "history_clip=True needs event_zero_rope=True, history_stride "
                    "(the clip's raw frame spacing) and num_history_frames >= 2 "
                    "history latents."
                )
            latent_steps = WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR * int(history_stride)
            if int(action_chunk_size) % int(history_stride) != 0:
                raise ValueError(
                    f"history_clip=True: action_chunk_size ({action_chunk_size}) must "
                    f"be a multiple of history_stride ({history_stride}) so every "
                    "chunk boundary is a captured frame."
                )
            if (int(num_history_frames) - 1) * latent_steps != int(action_horizon):
                raise ValueError(
                    "history_clip=True: the clip is exactly the previous window, so "
                    f"(num_history_frames - 1) x {latent_steps} = "
                    f"{(int(num_history_frames) - 1) * latent_steps} must equal "
                    f"action_horizon ({action_horizon})."
                )
        elif (
            history_stride is not None
            and int(num_history_frames) > 0
            and int(history_stride) % int(action_chunk_size) != 0
        ):
            # History frames are captured at chunk boundaries (every step()
            # call is one chunk), every `history_stride` env steps -- the
            # spacing the checkpoint's data yml sampled history at
            # (processors.epilogue.params.history_stride). Independent of the
            # prefill cadence: a stride equal to one chunk records every
            # call, a stride equal to the window records once per prefill.
            raise ValueError(
                f"history_stride ({history_stride}) must be a multiple of "
                f"action_chunk_size ({action_chunk_size}): history frames are "
                "captured at chunk boundaries."
            )

        self.dit = dit
        self.action_tower = action_tower
        self.vae = vae
        self.prompter = prompter
        self.video_scheduler = video_scheduler
        self.action_scheduler = action_scheduler
        self.action_branch_embedding = action_branch_embedding

        self.chunks_per_prefill = int(chunks_per_prefill)
        self.action_chunk_size = int(action_chunk_size)
        self.execution_steps = self.action_chunk_size
        self.video_stride = int(video_stride)
        self.num_history_frames = int(num_history_frames)
        self.num_inference_steps = int(num_inference_steps)
        self.video_attention_mask_mode = video_attention_mask_mode
        self.enable_visual_obs_kv = bool(enable_visual_obs_kv)
        self.proprio_encoder = proprio_encoder
        self.clean_obs_context = bool(clean_obs_context)
        if self.clean_obs_context and not self.enable_visual_obs_kv:
            raise ValueError(
                "MotChunkARPolicy: clean_obs_context contextualizes the visual-obs "
                "latents; it needs enable_visual_obs_kv=True."
            )
        # Both the chunk-causal prefix and the clean obs context need every
        # obs block of the window so far (`_WindowState.obs_latents`).
        self.keep_window_obs_blocks = (
            self.action_chunk_causal or self.clean_obs_context
        ) and not self._memory_mode
        self.video_infer_shift_override = video_infer_shift_override
        self.action_infer_shift_override = action_infer_shift_override
        self.event_zero_rope = bool(event_zero_rope)
        self.history_stride = (
            int(history_stride) if history_stride is not None else None
        )
        self.video_rope_frame_stride = (
            int(video_rope_frame_stride)
            if video_rope_frame_stride is not None
            else None
        )
        self._clip_buffer: Optional[ClipFrameBuffer] = (
            ClipFrameBuffer(
                raw_frames=clip_raw_frames(self.num_history_frames),
                stride=self.history_stride,
            )
            if self.history_clip
            else None
        )

        self.action_dim = int(action_tower.action_dim)
        # The checkpoint's own trained window span -- see the `ValueError`
        # above for why this is a required, independent argument rather
        # than `chunks_per_prefill * action_chunk_size`.
        self.action_horizon = int(action_horizon)
        # Fail-close: mot_num_video_latent_frames itself raises if this
        # action_horizon is not a legal (4n+1)-raw-frame window at this
        # video_stride.
        self.num_video_frames = mot_num_video_latent_frames(
            action_horizon=self.action_horizon, video_stride=self.video_stride
        )

        params = next(dit.parameters())
        self.device = params.device
        self.torch_dtype = params.dtype

        # The single position-id call site. Under the default `arange`
        # scheme (event_zero_rope=False) both geometry outputs are static --
        # fixed by this instance's own config, never anything that varies
        # per episode or per prefill -- so `history_temporal_position_ids`
        # is computed once here. Under event_zero_rope,
        # `window_temporal_position_ids` is STILL static (the constant
        # anchor + arange(num_video_frames), independent of episode state --
        # see rope_anchor.py's own docstring), so it is still fixed here;
        # `history_temporal_position_ids` genuinely depends on real elapsed
        # episode time (which real frame occupies which history slot changes
        # every prefill), so under event_zero_rope this attribute is left
        # `None` and step()'s own prefill branch calls this SAME function
        # again, per prefill, with this call's real current/history lattice
        # indices -- see step()'s own comment at that call site.
        if self.event_zero_rope:
            self.history_temporal_position_ids = None
            _, self.window_temporal_position_ids = mot_history_and_window_position_ids(
                num_history_frames=self.num_history_frames,
                num_video_frames=self.num_video_frames,
                device=self.device,
                event_zero_rope=True,
                history_stride=self.history_stride,
                video_rope_frame_stride=self.video_rope_frame_stride,
                action_horizon=self.action_horizon,
            )
        else:
            self.history_temporal_position_ids, self.window_temporal_position_ids = (
                mot_history_and_window_position_ids(
                    num_history_frames=self.num_history_frames,
                    num_video_frames=self.num_video_frames,
                    device=self.device,
                )
            )
        # Real dry-run against this instance's own num_video_frames --
        # also this policy's one source for the per-chunk visual-obs K/V
        # route's frame index.
        self._chunk_video_indices = compute_chunk_obs_video_indices(
            action_horizon=self.action_horizon,
            action_chunk_size=self.action_chunk_size,
            num_video_frames=self.num_video_frames,
        ).to(device=self.device)

        self.reset()

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------
    def _record_history_frame(
        self, obs_pixels: torch.Tensor, current_env_step: int
    ) -> None:
        """Append this call's live frame to the history buffer (with its env
        step, under event_zero_rope) and apply the pin-trim rule. Called at the
        end of step() whenever `current_env_step` lands on the history lattice
        (every `history_stride` env steps; every prefill when no stride is
        known), for prefill and replay calls alike."""
        if self.history_clip:
            # The live frame joins the clip buffer (its env step is a chunk
            # boundary, hence on the stride lattice); the frames in between
            # arrive through step(recent_frames=...).
            self._clip_buffer.append([obs_pixels.detach().clone()], [current_env_step])
            return
        if self.num_history_frames > 0:
            self._history_frames.append(obs_pixels.detach().clone())
            if self.event_zero_rope:
                # Kept in exact lockstep with `_history_frames` (same
                # append, same pin-trim below) -- see this class's own
                # `history_lattice` comment above for why this parallel
                # list is how event_zero_rope's per-prefill position ids
                # get built without a separate "episode start" tracking
                # variable: `_history_frame_env_steps[0]` IS the episode-
                # first frame's own env step (0, by construction of an
                # episode's very first prefill) once the pin below has
                # triggered, matching `_history_frames[0]`.
                self._history_frame_env_steps.append(current_env_step)
            if self.rolling_context and not self.history_clip:
                self._history_frames = self._history_frames[-self.num_history_frames:]
                self._history_frame_env_steps = self._history_frame_env_steps[-self.num_history_frames:]
                return
            if len(self._history_frames) > self.num_history_frames:
                # Slot 0 pins to the EPISODE-FIRST frame forever once the
                # window has grown past it, mirroring training's own
                # construction (x2robot_dataset_v2's `vga_mot` epilogue,
                # `SparseHistoryWindowStrategy._history_slots`): `real[0] = first_frame`
                # once a plain last-N slide would otherwise have dropped
                # it. `self._history_frames[0]` already IS that frame --
                # `reset()` clears this list, and an episode's very
                # first prefill runs with `eff_hist == 0` (no history
                # read at all) right before appending its own
                # `obs_pixels` here, at the episode's own t0. Keeping
                # position 0 fixed and sliding only positions 1..
                # leaves slots 1..num_history_frames-1 the most recent
                # (num_history_frames - 1) observations, exactly
                # matching training's own slots 1..5.
                tail_len = self.num_history_frames - 1
                recent_tail = self._history_frames[-tail_len:] if tail_len > 0 else []
                self._history_frames = self._history_frames[:1] + recent_tail
                if self.event_zero_rope:
                    recent_tail_steps = (
                        self._history_frame_env_steps[-tail_len:]
                        if tail_len > 0
                        else []
                    )
                    self._history_frame_env_steps = (
                        self._history_frame_env_steps[:1] + recent_tail_steps
                    )

    def reset(self) -> None:
        """Episode boundary. Releases exactly:

        - ``_batch_size`` (the lockstep batch-size lock)
        - ``_episode_step_counter_per_slot`` (per-slot lockstep counters)
        - ``_window`` (the retained video K/V from the current prefill)
        - ``_history_frames`` (the raw-pixel history buffer)
        - ``_history_frame_env_steps`` (event_zero_rope only: the raw
          env-step each retained ``_history_frames`` slot was captured at,
          kept in exact lockstep with that list -- see ``step()``'s own
          comment at its append/pin-trim site)

        Does NOT touch ``dit``/``action_tower``/``vae``/``prompter``/the
        two schedulers/``action_branch_embedding``, nor any of the static
        geometry computed once at construction (``num_video_frames``,
        ``_chunk_video_indices``, the position-id tensors) -- none of that
        is episode state. Also not episode state, if this class ever grows
        one: a CUDA-graph/compiled-kernel wrapper (see ``pi0_pytorch.py``'s
        ``StaticKVCache`` for the precedent this codebase already has of
        such an object) -- releasing a compilation artifact on ``reset()``
        would crash the next call, not merely lose history.
        """
        self._batch_size: Optional[int] = None
        self._episode_step_counter_per_slot: Optional[List[int]] = None
        self._window: Optional[_WindowState] = None
        self._history_frames: List[torch.Tensor] = []
        self._history_frame_env_steps: List[int] = []
        if self._clip_buffer is not None:
            self._clip_buffer.reset()
        from .interaction_state import InteractionState

        self._interaction = InteractionState(
            # rolling context: only its completed-chunk store is used, one
            # context (mot_num_history_frames - 1 chunks) deep
            self.joint_history_chunks or max(self.num_history_frames - 1, 0),
            self.action_chunk_size,
            rope_anchor=self._action_rope_anchor(),
            action_reads=self.action_reads,
        )

    def compact_finished_slots(self, indices) -> None:
        """Drop finished inference rows only at an expired video-plan boundary.

        No slot can be added or reset here. Retained rows keep their observation
        history, completed/pending actions and execution counters. Restrict this
        operation to the base rolling-history configuration until other state
        layouts have explicit support.
        """
        if not self.needs_prefill():
            raise ValueError("Batch compaction requires a video-plan boundary")
        if (not self.rolling_context or not self.history_clip
                or self.joint_history_chunks or self.text_tower is not None):
            raise ValueError("Batch compaction supports base rolling-history policies only")
        batch = self._batch_size
        indices = list(indices)
        if (batch is None or not indices or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < batch for i in indices)):
            raise ValueError("Invalid retained batch indices")
        if getattr(self._interaction, "observations", None) is not None:
            raise ValueError("Joint-history state cannot be compacted by this path")
        def select(value):
            if value is None:
                return None
            if value.shape[0] != batch:
                raise ValueError("History batch dimension differs from policy batch")
            return value.index_select(0, torch.tensor(indices, device=value.device, dtype=torch.long))
        frames = [select(f) for f in self._history_frames]
        clip_frames = [select(f) for f in self._clip_buffer.frames]
        completed = [select(a) for a in self._interaction.completed]
        pending = select(self._interaction.pending)
        counters = [self._episode_step_counter_per_slot[i] for i in indices]
        self._window = None
        self._history_frames = frames
        self._clip_buffer.frames = clip_frames
        self._interaction.completed = completed
        self._interaction.pending = pending
        self._episode_step_counter_per_slot = counters
        self._batch_size = len(indices)

    def _action_rope_anchor(self) -> Optional[int]:
        """The current frame's video RoPE position (window latent 0) when the
        action tower rotates on the video lattice (``mot_action_rope:
        video_lattice``), else ``None`` -- the same value training derives from
        ``main_video_temporal_position_ids[0]``."""
        from .forward import action_rope_anchor_from_window_ids

        return action_rope_anchor_from_window_ids(
            self.action_tower, self.window_temporal_position_ids
        )

    def configure_execution(self, *, execution_steps: int, chunks_per_plan: int) -> None:
        """Inference-only receding horizon; prediction geometry stays unchanged."""
        if self._window is not None:
            raise ValueError('configure execution before the first prediction')
        if (type(execution_steps) is not int or type(chunks_per_plan) is not int
                or not 1 <= execution_steps <= self.action_chunk_size
                or not 1 <= chunks_per_plan <= 4):
            raise ValueError('invalid execution horizon or plan cadence')
        if execution_steps != self.action_chunk_size:
            if (not self.history_clip or not self.rolling_context or self.context_actions
                    or self.joint_history_chunks or self.text_tower is not None
                    or not self.action_tower.uses_content_memory):
                raise ValueError('partial execution requires dense content-memory visual context without action/text history')
            if execution_steps % self.history_stride:
                raise ValueError('execution_steps must align with history sampling stride')
        self.execution_steps = execution_steps
        self.chunks_per_prefill = chunks_per_plan

    def needs_prefill(self) -> bool:
        """Whether the NEXT ``step()`` call will trigger a fresh video
        prefill, with no side effects."""
        return (
            self._window is None
            or self._window.next_chunk_index >= self.chunks_per_prefill
        )

    def _assert_lockstep(self) -> None:
        """Every live batch slot must be at the same episode-relative step:
        a single video prefill / RoPE window is computed once per call and
        shared across the whole batch. Fails closed rather than silently
        mixing episode-relative state across slots -- e.g. a simulator
        reseeding a fresh episode into an existing batch slot without a
        matching ``reset()`` reaching this policy."""
        counters = self._episode_step_counter_per_slot
        if counters and len(set(counters)) > 1:
            raise RuntimeError(
                "MotChunkARPolicy.step: episode step counters disagree across "
                f"slots -- {dict(enumerate(counters))}. Call reset() before "
                "mixing episodes in one batched call."
            )

    # ------------------------------------------------------------------
    # Closed-loop step
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _clean_obs_kv_cache(
        self,
        obs_latents_raw: torch.Tensor,
        obs_frame_index: torch.Tensor,
        context: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """``clean_obs_context``: this window's obs blocks so far, contextualized
        through the video tower at timestep 0 -- once per chunk, shared by the
        chunk's denoising steps as ``obs_kv_cache``."""
        return prefill_clean_obs_kv_cache(
            self.dit,
            obs_latents_raw=obs_latents_raw,
            obs_temporal_position_ids=obs_frame_index,
            context=context,
        )

    def _ingest_recent_frames(
        self, recent_frames: Optional[Sequence[torch.Tensor]], current_env_step: int
    ) -> None:
        """history_clip: the frames observed since the previous call, every
        ``history_stride`` env steps, EXCLUDING the live frame -- exactly
        ``execution_steps / history_stride - 1`` of them after the episode's
        first call, none at that first call."""
        frames = list(recent_frames) if recent_frames is not None else []
        expected = (
            self.execution_steps // self.history_stride - 1
            if len(self._clip_buffer)
            else 0
        )
        if len(frames) != expected:
            raise ValueError(
                f"history_clip policy expects {expected} recent frames (one every "
                f"{self.history_stride} env steps since the previous call, excluding "
                f"the live frame), got {len(frames)}."
            )
        if not frames:
            return
        steps = [
            current_env_step - self.execution_steps + self.history_stride * (j + 1)
            for j in range(expected)
        ]
        self._clip_buffer.append([f.detach() for f in frames], steps)

    def _rolling_memories(
        self, obs_pixels, chunk_index: int, text_context, *, plan_tokens: int, need_prefill: bool
    ):
        """``(action_memory, planner_memory)`` for the chunk being decoded.

        The action expert's context is the clip of its last ``action_context_chunks``
        chunks (``None`` = the whole window); the planner's history prefix is
        always the whole-window clip -- training encodes the two separately
        (``loss.prepare_rolling_memory``: ``planner_latents`` vs the per-chunk
        contexts), so they only coincide when ``action_context_chunks`` is unset.
        The planner asks once per window (``need_prefill``); the other calls
        return ``None`` for it."""
        from .rolling_context import read_contexts

        content_keys = getattr(getattr(self, "action_tower", None), "uses_content_memory", False)
        context_memory = self._rolling_memory(
            obs_pixels, chunk_index, text_context,
            **({"export_content_keys": True} if content_keys else {}))
        action_memory = read_contexts(
            context_memory, batch=int(obs_pixels.shape[0]), plan_tokens=int(plan_tokens)
        )
        planner_memory = None
        if need_prefill:
            planner_memory = (
                context_memory
                if self.action_context_chunks is None and not content_keys
                else self._rolling_memory(
                    obs_pixels, chunk_index, text_context, chunks=None
                )
            )
        return action_memory, planner_memory

    def _rolling_memory(
        self, obs_pixels, chunk_index: int, text_context, chunks: Any = _UNSET,
        *, export_content_keys: bool = False,
    ):
        """The context of the chunk being decoded: the clip ending at the live
        frame (``_clip_history``: the last ``chunks`` chunks of buffered frames
        plus this one, one causal clip; default ``action_context_chunks``,
        ``None`` = the whole window = the planner's clip) and, with
        ``context_actions``, the chunks completed over the same span -- encoded
        exactly as training encodes a window's context ``chunk_index``
        (``rolling_context.encode_contexts``). Nothing here knows where the
        window started except the RoPE positions."""
        from .rolling_context import encode_contexts

        if chunks is _UNSET:
            chunks = self.action_context_chunks
        if not self.history_clip:
            return self._sparse_rolling_memory(
                obs_pixels, chunk_index, text_context, planner=chunks is None,
                export_content_keys=export_content_keys,
            )
        history_result = self._clip_history(obs_pixels, chunks=chunks, return_pixels=self.dit.has_image_input)
        latents, valid_len, positions = history_result[:3]
        i2v_clip_feature = None
        if self.dit.has_image_input:
            from .i2v_conditioning import encode_clip_image
            i2v_clip_feature = encode_clip_image(self.image_encoder, history_result[3][:, :, 0]).to(self.torch_dtype)
        batch = latents.shape[0]
        count = int(latents.shape[2])
        valid = (
            torch.arange(count, device=self.device)[None]
            >= (count - valid_len.to(self.device))[:, None]
        )
        # `positions` are those of a clip ending on the window's first frame; this
        # chunk's clip ends `chunk_index` chunks later = that many groups of
        # `latents_per_chunk` latents on the uniform time axis
        latents_per_chunk = self.action_chunk_size // self.video_rope_frame_stride
        positions = positions.to(self.device).reshape(1, -1).expand(batch, -1) + int(
            chunk_index
        ) * latents_per_chunk
        actions = action_valid = None
        if self.context_actions:
            horizon = (count - 1) // latents_per_chunk      # chunks in this clip
            done = self._interaction.completed[-horizon:]
            self._interaction.completed = done
            padding = (horizon - len(done)) * self.action_chunk_size
            empty = latents.new_zeros(batch, padding, self.action_dim)
            actions = torch.cat([empty] + [c.to(latents) for c in done], 1)
            action_valid = (
                torch.arange(actions.shape[1], device=self.device)[None] >= padding
            ).expand(batch, -1)
        return encode_contexts(
            self.dit,
            self.action_tower,
            export_content_keys=export_content_keys,
            latents=latents,
            valid=valid,
            position_ids=positions,
            i2v_clip_feature=i2v_clip_feature,
            context=text_context,
            chunk_size=self.action_chunk_size,
            steps_per_latent=self.video_rope_frame_stride,
            action_rope_anchor=self._action_rope_anchor(),
            action_branch_embedding=self.action_branch_embedding,
            actions=actions,
            action_valid=action_valid,
            chunk_offsets=torch.full(
                (batch,), int(chunk_index), dtype=torch.long, device=self.device
            ),
            # text tower v3 history_read: the planner's clip is also projected
            # for the text layers (attached to the canvas state below)
            text_tower=(
                self.text_tower
                if self.text_tower is not None and self.text_tower.spec.history_read
                else None
            ),
        )

    def _sparse_rolling_memory(
        self, obs_pixels, chunk_index, text_context, *, planner, export_content_keys=False,
    ):
        """Cold still images at chunk boundaries; no intermediate video frames needed."""
        from .rolling_context import encode_contexts, sparse_image_context_inputs

        current = _encode_frames_independently(
            self.vae, obs_pixels.unsqueeze(2).to(self.torch_dtype), device=self.device
        ).to(self.torch_dtype)
        batch = current.shape[0]
        anchor = self._action_rope_anchor()
        position = anchor + int(chunk_index) * self.action_chunk_size // self.video_rope_frame_stride
        current_ids = torch.full((batch, 1), position, device=self.device, dtype=torch.long)
        observation_steps = None
        if planner:
            count = len(self._history_frames)
            if count:
                pixels = _left_pad_history(
                    torch.stack(self._history_frames, 2), self.num_history_frames
                ).to(self.torch_dtype)
                history = _encode_frames_independently(self.vae, pixels, device=self.device).to(self.torch_dtype)
            else:
                history = current.new_zeros(batch, current.shape[1], self.num_history_frames, *current.shape[3:])
            rc = sparse_image_context_inputs(
                history_latents=history,
                history_valid_len=torch.full((batch,), count, device=self.device),
                chunk_observations=current,
                chunk_position_ids=current_ids, chunk_size=self.action_chunk_size,
                video_rope_stride=self.video_rope_frame_stride,
            )
            latents, valid, positions = rc['planner_latents'], rc['planner_valid'], rc['planner_position_ids']
            observation_steps = rc['planner_observation_steps']
        else:
            latents, positions = current, current_ids
            valid = torch.ones(batch, 1, device=self.device, dtype=torch.bool)
        return encode_contexts(
            self.dit, self.action_tower, latents=latents, valid=valid, position_ids=positions,
            observation_steps=observation_steps, context=text_context,
            chunk_size=self.action_chunk_size, steps_per_latent=self.action_chunk_size,
            action_rope_anchor=anchor, action_branch_embedding=self.action_branch_embedding,
            export_content_keys=export_content_keys,
            text_tower=(self.text_tower if self.text_tower is not None and self.text_tower.spec.history_read else None),
        )

    def _clip_history(self, obs_pixels: torch.Tensor, chunks: Optional[int] = None, *, return_pixels=False):
        """``(history_latents, valid_history_len, history_temporal_position_ids)``
        for the previous-window clip ending at the live frame -- the same
        construction as training's ``build_mot_training_inputs``. ``chunks``
        (the action expert's ``action_context_chunks``): only the last that
        many chunks of buffered frames, encoded standalone like training's
        shorter action clips; ``None`` is the planner's whole-window clip."""
        raw, count = self._clip_buffer.history(obs_pixels)
        raw_frames = self._clip_buffer.raw_frames
        expected_latents = self.num_history_frames
        if chunks is not None:
            frames_per_chunk = self.action_chunk_size // self.history_stride
            keep = int(chunks) * frames_per_chunk
            if not 0 < keep <= raw_frames or keep % _VAE_F:
                raise ValueError(
                    f"action_context_chunks={chunks} -> {keep} history frames, but the "
                    f"clip buffer holds {raw_frames} in groups of {_VAE_F}"
                )
            raw = raw[:, :, raw_frames - keep:]
            count = min(int(count), keep)
            raw_frames = keep
            expected_latents = keep // _VAE_F + 1
        clip = assemble_clip(raw, obs_pixels).to(dtype=self.torch_dtype)
        latents = self.vae.encode(clip, device=self.device).to(self.torch_dtype)
        if int(latents.shape[2]) != expected_latents:
            raise ValueError(
                f"history clip encoded to {int(latents.shape[2])} latents, expected "
                f"{expected_latents}"
            )
        if int(count) == 0:
            # No real history yet (an episode's first call): training encodes this
            # state as the one-frame clip it is -- the live frame alone through the
            # VAE's first-frame path in the last, only valid slot (rolling_context
            # module docstring) -- so serving must too.
            single = self.vae.encode(
                obs_pixels.unsqueeze(2).to(dtype=self.torch_dtype), device=self.device
            ).to(self.torch_dtype)
            latents = latents.clone()
            latents[:, :, -1] = single[:, :, 0]
        valid = clip_valid_latents(
            torch.full(
                (obs_pixels.shape[0],), count, dtype=torch.long, device=self.device
            ),
            raw_frames,
        )
        positions, _ = mot_history_and_window_position_ids(
            num_history_frames=self.num_history_frames,
            num_video_frames=self.num_video_frames,
            device=self.device,
            event_zero_rope=True,
            history_stride=self.history_stride,
            video_rope_frame_stride=self.video_rope_frame_stride,
            action_horizon=self.action_horizon,
            history_clip=True,
        )
        if chunks is not None:
            positions = positions.reshape(-1)[-expected_latents:]
        result = (latents, valid, positions)
        return (*result, clip) if return_pixels else result

    def _begin_interaction_plan(self, current_latent, step, obs_pixels=None):
        batch = current_latent.shape[0]
        if self.history_clip:
            latents, valid_len, positions = self._clip_history(obs_pixels)
            steps = (
                clip_observation_steps(
                    torch.full((batch,), step, dtype=torch.long, device=self.device),
                    num_latents=self.num_history_frames,
                    latent_steps=WAN_VAE_TEMPORAL_DOWNSAMPLE_FACTOR
                    * self.history_stride,
                )
                - step
            )
            valid = (
                torch.arange(self.num_history_frames, device=self.device)[None]
                >= (self.num_history_frames - valid_len)[:, None]
            )
            self._interaction.begin_plan(
                step=step,
                observations=latents,
                observation_steps=steps,
                observation_ids=positions[None].expand(batch, -1),
                valid=valid,
            )
            return
        count = len(self._history_frames)
        padding = self.num_history_frames - count
        if count:
            pixels = _left_pad_history(
                torch.stack(self._history_frames, 2), self.num_history_frames
            )
            latents = _encode_frames_independently(
                self.vae, pixels, device=self.device
            ).to(self.torch_dtype)
        else:
            shape = list(current_latent.shape)
            shape[2] = self.num_history_frames
            latents = current_latent.new_zeros(shape)
        times = [0] * padding + self._history_frame_env_steps
        positions, _ = mot_history_and_window_position_ids(
            num_history_frames=self.num_history_frames,
            num_video_frames=self.num_video_frames,
            device=self.device,
            event_zero_rope=True,
            history_stride=self.history_stride,
            video_rope_frame_stride=self.video_rope_frame_stride,
            action_horizon=self.action_horizon,
            current_frame_index=[step // self.video_rope_frame_stride],
            history_frame_indices=[[t // self.video_rope_frame_stride for t in times]],
            video_history_valid_len=[count],
        )
        steps = torch.tensor(times, device=self.device)[None].expand(batch, -1) - step
        valid = (
            (torch.arange(self.num_history_frames, device=self.device) >= padding)[None]
            .expand(batch, -1)
            .clone()
        )
        for index in range(self.num_history_frames):
            valid[:, index] &= ~(
                (steps[:, :index] == steps[:, index : index + 1]) & valid[:, :index]
            ).any(1)
        self._interaction.begin_plan(
            step=step,
            observations=latents,
            observation_steps=steps,
            observation_ids=positions.expand(batch, -1),
            valid=valid,
        )

    def step(
        self,
        obs_pixels: torch.Tensor,
        agent_pos: torch.Tensor,
        instruction: str | Sequence[str],
        *,
        generator: Optional[torch.Generator] = None,
        completed_action: Optional[torch.Tensor] = None,
        recent_frames: Optional[Sequence[torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """One closed-loop control step: denoises exactly one action chunk,
        video-prefilling first if this window is exhausted or this is the
        first call of the episode.

        With joint history, each new call acknowledges completion of the previous
        full chunk. ``completed_action`` can replace it with measured/model-space
        executed actions. Partial execution requires reset; unexecuted predictions
        are never committed at generation time.

        ``obs_pixels``: ``[B, 3, H, W]``, already mosaic'd, ``[-1, 1]``
        pixel convention (see this module's docstring). ``agent_pos``:
        ``[B, D]``, always echoed verbatim into the returned anchor
        context; when this instance was constructed with ``proprio_
        encoder`` (see this class's own docstring), the SAME tensor also
        conditions this call's action chunk via the proprio cross-
        attention route -- in that case it must already be the z-scored
        quantity training's ``mot_proprio_chunk_start`` fed ``mot_proprio_
        encoder`` (this method applies no normalization of its own); with
        ``proprio_encoder=None`` (the default) ``agent_pos`` is read only
        for the anchor, exactly as before, and any physical-unit
        convention is fine. ``instruction``: one string, shared across the
        batch, or one string per batch row, consulted only on a prefill call.

        Returns ``{"action": [B, action_chunk_size, action_dim]`` normalized
        chunk-relative action, model space, no unnormalization or pose
        conversion -- that is downstream (harrix)'s job --
        ``"anchor": agent_pos`` (echoed verbatim), ``"chunk_index"``: this
        chunk's 0-based index within its window, ``"prefilled"``: whether
        this call ran a fresh video prefill``}``.
        """
        batch_size = int(obs_pixels.shape[0])
        instructions = [instruction] * batch_size if isinstance(instruction, str) else list(instruction)
        if len(instructions) != batch_size or not all(isinstance(x, str) for x in instructions):
            raise ValueError('instruction must be a string or one string per batch row')
        if int(agent_pos.shape[0]) != batch_size:
            raise ValueError(
                f"MotChunkARPolicy.step: obs_pixels batch size ({batch_size}) and "
                f"agent_pos batch size ({int(agent_pos.shape[0])}) must match."
            )
        if self._batch_size is None:
            self._batch_size = batch_size
        elif batch_size != self._batch_size:
            raise ValueError(
                f"MotChunkARPolicy.step: got batch size {batch_size}, but this "
                f"episode was started with {self._batch_size}. Call reset() "
                "before changing batch size."
            )
        if self._episode_step_counter_per_slot is None:
            self._episode_step_counter_per_slot = [0] * batch_size
        self._assert_lockstep()
        if self.joint_history_chunks or self.context_actions:
            self._interaction.complete(completed_action)
        elif completed_action is not None:
            raise ValueError(
                "completed_action requires an action history (joint history, or "
                "rolling_context with context_actions)"
            )

        obs_pixels = obs_pixels.to(device=self.device, dtype=self.torch_dtype)
        current_latent = _encode_frames_independently(
            self.vae, obs_pixels.unsqueeze(2), device=self.device
        ).to(
            dtype=self.torch_dtype
        )  # [B, C, 1, Hlat, Wlat]

        need_prefill = self.needs_prefill()
        chunk_index = 0 if need_prefill else self._window.next_chunk_index
        if need_prefill:
            # The exhausted plan is never read by the next prefill. Release its
            # per-denoising-step KV before building the replacement; retaining
            # both plans makes the batch inference memory peak almost double.
            self._window = None

        current_obs_block = current_latent.transpose(
            1, 2
        ).contiguous()  # [B, 1, C, H, W]
        action_clean_prefix = None
        if self.enable_visual_obs_kv:
            if self.keep_window_obs_blocks and not need_prefill:
                # Chunk-causal / clean obs context: the obs block of every
                # chunk of this window so far (0..chunk_index), each the raw
                # obs latent that chunk started from.
                obs_blocks = list(self._window.obs_latents) + [current_obs_block]
                obs_frame_index = self.window_temporal_position_ids[
                    self._chunk_video_indices[: chunk_index + 1]
                ].reshape(-1)
                action_obs_latents_raw = torch.cat(
                    obs_blocks, dim=1
                )  # [B, chunk_index+1, C, H, W]
            else:
                obs_frame_index = self.window_temporal_position_ids[
                    self._chunk_video_indices[chunk_index]
                ].reshape(1)
                action_obs_latents_raw = current_obs_block
        else:
            # `forward.py`/`inference.py` require these two paired (both
            # None or neither, see their own `!=` check) -- passing None
            # for both here is what actually omits the route, not zeros.
            obs_frame_index = None
            action_obs_latents_raw = None
        if (
            self.action_chunk_causal
            and not need_prefill
            and not self._memory_mode
        ):
            # The decoded chunks of this window are chunk_index's clean prefix.
            action_clean_prefix = torch.cat(self._window.decoded_chunks, dim=1)

        action_proprio_add = None
        if self.proprio_encoder is not None and self.proprio_route == "token_add":
            # token_add route: this chunk's start proprio (the call's own, already
            # z-scored `agent_pos`), encoded to the action hidden width and added
            # to this chunk's noisy tokens -- what training does per window chunk.
            action_proprio_add = self.proprio_encoder(
                agent_pos.to(device=self.device, dtype=self.torch_dtype).unsqueeze(1)
            )  # [B, 1, action_hidden]
            action_proprio_context = None
            action_proprio_mask = None
        elif self.proprio_encoder is not None:
            # Same call, same `agent_pos`, for whichever branch below runs
            # (prefill's chunk 0 or a replayed later chunk) -- see this
            # class's own docstring for why there is no separate rollout
            # for a chunk the caller hasn't executed yet, and why
            # `agent_pos` must already be z-scored here. One "chunk" worth
            # of proprio (`num_chunks=1`), mirroring `_mot_training_loss`'s
            # own `mot_proprio_encoder(raw_proprio)` call on a `[B,
            # num_chunks, D]` tensor. This ALSO sidesteps `ActionTower.
            # chunk_folded_proprio_cross_attention`'s own coupled-quantity
            # hazard (its own docstring): that method folds `x_normed`'s
            # seq_len into `proprio_context.shape[1]` groups, so a caller
            # passing a WINDOW-level, multi-chunk proprio_context to a
            # single served chunk's call would silently mispair tokens
            # whenever the division happened to still come out even --
            # building a fresh 1-slot tensor here every call, instead of
            # caching and slicing a multi-chunk one, means `num_chunks` is
            # always 1 and there is no slice to get wrong.
            action_proprio_context = self.proprio_encoder(
                agent_pos.to(device=self.device, dtype=self.torch_dtype).unsqueeze(1)
            )  # [B, 1, text_dim]
            action_proprio_mask = torch.ones(
                action_proprio_context.shape[:2], dtype=torch.bool, device=self.device
            )
        else:
            action_proprio_context = None
            action_proprio_mask = None

        # Real elapsed env steps since episode start as of the LIVE frame
        # `obs_pixels` (captured BEFORE this call's own end-of-step increment):
        # event_zero_rope's per-prefill history rebase and the env step
        # recorded with this frame if it joins `_history_frames` below.
        current_env_step = int(self._episode_step_counter_per_slot[0])
        if self.history_clip:
            # ``recent_frames``: the frames observed every history_stride env
            # steps since the previous call (see _ingest_recent_frames).
            self._ingest_recent_frames(recent_frames, current_env_step)
        elif recent_frames:
            raise ValueError("recent_frames only applies to a history_clip policy")
        action_memory = None
        planner_memory = None
        if self.rolling_context:
            action_text_context = (
                self.prompter.encode_prompt(
                    instructions, device=self.device
                ).to(dtype=self.torch_dtype)
                if need_prefill
                else self._window.action_text_context
            )
            action_memory, planner_memory = self._rolling_memories(
                obs_pixels,
                chunk_index,
                action_text_context,
                plan_tokens=self.num_video_frames
                * _video_tokens_per_frame(self.dit, current_latent),
                need_prefill=need_prefill,
            )
            action_obs_latents_raw = obs_frame_index = None
        elif self.joint_history_chunks:
            action_text_context = (
                self.prompter.encode_prompt(
                    instructions, device=self.device
                ).to(dtype=self.torch_dtype)
                if need_prefill
                else self._window.action_text_context
            )
            if need_prefill:
                self._begin_interaction_plan(
                    current_latent, current_env_step, obs_pixels=obs_pixels
                )
            self._interaction.observe(
                current_latent,
                current_env_step,
                self.window_temporal_position_ids[
                    self._chunk_video_indices[chunk_index]
                ],
            )
            action_memory = self._interaction.prefill(
                self.dit,
                self.action_tower,
                context=action_text_context,
                branch_embedding=self.action_branch_embedding,
                step=current_env_step,
                plan_tokens=self.num_video_frames
                * _video_tokens_per_frame(self.dit, current_latent),
            )
            action_obs_latents_raw = obs_frame_index = None
            planner_memory = action_memory.memory

        if need_prefill:
            if not self._memory_mode:
                action_text_context = self.prompter.encode_prompt(
                    instructions, device=self.device
                ).to(dtype=self.torch_dtype)

            # Captured BEFORE this call's own end-of-step increment below --
            # the real elapsed env steps since episode start, as of the LIVE
            # frame `obs_pixels` this call just captured. Used both for
            # event_zero_rope's per-prefill history rebase just below and
            # (unconditionally) as the env-step value recorded alongside
            # this frame if/when it joins `_history_frames`.
            eff_hist = len(self._history_frames)  # history frames captured so far
            history_kv_cache = None
            history_attention_mask = None
            if self.history_clip and not self._memory_mode:
                latents, valid_history_len, history_temporal_position_ids = (
                    self._clip_history(obs_pixels)
                )
                history_kv_cache, history_attention_mask = _build_history_kv_and_mask(
                    self.dit,
                    history_latents=latents,
                    history_temporal_position_ids=history_temporal_position_ids,
                    context=action_text_context,
                    valid_history_len=valid_history_len,
                    num_history_frames=self.num_history_frames,
                    num_video_frames=self.num_video_frames,
                    tokens_per_frame=_video_tokens_per_frame(self.dit, current_latent),
                    video_attention_mask_mode=self.video_attention_mask_mode,
                    vae=self.vae,
                    device=self.device,
                    torch_dtype=self.torch_dtype,
                )
            elif eff_hist > 0 and not self._memory_mode:
                history_pixels = _left_pad_history(
                    torch.stack(self._history_frames, dim=2), self.num_history_frames
                )
                valid_history_len = torch.full(
                    (batch_size,), eff_hist, dtype=torch.long, device=self.device
                )
                if self.event_zero_rope:
                    # The single position-id call site again (see __init__'s
                    # own comment): history genuinely changes every prefill
                    # under event_zero_rope, so it cannot be the fixed
                    # `self.history_temporal_position_ids` the arange scheme
                    # uses -- recompute it fresh here from THIS prefill's
                    # real lattice indices. Left-pad `_history_frame_env_
                    # steps` (kept in exact lockstep with `_history_frames`,
                    # see step()'s own append/pin-trim comment below) to
                    # `num_history_frames` with 0, matching `_left_pad_
                    # history`'s own zero-pixel padding above and
                    # x2robot_dataset_v2's sparse_history_window / vga_mot epilogue left-pad rule
                    # convention (`[0]*pad + rope`) -- a batch of size 1
                    # (this policy's own lockstep-asserted single real
                    # episode: every real batch SLOT shares this one
                    # episode-relative position, so `history_temporal_
                    # position_ids` comes back `[1, num_history_frames]` and
                    # is broadcast across the real batch by `_apply_self_
                    # attn_rope`). `eff_hist` (this prefill's own real
                    # history depth) doubles as `video_history_valid_len`
                    # here -- the exact quantity `rebase_history_frame_
                    # indices` needs to tell the pinned/padded slot from a
                    # genuine frame that happens to land on the same lattice
                    # index (see rope_anchor.py).
                    pad = self.num_history_frames - eff_hist
                    padded_env_steps = (
                        [0] * pad + self._history_frame_env_steps
                        if pad > 0
                        else list(self._history_frame_env_steps)
                    )
                    history_lattice = [
                        [e // self.video_rope_frame_stride for e in padded_env_steps]
                    ]
                    current_lattice = [current_env_step // self.video_rope_frame_stride]
                    history_temporal_position_ids, _ = (
                        mot_history_and_window_position_ids(
                            num_history_frames=self.num_history_frames,
                            num_video_frames=self.num_video_frames,
                            device=self.device,
                            event_zero_rope=True,
                            history_stride=self.history_stride,
                            video_rope_frame_stride=self.video_rope_frame_stride,
                            action_horizon=self.action_horizon,
                            current_frame_index=current_lattice,
                            history_frame_indices=history_lattice,
                            video_history_valid_len=[eff_hist],
                        )
                    )
                else:
                    history_temporal_position_ids = self.history_temporal_position_ids
                history_kv_cache, history_attention_mask = _build_history_kv_and_mask(
                    self.dit,
                    history_pixels=history_pixels,
                    history_temporal_position_ids=history_temporal_position_ids,
                    context=action_text_context,
                    valid_history_len=valid_history_len,
                    num_history_frames=self.num_history_frames,
                    num_video_frames=self.num_video_frames,
                    tokens_per_frame=_video_tokens_per_frame(self.dit, current_latent),
                    video_attention_mask_mode=self.video_attention_mask_mode,
                    vae=self.vae,
                    device=self.device,
                    torch_dtype=self.torch_dtype,
                )

            if action_memory is not None:
                from .attention import dense_video_self_attention_mask

                # A window's chunk 0 and its planner query the same step; the
                # planner's prefix is the whole-window clip (``_rolling_memories``:
                # the same memory as the action expert's only without
                # ``action_context_chunks``).
                history_kv_cache, history_attention_mask = planner_memory.planner_inputs(
                    torch.zeros(batch_size, device=self.device, dtype=torch.long),
                    action_memory.plan_tokens,
                )
                history_attention_mask[..., -action_memory.plan_tokens :] = (
                    dense_video_self_attention_mask(
                        num_frames=self.num_video_frames,
                        tokens_per_frame=_video_tokens_per_frame(
                            self.dit, current_latent
                        ),
                        video_attention_mask_mode=self.video_attention_mask_mode,
                        device=self.device,
                    )
                )

            video_shape = (
                batch_size,
                getattr(self.dit, "out_dim", self.dit.in_dim),
                self.num_video_frames,
                int(current_latent.shape[3]),
                int(current_latent.shape[4]),
            )
            video_latents = torch.randn(
                video_shape,
                generator=generator,
                dtype=self.torch_dtype,
                device=self.device,
            )
            video_latents[:, :, 0:1] = current_latent
            i2v_condition = None
            if self.dit.has_image_input:
                from .i2v_conditioning import build_i2v_condition
                i2v_condition = build_i2v_condition(
                    self.vae, self.image_encoder, obs_pixels, self.num_video_frames,
                    device=self.device, dtype=self.torch_dtype,
                )
            action_tokens = torch.randn(
                (batch_size, self.action_chunk_size, self.action_dim),
                generator=generator,
                dtype=self.torch_dtype,
                device=self.device,
            )

            video_timesteps, video_deltas = (
                self.video_scheduler.build_inference_schedule(
                    self.num_inference_steps,
                    self.device,
                    self.torch_dtype,
                    shift_override=self.video_infer_shift_override,
                )
            )
            action_timesteps, action_deltas = (
                self.action_scheduler.build_inference_schedule(
                    self.num_inference_steps,
                    self.device,
                    self.torch_dtype,
                    shift_override=self.action_infer_shift_override,
                )
            )

            # Chunks 1..chunks_per_prefill-1 (the `else` branch below) each
            # replay THIS window's video K/V at their own denoising step i --
            # never the terminal, fully-denoised snapshot (see
            # `_WindowState.video_kv_cache`'s own docstring). That replay is
            # only possible if every step's own K/V is kept, not just the
            # last one -- but retaining all `num_inference_steps` full
            # per-layer video-K/V snapshots instead of one is NOT free
            # (roughly `num_inference_steps`x this window's video-K/V
            # memory). Only pay it when a later chunk of this window will
            # actually read it: `chunks_per_prefill == 1` never reaches the `else`
            # branch at all (`needs_prefill()` is true again next call), so
            # nothing would ever read a retained cache.
            keep_step_cache = self.chunks_per_prefill > 1
            video_step_kv_cache: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
            video_tokens_per_frame_final = None
            text_state = None
            if self.text_tower is not None:
                text_state = self.text_tower.serving_state(
                    instructions,
                    num_video_tokens=self.num_video_frames
                    * _video_tokens_per_frame(self.dit, current_latent),
                    device=self.device,
                    global_step=self.text_edge_step,
                )
                if planner_memory is not None and getattr(planner_memory, "text_layers", None) is not None:
                    # v3 history_read: the canvas reads the planner clip's columns
                    text_state = self.text_tower.attach_history(
                        text_state,
                        planner_memory.text_layers,
                        planner_memory.text_key_mask(
                            torch.zeros(batch_size, device=self.device, dtype=torch.long)
                        ),
                    )
            obs_kv_cache = None
            if self.clean_obs_context and action_memory is None:
                obs_kv_cache = self._clean_obs_kv_cache(
                    action_obs_latents_raw, obs_frame_index, action_text_context
                )
                action_obs_latents_raw = obs_frame_index = None
            for i in range(self.num_inference_steps):
                out = mot_synchronous_denoising_step(
                    self.dit,
                    self.action_tower,
                    i2v_condition=i2v_condition,
                    latents=video_latents,
                    timestep=video_timesteps[i].expand(batch_size),
                    context=action_text_context,
                    action_tokens=action_tokens,
                    action_timestep=action_timesteps[i].expand(batch_size),
                    action_text_context=action_text_context,
                    video_attention_mask_mode=self.video_attention_mask_mode,
                    main_video_temporal_position_ids=self.window_temporal_position_ids,
                    history_video_kv_cache=history_kv_cache,
                    history_video_attention_mask=history_attention_mask,
                    noisy_action_position_offset=0,
                    action_obs_latents_raw=action_obs_latents_raw,
                    action_obs_chunk_video_frame_indices=obs_frame_index,
                    action_proprio_context=action_proprio_context,
                    action_proprio_mask=action_proprio_mask,
                    action_proprio_add=action_proprio_add,
                    action_branch_embedding=self.action_branch_embedding,
                    action_chunk_causal=self.action_chunk_causal,
                    obs_kv_cache=obs_kv_cache,
                    text_tower=self.text_tower,
                    text_state=text_state,
                    action_memory=action_memory,
                )
                video_latents = self.video_scheduler.step(
                    out["video_output"], video_deltas[i], video_latents
                )
                video_latents[:, :, 0:1] = current_latent
                if text_state is not None and self.text_decode_mode == "lockstep":
                    # v2 schedule: the progress is 1 - sigma of the video the
                    # text just read (this step's input), never a step count
                    # (under inference shift 5 the step fraction runs far
                    # ahead of 1 - sigma); the video reads every committed
                    # token from the next step on.
                    text_state = self.text_tower.decode_step(
                        text_state,
                        out["text_logits"],
                        video_progress(
                            float(video_timesteps[i]) / self.video_scheduler.num_train_timesteps
                        ),
                        self.text_decode,
                    )
                action_tokens = self.action_scheduler.step(
                    out["action_output"], action_deltas[i], action_tokens
                )
                if keep_step_cache:
                    video_step_kv_cache.append(out["video_kv_cache"])
                video_tokens_per_frame_final = out["tokens_per_frame"]

            video_plan_callback = getattr(self, "video_plan_callback", None)
            if video_plan_callback is not None:
                video_plan_callback(self, video_latents.detach())

            captions = None
            if text_state is not None:
                # Whatever is still masked is decoded by extra text passes on
                # the finished video (the video output of these passes is
                # discarded; under allmask this is the whole caption).
                last_progress = video_progress(
                    float(video_timesteps[-1]) / self.video_scheduler.num_train_timesteps
                )
                for j in range(self.text_decode.extra_steps):
                    if not bool((text_state.masked & text_state.canvas_mask).any()):
                        break
                    extra = mot_video_denoising_step(
                        self.dit,
                        i2v_condition=i2v_condition,
                        latents=video_latents,
                        timestep=video_timesteps[-1].expand(batch_size),
                        context=action_text_context,
                        video_attention_mask_mode=self.video_attention_mask_mode,
                        main_video_temporal_position_ids=self.window_temporal_position_ids,
                        history_video_kv_cache=history_kv_cache,
                        history_video_attention_mask=history_attention_mask,
                        text_tower=self.text_tower,
                        text_state=text_state,
                    )
                    text_state = self.text_tower.decode_step(
                        text_state,
                        extra["text_logits"],
                        self.text_decode.extra_progress(j, last_progress),
                        self.text_decode,
                    )
                captions = self.text_tower.decode_text(text_state)
            self._window = _WindowState(
                video_kv_cache=video_step_kv_cache if keep_step_cache else None,
                video_tokens_per_frame=video_tokens_per_frame_final,
                action_text_context=action_text_context,
                next_chunk_index=1,
                caption=captions,
                obs_latents=(
                    [current_obs_block] if self.keep_window_obs_blocks else None
                ),
                decoded_chunks=(
                    [action_tokens]
                    if self.action_chunk_causal and not self._memory_mode
                    else None
                ),
            )
        else:
            window = self._window
            # Fail-close, not "reuse whatever is there": `action_video_kv_
            # window="full_window"` (`resolve_action_video_kv_window(True)`
            # below) requires a well-defined video K/V at EVERY denoising
            # step of THIS chunk, and this is the one place that per-step
            # cache is read back -- so its shape is checked here, once,
            # rather than letting a bad index silently read the wrong
            # step's (or a stale run's) K/V downstream.
            problem = describe_unusable_video_step_cache(
                window.video_kv_cache,
                num_inference_steps=self.num_inference_steps,
                num_layers=len(self.action_tower.blocks),
            )
            if problem is not None:
                raise RuntimeError(
                    "MotChunkARPolicy.step: this window's per-step video K/V "
                    f"cache is unusable for chunk {chunk_index}: {problem}. "
                    "Synchronous denoising ties each action step to the "
                    "video's OWN step at that noise level "
                    "(action_video_kv_window='full_window'), so chunks "
                    "1..chunks_per_prefill-1 require the full per-step cache "
                    "the prefill built (see `_WindowState.video_kv_cache`'s "
                    "own docstring), not just its terminal snapshot."
                )
            action_tokens = torch.randn(
                (batch_size, self.action_chunk_size, self.action_dim),
                generator=generator,
                dtype=self.torch_dtype,
                device=self.device,
            )
            action_timesteps, action_deltas = (
                self.action_scheduler.build_inference_schedule(
                    self.num_inference_steps,
                    self.device,
                    self.torch_dtype,
                    shift_override=self.action_infer_shift_override,
                )
            )
            obs_kv_cache = None
            if self.clean_obs_context and action_memory is None:
                obs_kv_cache = self._clean_obs_kv_cache(
                    action_obs_latents_raw, obs_frame_index, window.action_text_context
                )
                action_obs_latents_raw = obs_frame_index = None
            for i in range(self.num_inference_steps):
                out = mot_action_denoising_step(
                    self.dit,
                    self.action_tower,
                    action_tokens=action_tokens,
                    action_timestep=action_timesteps[i].expand(batch_size),
                    action_text_context=window.action_text_context,
                    # Step i's action reads video step i's OWN K/V -- the
                    # noise-matched pairing synchronous denoising requires
                    # (this module's own docstring) -- never a fixed
                    # snapshot shared across every i.
                    video_kv_cache=window.video_kv_cache[i],
                    video_tokens_per_frame=window.video_tokens_per_frame,
                    action_video_kv_window=resolve_action_video_kv_window(True),
                    noisy_action_position_offset=chunk_index * self.action_chunk_size,
                    action_obs_latents_raw=action_obs_latents_raw,
                    action_obs_chunk_video_frame_indices=obs_frame_index,
                    action_proprio_context=action_proprio_context,
                    action_proprio_mask=action_proprio_mask,
                    action_proprio_add=action_proprio_add,
                    action_branch_embedding=self.action_branch_embedding,
                    action_clean_prefix=action_clean_prefix,
                    action_chunk_causal=self.action_chunk_causal,
                    obs_kv_cache=obs_kv_cache,
                    action_memory=action_memory,
                    action_rope_anchor=self._action_rope_anchor(),
                )
                action_tokens = self.action_scheduler.step(
                    out["action_output"], action_deltas[i], action_tokens
                )
            if self.keep_window_obs_blocks:
                window.obs_latents.append(current_obs_block)
            if self.action_chunk_causal and not self._memory_mode:
                window.decoded_chunks.append(action_tokens)
            window.next_chunk_index += 1

        if self.joint_history_chunks or self.context_actions:
            self._interaction.stage(action_tokens)
        if self.num_history_frames > 0:
            stride = (
                self.history_stride
                if self.history_stride is not None
                else self.chunks_per_prefill * self.action_chunk_size
            )
            if current_env_step % stride == 0:
                self._record_history_frame(obs_pixels, current_env_step)

        self._episode_step_counter_per_slot = [
            c + self.execution_steps for c in self._episode_step_counter_per_slot
        ]

        return {
            "action": action_tokens,
            "anchor": agent_pos,
            "chunk_index": chunk_index,
            "prefilled": need_prefill,
            "caption": self._window.caption,
        }


TEXT_DECODE_MODES = ("lockstep", "allmask")


__all__ = ["MotChunkARPolicy", "mot_num_video_latent_frames"]
