"""Event-caption text tower for MoT chunk-AR: a pretrained dense decoder LM
(Qwen3 family) run as a masked-diffusion "third tower" in lockstep with the
video tower, exchanging K/V with it layer by layer.

Everything text-tower specific lives in this module: the LM wrapper and its
weight loading, the fixed-length caption canvas and its masking, the
per-layer step that reads the video tower, the projections that let the
video tower read the text tower, the non-learnable open/ramp schedule of
that edge, and the caption loss. ``forward.py``/``loss.py``/``wan_video.py``
only carry the hooks (an optional ``text_kv`` column block in the video
self-attention, an optional per-layer text step in the two layer loops, an
optional loss term); with ``model.mot_text_tower_enabled=False`` (the
default) none of this is constructed or called and every existing path is
byte-for-byte what it was.

**Lockstep, not a pipeline.** At video layer ``l`` the video block reads the
text tower's CURRENT hidden state (through ``kv_for_video``) and the text
layer mapped to ``l`` reads the video block's INPUT (``layer_step``); both
read the other's pre-layer state, so there is no intra-layer ordering --
the same Jacobi-style exchange the video/action pair already uses. Text
layers are spread over the (deeper) video stack by ``spread_layer_map``.

**Two edges, one schedule.** video -> text is open from step 0 (the LM must
see video to learn captions); text -> video follows ``edge_bias``: a hard
exclusion (the columns are not concatenated at all, so the video tower is
bit-identical to the text-less model) until ``edge_open_step``, then a
linear additive-bias ramp from ``edge_bias_floor`` to 0 over
``edge_ramp_steps``, then plain concatenation. A freshly projected text key
is noise to the pretrained video queries; zero-initialising a gate would
not be an identity start (the logit stays 0 and still absorbs softmax
mass), hence the mask-side schedule.

**Prompted, in the LM's own chat template.** Each row's text sequence is
``[prompt prefix | caption canvas]``: the prefix is the LM's chat template
rendered from a system message that explains the job (see
``DEFAULT_SYSTEM_PROMPT``) and a user message carrying the row's task
instruction, ending with the assistant header -- clean tokens, never
masked, no loss, so the pretrained LM meets the format it was trained on.
The canvas (``canvas_len`` positions) is the assistant turn: the caption's
tokens, ``<|im_end|>``, then ``pad`` to fill -- ALL of them are prediction
targets (LLaDA-style padded canvas), so the LM also learns where the
caption ends. Prefix lengths vary per row; the batch is right-padded and
``attn_mask`` excludes the padding from every attention (text self-
attention and the text -> video columns).

**Captions are optional per row.** A row without a caption keeps its
prompt prefix but gets an all-``[MASK]`` canvas and no CE term; its text
stream still runs and still feeds the video tower (which thereby also
sees the task instruction through the text tower), so the tower learns
from the video loss on every row; rows with a caption anchor that stream
to language. ``full_mask_prob`` forces the all-mask canvas on captioned
rows too, so the "unknown caption" mode is trained on the same
distribution it is served in.

Serving: ``MotChunkARPolicy`` takes ``text_tower=`` and runs the caption
canvas alongside the video denoising (``text_decode_mode``); without it the
video tower runs without text columns, the (trained) CFG-dropout mode.

**v2 (block-causal design revision).** Every default keeps the v1 behaviour
above; the recipe opts in per field:

* ``attention``: ``bidirectional`` (v1) | ``prefix_causal`` (the prompt
  prefix is causal and never reads the canvas; the canvas reads the prefix
  and itself bidirectionally) | ``block_causal`` (as prefix_causal, and the
  canvas is split into ``block_size`` blocks: bidirectional inside a block,
  causal across blocks). The video columns are readable by every text
  query in every mode; the video tower reads every real text token.
* ``shift``: the hidden state at canvas position ``i-1`` predicts the token
  at ``i`` (the AR output head's own alignment); ``finish`` returns the
  logits already re-aligned to positions, so every consumer indexes them
  by position.
* ``loss_scope``: ``canvas`` (v1: every canvas position, pads included) |
  ``caption_eos`` (the caption's tokens and the first ``<|im_end|>`` only).
* Masking: ``mask_min``/``mask_max`` clip the per-row ratio ``r``;
  ``full_mask_prob`` still forces ``r = 1``. Under ``block_causal`` the
  canvas is masked as a BLOCK SUFFIX (the first ``round((1-r) * caption_len)``
  positions known -- whole blocks, then a random subset of the last partial
  block -- everything after masked; a fully known caption also knows its
  pads), matching the left-to-right commit order of the decoder. ``mask_schedule`` couples ``r`` to the row's video noise
  level ``sigma`` (``begin(video_sigma=...)``): ``video_coupled_after`` (the
  narrator: the canvas is never more known than the video's denoising
  progress allows, ``r >= 1 - known_frac(sigma)`` with the decoder's own
  commit schedule) or ``video_coupled_before`` (the reasoner: ``r <=
  sigma``); a fixed ``COUPLE_FRAC`` of the rows stay independently drawn.
* ``self_condition_prob``: ``loss.py`` runs a no-grad pass on the all-mask
  canvas first and, on that fraction of the captioned rows, replaces the
  KNOWN canvas tokens of the graded pass by the model's own predictions
  (``self_condition``), so the video tower is trained on reading its own
  caption, which is what serving hands it.
* Decoding (``decode_step``/``DecodeSchedule``): the caller passes the
  progress ``1 - sigma`` of the video the text just read; the target known
  count is ``known_frac * nominal_len`` on the tower's commit window,
  committing (per row, inside the leftmost unfinished block under
  ``block_causal``) every candidate above ``threshold`` and at least the
  quota; a committed ``<|im_end|>`` pins every later position to pad;
  whatever is still masked when the video is done is filled by
  ``extra_steps`` text passes on the finished video (progress from the
  last sigma to 1), never in one shot.

**v3 (draft-then-revise design revision): draft, then revise with the
video.** A masked-diffusion LM only ever sees "right tokens + [MASK]" in
training, so its sampler never revisits a committed token; a plan drafted
while the video was noise can therefore not follow the video as it forms.
v3 adds the missing half, every default keeping the v2 behaviour:
* ``perturb_max`` (rho_max): besides masking, a training row's KNOWN caption
  tokens are corrupted at a per-row rate rho -- ``perturb_max * sigma`` on
  ``COUPLE_FRAC`` of the rows (a noisy video comes with a draft full of
  errors, a clean one with a clean caption), ``U[0, perturb_max]`` on the
  rest -- by the model's own all-mask predictions (the self-conditioning
  pass) or, on ``perturb_random_frac`` of them (and wherever the model was
  right), a random token (``perturb``). Those positions are graded like
  masked ones (target = the true token): the LM learns to FIND and FIX
  errors, i.e. absorbing + a little uniform noise, and the video tower
  trains on reading an imperfect draft (the graded pass conditions on the
  corrupted canvas), which is what serving hands it.
* ``clean_loss_weight``: the un-corrupted known positions are graded too, at
  this weight. Without it the logits at clean positions are never trained,
  and the decoder's revise step (below) would have no calibrated confidence
  to decide what to re-mask.
* ``history_read``: the text layers also read the rolling context (the
  planner's clip) -- the per-layer history inputs projected through the same
  ``v2t_k``/``v2t_v`` at prefill (``history_kv``, cached on the memory,
  ``attach_history``), RoPE'd at positions before the window. A plan
  drafted at sigma ~ 1 sees only frame 0 and the instruction otherwise.
* Decoding (``DecodeSchedule.remask_budget``): at each lockstep move, before
  committing, up to ``remask_count(progress)`` (``remask_budget`` at
  progress 0, linearly to 0 at ``remask_end``) committed caption tokens whose
  current prediction disagrees with them or falls under
  ``remask_threshold`` are re-masked, least confident first, and re-decoded
  at the NEXT step from the cleaner video (ReMDM-style remasking on the
  trained MDM; a re-masked token is never re-committed from the same logits).
  The EOS and its pads are never re-masked; the final pass never re-masks.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from wall_x.model.core.ops.compiled import fuse_cuda
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config / batch containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MotTextTowerSpec:
    """The ``model.mot_text_*`` fields that reach this module."""

    path: Optional[str]
    canvas_len: int
    loss_weight: float
    full_mask_prob: float
    caption_key: str
    edge_open_step: int
    edge_ramp_steps: int
    edge_bias_floor: float
    system_prompt: Optional[str] = None  # None -> DEFAULT_SYSTEM_PROMPT
    prompt_max_len: int = 160  # cap on the rendered prefix (instruction gets truncated)
    # v2 fields (module docstring); the defaults are the v1 behaviour.
    attention: str = "bidirectional"
    block_size: int = 16
    shift: bool = False
    loss_scope: str = "canvas"
    mask_schedule: str = "independent"
    mask_min: float = 0.0
    mask_max: float = 1.0
    self_condition_prob: float = 0.0
    # the known-count basis shared by the coupling and the decoder; None -> min(32, canvas_len)
    nominal_len: Optional[int] = None
    # v3 fields (module docstring); the defaults are the v2 behaviour.
    perturb_max: float = 0.0
    perturb_random_frac: float = 0.2
    clean_loss_weight: float = 0.0
    history_read: bool = False
    task_state_enabled: bool = False
    task_state_tokens: int = 8
    task_state_width: int = 256
    task_state_feedback: bool = True
    task_state_loss_weight: float = 0.1
    caption_feedback: bool = True

    def __post_init__(self) -> None:
        if self.task_state_tokens < 2 or self.task_state_tokens % 2 or self.task_state_width < 4 or self.task_state_width % 4:
            raise ValueError("invalid task-state tokens/width")
        if self.task_state_loss_weight < 0:
            raise ValueError("task_state_loss_weight must be nonnegative")
        if not self.task_state_enabled and not self.caption_feedback:
            raise ValueError("caption_feedback=False requires task_state_enabled")
        if self.canvas_len <= 0:
            raise ValueError(f"mot_text_canvas_len must be > 0, got {self.canvas_len}")
        if self.nominal_len is None:
            object.__setattr__(self, "nominal_len", min(32, int(self.canvas_len)))
        if not 1 <= self.nominal_len <= self.canvas_len:
            raise ValueError(
                f"mot_text_nominal_len must be in [1, canvas_len], got {self.nominal_len}"
            )
        if self.attention not in TEXT_ATTENTION_MODES:
            raise ValueError(
                f"mot_text_attention must be one of {TEXT_ATTENTION_MODES}, got {self.attention!r}"
            )
        if self.block_size <= 0:
            raise ValueError(f"mot_text_block_size must be > 0, got {self.block_size}")
        if self.loss_scope not in TEXT_LOSS_SCOPES:
            raise ValueError(
                f"mot_text_loss_scope must be one of {TEXT_LOSS_SCOPES}, got {self.loss_scope!r}"
            )
        if self.mask_schedule not in TEXT_MASK_SCHEDULES:
            raise ValueError(
                f"mot_text_mask_schedule must be one of {TEXT_MASK_SCHEDULES}, "
                f"got {self.mask_schedule!r}"
            )
        if not 0.0 <= self.mask_min <= self.mask_max <= 1.0:
            raise ValueError(
                "mot_text_mask_min/max must satisfy 0 <= min <= max <= 1, got "
                f"{self.mask_min}/{self.mask_max}"
            )
        if not 0.0 <= self.self_condition_prob <= 1.0:
            raise ValueError(
                f"mot_text_self_condition_prob must be in [0, 1], got {self.self_condition_prob}"
            )
        if not 0.0 <= self.perturb_max <= 1.0:
            raise ValueError(f"mot_text_perturb_max must be in [0, 1], got {self.perturb_max}")
        if not 0.0 <= self.perturb_random_frac <= 1.0:
            raise ValueError(
                f"mot_text_perturb_random_frac must be in [0, 1], got {self.perturb_random_frac}"
            )
        if self.clean_loss_weight < 0.0:
            raise ValueError(
                f"mot_text_clean_loss_weight must be >= 0, got {self.clean_loss_weight}"
            )
        if self.prompt_max_len <= 0:
            raise ValueError(
                f"mot_text_prompt_max_len must be > 0, got {self.prompt_max_len}"
            )
        if self.loss_weight < 0:
            raise ValueError(
                f"mot_text_loss_weight must be >= 0, got {self.loss_weight}"
            )
        if not 0.0 <= self.full_mask_prob <= 1.0:
            raise ValueError(
                f"mot_text_full_mask_prob must be in [0, 1], got {self.full_mask_prob}"
            )
        if self.edge_open_step < 0 or self.edge_ramp_steps < 0:
            raise ValueError("mot_text_edge_open_step/ramp_steps must be >= 0")
        if self.edge_bias_floor > 0:
            raise ValueError(
                f"mot_text_edge_bias_floor must be <= 0, got {self.edge_bias_floor}"
            )


TEXT_ATTENTION_MODES = ("bidirectional", "prefix_causal", "block_causal")
TEXT_LOSS_SCOPES = ("canvas", "caption_eos")
TEXT_MASK_SCHEDULES = ("independent", "video_coupled_after", "video_coupled_before")
# The decoder's commit schedule and the training-time coupling share these two
# constants: no canvas token is committed while the video's denoising progress
# (1 - sigma) is below COMMIT_START_FRAC, and after that the known fraction of
# the canvas grows linearly with the progress. Under `video_coupled_after` a
# training row's canvas is masked at least that much (COUPLE_FRAC of the rows;
# the rest keep an independent ratio, Diffusion Forcing's robustness argument).
COMMIT_START_FRAC = 0.3
COUPLE_FRAC = 0.8
# The two commit windows on the video's denoising progress ``1 - sigma`` (the
# SAME quantity in training and serving -- a step
# fraction runs far ahead of 1 - sigma under inference shift 5):
#   narrator (`video_coupled_after`):  nothing known until progress 0.3, then
#                                       linear to fully known at progress 1;
#   reasoner (`video_coupled_before`): decoded during the first 0.3 of the
#                                       progress (sigma >= ~0.7), fully known after.
COMMIT_WINDOWS = {
    "video_coupled_after": (COMMIT_START_FRAC, 1.0),
    "video_coupled_before": (0.0, COMMIT_START_FRAC),
    "independent": (COMMIT_START_FRAC, 1.0),  # decoded like the narrator
}


def known_fraction_for_progress(progress, start: float = COMMIT_START_FRAC, end: float = 1.0):
    """The decoder's target known fraction of the NOMINAL caption length at
    video denoising ``progress = 1 - sigma`` in [0, 1] (tensor or float): 0
    until ``start``, linear to 1 at ``end``, 1 after. Training bounds its
    mask ratio with the same map at the row's own sigma."""
    span = max(float(end) - float(start), 1e-6)
    if isinstance(progress, torch.Tensor):
        return ((progress - start) / span).clamp(0.0, 1.0)
    return min(max((float(progress) - start) / span, 0.0), 1.0)


def video_progress(sigma):
    """``1 - sigma`` for a sigma in [0, 1] (tensor or float): the one
    progress measure both sides use."""
    if isinstance(sigma, torch.Tensor):
        return 1.0 - sigma.clamp(0.0, 1.0)
    return 1.0 - min(max(float(sigma), 0.0), 1.0)


@dataclass(frozen=True)
class DecodeSchedule:
    """Serving-side knobs of the v2 decoder (not checkpoint-carried). The
    commit window itself is NOT here: it is the tower's ``mask_schedule``'s
    (``COMMIT_WINDOWS``), so training and serving cannot drift apart.
    ``threshold``: confidence above which a candidate is committed even
    beyond the quota; ``min_commit``: the least positions committed per
    call once committing (when any candidate remains); ``extra_steps``:
    text passes on the finished video that fill what is still masked."""

    threshold: float = 0.9
    min_commit: int = 1
    extra_steps: int = 4
    # v3 revise (module docstring): ``remask_budget`` committed caption tokens may
    # be re-masked per move at progress 0, linearly fewer until ``remask_end``,
    # none after; a token qualifies when its current prediction disagrees with it
    # or its confidence is below ``remask_threshold``. 0 = v2 (never revise).
    remask_budget: int = 0
    remask_threshold: float = 0.5
    remask_end: float = 0.9

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        if self.min_commit < 0 or self.extra_steps < 0:
            raise ValueError("min_commit / extra_steps must be >= 0")
        if self.remask_budget < 0:
            raise ValueError(f"remask_budget must be >= 0, got {self.remask_budget}")
        if not 0.0 <= self.remask_threshold <= 1.0:
            raise ValueError(f"remask_threshold must be in [0, 1], got {self.remask_threshold}")
        if not 0.0 < self.remask_end <= 1.0:
            raise ValueError(f"remask_end must be in (0, 1], got {self.remask_end}")

    def remask_count(self, progress: float) -> int:
        """How many committed tokens this move may re-mask: ``remask_budget``
        at progress 0, linearly to 0 at ``remask_end`` (0 from there on)."""
        if self.remask_budget <= 0:
            return 0
        p = min(max(float(progress), 0.0), 1.0)
        if p >= self.remask_end:
            return 0
        return int(round(self.remask_budget * (self.remask_end - p) / self.remask_end))

    def extra_progress(self, j: int, last_progress: float) -> float:
        """The progress the ``j``-th (0-based) extra pass decodes at: from
        the finished video's ``last_progress`` linearly to 1.0 on the last
        pass, so the canvas is complete after it."""
        p0 = min(max(float(last_progress), 0.0), 1.0)
        return p0 + (1.0 - p0) * (j + 1) / max(self.extra_steps, 1)


DEFAULT_SYSTEM_PROMPT = (
    "You are the language head of a robot world model. Together with this "
    "conversation you receive the robot's current camera observation and the "
    "video frames the model predicts for the next few seconds. Describe, in "
    "one sentence, the manipulation event the robot performs in that video "
    "window: which arm moves, what object it acts on, and where it goes. "
    "Answer with the description only."
)


@dataclass(frozen=True)
class TextBatch:
    """One batch's tokenised ``[prompt prefix | caption canvas]`` rows,
    right-padded to a common length ``L``. ``tokens``/``labels`` ``[B, L]``
    long -- ``labels`` is -100 everywhere except the canvas of a captioned
    row (caption tokens, ``<|im_end|>``, then pad, all targets);
    ``attn_mask`` ``[B, L]`` bool marks real tokens (prefix + canvas);
    ``canvas_mask`` ``[B, L]`` bool marks the canvas positions;
    ``has_caption`` ``[B]`` bool; ``caption_len`` ``[B]`` long is the number
    of caption tokens including the ``<|im_end|>`` (0 without a caption).
    Under ``loss_scope == "caption_eos"`` the labels of the pads after it
    are -100."""

    tokens: torch.Tensor
    labels: torch.Tensor
    has_caption: torch.Tensor
    attn_mask: torch.Tensor
    canvas_mask: torch.Tensor
    caption_len: Optional[torch.Tensor] = None
    task_state_targets: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.caption_len is None:
            object.__setattr__(
                self, "caption_len", torch.zeros_like(self.has_caption, dtype=torch.long)
            )
        if self.tokens.ndim != 2 or self.labels.shape != self.tokens.shape:
            raise ValueError("TextBatch.tokens/labels must be [B, L] with equal shapes")
        if (
            self.attn_mask.shape != self.tokens.shape
            or self.canvas_mask.shape != self.tokens.shape
        ):
            raise ValueError("TextBatch.attn_mask/canvas_mask must be [B, L]")
        if self.has_caption.shape != self.tokens.shape[:1]:
            raise ValueError("TextBatch.has_caption must be [B]")
        if bool((self.canvas_mask & ~self.attn_mask).any()):
            raise ValueError("TextBatch.canvas positions must be real tokens")


@dataclass(frozen=True, eq=False)
class MotTextState:
    """Per-forward, per-batch text-side state (built once by
    ``MotTextTower.begin``; the running hidden state itself is carried as
    a plain tensor through the layer loops, never stored here)."""

    labels: torch.Tensor  # [B, L], -100 = no loss
    masked: torch.Tensor  # [B, L] bool, positions replaced by [MASK]
    has_caption: torch.Tensor  # [B] bool
    attn_mask: torch.Tensor  # [B, L] bool, real tokens (prefix + canvas)
    tokens: torch.Tensor  # [B, L] long, the current canvas/prefix token ids
    canvas_mask: torch.Tensor  # [B, L] bool, canvas positions
    mask_ratio: torch.Tensor  # [B] float, the r each row's canvas was masked at
    initial_hidden: torch.Tensor  # [B, L, hidden], embeddings with masks applied
    edge_bias: Optional[float]  # None = text->video edge closed this step
    # v2: [B, L, L] bool text self-attention (query x key) under prefix_causal /
    # block_causal, None under bidirectional (the key mask alone applies);
    # canvas_start [B] = each row's prefix length; caption_len [B] as TextBatch's.
    # Qwen RoPE tables: video prefix positions [1, Sv, head_dim]; text
    # positions per row [B, L, head_dim] (prefix then canvas, contiguous
    # after the video prefix; padding gets position 0, it is never a key)
    cos_video: torch.Tensor
    sin_video: torch.Tensor
    cos_text: torch.Tensor
    sin_text: torch.Tensor
    self_mask: Optional[torch.Tensor] = None
    canvas_start: Optional[torch.Tensor] = None
    caption_len: Optional[torch.Tensor] = None
    # v3: [B] float, the rate rho each row's known caption tokens are corrupted at
    # (0 = none; ``perturb`` applies it); the rolling context read by the text
    # layers -- one un-RoPE'd (k, v) ``[B, Sh, kv_heads, head_dim]`` per TEXT layer
    # (None where the tower has no history for that layer), its key mask
    # ``[B, Sh]`` and RoPE tables (``attach_history``); None = no history columns.
    perturb_ratio: Optional[torch.Tensor] = None
    history_kv: Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], ...]] = None
    history_key_mask: Optional[torch.Tensor] = None
    cos_history: Optional[torch.Tensor] = None
    sin_history: Optional[torch.Tensor] = None

    def block_index(self, block_size: int) -> torch.Tensor:
        """``[B, L]`` long: each canvas position's block (0-based); -1 off
        the canvas."""
        L = self.tokens.shape[1]
        idx = torch.arange(L, device=self.tokens.device)[None, :]
        start = self.canvas_start.to(self.tokens.device)[:, None]
        return torch.where(self.canvas_mask, (idx - start) // int(block_size), torch.full_like(idx, -1))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def spread_layer_map(
    num_text_layers: int, num_video_layers: int
) -> List[Optional[int]]:
    """Which text layer (or ``None``) runs at each video layer: text layer
    ``j`` runs at video layer ``floor(j * num_video / num_text)``. Every text
    layer runs exactly once, in order, spread over the whole video stack (a
    28-layer LM on a 30-layer DiT leaves two video layers without a text
    step; a deeper LM than DiT is refused)."""
    if num_text_layers <= 0 or num_video_layers <= 0:
        raise ValueError("layer counts must be positive")
    if num_text_layers > num_video_layers:
        raise ValueError(
            f"text tower has {num_text_layers} layers but the video tower only "
            f"{num_video_layers}; lockstep needs num_text_layers <= num_video_layers"
        )
    mapping: List[Optional[int]] = [None] * num_video_layers
    for j in range(num_text_layers):
        mapping[(j * num_video_layers) // num_text_layers] = j
    return mapping


def edge_bias_for_step(
    global_step: int, *, open_step: int, ramp_steps: int, floor: float
) -> Optional[float]:
    """``None`` (closed, hard exclusion) before ``open_step``; a linear ramp
    from ``floor`` to 0.0 over ``ramp_steps``; 0.0 (plain concatenation)
    after. ``floor`` must be <= 0."""
    if global_step < open_step:
        return None
    if ramp_steps <= 0 or global_step >= open_step + ramp_steps:
        return 0.0
    frac = (global_step - open_step) / float(ramp_steps)
    return float(floor + (0.0 - floor) * frac)


def _qwen_rope_tables(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float,
    device,
    dtype=torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """HF-style (rotate-half, full head_dim) cos/sin tables ``[1, S,
    head_dim]`` from the checkpoint's own ``rotary_emb.inv_freq``/
    ``attention_scaling`` (transformers 5 keeps theta under
    ``config.rope_parameters``; reading the buffer sidesteps the
    version-dependent config layout)."""
    freqs = (
        positions.to(device=device, dtype=torch.float32)[:, None]
        * inv_freq.to(device=device, dtype=torch.float32)[None, :]
    )
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = (emb.cos() * attention_scaling).to(dtype)
    sin = (emb.sin() * attention_scaling).to(dtype)
    return cos[None], sin[None]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def _apply_qwen_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """``x``: ``[B, S, H, D]``; ``cos``/``sin``: ``[1, S, D]``."""
    cos = cos[:, :, None, :].to(x.dtype)
    sin = sin[:, :, None, :].to(x.dtype)
    return x * cos + _rotate_half(x) * sin


@fuse_cuda
def _rms_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


# ---------------------------------------------------------------------------
# The tower
# ---------------------------------------------------------------------------


class _TextLayerUnit(nn.Module):
    """One HF decoder layer as its own FSDP2 unit. ``forward(*tensors,
    step_fn)`` runs ``step_fn(self.layer, *tensors)``, so the custom per-
    layer step (which drives the layer's submodules directly, with its own
    attention call) still enters through THIS module's ``__call__`` -- where
    FSDP2's unshard/reshard hooks live -- exactly like the DiT blocks'
    ``block(x, step_fn=...)`` convention in ``forward.py``."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, *tensors: torch.Tensor, step_fn):
        return step_fn(self.layer, *tensors)


class MotTextTower(nn.Module):
    """See the module docstring.

    ``video_dim``/``video_num_heads``/``video_head_dim``/``video_num_layers``
    are the DiT's; the LM comes from ``spec.path`` (a Hugging Face Qwen3
    checkpoint directory, loaded with ``transformers``) or, for tests, from
    an explicit ``hf_config`` (random init). Only Qwen3's dense decoder
    layout is supported: the per-layer step below drives each HF decoder
    layer's own submodules (norms, q/k/v/o projections with q/k RMSNorm,
    MLP) with its own attention call, so foreign K/V columns can be
    concatenated and the canvas can attend bidirectionally.
    """

    def __init__(
        self,
        *,
        spec: MotTextTowerSpec,
        video_dim: int,
        video_num_heads: int,
        video_head_dim: int,
        video_num_layers: int,
        hf_config: Any = None,
        tokenizer: Any = None,
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.spec = spec
        self.video_dim = int(video_dim)
        self.video_num_heads = int(video_num_heads)
        self.video_head_dim = int(video_head_dim)
        self.video_num_layers = int(video_num_layers)

        from transformers import Qwen3ForCausalLM

        if spec.path:
            lm = Qwen3ForCausalLM.from_pretrained(spec.path, dtype=torch_dtype)
            if tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(spec.path)
        else:
            if hf_config is None:
                raise ValueError(
                    "MotTextTower needs spec.path or an explicit hf_config"
                )
            lm = Qwen3ForCausalLM(hf_config).to(torch_dtype)
        self.tokenizer = tokenizer
        cfg = lm.config
        if getattr(cfg, "model_type", "qwen3") != "qwen3":
            raise ValueError(
                f"MotTextTower supports Qwen3 dense checkpoints only, got {cfg.model_type!r}"
            )
        self.hidden = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(
            getattr(cfg, "head_dim", None) or self.hidden // self.num_heads
        )
        rotary = lm.model.rotary_emb
        self.register_buffer(
            "rope_inv_freq", rotary.inv_freq.detach().clone().float(), persistent=False
        )
        self.rope_attention_scaling = float(getattr(rotary, "attention_scaling", 1.0))
        self.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        self.pad_token_id = int(
            cfg.pad_token_id
            if cfg.pad_token_id is not None
            else (cfg.eos_token_id or 0)
        )
        # Canvas terminator: the chat template's turn end (`<|im_end|>` on
        # Qwen), falling back to the config's eos.
        eos = None
        if tokenizer is not None:
            eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if eos is None or eos == getattr(tokenizer, "unk_token_id", None):
                eos = tokenizer.eos_token_id
        if eos is None:
            eos = (
                cfg.eos_token_id if cfg.eos_token_id is not None else self.pad_token_id
            )
        self.eos_token_id = int(eos)
        self._prompt_cache: Dict[str, List[int]] = {}
        if tokenizer is not None:
            overhead = len(self._render_prompt(""))
            if overhead + 8 > spec.prompt_max_len:
                raise ValueError(
                    f"mot_text_prompt_max_len={spec.prompt_max_len} leaves no room for the "
                    f"task instruction: the chat template with the system prompt alone is "
                    f"{overhead} tokens. Raise mot_text_prompt_max_len or shorten "
                    "mot_text_system_prompt."
                )
        # The HF wrapper is taken apart into this module's own children: each
        # decoder layer becomes a `_TextLayerUnit` (its own FSDP2 unit, see
        # that class), and the state_dict keys are `{embed_tokens, layers.j.
        # layer, norm, lm_head}.*` under `pipe.mot_text_tower.` with no tied/
        # duplicate entries -- a tied lm_head is untied by copying, so the
        # root FSDP2 unit never sees one parameter under two modules.
        self.embed_tokens = lm.model.embed_tokens
        self.layers = nn.ModuleList(
            [_TextLayerUnit(layer) for layer in lm.model.layers]
        )
        self.norm = lm.model.norm
        if lm.lm_head.weight is lm.model.embed_tokens.weight:
            self.lm_head = nn.Linear(self.hidden, int(cfg.vocab_size), bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(lm.model.embed_tokens.weight)
        else:
            self.lm_head = lm.lm_head
        self.hf_config = cfg
        del lm
        self.layer_map = spread_layer_map(len(self.layers), self.video_num_layers)

        embed = self.embed_tokens.weight
        with torch.no_grad():
            init = embed.float().mean(0)
        self.mask_embed = nn.Parameter(init.to(embed.dtype))

        kv_width = self.num_kv_heads * self.head_dim
        self.v2t_k = nn.ModuleList(
            [nn.Linear(self.video_dim, kv_width, bias=False) for _ in self.layers]
        )
        self.v2t_v = nn.ModuleList(
            [nn.Linear(self.video_dim, kv_width, bias=False) for _ in self.layers]
        )
        video_kv_width = self.video_num_heads * self.video_head_dim
        self.t2v_k = nn.ModuleList(
            [
                nn.Linear(self.hidden, video_kv_width, bias=False)
                for _ in range(self.video_num_layers)
            ]
        )
        self.t2v_v = nn.ModuleList(
            [
                nn.Linear(self.hidden, video_kv_width, bias=False)
                for _ in range(self.video_num_layers)
            ]
        )
        for m in (*self.v2t_k, *self.v2t_v, *self.t2v_k, *self.t2v_v):
            nn.init.normal_(m.weight, std=0.02)
        self.task_state = None
        if spec.task_state_enabled:
            from .task_state import TaskStateAdapter
            self.task_state = TaskStateAdapter(self.hidden, self.video_dim, kv_width,
                                              spec.task_state_tokens, spec.task_state_width)
        self.to(torch_dtype)

    def initial_joint_hidden(self, state, video_patches, tokens_per_frame, temporal_patch_size=1):
        """Hook before video layers: capture ONLY the clean current-frame patches.

        Video patch embedding must be frame-local (Wan temporal patch size 1).
        No updated video hidden, caption embedding or target enters current slots.
        """
        if self.task_state is None:
            return state.initial_hidden
        if temporal_patch_size != 1:
            raise ValueError("causal task-state observation requires frame-local temporal patch size 1")
        if tokens_per_frame <= 0 or tokens_per_frame > video_patches.shape[1]:
            raise ValueError("invalid current-frame patch count")
        hist = None
        if state.history_kv is not None:
            entry = next((v for v in state.history_kv if v is not None), None)
            if entry is not None:
                hist = entry[1].flatten(2)
        slots = self.task_state.initialize(
            self.embed_tokens(state.tokens), state.attn_mask & ~state.canvas_mask,
            video_patches[:, :tokens_per_frame], hist, state.history_key_mask)
        return torch.cat([state.initial_hidden, slots], 1)

    def task_predictions(self, hidden):
        if self.task_state is None:
            return None
        return self.task_state.predictions(hidden[:, -self.spec.task_state_tokens:])

    def task_loss(self, predictions, batch):
        targets = batch.task_state_targets or {}
        b = batch.tokens.shape[0]
        semantic = {}
        for name, field in (("current_semantic", "current_caption"), ("next_semantic", "next_caption")):
            texts = targets.get(field) or [""] * b
            if len(texts) != b:
                raise ValueError(f"task_state {field}: expected B strings")
            vectors, valid = [], []
            for text in texts:
                ids = self.tokenizer.encode(str(text or ""), add_special_tokens=False)[:self.spec.canvas_len]
                valid.append(bool(ids))
                index = torch.tensor(ids or [self.pad_token_id], device=batch.tokens.device, dtype=torch.long)
                index = index.to(self.embed_tokens.weight.device)
                vectors.append(self.embed_tokens(index).detach().mean(0))
            semantic[name] = (torch.stack(vectors), torch.tensor(valid, device=vectors[0].device))
        return self.task_state.loss(predictions, targets, semantic)

    # ---- captions -> tokens ------------------------------------------------

    def prompt_ids(self, instruction: Optional[str]) -> List[int]:
        """The chat-template prefix for one row: system prompt + user turn
        carrying the task instruction + assistant header (``add_generation_
        prompt``; thinking disabled where the template supports it). Capped
        at ``spec.prompt_max_len`` by truncating the instruction text, never
        the template scaffolding. Cached per instruction string."""
        if self.tokenizer is None:
            raise RuntimeError(
                "MotTextTower has no tokenizer (built without spec.path)"
            )
        text = " ".join(str(instruction or "").split())
        cached = self._prompt_cache.get(text)
        if cached is not None:
            return cached
        ids = self._render_prompt(text)
        if len(ids) > self.spec.prompt_max_len:
            # Truncate the instruction text only; the scaffolding (system
            # prompt, turn markers, assistant header) always survives --
            # __init__ guarantees it fits with room to spare.
            overhead = len(self._render_prompt(""))
            budget = max(self.spec.prompt_max_len - overhead, 1)
            instr_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            while budget > 0:
                ids = self._render_prompt(self.tokenizer.decode(instr_ids[:budget]))
                if len(ids) <= self.spec.prompt_max_len:
                    break
                budget -= max(1, len(ids) - self.spec.prompt_max_len)
            else:
                ids = self._render_prompt("")
        if len(self._prompt_cache) >= 4096:
            self._prompt_cache.clear()
        self._prompt_cache[text] = ids
        return ids

    def _render_prompt(self, instruction_text: str) -> List[int]:
        system = self.spec.system_prompt or DEFAULT_SYSTEM_PROMPT
        user = (
            f"Task instruction: {instruction_text}"
            if instruction_text
            else "Task instruction: (none)"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        out = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
        ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out
        return [int(t) for t in ids]

    def encode_captions(
        self, instructions: Sequence[Optional[str]], captions: Sequence[Optional[str]]
    ) -> TextBatch:
        """Build one batch's ``[prompt prefix | canvas]`` rows (see the module
        docstring). ``instructions[i]`` is the row's task instruction (goes
        into the prompt); ``captions[i]`` its event caption or ``None``/empty
        for a caption-less row (all-pad canvas, labels -100)."""
        if len(instructions) != len(captions):
            raise ValueError("instructions and captions must have the same length")
        T = self.spec.canvas_len
        prefixes = [self.prompt_ids(ins) for ins in instructions]
        L = max(len(pf) for pf in prefixes) + T
        B = len(captions)
        tokens = torch.full((B, L), self.pad_token_id, dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        attn = torch.zeros(B, L, dtype=torch.bool)
        canvas = torch.zeros(B, L, dtype=torch.bool)
        has = torch.zeros(B, dtype=torch.bool)
        cap_len = torch.zeros(B, dtype=torch.long)
        for i, (pf, cap) in enumerate(zip(prefixes, captions)):
            P = len(pf)
            tokens[i, :P] = torch.tensor(pf, dtype=torch.long)
            attn[i, : P + T] = True
            canvas[i, P : P + T] = True
            if cap is None or not str(cap).strip():
                continue
            ids = self.tokenizer(str(cap).strip(), add_special_tokens=False)[
                "input_ids"
            ][: T - 1]
            if not ids:
                continue
            row = ids + [self.eos_token_id] + [self.pad_token_id] * (T - len(ids) - 1)
            tokens[i, P : P + T] = torch.tensor(row, dtype=torch.long)
            n_cap = len(ids) + 1
            if self.spec.loss_scope == "caption_eos":
                labels[i, P : P + n_cap] = tokens[i, P : P + n_cap]
            else:
                labels[i, P : P + T] = tokens[i, P : P + T]
            cap_len[i] = n_cap
            has[i] = True
        return TextBatch(
            tokens=tokens,
            labels=labels,
            has_caption=has,
            attn_mask=attn,
            canvas_mask=canvas,
            caption_len=cap_len,
        )

    # ---- per-forward state ---------------------------------------------------

    def edge_bias(self, global_step: int) -> Optional[float]:
        return edge_bias_for_step(
            int(global_step),
            open_step=self.spec.edge_open_step,
            ramp_steps=self.spec.edge_ramp_steps,
            floor=self.spec.edge_bias_floor,
        )

    def begin(
        self,
        text_batch: TextBatch,
        *,
        num_video_tokens: int,
        device: torch.device,
        global_step: int,
        mask_ratio: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        video_sigma: Optional[torch.Tensor] = None,
        perturb_ratio: Optional[torch.Tensor] = None,
    ) -> MotTextState:
        """Sample this forward's masks, embed the canvas, build RoPE tables.
        ``mask_ratio`` (``[B]`` in [0, 1]) overrides the sampling (tests /
        serving); caption-less rows are always fully masked. ``video_sigma``
        (``[B]`` in [0, 1], the row's video noise level) drives the
        ``mask_schedule`` coupling (module docstring); without it the ratio
        is drawn independently."""
        tokens = text_batch.tokens.to(device)
        labels = text_batch.labels.to(device)
        has = text_batch.has_caption.to(device)
        attn = text_batch.attn_mask.to(device)
        canvas = text_batch.canvas_mask.to(device)
        cap_len = text_batch.caption_len.to(device)
        B, L = tokens.shape
        spec = self.spec
        if mask_ratio is None:
            u_row = torch.rand(B, device=device, generator=generator)
            r = spec.mask_min + (spec.mask_max - spec.mask_min) * u_row
            force_full = (
                torch.rand(B, device=device, generator=generator) < spec.full_mask_prob
            )
            if spec.mask_schedule != "independent" and video_sigma is not None:
                sigma = video_sigma.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                coupled = torch.rand(B, device=device, generator=generator) < COUPLE_FRAC
                start, end = COMMIT_WINDOWS[spec.mask_schedule]
                known = known_fraction_for_progress(video_progress(sigma), start, end)
                # A coupled row draws from [0, mask_max] (mask_min stays a
                # variance control for the independent rows only), so the
                # fully known caption -- serving's state once the video is
                # clean -- is reachable in training.
                r_c = spec.mask_max * u_row
                if spec.mask_schedule == "video_coupled_after":
                    # narrator: never more known than the decoder has committed
                    r_c = torch.maximum(r_c, 1.0 - known)
                else:
                    # reasoner: at least as known as the decoder has committed
                    r_c = torch.minimum(r_c, 1.0 - known)
                r = torch.where(coupled, r_c, r)
            r = torch.where(force_full, torch.ones_like(r), r)
        else:
            r = mask_ratio.to(device=device, dtype=torch.float32)
        r = torch.where(has, r, torch.ones_like(r))
        # v3: the rate the row's known caption tokens are corrupted at (``perturb``):
        # coupled to the video like r (a noisy video comes with an error-ridden
        # draft), independently drawn on the rest; 0 unless perturb_max > 0.
        if perturb_ratio is not None:
            rho = perturb_ratio.to(device=device, dtype=torch.float32)
        elif spec.perturb_max > 0.0:
            rho = spec.perturb_max * torch.rand(B, device=device, generator=generator)
            if video_sigma is not None:
                sigma_r = video_sigma.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                coupled_rho = torch.rand(B, device=device, generator=generator) < COUPLE_FRAC
                rho = torch.where(coupled_rho, spec.perturb_max * sigma_r, rho)
        else:
            rho = torch.zeros(B, device=device, dtype=torch.float32)
        rho = torch.where(has, rho, torch.zeros_like(rho))
        canvas_start = canvas.long().argmax(dim=1)  # first canvas position (the prefix length)
        if spec.attention == "block_causal":
            masked = self._block_suffix_mask(
                r, canvas, canvas_start, has, cap_len, generator=generator
            )
        elif spec.mask_schedule != "independent":
            # v2 without blocks: the same known COUNT on the nominal length,
            # at random caption positions (the decoder commits anywhere)
            masked = self._count_mask(r, canvas, canvas_start, has, cap_len, generator=generator)
        else:
            u = torch.rand(B, L, device=device, generator=generator)
            # v1: only canvas positions are ever masked (the prompt prefix is
            # clean); caption-less rows mask their whole canvas.
            masked = canvas & ((u < r[:, None]) | ~has[:, None])

        embed = self.embed_tokens(tokens)
        hidden = torch.where(
            masked[..., None], self.mask_embed.to(embed.dtype)[None, None, :], embed
        )
        self_mask = self._self_attention_mask(attn, canvas, canvas_start)

        pos_video = torch.arange(num_video_tokens, device=device)
        # Per-row text positions: contiguous after the video prefix over the
        # real tokens (prefix then canvas); padding gets 0 and is never a key.
        pos_text = (torch.cumsum(attn.long(), dim=1) - 1 + num_video_tokens).clamp_min(
            0
        )
        pos_text = torch.where(attn, pos_text, torch.zeros_like(pos_text))
        cos_v, sin_v = _qwen_rope_tables(
            pos_video, self.rope_inv_freq, self.rope_attention_scaling, device
        )
        cos_t, sin_t = _qwen_rope_tables(
            pos_text.reshape(-1),
            self.rope_inv_freq,
            self.rope_attention_scaling,
            device,
        )
        cos_t = cos_t.reshape(B, L, -1)
        sin_t = sin_t.reshape(B, L, -1)
        return MotTextState(
            labels=labels,
            masked=masked,
            has_caption=has,
            attn_mask=attn,
            tokens=tokens,
            canvas_mask=canvas,
            mask_ratio=r,
            initial_hidden=hidden,
            edge_bias=self.edge_bias(global_step),
            cos_video=cos_v,
            sin_video=sin_v,
            cos_text=cos_t,
            sin_text=sin_t,
            self_mask=self_mask,
            canvas_start=canvas_start,
            caption_len=cap_len,
            perturb_ratio=rho,
        )

    def _block_suffix_mask(
        self,
        r: torch.Tensor,
        canvas: torch.Tensor,
        canvas_start: torch.Tensor,
        has: torch.Tensor,
        cap_len: torch.Tensor,
        *,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """Block-suffix masking (module docstring): per row ``n = round((1 -
        r) * nominal_len)`` known positions -- the first whole blocks, then a
        random subset of the next block -- and everything after masked. The
        count is on ``spec.nominal_len`` (the decoder's basis too, since
        serving does not know the caption length), never on the canvas (a
        128-position canvas would leave a 24-token caption fully visible at
        most ratios). Once the count reaches the caption's end (tokens +
        EOS) the pads after it are known too (serving's EOS rule).
        Caption-less rows are fully masked."""
        B, L = canvas.shape
        T = int(self.spec.canvas_len)
        bs = int(self.spec.block_size)
        n_known = self._known_count(r, cap_len, has)
        idx = torch.arange(L, device=canvas.device)[None, :]
        ci = idx - canvas_start[:, None]  # canvas index, negative on the prefix
        k = n_known // bs
        m = n_known % bs
        whole_known = ci < (k * bs)[:, None]
        in_partial = (ci >= (k * bs)[:, None]) & (ci < ((k + 1) * bs)[:, None])
        # rank the partial block's positions by a random key; the first m are known
        u = torch.rand(B, L, device=canvas.device, generator=generator)
        u = torch.where(in_partial & canvas, u, torch.full_like(u, 2.0))
        order = u.argsort(dim=1)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, idx.expand(B, L))
        partial_known = in_partial & (rank < m[:, None])
        known = canvas & (whole_known | partial_known)
        return canvas & ~known

    def _known_count(self, r: torch.Tensor, cap_len: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
        """``[B]`` long: ``round((1 - r) * nominal_len)`` clamped to the
        caption; the whole canvas (``canvas_len``) once the caption is fully
        known; 0 for caption-less rows."""
        T = int(self.spec.canvas_len)
        cap = cap_len.to(r.device).clamp(1, T)
        n = torch.round((1.0 - r) * float(self.spec.nominal_len)).long().clamp(0, T)
        n = torch.where(n >= cap, torch.full_like(n, T), n)
        return torch.where(has, n, torch.zeros_like(n))

    def _count_mask(
        self,
        r: torch.Tensor,
        canvas: torch.Tensor,
        canvas_start: torch.Tensor,
        has: torch.Tensor,
        cap_len: torch.Tensor,
        *,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        """The v2 mask for the non-block attention modes: the same known
        count as ``_block_suffix_mask`` (``_known_count``), at RANDOM caption
        positions; pads after the caption are masked unless the caption is
        fully known."""
        B, L = canvas.shape
        n_known = self._known_count(r, cap_len, has)
        idx = torch.arange(L, device=canvas.device)[None, :]
        ci = idx - canvas_start[:, None]
        in_caption = canvas & (ci < cap_len.to(canvas.device)[:, None])
        u = torch.rand(B, L, device=canvas.device, generator=generator)
        u = torch.where(in_caption, u, torch.full_like(u, 2.0))
        order = u.argsort(dim=1)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, idx.expand(B, L))
        known = (in_caption & (rank < n_known[:, None])) | (canvas & (n_known >= int(self.spec.canvas_len))[:, None])
        return canvas & ~known

    def training_known_bound(self, sigma, caption_len: int) -> int:
        """The most canvas positions a coupled training row may have known
        at video noise ``sigma`` (the consistency contract the decoder must
        respect): narrator -> an upper bound, reasoner -> the count the row
        has at least. Tests use it against ``decode_step``'s targets."""
        start, end = COMMIT_WINDOWS[self.spec.mask_schedule]
        known = known_fraction_for_progress(video_progress(float(sigma)), start, end)
        n = int(round(known * self.spec.nominal_len))
        return int(self.spec.canvas_len) if n >= int(caption_len) else n

    def _self_attention_mask(
        self, attn: torch.Tensor, canvas: torch.Tensor, canvas_start: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """``[B, L, L]`` bool query x key text self-attention under the v2
        modes (``None`` under ``bidirectional``, where only the key mask
        applies): the prefix is causal and never reads the canvas; the
        canvas reads the whole prefix and, under ``block_causal``, only the
        canvas blocks up to its own. Padding is never a key."""
        mode = self.spec.attention
        if mode == "bidirectional":
            return None
        B, L = attn.shape
        idx = torch.arange(L, device=attn.device)
        prefix = attn & ~canvas
        q_prefix = prefix[:, :, None]
        k_prefix = prefix[:, None, :]
        causal = (idx[None, :, None] >= idx[None, None, :])  # [1, L, L] key <= query
        allow = q_prefix & k_prefix & causal  # prefix -> earlier prefix
        q_canvas = canvas[:, :, None]
        allow = allow | (q_canvas & k_prefix)  # canvas -> whole prefix
        if mode == "prefix_causal":
            allow = allow | (q_canvas & canvas[:, None, :])
        else:
            ci = idx[None, :] - canvas_start[:, None]
            blk = torch.where(canvas, ci // int(self.spec.block_size), torch.full_like(ci, -1))
            allow = allow | (q_canvas & canvas[:, None, :] & (blk[:, None, :] <= blk[:, :, None]))
        return allow & attn[:, None, :]

    # ---- self-conditioning (training) ---------------------------------------

    def allmask_state(self, state: MotTextState) -> MotTextState:
        """The same rows with a fully masked canvas (what serving starts from
        and what the self-conditioning pass sees)."""
        masked = state.canvas_mask.clone()
        embed = self.embed_tokens(state.tokens)
        hidden = torch.where(
            masked[..., None], self.mask_embed.to(embed.dtype)[None, None, :], embed
        )
        return dataclasses.replace(state, masked=masked, initial_hidden=hidden)

    def self_condition(
        self,
        state: MotTextState,
        logits: torch.Tensor,
        *,
        prob: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[MotTextState, torch.Tensor]:
        """On a ``prob`` fraction of the captioned rows, replace the KNOWN
        canvas tokens by the argmax of ``logits`` (position-aligned, from a
        pass on the all-mask canvas), keeping the masks and the labels: the
        graded pass then conditions the video on the model's own caption,
        as serving does. Returns the new state and the ``[B]`` bool of the
        rows that were replaced."""
        p = float(self.spec.self_condition_prob if prob is None else prob)
        B = state.tokens.shape[0]
        pick = (torch.rand(B, device=state.tokens.device, generator=generator) < p) & state.has_caption
        known = state.canvas_mask & ~state.masked & pick[:, None]
        if not bool(known.any()):
            return state, pick
        pred = logits.detach().argmax(-1)
        tokens = torch.where(known, pred, state.tokens)
        embed = self.embed_tokens(tokens)
        hidden = torch.where(
            state.masked[..., None], self.mask_embed.to(embed.dtype)[None, None, :], embed
        )
        return dataclasses.replace(state, tokens=tokens, initial_hidden=hidden), pick

    def perturb(
        self,
        state: MotTextState,
        logits: Optional[torch.Tensor] = None,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> MotTextState:
        """v3 (module docstring): corrupt ``round(rho * n)`` of each row's
        KNOWN caption tokens (``n`` = its known content positions; the EOS
        and the pads are never touched, the masks are kept) so the graded
        pass sees a draft with errors. The wrong token is the model's own
        argmax from ``logits`` (position-aligned, the all-mask pass) where
        that differs from the truth, else -- and on ``perturb_random_frac``
        of the picks regardless -- a random vocabulary token. Positions whose
        token differs from the label afterwards are what ``loss`` grades as
        corrections. No-op when every row's ``perturb_ratio`` is 0."""
        rho = state.perturb_ratio
        if rho is None or not bool((rho > 0).any()):
            return state
        tokens, labels = state.tokens, state.labels
        B, L = tokens.shape
        device = tokens.device
        idx = torch.arange(L, device=device)[None, :]
        ci = idx - state.canvas_start.to(device)[:, None]
        content = (
            state.canvas_mask
            & ~state.masked
            & state.has_caption[:, None]
            & (ci < (state.caption_len.to(device) - 1)[:, None])  # caption tokens, not the EOS
            & (labels != -100)
        )
        n_pick = torch.round(rho.clamp(0.0, 1.0) * content.float().sum(1)).long()
        u = torch.rand(B, L, device=device, generator=generator)
        u = torch.where(content, u, torch.full_like(u, 2.0))
        order = u.argsort(dim=1)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, idx.expand(B, L))
        pick = content & (rank < n_pick[:, None])
        if not bool(pick.any()):
            return state
        vocab = int(self.embed_tokens.num_embeddings)
        random_tok = torch.randint(0, vocab, (B, L), device=device, generator=generator)
        for special in (self.eos_token_id, self.pad_token_id):
            random_tok = torch.where(random_tok == int(special), (random_tok + 1) % vocab, random_tok)
        random_tok = torch.where(random_tok == labels, (random_tok + 1) % vocab, random_tok)
        use_random = torch.rand(B, L, device=device, generator=generator) < float(
            self.spec.perturb_random_frac
        )
        if logits is not None:
            pred = logits.detach().argmax(-1)
            wrong = torch.where(use_random | (pred == labels), random_tok, pred)
        else:
            wrong = random_tok
        new_tokens = torch.where(pick, wrong, tokens)
        embed = self.embed_tokens(new_tokens)
        hidden = torch.where(
            state.masked[..., None], self.mask_embed.to(embed.dtype)[None, None, :], embed
        )
        return dataclasses.replace(state, tokens=new_tokens, initial_hidden=hidden)

    # ---- v3: the text layers read the rolling context ---------------------------

    def history_kv(
        self, video_layer: int, history_hidden_in: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """The text layer mapped to ``video_layer`` (None if none) reads the
        context clip's INPUT at that layer, ``[B, Sh, video_dim]``, through the
        same ``v2t_k``/``v2t_v`` it reads the window with: un-RoPE'd ``(k, v)``
        ``[B, Sh, kv_heads, head_dim]`` for ``attach_history``. Called by the
        context prefill (joint_history.prefill_joint_history) when
        ``spec.history_read``."""
        j = self.layer_map[video_layer]
        if j is None:
            return None
        B, Sh, _ = history_hidden_in.shape
        vh = _rms_normalize(history_hidden_in, self.rms_eps).to(self.v2t_k[j].weight.dtype)
        return (
            self.v2t_k[j](vh).view(B, Sh, self.num_kv_heads, self.head_dim),
            self.v2t_v[j](vh).view(B, Sh, self.num_kv_heads, self.head_dim),
        )

    def attach_history(
        self,
        state: MotTextState,
        layers: Optional[Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]]],
        key_mask: Optional[torch.Tensor],
    ) -> MotTextState:
        """Give ``state`` the context columns (``history_kv`` per TEXT layer,
        ``key_mask`` ``[B, Sh]`` bool = real context tokens) and re-lay the
        RoPE positions as ``[history | video | text]``: history at ``0..Sh``,
        the video prefix after it, the text after both -- so the plan's
        tokens sit before the window's in the LM's own position space.
        ``layers=None`` returns ``state`` unchanged."""
        if layers is None:
            return state
        layers = tuple(layers)
        if len(layers) != len(self.layers):
            raise ValueError(
                f"attach_history: {len(layers)} history entries for {len(self.layers)} text layers"
            )
        if key_mask is None:
            raise ValueError("attach_history: key_mask is required with history layers")
        device = state.tokens.device
        key_mask = key_mask.to(device=device, dtype=torch.bool)
        Sh = int(key_mask.shape[1])
        for entry in layers:
            if entry is not None and (entry[0].shape[1] != Sh or entry[1].shape[1] != Sh):
                raise ValueError("attach_history: history K/V length differs from key_mask")
        Sv = int(state.cos_video.shape[1])
        cos_h, sin_h = _qwen_rope_tables(
            torch.arange(Sh, device=device), self.rope_inv_freq, self.rope_attention_scaling, device
        )
        cos_v, sin_v = _qwen_rope_tables(
            torch.arange(Sv, device=device) + Sh, self.rope_inv_freq, self.rope_attention_scaling, device
        )
        attn = state.attn_mask
        B, L = attn.shape
        pos_text = (torch.cumsum(attn.long(), dim=1) - 1 + Sh + Sv).clamp_min(0)
        pos_text = torch.where(attn, pos_text, torch.zeros_like(pos_text))
        cos_t, sin_t = _qwen_rope_tables(
            pos_text.reshape(-1), self.rope_inv_freq, self.rope_attention_scaling, device
        )
        return dataclasses.replace(
            state,
            history_kv=layers,
            history_key_mask=key_mask,
            cos_history=cos_h,
            sin_history=sin_h,
            cos_video=cos_v,
            sin_video=sin_v,
            cos_text=cos_t.reshape(B, L, -1),
            sin_text=sin_t.reshape(B, L, -1),
        )

    # ---- serving: masked-diffusion decoding of the canvas ----------------------

    def serving_state(
        self,
        instructions: Sequence[Optional[str]],
        *,
        num_video_tokens: int,
        device: torch.device,
        global_step: int,
    ) -> MotTextState:
        """The state a serving prefill starts from: every row's prompt
        prefix (task instruction) plus an all-``[MASK]`` canvas -- exactly
        a caption-less training row. ``global_step`` is the checkpoint's own
        step, so the text->video bias is the one training had reached."""
        batch = self.encode_captions(list(instructions), [None] * len(instructions))
        # Every row is caption-less, so the canvas is fully masked whatever
        # is drawn; a private generator keeps this from touching the global
        # RNG the caller's own noise draws may depend on.
        private = torch.Generator(device=device)
        private.manual_seed(0)
        return self.begin(
            batch,
            num_video_tokens=num_video_tokens,
            device=device,
            global_step=int(global_step),
            mask_ratio=torch.ones(len(instructions), device=device),
            generator=private,
        )

    @torch.no_grad()
    def decode_step(
        self,
        state: MotTextState,
        logits: torch.Tensor,
        progress: float,
        schedule: DecodeSchedule = DecodeSchedule(),
    ) -> MotTextState:
        """One v2 decoding move at video denoising ``progress = 1 - sigma``
        of the video the text just read (module docstring): the target
        known count is ``ceil(known_fraction * nominal_len)`` on the
        tower's own commit window (``COMMIT_WINDOWS[mask_schedule]``, the
        same map training bounds its masks with), committing every
        candidate above ``schedule.threshold`` plus the most confident ones
        up to the quota (at least ``min_commit`` when candidates remain);
        under ``block_causal`` the candidates are the leftmost unfinished
        block's masked positions; a committed ``<|im_end|>`` pins every
        later canvas position to pad. ``progress >= 1`` commits everything
        that is left (the last extra pass). ``logits`` are position-aligned
        (``finish``)."""
        start, end = COMMIT_WINDOWS[self.spec.mask_schedule]
        frac = known_fraction_for_progress(float(progress), start, end)
        if frac <= 0.0:
            return state
        B, L = state.tokens.shape
        probs = logits.float().softmax(-1)
        conf, pred = probs.max(-1)
        canvas = state.canvas_mask
        masked = state.masked
        final = float(progress) >= 1.0
        tokens = state.tokens
        idx = torch.arange(L, device=tokens.device)[None, :]
        # v3 revise (module docstring): re-mask up to remask_count(progress)
        # committed caption tokens the model now disagrees with or doubts, least
        # confident first; they are NOT candidates of this move (re-decoded at the
        # next step from the cleaner video), and the EOS / its pads never qualify.
        budget = 0 if final else schedule.remask_count(float(progress))
        remask = torch.zeros_like(masked)
        if budget > 0:
            committed = (
                canvas & ~masked & (tokens != self.pad_token_id) & (tokens != self.eos_token_id)
            )
            doubt = committed & ((pred != tokens) | (conf < float(schedule.remask_threshold)))
            score = torch.where(doubt, conf, torch.full_like(conf, 2.0))
            order_r = score.argsort(dim=1)
            rank_r = torch.empty_like(order_r)
            rank_r.scatter_(1, order_r, idx.expand(B, L))
            remask = doubt & (rank_r < budget)
            masked = masked | remask
        candidate = masked & canvas & ~remask
        if self.spec.attention == "block_causal" and not final:
            # left-to-right: only the leftmost unfinished block is decodable
            # (at progress >= 1, the last extra pass, whatever is left goes)
            blk = state.block_index(self.spec.block_size)
            first_open = torch.where(candidate, blk, torch.full_like(blk, 10**9)).min(dim=1).values
            candidate = candidate & (blk == first_open[:, None])
        n_canvas = canvas.sum(1)
        known = (canvas & ~masked).sum(1)
        # ceil with a rounding guard: 0.15 * 12 = 6.000...01 must be 6, not 7
        target = torch.full_like(n_canvas, int(math.ceil(frac * self.spec.nominal_len - 1e-6)))
        target = torch.minimum(target, n_canvas) if not final else n_canvas
        quota = (target - known).clamp_min(0)
        has_cand = candidate.any(1)
        quota = torch.where(has_cand, quota.clamp_min(int(schedule.min_commit)), quota)
        quota = torch.minimum(quota, candidate.sum(1))
        score = torch.where(candidate, conf, torch.full_like(conf, -1.0))
        order = score.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(L, device=order.device).expand(B, L))
        select = candidate & ((rank < quota[:, None]) | (conf >= schedule.threshold))
        new_masked = masked & ~select
        new_tokens = torch.where(select, pred, tokens)
        # EOS rule: everything after the earliest committed <|im_end|> is pad, known
        is_eos = (new_tokens == self.eos_token_id) & canvas & ~new_masked
        eos_pos = torch.where(is_eos, idx, torch.full_like(idx, L)).min(dim=1).values
        after = canvas & (idx > eos_pos[:, None])
        new_tokens = torch.where(after, torch.full_like(new_tokens, self.pad_token_id), new_tokens)
        new_masked = new_masked & ~after
        embed = self.embed_tokens(new_tokens)
        hidden = torch.where(
            new_masked[..., None], self.mask_embed.to(embed.dtype)[None, None, :], embed
        )
        return dataclasses.replace(
            state, masked=new_masked, tokens=new_tokens, initial_hidden=hidden
        )

    def decode_text(self, state: MotTextState) -> List[str]:
        """Each row's canvas as text: tokens up to the first ``<|im_end|>``,
        pads dropped, decoded with the tokenizer (token ids joined by spaces
        when the tower was built without one)."""
        out: List[str] = []
        for b in range(state.tokens.shape[0]):
            ids = state.tokens[b][state.canvas_mask[b]].tolist()
            cut = ids.index(self.eos_token_id) if self.eos_token_id in ids else len(ids)
            ids = [t for t in ids[:cut] if t != self.pad_token_id]
            if self.tokenizer is None:
                out.append(" ".join(str(t) for t in ids))
            else:
                out.append(self.tokenizer.decode(ids, skip_special_tokens=True).strip())
        return out

    # ---- the two edges ---------------------------------------------------------

    def kv_for_video(
        self, video_layer: int, text_hidden: torch.Tensor, state: MotTextState
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]]:
        """The text -> video edge at ``video_layer``: ``(k, v, bias, key_mask)``
        with ``k``/``v`` ``[B, L, video_num_heads * video_head_dim]``
        (un-RoPE'd; the caller applies the video tower's own RoPE at its
        anchor position), the scalar additive ``bias``, and ``key_mask``
        ``[B, L]`` bool (True = real text token; padding must be excluded),
        or ``None`` while the edge is closed."""
        if state.edge_bias is None:
            return None
        key_mask = state.attn_mask
        if self.task_state is not None:
            n = self.spec.task_state_tokens
            parts, masks = [], []
            if self.spec.task_state_feedback:
                parts.append(text_hidden[:, -n:])
                masks.append(torch.ones(text_hidden.shape[0], n, device=text_hidden.device, dtype=torch.bool))
            if self.spec.caption_feedback:
                parts.append(text_hidden[:, :-n])
                masks.append(state.attn_mask)
            if not parts:
                return None
            text_hidden, key_mask = torch.cat(parts, 1), torch.cat(masks, 1)
        h = _rms_normalize(text_hidden, self.rms_eps)
        return (
            self.t2v_k[video_layer](h),
            self.t2v_v[video_layer](h),
            float(state.edge_bias),
            key_mask,
        )

    def layer_step(
        self,
        video_layer: int,
        text_hidden: torch.Tensor,
        video_hidden_in: torch.Tensor,
        state: MotTextState,
    ) -> torch.Tensor:
        """Run the text layer mapped to ``video_layer`` (if any) on
        ``text_hidden`` ``[B, T, hidden]``, reading ``video_hidden_in``
        ``[B, Sv, video_dim]`` (the video block's INPUT at this layer) as
        extra K/V columns. Returns the new text hidden state (unchanged when
        no text layer is mapped here)."""
        j = self.layer_map[video_layer]
        if j is None:
            return text_hidden

        def step(layer: nn.Module, tx: torch.Tensor, vx: torch.Tensor) -> torch.Tensor:
            if self.task_state is not None:
                n = self.spec.task_state_tokens
                caption, slots = tx[:, :-n], tx[:, -n:]
                updated = self._text_layer_forward(layer, j, caption, vx, state, slots=slots)
                return torch.cat([updated, self.task_state.step(slots, vx, caption, state.attn_mask)], 1)
            return self._text_layer_forward(layer, j, tx, vx, state)

        return self.layers[j](text_hidden, video_hidden_in, step_fn=step)

    def _text_layer_forward(
        self,
        layer: nn.Module,
        j: int,
        text_hidden: torch.Tensor,
        video_hidden_in: torch.Tensor,
        state: MotTextState,
        slots: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``layer_step``'s body, entered through ``_TextLayerUnit.__call__``."""
        attn = layer.self_attn
        B, T, _ = text_hidden.shape
        Sv = video_hidden_in.shape[1]

        h = layer.input_layernorm(text_hidden)
        q = attn.q_norm(attn.q_proj(h).view(B, T, self.num_heads, self.head_dim))
        k = attn.k_norm(attn.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim))
        v = attn.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim)
        q = _apply_qwen_rope(q, state.cos_text, state.sin_text)
        k = _apply_qwen_rope(k, state.cos_text, state.sin_text)

        vh = _rms_normalize(video_hidden_in, self.rms_eps).to(text_hidden.dtype)
        vk = self.v2t_k[j](vh).view(B, Sv, self.num_kv_heads, self.head_dim)
        vv = self.v2t_v[j](vh).view(B, Sv, self.num_kv_heads, self.head_dim)
        vk = _apply_qwen_rope(vk, state.cos_video, state.sin_video)

        columns_k, columns_v, masks = [vk], [vv], []
        hist = state.history_kv[j] if state.history_kv is not None else None
        if hist is not None:
            # v3 history read: the context clip's columns sit before the window's
            hk = _apply_qwen_rope(hist[0].to(text_hidden.dtype), state.cos_history, state.sin_history)
            columns_k.insert(0, hk)
            columns_v.insert(0, hist[1].to(text_hidden.dtype))
            masks.append(state.history_key_mask[:, None, :].expand(B, T, hk.shape[1]))
        K = torch.cat(columns_k + [k], dim=1)
        V = torch.cat(columns_v + [v], dim=1)
        if slots is not None:
            sh = layer.input_layernorm(slots)
            sk = attn.k_norm(attn.k_proj(sh).view(B, slots.shape[1], self.num_kv_heads, self.head_dim))
            sv = attn.v_proj(sh).view(B, slots.shape[1], self.num_kv_heads, self.head_dim)
            K, V = torch.cat([K, sk], 1), torch.cat([V, sv], 1)
        rep = self.num_heads // self.num_kv_heads
        if rep > 1:
            K = K.repeat_interleave(rep, dim=2)
            V = V.repeat_interleave(rep, dim=2)
        # Keys: every video column, plus the row's real text tokens (prefix +
        # canvas); right-padding is never a key. [B, 1, L, Sv + L] bool. Under
        # the v2 attention modes the text x text block is the state's
        # query x key self mask (prefix causal, canvas block-causal).
        video_ok = torch.ones(B, T, Sv, dtype=torch.bool, device=text_hidden.device)
        if state.self_mask is None:
            text_ok = state.attn_mask[:, None, :].expand(B, T, T)
        else:
            text_ok = state.self_mask
        attn_mask = torch.cat(masks + [video_ok, text_ok], dim=2)[:, None, :, :]
        if slots is not None:
            slot_ok = torch.ones(B, 1, T, slots.shape[1], dtype=torch.bool, device=text_hidden.device)
            attn_mask = torch.cat([attn_mask, slot_ok], -1)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2), attn_mask=attn_mask
        )
        out = out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        text_hidden = text_hidden + attn.o_proj(out)
        text_hidden = text_hidden + layer.mlp(
            layer.post_attention_layernorm(text_hidden)
        )
        return text_hidden

    def lm_only_step(
        self, j: int, text_hidden: torch.Tensor, cos, sin, causal: bool
    ) -> torch.Tensor:
        """Text layer ``j`` with NO video columns (parity tests against the
        HF forward; also the shape every caption-less row degenerates to if
        the video tower were absent)."""

        def step(layer: nn.Module, tx: torch.Tensor) -> torch.Tensor:
            attn = layer.self_attn
            B, T, _ = tx.shape
            h = layer.input_layernorm(tx)
            q = attn.q_norm(attn.q_proj(h).view(B, T, self.num_heads, self.head_dim))
            k = attn.k_norm(attn.k_proj(h).view(B, T, self.num_kv_heads, self.head_dim))
            v = attn.v_proj(h).view(B, T, self.num_kv_heads, self.head_dim)
            q = _apply_qwen_rope(q, cos, sin)
            k = _apply_qwen_rope(k, cos, sin)
            rep = self.num_heads // self.num_kv_heads
            if rep > 1:
                k = k.repeat_interleave(rep, dim=2)
                v = v.repeat_interleave(rep, dim=2)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=causal,
            )
            out = out.transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
            tx = tx + attn.o_proj(out)
            return tx + layer.mlp(layer.post_attention_layernorm(tx))

        return self.layers[j](text_hidden, step_fn=step)

    def finish(self, text_hidden: torch.Tensor) -> torch.Tensor:
        """Final norm + LM head -> logits ``[B, T, vocab]``, POSITION-ALIGNED:
        with ``spec.shift`` the logits of position ``i`` come from the hidden
        state at ``i - 1`` (position 0, always prefix, keeps its own)."""
        if self.task_state is not None:
            text_hidden = text_hidden[:, :-self.spec.task_state_tokens]
        logits = self.lm_head(self.norm(text_hidden))
        if self.spec.shift:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits

    # ---- loss ------------------------------------------------------------------

    def loss(
        self, logits: torch.Tensor, state: MotTextState
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Weighted cross-entropy over the labelled canvas positions: masked
        ones at weight 1 (v1/v2), known-but-wrong ones (v3 ``perturb`` /
        self-conditioning, only under ``perturb_max > 0``) at weight 1 with
        the true token as target, and known-and-right ones at
        ``clean_loss_weight``; exactly 0 (grad-safe) when nothing is graded."""
        labels = state.labels
        valid = labels != -100
        masked_v = valid & state.masked
        known = valid & ~state.masked
        wrong = known & (state.tokens != labels)
        right = known & ~wrong
        spec = self.spec
        weight = masked_v.float()
        if spec.perturb_max > 0.0:
            weight = weight + wrong.float()
        if spec.clean_loss_weight > 0.0:
            weight = weight + right.float() * float(spec.clean_loss_weight)
        graded = weight > 0
        target = labels.masked_fill(~masked_v, -100)  # the v2 metrics' targets
        n = int(masked_v.sum())
        if not bool(graded.any()):
            loss = logits.float().sum() * 0.0
        else:
            ce = F.cross_entropy(logits[graded].float(), labels[graded], reduction="none")
            w = weight[graded]
            loss = (ce * w).sum() / w.sum()
        metrics = {
            "loss_text": loss.detach(),
            "text_masked_tokens": torch.tensor(float(n), device=logits.device),
            "text_perturbed_tokens": wrong.float().sum().detach(),
            "text_captioned_frac": state.has_caption.float().mean().detach(),
            "text_mask_ratio": state.mask_ratio.float().mean().detach(),
        }
        # Hit / count pairs, present on EVERY rank (0 when this rank has no such
        # target): the trainer all-reduces one collective per metric key, so a
        # key a rank sometimes omits deadlocks the job. The accuracies are
        # hits / count after the reduction (vga_model_adapter.collect_output_stats).
        with torch.no_grad():
            pred = logits.argmax(-1)
            hit = (pred == target) & masked_v
            # content = labelled, masked canvas positions that are not pad
            content = masked_v & (target != self.pad_token_id)
            eos = masked_v & (target == self.eos_token_id)
            metrics["text_content_hits"] = (hit & content).float().sum()
            metrics["text_content_count"] = content.float().sum()
            metrics["text_eos_hits"] = (hit & eos).float().sum()
            metrics["text_eos_count"] = eos.float().sum()
            # v3: corrections (known-but-wrong positions predicted right) and keeps
            # (known-and-right positions predicted right); 0/0 when the row set is empty
            right_pred = pred == labels
            metrics["text_correct_hits"] = (right_pred & wrong).float().sum()
            metrics["text_correct_count"] = wrong.float().sum()
            metrics["text_keep_hits"] = (right_pred & right).float().sum()
            metrics["text_keep_count"] = right.float().sum()
        return loss, metrics

    # ---- misc --------------------------------------------------------------------

    def sharded_blocks(self) -> List[nn.Module]:
        """The per-layer units FSDP2 should shard individually."""
        return list(self.layers)

    def extra_repr(self) -> str:
        return (
            f"lm=Qwen3(layers={len(self.layers)}, hidden={self.hidden}, "
            f"heads={self.num_heads}/{self.num_kv_heads}x{self.head_dim}), "
            f"canvas={self.spec.canvas_len}, video={self.video_num_layers}x"
            f"{self.video_num_heads}x{self.video_head_dim}"
        )


__all__ = [
    "COMMIT_START_FRAC",
    "COMMIT_WINDOWS",
    "COUPLE_FRAC",
    "DecodeSchedule",
    "MotTextTower",
    "MotTextTowerSpec",
    "MotTextState",
    "TEXT_ATTENTION_MODES",
    "TEXT_LOSS_SCOPES",
    "TEXT_MASK_SCHEDULES",
    "TextBatch",
    "edge_bias_for_step",
    "known_fraction_for_progress",
    "spread_layer_map",
    "video_progress",
]
