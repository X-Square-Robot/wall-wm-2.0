"""Typed config for the internal VGA model family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from wall_x.config.model_config import ModelConfig
from wall_x.config.registry import register_model_config
from wall_x.model.vga.mot_mode import (
    require_mot_single_view_no_segments,
    resolve_mot_config,
    resolve_multi_view_mode,
)
from wall_x.model.vga.segment_mode import normalize_segment_mode


@register_model_config("wan")
@dataclass
class VGAModelConfig(ModelConfig):
    """VGA/WAN model config."""

    # Strictly validated by the active adapter; these switches never leak
    # into another model family's optimization namespace.
    optimizations: Dict[str, Any] = None

    model_paths: Optional[List[str]] = None
    model_id_with_origin_paths: Optional[List[str]] = None
    redirect_common_files: bool = True
    trainable_models: Optional[List[str]] = None
    enable_action: bool = False
    action_dim: int = 14
    action_transformer_dim: Optional[int] = None
    action_loss_weight: float = 1.0
    video_loss_weight: float = 1.0
    video_loss_weight_start_step: int = 15000
    ignore_video_loss: bool = False
    action_video_block_mapping: Optional[str] = None
    constraint_loss_weight: float = 0.0
    dct_loss_weight: float = 0.0
    separate_flow_matching: bool = False
    # Per-segment video diffusion timestep (segment_isolated packing): sample one
    # video t per packed segment + noise each segment's latent frames at its own
    # sigma, recovering the per-step timestep diversity an accum>1 stack-batch
    # baseline gets from its multiple forwards. Off by default → shared single t.
    per_segment_video_timestep: bool = False
    # Per-segment ACTION diffusion timestep (segment_isolated packing): sample one
    # action t per packed segment + noise each segment's action target at its own
    # sigma + condition the action transformer's AdaLN per-segment. Recovers the
    # per-step action-timestep diversity an accum>1 stack-batch baseline gets from
    # its multiple forwards (a K-seg pack otherwise trains action at ONE t/step).
    # Off by default → single shared action t. Needs action_batch_size==1.
    per_segment_action_timestep: bool = False
    action_batch_size: int = 4
    action_pred_type: str = "v_pred"
    second_head_loss_weight: float = 0.0
    timestep_sample_mode: str = "uniform"
    action_beta_alpha: float = 1.0
    action_beta_beta: float = 3.0
    enable_action_training_weight: bool = False
    sync_action_denoising: bool = False
    skip_vae_decode: bool = False
    scheduler_shift: float = 5.0
    share_state_action_encoder: bool = True
    local_alignment_pe: bool = False
    abs_time_pe_size: int = 64
    state_attn: bool = False
    action_as_condition: bool = False
    action_tokenizer_ckpt_path: Optional[str] = None
    action_calib_json_path: Optional[str] = None
    action_timestep_mapping: Optional[str] = None
    video_early_stop_for_action: bool = True
    video_train_anchors: Optional[Union[str, List[int]]] = None
    video_train_anchor_inference_steps: int = 50
    video_train_window: int = 20
    vga_post_training: bool = False
    vga_post_action_updates_per_video: int = 1
    detach_video_features: bool = True
    action_to_video_grad_scale: float = 1.0
    fixed_resolution: bool = True
    height: int = 208
    width: int = 224
    num_views: int = 3
    multi_views: bool = True
    extra_inputs: Optional[List[str]] = None
    view_as_tokens: bool = False
    view_attn_block_interval: int = 1
    # Named axis over how multi-view conditioning reaches the model: "view_attn"
    # (in-model cross-view K/V, multi_views=True/view_as_tokens=False) /
    # "view_as_tokens" (multi_views=True/view_as_tokens=True) / "mosaic" (a
    # data-side camera-tiling scheme -- cameras are already tiled into
    # one frame upstream, so the model allocates no view machinery at all:
    # multi_views=False, num_views=1). `None` (default) derives silently from
    # multi_views/view_as_tokens, so an existing config that never sets this
    # keeps its exact prior behavior regardless of which combination it uses;
    # set explicitly it must agree with them, else __post_init__ raises.
    multi_view_mode: Optional[str] = None
    view_keep_all_prob: float = 1.0
    use_sightcone_matching: bool = False
    cross_view_masking_prob: float = 0.0
    cross_view_masking_condition_prob: float = 0.0
    cross_view_masking_max_len: int = 5
    mask_region_loss_weight: float = 1.0
    physical_view_ids: Optional[Dict[str, int]] = None
    only_train_view_attention: bool = False
    init_action_from_dit: bool = False
    init_cross_attn_q_from_dit: bool = False
    zero_init_cross_attn_o: bool = False
    zero_init_action_output: bool = False
    max_timestep_boundary: float = 1.0
    min_timestep_boundary: float = 0.0
    use_qwen25: bool = False
    qwen25_path: Optional[str] = None
    qwen_proj_out_dim: int = 4096
    qwen25_cascade_t5: bool = False
    qwen25_prompt_template: Optional[str] = None
    print_qwen_output: bool = False
    use_qwen35: bool = False
    qwen35_path: Optional[str] = None
    qwen35_cascade_t5: bool = False
    qwen35_system_prompt: Optional[str] = None
    prompt_template: Optional[str] = None
    prompt_priority_order: Optional[List[str]] = None
    text_feature_cache_path: Optional[str] = None
    lora_base_model: Optional[str] = None
    lora_target_modules: str = "q,k,v,o,ffn.0,ffn.2"
    lora_rank: int = 32
    lora_checkpoint: Optional[str] = None
    use_custom_lr_groups: bool = False
    inference: bool = False
    event_level_weighted_sampling: bool = False
    # Segment-isolated training: routes the dit forward through the free
    # seg_wan_forward function and enables the seg training-loss path. Read
    # directly off the model config by WanTrainingModule (no longer threaded
    # through the trainer/adapter).
    # "none": ordinary global video/action attention with one shared context.
    # "segment_isolated": reset temporal RoPE at each packed segment and use
    # block-diagonal video/action attention so no segment can see another.
    segment_mode: str = "none"

    # Gates the MoT chunk-AR forward/loss path. While False, every mot_*
    # field below must stay at its dataclass default or __post_init__
    # raises (mot_mode.py). See mot/CONFIG.md for the full field reference.
    mot_enabled: bool = False
    # Chunk-AR geometry: `mot_action_horizon` must be a whole multiple of
    # `mot_action_chunk_size` (num_chunks = horizon // chunk_size).
    mot_action_chunk_size: int = 0
    mot_action_horizon: int = 0
    # Action tower width only -- independent of the video tower's
    # hidden_dim/ffn_dim. Depth, head count, and attn_head_dim are always
    # derived from the loaded video DiT, never configured here.
    mot_action_hidden_dim: int = 1024
    mot_action_ffn_dim: int = 4096
    # One-shot init-from-DiT for the MoT action tower, mirroring the
    # ActionTransformer's init_action_from_dit/zero_init_action_output pair.
    # Off by default
    # (random init). See mot/CONFIG.md for what each copies/zeros.
    mot_dit_init_action_tower: bool = False
    mot_zero_init_action_head: bool = False
    # Video tower's own self-attention visibility: "bidirectional",
    # "per_frame_causal" (frame-level lower-triangular), or
    # "first_frame_causal".
    mot_video_attention_mask_mode: str = "bidirectional"
    # History conditioning.
    mot_num_history_frames: int = 0
    mot_detach_history_kv: bool = True
    # Video RoPE convention for history/main-window positions (rope_anchor.py).
    # CHECKPOINT-CARRIED -- never hand-set to match a checkpoint, always read
    # back from config.yml. True requires mot_history_stride>0 and
    # mot_video_rope_stride>0 (both must stay 0 otherwise). See mot/CONFIG.md.
    mot_event_zero_rope: bool = False
    # Raw env-step spacing between history frames -- must match the data
    # yml's processors.epilogue.params.history_stride (cross-checked at
    # dataset-build time, see mot/CONFIG.md).
    mot_history_stride: int = 0
    # Raw-env-step-to-RoPE-unit divisor for mot_event_zero_rope's anchor
    # math -- must match the data yml's processors.epilogue.params.
    # video_rope_stride.
    mot_video_rope_stride: int = 0
    # Ties the two towers' denoising STEP (not the action tower's noise level --
    # that is still `mot_action_train_timestep_mode`). Refuses pairing with
    # `mot_action_train_timestep_mode="shared"`, see mot_mode.py.
    mot_synchronous_denoising: bool = False
    # Action-tower training-time diffusion-timestep sampling: "per_chunk" (one
    # tau per chunk) or "shared" (one tau per sample, all chunks).
    mot_action_train_timestep_mode: str = "per_chunk"
    # Min-over-K action-loss noise candidates: K<=1 (default 0) is the
    # untouched single-draw path (K>=2 is a mode-seeking argmin over K, not
    # a mean, and requires segment_mode="none", mot_mode.py). See
    # mot/loss.py and mot/CONFIG.md.
    mot_action_loss_noise_candidates: int = 0
    # Selection unit of that argmin: "sample" (default) keeps ONE winning noise
    # for the whole window; "chunk" keeps each chunk's own best candidate
    # (requires mot_action_chunk_causal, where no chunk reads another chunk's
    # noise). See mot/loss.py and mot/CONFIG.md.
    mot_action_loss_noise_select: str = "sample"
    # Per-dim coefficients on the action MSE (length action_dim; None = all 1).
    # Applied to the loss AND to the min-over-K candidate ranking. The
    # chunk-relative targets are normalized per dim with very different
    # headroom (q01/q99: pose dims' normalized std ~0.28, gripper ~0.7), so
    # without coefficients the gripper dominates. See mot/CONFIG.md.
    mot_action_loss_dim_weights: Optional[List[float]] = None
    # Flow-matching TIME weight on the action loss. "bump": the
    # scheduler's Gaussian-bump training_weight, Wan's -- peaks at sigma 0.5 and
    # is ~1/30 of that at sigma 0.01, so it takes back most of what a uniform
    # sigma draw (mot_action_train_shift 1) spends on the low-noise steps that
    # decide fine positioning. "constant": every sigma weighs 1. The video loss
    # keeps the bump either way. See mot/CONFIG.md.
    mot_action_loss_time_weight: str = "bump"
    mot_video_loss_time_weight: str = "bump"
    mot_video_pure_noise_prob: float = 0.0
    mot_batch_video_history: bool = False
    mot_mosaic_layout: str = "top_320x384"
    mot_action_continuity: Optional[Dict[str, Any]] = None
    # Per-tower flow-matching schedule shift (replaces the single shared
    # `scheduler_shift` for the MoT video/action towers).
    mot_video_train_shift: float = 5.0
    mot_action_train_shift: float = 5.0
    # Inference schedule shifts, separate from the TRAINING shifts above (which
    # only shape how training noise levels are drawn: sigma = phi(u, shift),
    # u ~ U(0,1); shift 5 puts half of the draws above sigma 0.83 and ~5% below
    # 0.2, shift 1 draws sigma uniformly). Serving builds each tower's denoising
    # grid from these. None = that tower's train shift, which is what every
    # checkpoint saved earlier means. The two towers' shifts need not
    # be equal, in training or at inference: training draws their noise levels
    # independently, so every combination along an unequal-shift path is seen.
    mot_video_inference_shift: Optional[float] = None
    mot_action_inference_shift: Optional[float] = None
    # Chunk-start proprioception conditioning. `None` (default) is off -- no
    # params, no data-path cost. Set to the raw proprio width (e.g. 20) to
    # build `mot_proprio_encoder` and derive `mot_proprio_chunk_start` from
    # `unnorm_proprioception`/`unnorm_action`.
    mot_proprio_dim: Optional[int] = None
    # False (default): action-tower cross-attention K/V keeps [text
    # tokens..., one proprio token]. True: text-free per-arm route via
    # ArmSplitProprioEncoder (2 tokens/chunk, shared linear + per-arm
    # embedding) -- requires mot_proprio_dim=20. CHECKPOINT-CARRIED, same
    # as mot_event_zero_rope. See mot/CONFIG.md and ArmSplitProprioEncoder's
    # own docstring.
    mot_proprio_arm_tokens: bool = False
    # How the chunk-start proprioception reaches the action tower.
    # "cross_attn" (default, the original route): one proprio token in the
    # tower's cross-attention K/V -- needs mot_action_cross_attn=True and
    # cannot be combined with the chunk-causal tower or joint history.
    # "token_add": mot_proprio_encoder maps the proprio to the action HIDDEN
    # width and the result is ADDED to every noisy action token of that chunk
    # (the history copies in the joint memory carry none). Works with the
    # chunk-causal joint-history tower and without cross-attention. The
    # encoder is zero-initialized, so a checkpoint trained without proprio
    # warm-starts to exactly the same function. A row whose
    # `mot_proprio_chunk_start_mask` is all zero (the data yml's
    # `proprio_drop_domains`, e.g. UMI) adds nothing. CHECKPOINT-CARRIED.
    mot_proprio_route: str = "cross_attn"
    # token_add only, training only: per noisy chunk, the probability of
    # adding nothing, so the tower keeps working from the images alone and
    # does not latch onto the proprio (same idea as the history chunk dropout).
    mot_proprio_dropout: float = 0.0
    # Space of the MoT action TARGET the action tower is trained on.
    # "chunk_relative" (default): data["mot_chunk_relative_action"], each
    # chunk's delta from its own start state. "absolute": data["mot_absolute_
    # action"], the absolute pose each step moves to (z-scored with the
    # absolute-state statistics the chunk-start proprio already uses). Must
    # agree with the data yml's processors.action.params.chunk_relative_
    # targets.target_space (checked at startup, action_chunk_geometry.
    # validate_mot_action_layout_dims; the data side emits exactly one of
    # the two keys, so a disagreement is also a missing-key error at the
    # first batch, never a silently re-interpreted tensor). Requires
    # data.mot_chunk_relative_action=True either way: that flag selects the
    # ee20chunkrel processor family, this one selects its target space.
    # CHECKPOINT-CARRIED (harrix reads it to decide whether to compose the
    # decoded action onto the observed anchor). Forwarded to
    # WanVideoPipeline via _PIPE_PARAMS; mot_forward_preprocess reads it
    # off the pipe to pick the batch key build_mot_training_inputs reads.
    mot_action_target_space: str = "chunk_relative"
    # False: the action tower is built WITHOUT cross-attention -- no per-
    # block cross_attn/norm3 and no text_embedding (ActionTower.__init__'s
    # has_cross_attn) -- for a recipe whose action tower has nothing to
    # attend to: no proprio (mot_proprio_dim: null) and the task text only
    # in the video tower; its conditioning is then the per-layer video K/V
    # and the visual-obs K/V route only. Requires mot_proprio_dim=None
    # (mot_mode.py). CHECKPOINT-CARRIED: the parameter set differs.
    mot_action_cross_attn: bool = True
    # True: chunk-causal action tower. Chunk n's noisy action tokens read the
    # visual-obs blocks of chunks <= n and the clean actions of chunks < n
    # (the ground-truth targets in training, the decoded chunks at serving)
    # instead of only their own chunk's obs block. The clean prefix runs
    # through the tower at timestep 0 and is not supervised. Requires
    # mot_proprio_dim=None (the proprio cross-attention route folds the
    # sequence per chunk and cannot carry the prefix). CHECKPOINT-CARRIED:
    # serving feeds the decoded prefix the same way.
    mot_action_chunk_causal: bool = False
    # True: clean observation context. The chunk-start observation latents
    # (the visual-obs K/V route's own inputs) go through the video tower
    # once at timestep 0 as a frame-causal clean clip, and their per-layer
    # post-RoPE K/V replace the raw obs K/V; every action chunk n reads the
    # contextualized blocks of chunks <= n (ActionTower.visual_obs_causal),
    # so a later chunk sees the whole observed past of its window. The noisy
    # window never reads these tokens, so its cached K/V stay valid across
    # the chunks a policy replays. Serving rebuilds the blocks from the
    # frames observed so far, once per chunk. CHECKPOINT-CARRIED.
    mot_clean_obs_context: bool = False
    mot_joint_history_chunks: int = 0
    # Previous-window video clip as history: the raw frames of the last
    # mot_action_horizon env steps, sampled every mot_history_stride steps
    # (= the data side's video stride) and VAE-encoded as ONE clip together
    # with the current frame, so the history K/V carries scene dynamics
    # instead of independent still frames. mot_num_history_frames then counts
    # history LATENTS (1 + horizon / (4 * history_stride)); the data yml
    # delivers the horizon / history_stride raw frames. Serving captures a
    # frame every history_stride env steps. CHECKPOINT-CARRIED.
    mot_history_clip: bool = False
    # Robust history copy (VAP's robust-A0 carried over to the joint memory):
    # pack a second, corrupted copy of the history actions into the joint
    # prefill; the noisy window reads ONLY that copy, the planner and the clean
    # action chain read the clean one. Serving keeps the single clean copy,
    # which equals an uncorrupted training sample. Training-only knobs: per-
    # sample Gaussian noise (z-scored action units, grippers excluded via
    # exclude_dims) and per-chunk dropout (the chunk is hidden from the copy).
    mot_joint_history_robust_copy: bool = False
    mot_joint_history_noise_prob: float = 0.0
    mot_joint_history_noise_std: float = 0.0
    mot_joint_history_chunk_dropout: float = 0.0
    mot_joint_history_noise_warmup_steps: int = 0
    mot_joint_history_noise_exclude_dims: Tuple[int, ...] = ()
    # On-policy history for the noisy window's copy: with the min-over-K
    # candidate pass available, each window GT prefix chunk is replaced (per-
    # chunk probability) by the model's own one-step clean estimate from a
    # random candidate, only where that chunk's sigma <= max_sigma. Shares the
    # warm-up above. Needs mot_joint_history_robust_copy and K > 1.
    mot_joint_history_onpolicy_prob: float = 0.0
    mot_joint_history_onpolicy_max_sigma: float = 0.5
    # Where the action tower's RoPE lives (wall_x/model/vga/mot/action_rope.py).
    # "own": the tower's 1D table, one position per action step. "video_lattice":
    # the video tower's 3D RoPE and time axis -- an action step k of the chunk
    # starting at step s sits at the current frame's event-zero position +
    # (s + k) / mot_video_rope_stride, i.e. exactly where the video latent
    # covering that step sits on the uniform time axis (mot_video_rope_stride
    # == 4 x data.mot_video_stride; a chunk spans whole RoPE units), so
    # cross-tower attention phases mean real time differences. Requires
    # mot_event_zero_rope. Not checkpoint-compatible with "own". CHECKPOINT-CARRIED.
    # "content_memory": local action-action RoPE with the same frequencies;
    # unrotated Q/K for action reads of plan and visual context, ONE softmax.
    # Requires vision-only rolling context. Same parameter shapes, changed function.
    mot_action_rope: str = "own"
    # What the noisy window's action tokens read from the joint history memory
    # (mot_joint_history_chunks > 0). "memory": every observation up to their
    # chunk plus the ended action chunks (the robust copy when one is packed).
    # "own_obs": only the observation at their own chunk's start (the still,
    # or under mot_history_clip the clip latent ending there) -- no action
    # history, no clean prefix; the planner still reads the whole memory, so
    # the plan carries the dynamics and the action head decodes from the plan
    # and its own observation. CHECKPOINT-CARRIED.
    mot_action_reads: str = "memory"
    # Rolling past context (wall_x/model/vga/mot/rolling_context.py): the past of
    # a query is the last window's worth of chunks ending AT the query, its raw
    # frames VAE-encoded as one causal clip (the previous-window clip's own
    # convention, mot_history_clip) and run through the towers at t=0. The
    # planner queries once per window, the action expert once per chunk -- the
    # same construction at two strides -- so chunk 0 reads the previous window's
    # chunks, chunk 1 the last three plus the chunk just executed, and the video
    # tower only ever encodes one kind of clip. Replaces the joint history memory
    # (mot_joint_history_chunks stays 0) and the chunk-start stills. The context
    # length is not a knob: it is the clip, mot_num_history_frames - 1 chunks.
    # CHECKPOINT-CARRIED (serving rebuilds the context every chunk).
    mot_rolling_context: bool = False
    # Interleave the context's action chunks into it (for the planner too).
    # False (default): the context is vision-only -- no action history anywhere.
    # CHECKPOINT-CARRIED.
    mot_context_actions: bool = False
    # Training only: probability that one chunk's action context is encoded as a
    # fresh episode start (history slots = the current frame, only the last
    # latent valid, no action chunk valid), so the action expert also has to work
    # from the current observation and the plan alone. The planner's context is
    # never dropped. The dropped state is the one every episode starts in, so
    # serving has no counterpart to configure.
    mot_context_dropout: float = 0.0
    # Rolling context: how many chunks of past the ACTION expert's per-chunk
    # clip covers, ending at the chunk's own start. None (default) = the whole
    # window, the same clip length the planner reads. 1 = the last chunk only:
    # the action expert keeps the recent motion, the long memory reaches it
    # through the plan (the planner's clip is always the whole window). Cheaper
    # by (window chunks / this) on the per-chunk context encodes.
    # CHECKPOINT-CARRIED: serving builds the action clip the same length.
    mot_action_context_chunks: Optional[int] = None
    # Sparse rolling-image variant: mot_rolling_context=True with
    # mot_history_clip=False reads mot_num_history_frames independent past
    # chunk-start stills (history_stride=chunk_size, no episode-first pin).
    # The action context is the live chunk-start still, requiring
    # mot_action_context_chunks=1, context_actions=False, context_dropout=0,
    # and mot_batch_video_history=False. The future video stays a dense clip.
    # Event-caption text tower (wall_x/model/vga/mot/text_tower.py): a
    # pretrained Qwen3 dense LM run as a masked-diffusion caption canvas in
    # lockstep with the video tower, exchanging K/V per layer. The ONE
    # switch is mot_text_tower_enabled: False (default) is structurally off
    # (no params/compute/data path, byte-identical MoT behaviour); True
    # requires mot_enabled and mot_text_tower_path. mot_text_edge_* govern
    # the non-learnable text->video attention-bias hold/ramp schedule;
    # mot_text_caption_key names the batch field carrying the per-row
    # caption (rows without one still run, all-[MASK]). See mot/CONFIG.md.
    mot_text_tower_enabled: bool = False
    mot_text_tower_path: Optional[str] = None
    mot_text_canvas_len: int = 48
    mot_text_loss_weight: float = 1.0
    mot_text_full_mask_prob: float = 0.1
    mot_text_caption_key: str = "event_caption"
    mot_text_edge_open_step: int = 1000
    mot_text_edge_ramp_steps: int = 1000
    mot_text_edge_bias_floor: float = -10.0
    # Chat prompt in front of the caption canvas: system message (None ->
    # text_tower.DEFAULT_SYSTEM_PROMPT) + user turn with the row's task
    # instruction, capped at mot_text_prompt_max_len tokens.
    mot_text_system_prompt: Optional[str] = None
    mot_text_prompt_max_len: int = 160
    # Text tower v2 (text_tower.py module docstring): defaults = v1.
    # mot_text_attention: bidirectional | prefix_causal | block_causal (the prompt
    # prefix causal and blind to the canvas; the canvas block-causal over
    # mot_text_block_size tokens, and masked as a block suffix). mot_text_shift:
    # hidden i-1 predicts token i. mot_text_loss_scope: canvas | caption_eos
    # (caption tokens + the first <|im_end|> only). mot_text_mask_schedule:
    # independent | video_coupled_after (narrator: the canvas is never more known
    # than the decoder would have committed at the row's video sigma) |
    # video_coupled_before (reasoner: r <= sigma); mot_text_mask_min/max clip the
    # per-row mask ratio. mot_text_self_condition_prob: fraction of captioned rows
    # whose known canvas tokens are the model's own all-mask predictions (a
    # no-grad pass first). The first five are CHECKPOINT-CARRIED (they change what
    # the weights mean); serving reads them from the checkpoint's config.
    mot_text_attention: str = "bidirectional"
    mot_text_block_size: int = 16
    mot_text_shift: bool = False
    mot_text_loss_scope: str = "canvas"
    mot_text_mask_schedule: str = "independent"
    mot_text_mask_min: float = 0.0
    mot_text_mask_max: float = 1.0
    mot_text_self_condition_prob: float = 0.0
    # The known-count basis shared by the training coupling and the decoder
    # (serving does not know the caption length): round((1 - r) * nominal_len)
    # positions known in training, ceil(known_frac * nominal_len) committed in
    # serving; ~p75-p90 of the caption length in tokens. CHECKPOINT-CARRIED.
    mot_text_nominal_len: int = 32
    # Text tower v3 (draft -> revise; text_tower.py module docstring):
    # defaults = v2. mot_text_perturb_max: the rate rho_max a row's KNOWN caption
    # tokens are corrupted at (rho = rho_max * sigma on the coupled rows) and graded
    # as corrections; mot_text_perturb_random_frac: the share of those picks that
    # get a random token rather than the model's own wrong guess;
    # mot_text_clean_loss_weight: CE weight on the un-corrupted known positions
    # (calibrates the confidence the revise decoder re-masks by);
    # mot_text_history_read: the text layers also read the rolling context (needs
    # mot_rolling_context). All four CHECKPOINT-CARRIED.
    mot_text_perturb_max: float = 0.0
    mot_text_perturb_random_frac: float = 0.2
    mot_text_clean_loss_weight: float = 0.0
    mot_text_history_read: bool = False
    mot_text_task_state_enabled: bool = False
    mot_text_task_state_tokens: int = 8
    mot_text_task_state_width: int = 256
    mot_text_task_state_feedback: bool = True
    mot_text_task_state_loss_weight: float = 0.1
    mot_text_caption_feedback: bool = True

    validation: Optional[Dict[str, Any]] = None
    policy: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        self.segment_mode = normalize_segment_mode(
            self.segment_mode,
            field="model.segment_mode",
        )
        resolve_mot_config(self)
        resolve_multi_view_mode(self)
        require_mot_single_view_no_segments(self)


__all__ = ["VGAModelConfig"]
