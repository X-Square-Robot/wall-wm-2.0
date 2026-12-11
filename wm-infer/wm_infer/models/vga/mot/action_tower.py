"""The MoT action expert: a chunked-AR action tower built from vga's
widened ``DiTBlock`` (``wm_infer.models.vga.modeling.wan_dit``). Narrower than
the video tower, but shares its ``attn_head_dim`` so a joint attention
integrator can concatenate this tower's per-layer K/V with the video
tower's.

Pre/post split: ``pre_forward`` encodes action tokens (and, when a clean
prefix is given, teacher-forced clean action tokens) plus text context and
time modulation into a dict; the caller loops ``.blocks`` externally
(mirroring how the video tower's own block loop lives outside
``WanModel.forward`` in ``wan_video.py::model_fn_wan_video``, so a joint
attention integrator can interleave video/action layers and monkey-patch
each block's inner forward the way ``seg_wan_forward`` does); ``post_forward``
projects the final block output back to ``action_dim``. What crosses the
seam: ``{tokens, context, t_mod, freqs, self_attn_mask, meta}`` out of
``pre_forward``; the block-loop output tensor into ``post_forward``.

Blocks carry no cross-attention mask: vga's ``CrossAttention``/``DiTBlock``
take no ``context_mask`` anywhere on the video path either -- text context
is expected pre-masked/fixed-length before it reaches here. Proprioception (``chunk_folded_proprio_
cross_attention`` below) needs per-chunk isolation instead: the same batch-
dim-folding trick ``chunk_routed_action_attention`` already uses on the
self-attention side, since folding gives an EXACT per-chunk restriction
without `CrossAttention` needing a mask parameter at all.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange

from wm_infer.models.vga.modeling.attention import flash_attention
from wm_infer.models.vga.modeling.wan_dit import (
    DiTBlock,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
)

from .action_chunk_geometry import build_action_self_attention_mask
from .attention import chunk_routed_attention
from .rope_fast import rope_interleave

#: Size of the rotary position table the tower precomputes. Every action
#: token must index below it, so under chunked-AR inference:
#: ``max_chunk_index * action_chunk_size + action_chunk_size <= ACTION_ROPE_MAX_POSITIONS``.
ACTION_ROPE_MAX_POSITIONS = 1024
#: `mot_action_rope`: "own" rotates action tokens on the tower's own 1D table
#: (one position per step); "video_lattice" rotates them on the video tower's
#: time axis (wm_infer.models.vga.mot.action_rope), one unit per chunk.
ACTION_ROPE_MODES = ("own", "video_lattice", "content_memory")


def compute_obs_patch_dim(vae_latent_channels: int, patch_h: int, patch_w: int) -> int:
    """The visual-obs K/V route's only new parameter pair maps this width
    (raw VAE latent channels times the video tower's own spatial patch cell)
    to the action tower's hidden width."""
    return int(vae_latent_channels) * int(patch_h) * int(patch_w)


class ActionTower(nn.Module):
    #: Selects `chunk_routed_action_attention`'s shared-video-K/V masked path
    #: (True, the default) over the per-chunk folded path (False) whenever
    #: both apply. Class-level so a test or a caller can flip it for every
    #: instance; the two paths compute the same attention but, because a
    #: whole window and a single served chunk then attend over key sets of
    #: different length, they agree only to floating-point rounding -- set
    #: False to recover bit-identical per-chunk/whole-window parity at the
    #: cost of replicating the video K/V per chunk.
    shared_video_kv_attention: bool = True

    def __init__(
        self,
        *,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        obs_patch_dim: int,
        action_chunk_size: int = 1,
        use_gradient_checkpointing: bool = False,
        has_cross_attn: bool = True,
        visual_obs_causal: bool = False,
        rope_mode: str = "own",
        rope_unit_steps: Optional[int] = None,
    ):
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(
                f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}"
            )
        if num_layers <= 0:
            raise ValueError(f"`num_layers` must be > 0, got {num_layers}")
        if action_chunk_size <= 0:
            raise ValueError(
                f"`action_chunk_size` must be > 0, got {action_chunk_size}"
            )

        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.action_chunk_size = int(action_chunk_size)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        # Text/proprio conditioning is plain cross-attention (`has_cross_attn`
        # below, one cross_attn/norm3 per block, sharing this projection).
        # `has_cross_attn=False` builds a tower with NO cross-attention at
        # all -- no per-block cross_attn/norm3 and no text_embedding -- for a
        # recipe whose action tower has nothing to attend to (no proprio,
        # task text only in the video tower): the video K/V route and the
        # visual-obs K/V route below are then its only conditioning. This
        # tower has no chunk-KV editor / obs-query conditioning mechanism --
        # see the visual-obs K/V route below for how observation reaches
        # the action tokens instead.
        self.has_cross_attn = bool(has_cross_attn)
        # Visibility of the visual-obs blocks (`chunk_routed_action_
        # attention`'s `obs_keys`): False (default) -- chunk n reads only
        # its own block n; True (`model.mot_clean_obs_context`) -- chunk n
        # reads the blocks of every chunk <= n, so a later chunk sees the
        # whole observed past of its window. Shared-video-K/V path only.
        self.visual_obs_causal = bool(visual_obs_causal)
        self.text_embedding = (
            nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if self.has_cross_attn
            else None
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6)
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    has_image_input=False,
                    dim=hidden_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                    head_dim=attn_head_dim,
                    has_cross_attn=self.has_cross_attn,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        # Visual-obs K/V route (unconditional): one projection pair, reused
        # every layer through
        # that layer's own `self_attn.k`/`.v` so the observation lands in
        # the same K/V space as the action tokens it joins.
        self.visual_obs_proj = nn.Sequential(
            nn.LayerNorm(int(obs_patch_dim)), nn.Linear(int(obs_patch_dim), hidden_dim)
        )
        # Plain attribute, not a buffer -- matches `wan_action.py`'s own
        # per-call `precompute_freqs_cis` convention: `Module.to(device)`
        # never moves it, every consumer must `.to()` the slice it
        # actually uses.
        self.freqs = precompute_freqs_cis(attn_head_dim, end=ACTION_ROPE_MAX_POSITIONS)
        if rope_mode not in ACTION_ROPE_MODES:
            raise ValueError(
                f"rope_mode must be one of {ACTION_ROPE_MODES}, got {rope_mode!r}"
            )
        self.rope_mode = rope_mode
        # video_lattice: env steps per video RoPE unit (model.mot_video_rope_
        # stride) -- the action step -> lattice position divisor.
        if rope_mode in ("video_lattice", "content_memory"):
            if rope_unit_steps is None or int(rope_unit_steps) <= 0:
                raise ValueError(
                    f"rope_mode={rope_mode!r} needs rope_unit_steps > 0 (the env "
                    "steps one video RoPE unit spans, model.mot_video_rope_stride)"
                )
            self.rope_unit_steps: Optional[int] = int(rope_unit_steps)
        elif rope_unit_steps is not None:
            raise ValueError(
                "rope_unit_steps only applies to video_lattice or content_memory"
            )
        else:
            self.rope_unit_steps = None
        # Boolean chunk-isolation masks for `chunk_routed_action_attention`'s
        # shared-video-K/V path, keyed by geometry -- a plain dict (not a
        # buffer): pure function of shapes, rebuilt on demand, never saved.
        self._chunk_mask_cache: Dict[tuple, torch.Tensor] = {}

    @property
    def uses_video_lattice_rope(self) -> bool:
        return self.rope_mode in ("video_lattice", "content_memory")

    @property
    def uses_content_memory(self) -> bool:
        return self.rope_mode == "content_memory"

    def video_lattice_rope_freqs(
        self, steps: torch.Tensor, *, anchor: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(cos, sin)`` ``[1, len(steps), attn_head_dim // 2]`` for action
        steps ``steps`` (relative to the current frame, negative = history)
        on the video tower's time lattice anchored at ``anchor`` (the
        current frame's RoPE position). Also used locally by content_memory."""
        from .action_rope import action_step_positions, video_lattice_rope_freqs

        if not self.uses_video_lattice_rope:
            raise RuntimeError(
                "video_lattice_rope_freqs needs rope_mode='video_lattice'"
            )
        positions = action_step_positions(
            torch.as_tensor(steps, device=device),
            anchor=int(anchor),
            rope_unit_steps=int(self.rope_unit_steps),
        )
        cos, sin = video_lattice_rope_freqs(self.attn_head_dim, positions)
        return cos.view(1, -1, cos.shape[-1]), sin.view(1, -1, sin.shape[-1])

    def _normalize_tokenwise_timestep(
        self, timestep: torch.Tensor, *, batch_size: int, seq_len: int, name: str
    ) -> tuple[torch.Tensor, bool]:
        """A `[1]`/`[B]` timestep broadcasts to every token (shared);
        `[B, num_chunks]` repeat-interleaves to `[B, seq_len]` (per-chunk);
        `[B, seq_len]` passes through as-is (already tokenwise)."""
        if timestep.ndim == 1:
            if timestep.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"`{name}` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
                )
            if timestep.shape[0] == 1 and batch_size > 1:
                if self.training:
                    raise ValueError(
                        f"During training, `{name}` length must match batch_size."
                    )
                timestep = timestep.expand(batch_size)
            return timestep, False
        if timestep.ndim != 2:
            raise ValueError(
                f"`{name}` must be 1D [B]/[1] or 2D [B,T]/[B,num_chunks], got shape {tuple(timestep.shape)}"
            )
        if timestep.shape[0] != batch_size:
            raise ValueError(
                f"`{name}` batch size mismatch: expected {batch_size}, got {timestep.shape[0]}"
            )
        if timestep.shape[1] == seq_len:
            return timestep, True
        num_chunks = seq_len // self.action_chunk_size
        if timestep.shape[1] == num_chunks:
            return timestep.repeat_interleave(self.action_chunk_size, dim=1), True
        if timestep.shape[1] == 1:
            return timestep.expand(batch_size, seq_len), True
        raise ValueError(
            f"`{name}` second dim must be 1, seq_len({seq_len}), or num_chunks({num_chunks}), "
            f"got {timestep.shape[1]}"
        )

    def _time_modulation(
        self, timestep: torch.Tensor, *, batch_size: int, seq_len: int
    ) -> torch.Tensor:
        timestep, is_tokenwise = self._normalize_tokenwise_timestep(
            timestep, batch_size=batch_size, seq_len=seq_len, name="timestep"
        )
        if is_tokenwise:
            t_emb = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, timestep.reshape(-1))
            ).view(batch_size, seq_len, self.hidden_dim)
            return self.time_projection(t_emb).view(
                batch_size, seq_len, 6, self.hidden_dim
            )
        t_emb = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        return (
            self.time_projection(t_emb)
            .view(batch_size, 1, 6, self.hidden_dim)
            .expand(-1, seq_len, -1, -1)
        )

    def pre_forward(
        self,
        *,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        noisy_position_offset: int = 0,
        clean_action_tokens: Optional[torch.Tensor] = None,
        clean_timestep: Optional[torch.Tensor] = None,
        rope_time_anchor: Optional[int] = None,
        inference_cache=None,
    ) -> Dict[str, Any]:
        """Encode noisy (and optionally teacher-forced clean-prefix) action
        tokens, project the text context, and compute AdaLN time modulation.

        `noisy_position_offset` is the chunk-AR sliding window's own RoPE
        anchor: inference on chunk `n` passes `n * action_chunk_size` so the
        chunk's tokens carry the SAME absolute position they were trained at
        (position 0 for chunk 0 of a fresh window). Must be chunk-aligned.
        Under `rope_mode="own"` it indexes the tower's own table; under
        `"video_lattice"` it is the window STEP offset and `rope_time_anchor`
        (the current frame's video RoPE position) is required -- the noisy
        tokens sit at `anchor + (offset + k) / rope_unit_steps`, a clean prefix
        at `anchor + k / rope_unit_steps` (the same window, teacher-forced).
        Under ``content_memory``, every chunk uses local k / rope_unit_steps;
        offset remains bookkeeping only, never a plan-progress condition.
        """
        if action_tokens.ndim != 3:
            raise ValueError(
                f"`action_tokens` must be 3D [B, T, action_dim], got shape {tuple(action_tokens.shape)}"
            )
        batch_size, seq_len, _ = action_tokens.shape
        if self.uses_content_memory and clean_action_tokens is not None:
            raise ValueError("content_memory supports vision-only rolling context, not clean actions")
        if seq_len % self.action_chunk_size != 0:
            raise ValueError(
                f"Action token length {seq_len} must be divisible by chunk_size {self.action_chunk_size}."
            )
        if (
            noisy_position_offset < 0
            or noisy_position_offset % self.action_chunk_size != 0
        ):
            raise ValueError(
                "`noisy_position_offset` must be >= 0 and chunk-aligned, "
                f"got offset={noisy_position_offset}, chunk_size={self.action_chunk_size}."
            )
        if (
            not self.uses_video_lattice_rope
            and noisy_position_offset + seq_len > self.freqs[0].shape[0]
        ):
            raise ValueError(
                "Action noisy positions exceed the RoPE cache: "
                f"offset={noisy_position_offset}, seq_len={seq_len}, cache={self.freqs[0].shape[0]}."
            )
        if self.uses_video_lattice_rope and rope_time_anchor is None:
            raise ValueError(
                "rope_mode='video_lattice' needs rope_time_anchor (the current frame's "
                "video RoPE position, main_video_temporal_position_ids[0])"
            )
        if (clean_action_tokens is None) != (clean_timestep is None):
            raise ValueError(
                "`clean_action_tokens` and `clean_timestep` must be provided together."
            )

        device = action_tokens.device
        tokens = self.action_encoder(action_tokens)
        clean_seq_len = 0
        if clean_action_tokens is not None:
            if (
                clean_action_tokens.shape[0] != batch_size
                or clean_action_tokens.shape[2] != action_tokens.shape[2]
            ):
                raise ValueError(
                    "`clean_action_tokens` must match batch/action_dim of `action_tokens`, "
                    f"got {tuple(clean_action_tokens.shape)} vs batch={batch_size}, action_dim={action_tokens.shape[2]}"
                )
            clean_seq_len = int(clean_action_tokens.shape[1])
            if clean_seq_len % self.action_chunk_size != 0:
                raise ValueError(
                    f"Clean action token length {clean_seq_len} must be divisible by "
                    f"chunk_size {self.action_chunk_size}."
                )
            tokens = torch.cat(
                [self.action_encoder(clean_action_tokens), tokens], dim=1
            )

        from .inference_runtime import cached
        noisy_t_mod = cached(
            inference_cache, (self, "time", batch_size, seq_len), (timestep,),
            lambda: self._time_modulation(timestep, batch_size=batch_size, seq_len=seq_len))
        if clean_seq_len > 0:
            clean_t_mod = self._time_modulation(
                clean_timestep, batch_size=batch_size, seq_len=clean_seq_len
            )
            t_mod = torch.cat([clean_t_mod, noisy_t_mod], dim=1)
            self_attn_mask = build_action_self_attention_mask(
                noisy_seq_len=seq_len,
                chunk_size=self.action_chunk_size,
                device=device,
                clean_seq_len=clean_seq_len,
                noisy_position_offset=noisy_position_offset,
            )
        else:
            t_mod = noisy_t_mod
            self_attn_mask = None

        if self.uses_content_memory:
            # Local action positions depend only on geometry, never the noisy
            # tokens, diffusion timestep or window offset. Keep the FP32 math.
            noisy_cos, noisy_sin = cached(
                inference_cache,
                (self, "local_rope", seq_len, self.action_chunk_size,
                 self.rope_unit_steps, self.attn_head_dim, device), (),
                lambda: self.video_lattice_rope_freqs(
                    torch.arange(seq_len, device=device) % self.action_chunk_size,
                    anchor=0, device=device))
        elif self.uses_video_lattice_rope:
            local_steps = torch.arange(seq_len, device=device)
            local_steps = local_steps + int(noisy_position_offset)
            noisy_cos, noisy_sin = self.video_lattice_rope_freqs(
                local_steps,
                anchor=int(rope_time_anchor),
                device=device,
            )
            if clean_seq_len > 0:
                clean_cos, clean_sin = self.video_lattice_rope_freqs(
                    torch.arange(clean_seq_len, device=device),
                    anchor=int(rope_time_anchor),
                    device=device,
                )
        else:
            cos, sin = self.freqs
            noisy_cos = (
                cos[noisy_position_offset : noisy_position_offset + seq_len]
                .view(1, seq_len, -1)
                .to(device)
            )
            noisy_sin = (
                sin[noisy_position_offset : noisy_position_offset + seq_len]
                .view(1, seq_len, -1)
                .to(device)
            )
            if clean_seq_len > 0:
                clean_cos = cos[:clean_seq_len].view(1, clean_seq_len, -1).to(device)
                clean_sin = sin[:clean_seq_len].view(1, clean_seq_len, -1).to(device)
        if clean_seq_len > 0:
            freqs = (
                torch.cat([clean_cos, noisy_cos], dim=1),
                torch.cat([clean_sin, noisy_sin], dim=1),
            )
        else:
            freqs = (noisy_cos, noisy_sin)

        return {
            "tokens": tokens,
            # None for a tower built without cross-attention: `context` is
            # accepted (the callers always pass the text) but unused.
            "context": (
                self.text_embedding(context)
                if self.text_embedding is not None
                else None
            ),
            "t_mod": t_mod,
            "freqs": freqs,
            "self_attn_mask": self_attn_mask,
            "meta": {
                "batch_size": batch_size,
                "seq_len": seq_len,
                "clean_seq_len": clean_seq_len,
            },
        }

    def post_forward(
        self, tokens: torch.Tensor, pre_state: Dict[str, Any]
    ) -> torch.Tensor:
        clean_seq_len = int(pre_state["meta"]["clean_seq_len"])
        if clean_seq_len > 0:
            tokens = tokens[:, clean_seq_len:]
        return self.head(tokens)

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        noisy_position_offset: int = 0,
        clean_action_tokens: Optional[torch.Tensor] = None,
        clean_timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Standalone forward (no joint video attention): every block runs
        its own bundled self-attn + cross-attn + FFN via `DiTBlock.forward`.
        The MoT integrator does NOT call this -- it loops `.blocks` itself,
        running `forward._action_block_step` through each block's own
        `__call__` (`block(x, step_fn=...)`). Each block is its own FSDP2
        unit (`modeling_wan_act.py::convert_to_fsdp`), so this method is
        safe on a sharded model too."""
        pre_state = self.pre_forward(
            action_tokens=action_tokens,
            timestep=timestep,
            context=context,
            noisy_position_offset=noisy_position_offset,
            clean_action_tokens=clean_action_tokens,
            clean_timestep=clean_timestep,
        )
        x = pre_state["tokens"]
        for block in self.blocks:
            x = block(
                x,
                pre_state["context"],
                pre_state["t_mod"],
                pre_state["freqs"],
                None,
                None,
                None,
                None,
                None,
                mask=pre_state["self_attn_mask"],
            )
        return self.post_forward(x, pre_state)

    def embed_visual_obs_tokens(
        self, obs_latents_raw: torch.Tensor, *, patch_h: int, patch_w: int
    ) -> tuple[torch.Tensor, int]:
        """Space-to-depth patchify a chunk-aligned raw VAE latent grid at the
        video tower's own spatial patch size, then project to this tower's
        hidden width. `obs_latents_raw`: `[B, N, C, H, W]`, one chunk's raw
        latent frame per `N`, BEFORE any pooling. Returns
        `(action_obs_tokens [B, N, (H/patch_h)*(W/patch_w), hidden_dim],
        action_obs_tokens_per_chunk)`.

        Token order is h-major/w-minor, matching the video tower's own
        `pre_dit` patchify ordering for one latent frame -- required so a
        later video-RoPE tag on the key lines up position-for-position.
        """
        if obs_latents_raw.ndim != 5:
            raise ValueError(
                f"`obs_latents_raw` must be 5D [B, N, C, H, W], got shape {tuple(obs_latents_raw.shape)}."
            )
        if (
            obs_latents_raw.shape[3] % patch_h != 0
            or obs_latents_raw.shape[4] % patch_w != 0
        ):
            raise ValueError(
                "`obs_latents_raw` spatial shape must be divisible by the video "
                f"tower's patch size, got HxW=({obs_latents_raw.shape[3]}, "
                f"{obs_latents_raw.shape[4]}), patch=({patch_h}, {patch_w})."
            )
        patch_tokens = rearrange(
            obs_latents_raw,
            "b n c (h ph) (w pw) -> b n (h w) (c ph pw)",
            ph=patch_h,
            pw=patch_w,
        )
        action_obs_tokens = self.visual_obs_proj(patch_tokens)
        return action_obs_tokens, int(action_obs_tokens.shape[2])

    @staticmethod
    def build_visual_obs_kv(
        *,
        block: Any,
        action_obs_tokens: torch.Tensor,
        rope_freqs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project chunk-aligned observation tokens into one layer's action
        K/V, through that layer's OWN `self_attn.k`/`.v` (and `norm_k`) so
        the observation lands in the same K/V space as the action tokens it
        joins -- no per-layer parameters added. `norm1` is parameter-free
        (no affine weight), so it stands alone with no gate/modulation.

        No timestep modulation: a fixed observation has no denoising step.
        `rope_freqs`, when given, is the SAME per-token video RoPE the
        observed latent frame's tokens carry in the video tower, applied to
        the KEY ONLY (never the value) -- an integrator builds this from the
        video tower's own freq tables and the chunk's latent frame index;
        this tower has no video-tower coupling of its own to build it.
        """
        if action_obs_tokens.ndim != 4:
            raise ValueError(
                "`action_obs_tokens` must be 4D [B, N, L_obs, hidden_dim], "
                f"got shape {tuple(action_obs_tokens.shape)}."
            )
        obs_input = block.norm1(action_obs_tokens)
        obs_k = block.self_attn.norm_k(block.self_attn.k(obs_input))
        # `.clone()`: `nn.Linear` on a >2D input returns a view of its
        # internal 2D result, and the K>1 split returns `obs_v` from the
        # action block's own forward (FSDP2 flags a returned view).
        obs_v = block.self_attn.v(obs_input).clone()
        if rope_freqs is not None:
            cos, sin = rope_freqs
            batch_size, num_chunks, num_obs_tokens, inner_dim = obs_k.shape
            num_heads = block.self_attn.num_heads
            k_flat = obs_k.reshape(batch_size, num_chunks * num_obs_tokens, inner_dim)
            k_flat = rearrange(k_flat, "b s (n d) -> b s n d", n=num_heads)
            # The SAME rotation the video/action self-attn RoPE uses
            # (`forward._apply_self_attn_rope` -> `rope_fast.rope_interleave`),
            # key-only: rotated once, never as a throwaway q/k pair. `out_shape`
            # hands back the [B, N, L_obs, D] layout as a fresh tensor (this is
            # a block-forward output when the K>1 split caches it).
            _, obs_k = rope_interleave(
                None,
                k_flat,
                cos,
                sin,
                out_shape=(batch_size, num_chunks, num_obs_tokens, inner_dim),
            )
        return obs_k, obs_v

    def chunk_folded_proprio_cross_attention(
        self,
        *,
        cross_attn: nn.Module,
        x_normed: torch.Tensor,
        context: torch.Tensor,
        proprio_context: torch.Tensor,
        num_candidates: int = 1,
    ) -> torch.Tensor:
        """Cross-attention over proprioception, one joint softmax per chunk
        via batch-dim folding -- `CrossAttention.forward` takes no mask, so
        this is how chunk isolation happens here. Exact, not an
        approximation of a per-query masked softmax, as long as `context`
        carries no per-batch padding (this tower's un-folded cross-attention
        already assumes that; folding does not relax it).

        TWO layouts, dispatched on ``proprio_context.ndim`` -- not on a
        separate flag, so the shape a caller builds is the single source of
        truth for which mode runs (mirrors ``chunk_routed_action_
        attention``'s own ``video_keys.ndim in (3, 4)`` dispatch below):

        - 3D ``[B, N, D]`` (``model.mot_proprio_arm_tokens=False``): K/V
          is ``[context, proprio_context[:, n]]`` for query chunk ``n`` --
          the shared text `context` plus ONE proprio token.

        - 4D ``[B, N, T, D]`` (``model.mot_proprio_arm_tokens=True``): K/V
          is ``proprio_context[:, n]`` ONLY, ``T`` tokens (``T=2``, one per
          arm -- see ``ArmSplitProprioEncoder`` above). ``context`` is still
          accepted here (every call site supplies it, matching the 3D
          branch's signature) but is UNUSED in this branch: the action
          tower's cross-attention carries no text. A single proprio token
          with no text would leave a one-key softmax -- identically 1.0
          regardless of the query, i.e. a per-chunk bias vector rather than
          attention, and the Q projection would receive exactly zero
          gradient -- so ``T`` must be >= 2 for this branch to be genuine,
          query-dependent attention. No learned null/sink token is added:
          with no text this cross-attention has nowhere else to route
          attention mass, i.e. proprio is a mandatory injection.

          Kept as its OWN ``N``/``T`` axis pair, never flattened to
          ``[B, N*T, D]``: ``num_chunks`` stays directly readable off
          ``proprio_context.shape[1]`` in EITHER layout, with no second
          quantity (``T``) folded into that same dimension for a caller to
          get wrong. Flattening would reopen the exact coupled-quantity
          trap this method's own guard exists to catch (below), just one
          level up, at whichever caller would then have to multiply N*T
          itself to build the flat tensor.

        `x_normed`: ``[B, S, D]`` (``S`` == ``proprio_context.shape[1]``,
        the chunk count in EITHER layout, times THIS TOWER'S OWN
        ``action_chunk_size`` -- not merely divisible by the chunk count,
        see below). Returns ``[B, S, D]``.

        Instance method (not ``@staticmethod``, though every call site
        already reads ``action_tower.chunk_folded_proprio_cross_attention(
        ...)`` unchanged) so ``self.action_chunk_size`` -- this tower's own,
        caller-independent ground truth for how many tokens make up ONE
        chunk, already used the identical way by ``pre_forward``'s own
        ``seq_len % self.action_chunk_size`` check -- is available to
        derive ``chunk_size`` FROM, rather than dividing ``seq_len`` by
        whatever ``proprio_context.shape[1]`` happens to be and merely
        checking even divisibility. The two disagree exactly when a caller
        passes a ``proprio_context`` whose fold count does not match its
        own actual chunk span, and the division still happens to come out
        even (e.g. a whole 4-chunk window's ``[B, 4, D]`` proprio_context
        passed for a single 16-token chunk call: ``16 % 4 == 0``, but the
        true chunk span is 16, not 4) -- silently folding ``x_normed`` into
        the WRONG groups, paired against the WRONG proprio rows, with no
        error. The SAME hazard applies identically under the 4D layout (it
        is still ``proprio_context.shape[1]`` doing the work) -- exactly why
        ``T`` was kept as its own axis instead of being multiplied into
        this one.
        """
        batch_size, seq_len, hidden_dim = x_normed.shape
        if proprio_context.ndim == 4 and num_candidates > 1:
            # Min-over-K candidate fold, 4D layout: `x_normed` rows are
            # [candidate, chunk, token] and every candidate's chunk n reads
            # the SAME T keys of chunk n, so fold the candidates into the
            # QUERY axis -- one [B*N, K*cs] x [B*N, T] attention per chunk,
            # K/V projected once -- instead of tiling the context K times
            # (attention is per-query, so the result is identical).
            num_chunks, num_tokens = proprio_context.shape[1], proprio_context.shape[2]
            chunk_size = self.action_chunk_size
            if seq_len != num_candidates * num_chunks * chunk_size:
                raise ValueError(
                    f"`x_normed` seq_len ({seq_len}) must equal num_candidates "
                    f"({num_candidates}) * chunk count ({num_chunks}) * "
                    f"action_chunk_size ({chunk_size})."
                )
            x_folded = (
                x_normed.reshape(
                    batch_size, num_candidates, num_chunks, chunk_size, hidden_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    batch_size * num_chunks, num_candidates * chunk_size, hidden_dim
                )
            )
            merged_context = proprio_context.reshape(
                batch_size * num_chunks, num_tokens, hidden_dim
            )
            out = cross_attn(x_folded, merged_context)
            return (
                out.reshape(
                    batch_size, num_chunks, num_candidates, chunk_size, hidden_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(batch_size, seq_len, hidden_dim)
            )
        if proprio_context.ndim not in (3, 4):
            raise ValueError(
                "`proprio_context` must be 3D [B, N, D] (legacy, text + 1 "
                "proprio token) or 4D [B, N, T, D] (mot_proprio_arm_"
                f"tokens=True, text-free, T proprio tokens), got shape "
                f"{tuple(proprio_context.shape)}."
            )
        num_chunks = proprio_context.shape[1]
        if seq_len != num_chunks * self.action_chunk_size:
            raise ValueError(
                f"`x_normed` seq_len ({seq_len}) must equal `proprio_context`'s "
                f"chunk count ({num_chunks}) times this tower's own "
                f"action_chunk_size ({self.action_chunk_size}) -- got "
                f"{seq_len} != {num_chunks} * {self.action_chunk_size}. See "
                "this method's own docstring for the coupled-quantity "
                "mistake this specifically catches."
            )
        chunk_size = self.action_chunk_size
        x_folded = x_normed.reshape(batch_size * num_chunks, chunk_size, hidden_dim)

        if proprio_context.ndim == 3:
            text_len = context.shape[1]
            context_folded = (
                context.unsqueeze(1)
                .expand(batch_size, num_chunks, text_len, hidden_dim)
                .reshape(batch_size * num_chunks, text_len, hidden_dim)
            )
            proprio_folded = proprio_context.reshape(
                batch_size * num_chunks, 1, hidden_dim
            )
            merged_context = torch.cat([context_folded, proprio_folded], dim=1)
        else:
            num_tokens = proprio_context.shape[2]
            merged_context = proprio_context.reshape(
                batch_size * num_chunks, num_tokens, hidden_dim
            )

        out = cross_attn(x_folded, merged_context)
        return out.reshape(batch_size, seq_len, hidden_dim)

    def chunk_routed_action_attention(
        self,
        *,
        q_action: torch.Tensor,
        k_action: torch.Tensor,
        v_action: torch.Tensor,
        video_keys: torch.Tensor,
        video_values: torch.Tensor,
        action_seq_len: int,
        obs_keys: Optional[torch.Tensor] = None,
        obs_values: Optional[torch.Tensor] = None,
        clean_action_keys: Optional[torch.Tensor] = None,
        clean_action_values: Optional[torch.Tensor] = None,
        clean_action_ctx_mask: Optional[torch.Tensor] = None,
        num_candidates: int = 1,
        chunk_causal: bool = False,
        clean_seq_len: int = 0,
        noisy_chunk_start: int = 0,
    ) -> torch.Tensor:
        """One layer's chunk-routed attention: the per-chunk key layout
        `video K/V | chunk obs | clean prefix | own action`. The obs blocks
        are visible to their own chunk only, or to every chunk at or after
        theirs under `visual_obs_causal` (`_chunk_isolation_mask`).

        `chunk_causal` (shared-video-K/V path only): the action tokens are
        `[clean prefix (clean_seq_len, chunks 0..) | noisy tokens]`, the
        noisy tokens' first chunk index is `noisy_chunk_start`, and the
        obs blocks are chunks 0..N_obs-1. A noisy chunk n then reads every
        video token, the obs blocks of chunks <= n, the clean chunks < n and
        its own tokens; a clean chunk m reads video, obs <= m and clean <= m
        (see `_chunk_causal_mask`). The output covers every query row; the
        caller drops the clean prefix rows after the block loop.

        `num_candidates` (K, default 1): the min-over-K candidate fold. The
        action query/key/value tensors then carry K candidates of the SAME
        sample along the sequence axis, laid out `[candidate, chunk, token]`
        (`action_seq_len` == K * N * chunk_size), while `video_keys` /
        `obs_keys` stay one per sample: candidate k's chunk n reads every
        video token, obs block n, and only its own action tokens. This is
        exactly K independent attentions sharing one K/V -- the video/obs
        cache is never replicated per candidate (the memory hazard a
        batch-dim fold would have). Shared-video-K/V path only.

        Two implementations of the SAME attention, dispatched on the inputs:

        - **Shared-video-K/V path** (the production case: `video_keys` 3D,
          i.e. one video window shared by every chunk, and no clean prefix):
          ONE attention call per layer, query `[B, T, D]` over the keys
          `[video | obs of every chunk | action of every chunk]` with a
          boolean mask that lets chunk n read all video tokens, only its own
          obs block and only its own action tokens. The video K/V is read
          once, never replicated per chunk -- the previous fold-into-batch
          formulation wrote `num_chunks` copies of `[S_video, D]` per K and
          per V per layer (the dominant memory traffic of an action-only
          forward at production scale). Same softmax over the same key set,
          so the output matches the folded path to floating-point rounding. Selected by the
          class attribute `shared_video_kv_attention` (default True).
        - **Folded path** (per-chunk 4D `video_keys`, a clean prefix, or
          `shared_video_kv_attention = False`):
          `.attention.chunk_routed_attention`'s hard-exclusion edges, chunks
          folded into the batch dimension so chunk n structurally reaches only
          its own obs block and its own action tokens; the clean prefix is
          narrowed by `clean_action_ctx_mask`.

        `video_keys`/`video_values`: `[B, S_video, D]` (shared across every
        chunk, e.g. `first_frame`/`full_window`) or `[B, N, S_video, D]`
        (already per-chunk, e.g. a future chunk-varying video-KV window).
        `obs_keys`/`obs_values`: `[B, N, L_obs, D]`. `clean_action_keys`/
        `_values`: `[B, L_clean, D]`, shared by every chunk and narrowed by
        `clean_action_ctx_mask` (`[N, chunk_size, L_clean]` or
        `[B, N, chunk_size, L_clean]`, True = readable).
        """
        batch_size = int(q_action.shape[0])
        chunk_size = self.action_chunk_size
        if action_seq_len % chunk_size != 0:
            raise ValueError(
                f"`action_seq_len` ({action_seq_len}) must be divisible by chunk_size ({chunk_size})."
            )
        num_chunks = action_seq_len // chunk_size
        if num_candidates < 1:
            raise ValueError(f"`num_candidates` must be >= 1, got {num_candidates}.")
        if num_candidates > 1:
            if num_chunks % num_candidates != 0:
                raise ValueError(
                    f"`action_seq_len` ({action_seq_len}) must hold num_candidates="
                    f"{num_candidates} whole candidates of chunk_size={chunk_size} chunks."
                )
            if not (
                self.shared_video_kv_attention
                and video_keys.ndim == 3
                and clean_action_keys is None
            ):
                raise ValueError(
                    "`num_candidates` > 1 (the min-over-K candidate fold) is only "
                    "implemented on the shared-video-K/V path: 3D `video_keys`, no "
                    "clean prefix, `shared_video_kv_attention=True`."
                )
            num_chunks //= num_candidates
        if video_keys.ndim not in (3, 4):
            raise ValueError(
                f"`video_keys` must be 3D [B,S,D] or 4D [B,N,S,D], got {tuple(video_keys.shape)}."
            )
        if (obs_keys is None) != (obs_values is None):
            raise ValueError("`obs_keys` and `obs_values` must be provided together.")
        if (clean_action_keys is None) != (clean_action_values is None):
            raise ValueError(
                "`clean_action_keys` and `clean_action_values` must be provided together."
            )

        if chunk_causal:
            if not (
                self.shared_video_kv_attention
                and video_keys.ndim == 3
                and clean_action_keys is None
            ):
                raise ValueError(
                    "`chunk_causal` is implemented on the shared-video-K/V path only: "
                    "3D `video_keys`, no folded clean prefix, `shared_video_kv_attention=True`."
                )
            return self._shared_video_kv_attention_chunk_causal(
                q_action=q_action,
                k_action=k_action,
                v_action=v_action,
                video_keys=video_keys,
                video_values=video_values,
                num_chunks=num_chunks,
                clean_seq_len=clean_seq_len,
                noisy_chunk_start=noisy_chunk_start,
                obs_keys=obs_keys,
                obs_values=obs_values,
                num_candidates=num_candidates,
            )
        if (
            self.shared_video_kv_attention
            and video_keys.ndim == 3
            and clean_action_keys is None
        ):
            return self._shared_video_kv_attention(
                q_action=q_action,
                k_action=k_action,
                v_action=v_action,
                video_keys=video_keys,
                video_values=video_values,
                num_chunks=num_chunks,
                obs_keys=obs_keys,
                obs_values=obs_values,
                num_candidates=num_candidates,
                noisy_chunk_start=noisy_chunk_start,
            )
        if self.visual_obs_causal and obs_keys is not None:
            raise ValueError(
                "`visual_obs_causal` obs blocks are implemented on the shared-video-K/V "
                "path only: 3D `video_keys`, no folded clean prefix, "
                "`shared_video_kv_attention=True`."
            )

        def chunk_view(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(batch_size, num_chunks, chunk_size, x.shape[-1])

        q_prior = chunk_view(q_action)
        k_prior = chunk_view(k_action)
        v_prior = chunk_view(v_action)

        kv_by_name = {"video": (video_keys, video_values)}
        open_names = ["video"]
        video_width = int(video_keys.shape[-2])
        obs_width = 0
        if obs_keys is not None:
            kv_by_name["obs"] = (obs_keys, obs_values)
            open_names.append("obs")
            obs_width = int(obs_keys.shape[-2])
        clean_key_offset = video_width + obs_width

        clean_key_len = 0
        if clean_action_keys is not None:
            if clean_action_ctx_mask is None:
                raise ValueError(
                    "`clean_action_ctx_mask` is required alongside `clean_action_keys` -- "
                    "without it every chunk would read every clean chunk, including later ones."
                )
            clean_key_len = int(clean_action_keys.shape[1])
            shared_shape = (num_chunks, chunk_size, clean_key_len)
            per_sample_shape = (batch_size,) + shared_shape
            if tuple(clean_action_ctx_mask.shape) not in (
                shared_shape,
                per_sample_shape,
            ):
                raise ValueError(
                    "`clean_action_ctx_mask` must be [N, chunk_size, L_clean] = "
                    f"{shared_shape} or [B, N, chunk_size, L_clean] = {per_sample_shape}, "
                    f"got {tuple(clean_action_ctx_mask.shape)}."
                )
            kv_by_name["clean"] = (clean_action_keys, clean_action_values)
            open_names.append("clean")
        kv_by_name["action"] = (k_prior, v_prior)
        open_names.append("action")

        ctx_mask: Optional[torch.Tensor] = None
        if clean_key_len > 0:
            prior_key_len = clean_key_offset + clean_key_len + chunk_size
            ctx_mask = torch.ones(
                (batch_size, num_chunks, chunk_size, prior_key_len),
                dtype=torch.bool,
                device=q_action.device,
            )
            ctx_mask[..., clean_key_offset : clean_key_offset + clean_key_len] = (
                clean_action_ctx_mask.to(device=q_action.device)
            )

        mixed = chunk_routed_attention(
            q_prior,
            kv_by_name,
            open_names,
            num_heads=self.num_heads,
            mask=ctx_mask,
        )
        return mixed.reshape(batch_size, action_seq_len, -1)

    def _chunk_isolation_mask(
        self,
        *,
        num_chunks: int,
        s_video: int,
        l_obs: int,
        device: torch.device,
        num_candidates: int = 1,
        num_obs_chunks: Optional[int] = None,
        noisy_chunk_start: int = 0,
    ) -> torch.Tensor:
        """`[1, 1, K*T, S_video + N*l_obs + K*T]` boolean SDPA mask (True =
        attend) for the shared-video-K/V path: every action query reads every
        video token; obs keys are visible only to the queries of their own
        chunk; action keys only to the queries of their own chunk AND their
        own candidate. `num_candidates` (K, default 1) is the min-over-K
        candidate fold: K noise candidates of the same sample laid out along
        the query axis as `[candidate, chunk, token]`, sharing the sample's
        video and obs keys without a copy (see `chunk_routed_action_
        attention`). Under `visual_obs_causal` the obs keys are the blocks of
        chunks `0..num_obs_chunks-1` of the window and the query chunks are
        `noisy_chunk_start..`: query chunk n reads the blocks of chunks <= n
        (training: every chunk of the window; serving: the one replayed
        chunk n against the blocks observed so far). Cached per geometry --
        it is a pure function of shapes."""
        chunk_size = self.action_chunk_size
        obs_causal = self.visual_obs_causal and l_obs > 0
        if not obs_causal:
            num_obs_chunks, noisy_chunk_start = num_chunks, 0
        key = (
            num_chunks,
            chunk_size,
            s_video,
            l_obs,
            num_candidates,
            obs_causal,
            num_obs_chunks,
            noisy_chunk_start,
            str(device),
        )
        mask = self._chunk_mask_cache.get(key)
        if mask is None:
            query_chunk = (
                torch.arange(num_chunks, device=device)
                .repeat_interleave(chunk_size)
                .repeat(num_candidates)
            )
            query_group = torch.arange(
                num_candidates * num_chunks, device=device
            ).repeat_interleave(chunk_size)
            parts = [
                torch.ones(
                    num_candidates * num_chunks * chunk_size,
                    s_video,
                    dtype=torch.bool,
                    device=device,
                )
            ]
            if l_obs > 0:
                obs_chunk = torch.arange(
                    num_obs_chunks, device=device
                ).repeat_interleave(l_obs)
                if obs_causal:
                    parts.append(
                        (query_chunk + noisy_chunk_start)[:, None] >= obs_chunk[None, :]
                    )
                else:
                    parts.append(query_chunk[:, None] == obs_chunk[None, :])
            parts.append(query_group[:, None] == query_group[None, :])
            mask = torch.cat(parts, dim=1)[None, None]
            self._chunk_mask_cache[key] = mask
        return mask

    def _chunk_causal_mask(
        self,
        *,
        num_clean_chunks: int,
        num_noisy_chunks: int,
        noisy_chunk_start: int,
        num_obs_chunks: int,
        s_video: int,
        l_obs: int,
        device: torch.device,
        num_candidates: int = 1,
    ) -> torch.Tensor:
        """`[1, 1, Q, S_video + N_obs*l_obs + Q]` boolean SDPA mask (True =
        attend) for the chunk-causal shared-video-K/V path. Query rows are
        `[clean chunks 0..N_clean-1 | K candidates x noisy chunks
        noisy_chunk_start..]` (chunk_size tokens each); key columns are
        `[video | obs blocks 0..N_obs-1 | the same clean tokens | the same
        noisy tokens]`. Every query reads every video token and the obs
        blocks of chunks up to its own. A clean token reads the clean chunks
        up to its own and no noisy token. A noisy token reads the clean
        chunks strictly before its own and only its own chunk of its own
        candidate. Cached per geometry."""
        chunk_size = self.action_chunk_size
        key = (
            "causal",
            num_clean_chunks,
            num_noisy_chunks,
            noisy_chunk_start,
            num_obs_chunks,
            chunk_size,
            s_video,
            l_obs,
            num_candidates,
            str(device),
        )
        mask = self._chunk_mask_cache.get(key)
        if mask is None:
            clean_q = torch.arange(num_clean_chunks, device=device).repeat_interleave(
                chunk_size
            )
            noisy_q = (
                (torch.arange(num_noisy_chunks, device=device) + noisy_chunk_start)
                .repeat_interleave(chunk_size)
                .repeat(num_candidates)
            )
            noisy_group = torch.arange(
                num_candidates * num_noisy_chunks, device=device
            ).repeat_interleave(chunk_size)
            n_clean, n_noisy = int(clean_q.numel()), int(noisy_q.numel())
            q_chunk = torch.cat([clean_q, noisy_q])
            is_noisy_q = torch.cat(
                [
                    torch.zeros(n_clean, dtype=torch.bool, device=device),
                    torch.ones(n_noisy, dtype=torch.bool, device=device),
                ]
            )
            parts = [
                torch.ones(n_clean + n_noisy, s_video, dtype=torch.bool, device=device)
            ]
            if l_obs > 0 and num_obs_chunks > 0:
                obs_chunk = torch.arange(
                    num_obs_chunks, device=device
                ).repeat_interleave(l_obs)
                parts.append(q_chunk[:, None] >= obs_chunk[None, :])
            if n_clean > 0:
                parts.append(
                    torch.where(
                        is_noisy_q[:, None],
                        q_chunk[:, None] > clean_q[None, :],
                        q_chunk[:, None] >= clean_q[None, :],
                    )
                )
            noisy_allow = torch.zeros(
                n_clean + n_noisy, n_noisy, dtype=torch.bool, device=device
            )
            noisy_allow[n_clean:] = noisy_group[:, None] == noisy_group[None, :]
            parts.append(noisy_allow)
            mask = torch.cat(parts, dim=1)[None, None]
            self._chunk_mask_cache[key] = mask
        return mask

    def _shared_video_kv_attention_chunk_causal(
        self,
        *,
        q_action: torch.Tensor,
        k_action: torch.Tensor,
        v_action: torch.Tensor,
        video_keys: torch.Tensor,
        video_values: torch.Tensor,
        num_chunks: int,
        clean_seq_len: int,
        noisy_chunk_start: int,
        obs_keys: Optional[torch.Tensor],
        obs_values: Optional[torch.Tensor],
        num_candidates: int = 1,
    ) -> torch.Tensor:
        """The chunk-causal variant of `_shared_video_kv_attention`: one
        masked attention of every action token (clean prefix + noisy) over
        `[video | obs blocks | clean | noisy]` under `_chunk_causal_mask`.
        `num_chunks` is the per-candidate NOISY chunk count; `obs_keys`
        `[B, N_obs, L_obs, D]` must cover chunks 0..noisy_chunk_start+num_chunks-1."""
        batch_size = int(q_action.shape[0])
        inner_dim = int(q_action.shape[-1])
        chunk_size = self.action_chunk_size
        n_noisy = num_candidates * num_chunks * chunk_size
        if clean_seq_len < 0 or clean_seq_len % chunk_size != 0:
            raise ValueError(
                f"`clean_seq_len` ({clean_seq_len}) must be a whole number of chunks."
            )
        if int(q_action.shape[1]) != clean_seq_len + n_noisy:
            raise ValueError(
                f"chunk-causal action tokens must be [B, clean_seq_len + noisy] = "
                f"{clean_seq_len} + {n_noisy}, got {tuple(q_action.shape)}."
            )
        k_parts, v_parts = [video_keys], [video_values]
        l_obs = 0
        num_obs_chunks = 0
        if obs_keys is not None:
            if obs_keys.ndim != 4:
                raise ValueError(
                    f"`obs_keys` must be [B, N_obs, L_obs, D], got {tuple(obs_keys.shape)}."
                )
            num_obs_chunks = int(obs_keys.shape[1])
            l_obs = int(obs_keys.shape[2])
            if num_obs_chunks < noisy_chunk_start + num_chunks:
                raise ValueError(
                    f"chunk-causal obs blocks must cover chunks 0..{noisy_chunk_start + num_chunks - 1}, "
                    f"got {num_obs_chunks} blocks."
                )
            k_parts.append(
                obs_keys.reshape(batch_size, num_obs_chunks * l_obs, inner_dim)
            )
            v_parts.append(
                obs_values.reshape(batch_size, num_obs_chunks * l_obs, inner_dim)
            )
        k_parts.append(k_action)
        v_parts.append(v_action)
        mask = self._chunk_causal_mask(
            num_clean_chunks=clean_seq_len // chunk_size,
            num_noisy_chunks=num_chunks,
            noisy_chunk_start=noisy_chunk_start,
            num_obs_chunks=num_obs_chunks,
            s_video=int(video_keys.shape[1]),
            l_obs=l_obs,
            device=q_action.device,
            num_candidates=num_candidates,
        )
        return flash_attention(
            q_action,
            torch.cat(k_parts, dim=1),
            torch.cat(v_parts, dim=1),
            self.num_heads,
            mask=mask,
        )

    def _shared_video_kv_attention(
        self,
        *,
        q_action: torch.Tensor,
        k_action: torch.Tensor,
        v_action: torch.Tensor,
        video_keys: torch.Tensor,
        video_values: torch.Tensor,
        num_chunks: int,
        obs_keys: Optional[torch.Tensor],
        obs_values: Optional[torch.Tensor],
        num_candidates: int = 1,
        noisy_chunk_start: int = 0,
    ) -> torch.Tensor:
        """The shared-video-K/V path of `chunk_routed_action_attention` (see
        its docstring): one masked attention over `[video | obs | action]`.
        `num_chunks` is the PER-CANDIDATE chunk count; the action query/key
        tensors carry `num_candidates * num_chunks * chunk_size` tokens."""
        batch_size = int(q_action.shape[0])
        inner_dim = int(q_action.shape[-1])
        k_parts, v_parts = [video_keys], [video_values]
        l_obs = 0
        num_obs_chunks = num_chunks
        if obs_keys is not None:
            if self.visual_obs_causal:
                # Causal obs blocks: chunks 0..N_obs-1 of the window, which
                # must cover the query chunks noisy_chunk_start..+num_chunks.
                if (
                    obs_keys.ndim != 4
                    or obs_keys.shape[1] < noisy_chunk_start + num_chunks
                ):
                    raise ValueError(
                        f"`obs_keys` must be [B, N>={noisy_chunk_start + num_chunks}, "
                        f"L_obs, D] under `visual_obs_causal`, got {tuple(obs_keys.shape)}."
                    )
            elif obs_keys.ndim != 4 or obs_keys.shape[1] != num_chunks:
                raise ValueError(
                    f"`obs_keys` must be [B, N={num_chunks}, L_obs, D], got {tuple(obs_keys.shape)}."
                )
            num_obs_chunks = int(obs_keys.shape[1])
            l_obs = int(obs_keys.shape[2])
            k_parts.append(
                obs_keys.reshape(batch_size, num_obs_chunks * l_obs, inner_dim)
            )
            v_parts.append(
                obs_values.reshape(batch_size, num_obs_chunks * l_obs, inner_dim)
            )
        k_parts.append(k_action)
        v_parts.append(v_action)
        k_cat = torch.cat(k_parts, dim=1)
        v_cat = torch.cat(v_parts, dim=1)
        mask = self._chunk_isolation_mask(
            num_chunks=num_chunks,
            s_video=int(video_keys.shape[1]),
            l_obs=l_obs,
            device=q_action.device,
            num_candidates=num_candidates,
            num_obs_chunks=num_obs_chunks,
            noisy_chunk_start=noisy_chunk_start,
        )
        return flash_attention(
            q_action,
            k_cat,
            v_cat,
            self.num_heads,
            mask=mask,
        )


# Each arm contributes XYZ position, 6D rotation and one gripper reading, left arm first.
_LEFT_ARM_SLICE = slice(0, 10)
_RIGHT_ARM_SLICE = slice(10, 20)
_ARM_DIM = 10
_PROPRIO_DIM = 20


class ArmSplitProprioEncoder(nn.Module):
    """Encodes a 20-D dual-arm EE proprio/action vector into TWO tokens,
    one per arm, each built from ONLY that arm's own 10 raw dims -- the
    token pair the text-free action cross-attention attends to (see
    ``ActionTower.chunk_folded_proprio_cross_attention``'s own docstring:
    a single proprio key with no text would give a one-element softmax,
    identically 1.0, a query-independent bias with zero gradient to the Q
    projection, so two tokens are the minimum).

    SHARED encoder (``self.state_encoder``, ONE ``nn.Linear(10, text_dim)``
    applied to BOTH arms' 10-D slices): the two arms are physically the
    same kind of thing, so "an arm in state X" has ONE representation
    learned from both arms' data -- pooling both arms' data through a
    single map is more sample-efficient and halves this encoder's
    parameter count.

    Sharing has a direct consequence: with one shared map and no positional
    signal anywhere on this cross-attention route (no RoPE, see the calling
    method's own docstring), two arms in IDENTICAL raw states would produce
    IDENTICAL tokens -- the query could not tell "this K/V row is the left
    arm" from "this K/V row is the right arm". A small LEARNED PER-ARM
    EMBEDDING (``self.arm_embedding``, an ``nn.Embedding(2, text_dim)``)
    added AFTER the shared encoder -- row 0 for the left arm, row 1 for
    the right -- restores that identity signal while the state encoder
    itself stays genuinely shared.

    Output layout: ``[..., 2, text_dim]`` given ``[..., 20]`` -- token 0 is
    the left arm, token 1 the right arm, kept on their OWN trailing axis
    (never flattened into ``[..., 2 * text_dim]`` or ``[..., N * 2,
    text_dim]``) so the chunk count a caller folds over downstream stays
    directly readable off its own axis -- see ``chunk_folded_proprio_
    cross_attention``'s own docstring for why flattening would reopen that
    method's coupled-quantity guard's blind spot one level up.
    """

    def __init__(self, text_dim: int):
        super().__init__()
        self.state_encoder = nn.Linear(_ARM_DIM, text_dim)
        self.arm_embedding = nn.Embedding(2, text_dim)

    def forward(self, raw_proprio: torch.Tensor) -> torch.Tensor:
        """``raw_proprio``: ``[..., 20]`` -- any number of leading dims
        (e.g. ``[B, N, 20]`` training's chunk-start proprio, or ``[B, 1,
        20]`` ``MotChunkARPolicy.step()``'s single-chunk call). Returns
        ``[..., 2, text_dim]``."""
        if raw_proprio.shape[-1] != _PROPRIO_DIM:
            raise ValueError(
                f"`raw_proprio` last dim must be {_PROPRIO_DIM} for the dual-arm layout, "
                f"got shape {tuple(raw_proprio.shape)}."
            )
        left_token = (
            self.state_encoder(raw_proprio[..., _LEFT_ARM_SLICE])
            + self.arm_embedding.weight[0]
        )
        right_token = (
            self.state_encoder(raw_proprio[..., _RIGHT_ARM_SLICE])
            + self.arm_embedding.weight[1]
        )
        return torch.stack([left_token, right_token], dim=-2)


class ActionBranchEmbedding(nn.Module):
    """A ``[2, hidden_dim]`` embedding, row 1 added to every action token
    before the block loop (see ``forward.py``'s ``mot_wan_forward``); row 0
    is a dead row, kept only so the shape matches the warm-start checkpoint
    this tensor is loaded from. Wrapped in a module (not a bare
    ``nn.Parameter`` on the pipe) so it has a ``named_children()`` name --
    ``BasePipeline.freeze_except`` can only see/manage genuine children, and
    a bare ``nn.Parameter`` never appears in ``named_children()``: it would
    stay trainable no matter what a recipe asked freeze_except to exclude.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(2, hidden_dim))


__all__ = [
    "ActionTower",
    "ActionBranchEmbedding",
    "ArmSplitProprioEncoder",
    "ACTION_ROPE_MAX_POSITIONS",
    "compute_obs_patch_dim",
]
