import torch
import torch.nn as nn

from wall_x.model.vga.checkpoint_layout import PackedProjectionCheckpointMixin

from wall_x.model.vga.modeling.wan_dit import (
    CrossAttention,
    SelfAttention,
    precompute_freqs_cis,
    split_modulation,
)
from wall_x.model.vga.modeling.attention import (
    _varlen_action_cross_attn,
    _varlen_self_attn,
    build_cu_seqlens,
)

from wall_x.model.vga.math_utils import (
    _relative2absolute,
    ActionProjector2D,
)


class ActionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        num_views: int = 3,
        view_as_tokens: bool = False,
        state_attn: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.state_attn = state_attn
        self.self_attn = SelfAttention(dim, num_heads, eps, enable_sp=False)
        if self.state_attn:
            # Cross-attention to state (proprioception) - action tokens attend to state
            self.cross_attn_state = CrossAttention(
                dim,
                num_heads,
                eps,
                has_image_input=False,
                multi_views=False,
            )
        # Cross-attention to video features (multi-view) — keep name "cross_attn"
        # for backward compatibility with existing checkpoints
        self.cross_attn = CrossAttention(
            dim,
            num_heads,
            eps,
            has_image_input=False,
            multi_views=True,
            view_as_tokens=view_as_tokens,
            num_views=num_views,
        )
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)  # for video cross-attn
        if self.state_attn:
            self.norm4 = nn.LayerNorm(dim, eps=eps)  # for state cross-attn
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = lambda x, g, r: x + g * r

    def forward(
        self,
        a_tokens: torch.Tensor,  # [B, 1+T, dim] - includes state at position 0
        state_tokens,  # [B, 1, dim] or None - state for explicit cross-attention
        video_tokens: torch.Tensor,
        t_mod: torch.Tensor,
        freqs_action,
        # seg-isolated: block-diagonal action self-attention. When provided,
        # each segment's action tokens attend only within their own segment
        # (state tokens share segment-0's group) — mirrors the video DiT's
        # _varlen_self_attn. None → ordinary full self-attention.
        seg_cu_seqlens=None,
        seg_max_seqlen=None,
        # seg-isolated: block-diagonal action->video cross-attention. When
        # provided, action segment i attends only to video segment i (cu_q =
        # action per-seg boundaries, cu_k_video = video per-seg token counts).
        # `video_tokens` is pre-reordered so each segment is contiguous. None →
        # ordinary global cross-attention over all video tokens.
        seg_cu_seqlens_video=None,
        seg_max_seqlen_video=None,
        # seg-isolated: block-diagonal action->state cross-attention. When
        # provided, action segment i attends only to state segment i (cu_q = the
        # SAME action per-seg boundaries as self-attn, cu_k_state = K blocks of
        # N_state). `state_tokens` is then [B, K*N_state, dim] (per-seg states
        # concatenated). None → ordinary global cross-attention to a single state.
        seg_cu_seqlens_state=None,
        seg_max_seqlen_state=None,
    ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            split_modulation(self.modulation, t_mod)
        )
        # Self-attention (state + actions attend to each other)
        inp = (self.norm1(a_tokens) * (1 + scale_msa)) + shift_msa
        if seg_cu_seqlens is not None:
            sa_out = _varlen_self_attn(
                self.self_attn, inp, freqs_action, seg_cu_seqlens, seg_max_seqlen
            )
        else:
            sa_out = self.self_attn(inp, freqs_action)
        a_tokens = self.gate(a_tokens, gate_msa, sa_out)
        if self.state_attn and state_tokens is not None:
            # Cross-attention to state - ensures state info preserved in deeper layers
            if seg_cu_seqlens_state is not None:
                # Block-diagonal: action segment i attends ONLY to state segment i.
                # cu_q = seg_cu_seqlens (action per-seg groups: [state+seg0],[seg1],…);
                # cu_k = seg_cu_seqlens_state (K blocks of N_state). Mirrors the
                # action->video isolation, reusing the same varlen primitive
                # (q from action tokens, k/v from the per-seg state context).
                a_tokens = a_tokens + _varlen_action_cross_attn(
                    self.cross_attn_state,
                    self.norm4(a_tokens),
                    state_tokens,
                    seg_cu_seqlens,
                    seg_cu_seqlens_state,
                    seg_max_seqlen,
                    seg_max_seqlen_state,
                )
            else:
                a_tokens = a_tokens + self.cross_attn_state(
                    self.norm4(a_tokens), state_tokens
                )
        # Cross-attention to video
        if seg_cu_seqlens_video is not None:
            a_tokens = a_tokens + _varlen_action_cross_attn(
                self.cross_attn,
                self.norm3(a_tokens),
                video_tokens,
                seg_cu_seqlens,
                seg_cu_seqlens_video,
                seg_max_seqlen,
                seg_max_seqlen_video,
            )
        else:
            a_tokens = a_tokens + self.cross_attn(self.norm3(a_tokens), video_tokens)
        # FFN
        inp = (self.norm2(a_tokens) * (1 + scale_mlp)) + shift_mlp
        ffn_out = self.ffn(inp)
        a_tokens = self.gate(a_tokens, gate_mlp, ffn_out)
        return a_tokens


class ActionTransformer(PackedProjectionCheckpointMixin, nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        action_dim: int,
        action_embed_dim: int,
        action_mlp_ratio: float = 4.0,
        eps: float = 1e-6,
        video_block_mapping: list = None,
        num_views: int = 3,
        view_as_tokens: bool = False,
        share_state_action_encoder: bool = True,
        local_alignment_pe: bool = False,
        abs_time_pe_size: int = 64,
        state_attn: bool = False,
        action_per_video_frame: int = 8,  # VAE_temporal_downsample(4) * video_interval
        action_pred_type: str = "v_pred",  # "v_pred"/"x_pred" single head; "v_pred_uni"/"x_pred_uni" dual head
        dit_dim: int = None,  # DiT hidden dim; when different from dim, projection layers are added
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.action_dim = action_dim
        self.action_embed_dim = action_embed_dim
        self.local_alignment_pe = local_alignment_pe
        self.state_attn = state_attn
        self.action_per_video_frame = action_per_video_frame
        self.view_as_tokens = view_as_tokens
        # _uni suffix → dual head (primary + second); otherwise single head
        self.dual_head = action_pred_type.endswith("_uni")
        # primary head's pred type: e.g. "x_pred_uni" → "x_pred", "v_pred" → "v_pred"
        self._primary_pred_type = action_pred_type.replace("_uni", "")
        hidden_dim = int(max(action_dim, action_embed_dim) * action_mlp_ratio)
        # Encoder: action -> action_embed
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_embed_dim),
        )

        self.share_state_action_encoder = share_state_action_encoder
        if not self.share_state_action_encoder:
            self.state_encoder = nn.Sequential(
                nn.Linear(action_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, action_embed_dim),
            )

        # Project embed to transformer dim
        self.proj_in = nn.Linear(action_embed_dim, dim)

        # Projection layers for bridging dit_dim -> action_transformer_dim
        self.dit_dim = dit_dim
        if dit_dim is not None and dit_dim != dim:
            self.video_proj = nn.Linear(dit_dim, dim)
            self.t_mod_proj = nn.Linear(dit_dim, dim)
        else:
            self.video_proj = None
            self.t_mod_proj = None

        self.abs_time_pe_size = int(abs_time_pe_size)
        if self.local_alignment_pe:
            # Time PE for temporal alignment (action <-> video frame)
            # time_id 0 = obs frame / state, time_id 1+ = subsequent frames
            # max_time_id = max_actions // action_per_video_frame + 1
            self.abs_time_pe = nn.Embedding(self.abs_time_pe_size, dim)

        # If no mapping specified, use all video blocks by default (1:1 mapping)
        if video_block_mapping is None:
            self.video_block_mapping = list(range(num_layers))
        else:
            self.video_block_mapping = video_block_mapping

        # Number of action blocks is determined by video_block_mapping length
        actual_num_layers = len(self.video_block_mapping)
        self.blocks = nn.ModuleList(
            [
                ActionBlock(
                    dim,
                    num_heads,
                    ffn_dim,
                    eps,
                    num_views=num_views,
                    view_as_tokens=view_as_tokens,
                    state_attn=self.state_attn,
                )
                for _ in range(actual_num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        # Primary head (the only head when dual_head=False; pred type determined by action_pred_type)
        self.head = nn.Linear(dim, action_embed_dim)  # 1536, 768
        self.action_decoder = nn.Sequential(
            nn.Linear(action_embed_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Secondary head (only created in _uni mode for the other pred type)
        if self.dual_head:
            self.head_second = nn.Linear(dim, action_embed_dim)
            self.action_decoder_second = nn.Sequential(
                nn.Linear(action_embed_dim, hidden_dim),
                nn.Mish(),
                nn.Linear(hidden_dim, action_dim),
            )

    def _get_action_time_ids(self, T, device, n_state=1):
        """Get time_ids for action sequence [state_0, ..., state_{N-1}, action_0, ..., action_{T-1}]
        state_0 (oldest) -> 0, state_1 -> 1, ..., state_{N-1} (newest) -> N-1,
        action[0:8] -> N, action[8:16] -> N+1, ...
        """
        # State tokens: oldest=0, newest=n_state-1
        state_ids = torch.arange(n_state, dtype=torch.long, device=device)
        # Action tokens: continue from n_state
        action_ids = (
            torch.arange(T, device=device) // self.action_per_video_frame + n_state
        )
        return torch.cat([state_ids, action_ids])  # [n_state+T]

    def _get_video_time_ids(self, f, hw, device):
        """Get time_ids for video sequence [frame_0, frame_1, ..., frame_{f-1}]
        Each frame has hw spatial tokens, all sharing the same time_id.
        frame_0 (obs) -> 0, frame_1 -> 1, frame_2 -> 2, ...
        """
        # [f] -> repeat each for hw tokens -> [f*hw]
        frame_ids = torch.arange(f, device=device)
        return frame_ids.repeat_interleave(hw)  # [f*hw]

    def _get_seg_action_time_ids(self, segment_action_boundaries, n_state, device):
        """Per-segment-reset action time_ids (seg-isolated). Each segment's
        actions restart at n_state, so abs_time_pe (a fixed-size Embedding)
        never overflows when K segments are packed. Mirrors the old
        _build_action_seg_meta time_ids. Layout: [state(n_state)] + per-seg
        [arange(a_len)//apvf + n_state]."""
        apvf = self.action_per_video_frame
        parts = [torch.arange(n_state, dtype=torch.long, device=device)]
        for a_s, a_e in segment_action_boundaries:
            a_len = int(a_e) - int(a_s)
            parts.append(torch.arange(a_len, device=device) // apvf + n_state)
        return torch.cat(parts)

    def _get_packed_seg_action_time_ids(
        self,
        segment_action_boundaries,
        prefix_len,
        device,
    ):
        """Time ids for [prefix_i, actions_i] repeated per packed segment."""
        apvf = self.action_per_video_frame
        parts = []
        for a_s, a_e in segment_action_boundaries:
            a_len = int(a_e) - int(a_s)
            prefix_ids = torch.arange(prefix_len, dtype=torch.long, device=device)
            action_ids = torch.arange(a_len, device=device) // apvf + prefix_len
            parts.extend([prefix_ids, action_ids])
        return torch.cat(parts)

    def _abs_time_pe_checked(self, time_ids, kind: str):
        """abs_time_pe lookup with an eager bounds check.

        Overflowing an nn.Embedding surfaces as an asynchronous CUDA
        device-side assert (`vectorized_gather_kernel index out of bounds`) ->
        SIGABRT with no Python frame, which is near-undiagnosable in a
        multi-node run. The table length is a function of max_clip_length, so a
        config change can silently exceed it; fail loudly instead.
        """
        if time_ids.numel():
            hi = int(time_ids.max())
            if hi >= self.abs_time_pe.num_embeddings:
                raise ValueError(
                    f"abs_time_pe overflow ({kind}): max time_id {hi} >= table "
                    f"size {self.abs_time_pe.num_embeddings}. Raise "
                    f"cfg.model.abs_time_pe_size (needs > "
                    f"max_clip_length latent frames, i.e. "
                    f"(max_clip_length-1)//4+1) or lower max_clip_length."
                )
        return self.abs_time_pe(time_ids)

    def _get_packed_seg_position_ids(
        self,
        segment_group_lens: list[int],
        device,
    ):
        """RoPE positions for [prefix_i, actions_i], reset inside each segment."""
        return torch.cat(
            [torch.arange(int(length), device=device) for length in segment_group_lens]
        )

    def _get_seg_video_time_ids(self, segment_latent_boundaries, hw, device):
        """Per-segment-reset video time_ids: frame positions restart at 0 in
        each segment so abs_time_pe never overflows on packed multi-segment
        video features. Each frame repeats over hw spatial tokens."""
        frame_parts = [
            torch.arange(int(e) - int(s), device=device)
            for s, e in segment_latent_boundaries
        ]
        frame_ids = torch.cat(frame_parts)
        return frame_ids.repeat_interleave(hw)

    def _reorder_video_per_segment(
        self,
        vt_flat: torch.Tensor,
        segment_latent_boundaries: list,
        num_views: int,
        hw: int,
        view_as_tokens: bool,
    ):
        """Reorder flattened video tokens so each segment (all views) is contiguous.

        Returns (vt_seg, seg_lens):
          - vt_seg: same B/feature dims as vt_flat, tokens reordered to
            ``[seg0(all views) | seg1(all views) | ...]`` so a block-diagonal
            cu_seqlens can isolate action segment i to video segment i.
          - seg_lens: token count per video segment (one entry per segment).

        Two input layouts (see ActionTransformer.forward):
          * view_as_tokens=False — vt_flat is [B, f*hw, dim*num_views]: views are
            concatenated in the channel dim, so the token axis is already
            frame-major (frame*hw + spatial). Segment i = tokens [s_i*hw:e_i*hw]
            are ALREADY contiguous; only seg_lens need computing, no reorder.
          * view_as_tokens=True  — vt_flat is [B, num_views*f*hw, dim]: views are
            tokens, laid out view-major ([view0 frames | view1 frames | ...]), so
            segment i is scattered once per view and must be regrouped to
            [seg-i view0 | seg-i view1 | ...].
        """
        B = vt_flat.shape[0]
        seg_frames = [int(e) - int(s) for s, e in segment_latent_boundaries]
        f = sum(seg_frames)
        if not view_as_tokens:
            # frame-major channel-concat: already per-segment contiguous.
            seg_lens = [sf * hw for sf in seg_frames]
            return vt_flat, seg_lens
        # view-major token layout: [B, V, f, hw, dim] -> per-segment regroup.
        dim_feat = vt_flat.shape[-1]
        vt = vt_flat.reshape(B, num_views, f, hw, dim_feat)
        parts = []
        seg_lens = []
        for s, e in segment_latent_boundaries:
            s, e = int(s), int(e)
            # [B, V, (e-s), hw, dim] -> [B, V*(e-s)*hw, dim] (views grouped inside seg)
            part = vt[:, :, s:e].reshape(B, num_views * (e - s) * hw, dim_feat)
            parts.append(part)
            seg_lens.append(num_views * (e - s) * hw)
        return torch.cat(parts, dim=1), seg_lens

    def forward(
        self,
        noisy_actions: torch.Tensor,
        agent_pos: torch.Tensor,
        video_features_per_block: list[torch.Tensor],
        t_mod: torch.Tensor,
        action_history: torch.Tensor,
        active_head: str = "both",
        # seg-isolated: reset action/video time PE per segment so abs_time_pe
        # (fixed-size Embedding) doesn't overflow on packed K-segment batches.
        segment_action_boundaries: list = None,
        segment_latent_boundaries: list = None,
        # seg-isolated state (proprio) isolation. [B_action, K, N_state, action_dim]
        # — one state block per packed segment. When provided (multi-seg + state_attn),
        # the action->state cross-attention (cross_attn_state) becomes block-diagonal:
        # action segment i attends ONLY to segment i's own state. None / single-seg /
        # inference keeps the original single global state behavior unchanged.
        agent_pos_per_segment: torch.Tensor = None,
        action_history_per_segment: torch.Tensor = None,
        num_views: int = None,
    ):
        """
        Args:
            noisy_actions: [B_action, T, action_dim]
            agent_pos: [B_action, N_state, action_dim]  (N_state >= 1)
            action_history_expanded: [B_action, T_history, action_dim]
            video_features_per_block: list of [B_video, f, h, w, dim]
            t_mod: [B_action, 6, dim]
            num_views: Runtime number of video views. When omitted, uses the
                model's configured view count. A runtime override is supported
                when ``view_as_tokens=True`` because K/V projection shapes are
                independent of the number of views in that layout.
            active_head: Which head(s) to compute. Only relevant when dual_head=True.
                - "both": compute both v_pred and x_pred heads (for training)
                - "v_pred": compute only the primary (v_pred) head
                - "x_pred": compute only the secondary (x_pred) head
        """
        B_action, T, _ = noisy_actions.shape
        N_state = agent_pos.shape[1]
        device = noisy_actions.device
        configured_num_views = int(self.blocks[0].cross_attn.num_views)
        runtime_num_views = (
            configured_num_views if num_views is None else int(num_views)
        )
        if runtime_num_views <= 0:
            raise ValueError(
                f"ActionTransformer num_views must be positive, got {runtime_num_views}"
            )
        if runtime_num_views != configured_num_views and not self.view_as_tokens:
            raise ValueError(
                "[WALLX_DYNAMIC_VIEWS_UNSUPPORTED] runtime num_views="
                f"{runtime_num_views} differs from configured num_views="
                f"{configured_num_views}, but view_as_tokens=False fixes the "
                "cross-attention K/V input width at construction time"
            )
        _seg_action = (
            segment_action_boundaries is not None and len(segment_action_boundaries) > 1
        )

        # Encode actions and (optionally) states
        action_embed = self.action_encoder(
            noisy_actions
        )  # [B_action, T, action_embed_dim]
        if self.share_state_action_encoder:
            state_embed = self.action_encoder(
                agent_pos
            )  # [B_action, N_state, action_embed_dim]
        else:
            state_embed = self.state_encoder(
                agent_pos
            )  # [B_action, N_state, action_embed_dim]
        if action_history is not None:
            action_history_embed = self.action_encoder(action_history)
            prefix_len = int(action_history.shape[1])
        else:
            action_history_embed = None
            prefix_len = int(N_state)

        seg_action_token_spans = None
        seg_group_lens = None
        seg_token_to_segment = None
        if _seg_action:
            num_segs = len(segment_action_boundaries)
            if action_history is not None:
                if (
                    action_history_per_segment is not None
                    and action_history_per_segment.dim() == 4
                    and action_history_per_segment.shape[1] == num_segs
                ):
                    ahps = action_history_per_segment.to(dtype=noisy_actions.dtype)
                    b_hist, k_hist, hist_len, hist_dim = ahps.shape
                    prefix_embed = self.action_encoder(
                        ahps.reshape(b_hist * k_hist, hist_len, hist_dim)
                    ).reshape(b_hist, k_hist, hist_len, -1)
                else:
                    prefix_embed = action_history_embed.unsqueeze(1).expand(
                        -1, num_segs, -1, -1
                    )
            elif (
                agent_pos_per_segment is not None
                and agent_pos_per_segment.dim() == 4
                and agent_pos_per_segment.shape[1] == num_segs
            ):
                aps = agent_pos_per_segment.to(dtype=noisy_actions.dtype)
                b_aps, k_aps, state_len, state_dim = aps.shape
                state_encoder = (
                    self.action_encoder
                    if self.share_state_action_encoder
                    else self.state_encoder
                )
                prefix_embed = state_encoder(
                    aps.reshape(b_aps * k_aps, state_len, state_dim)
                ).reshape(b_aps, k_aps, state_len, -1)
            else:
                prefix_embed = state_embed.unsqueeze(1).expand(-1, num_segs, -1, -1)

            packed_parts = []
            seg_action_token_spans = []
            seg_group_lens = []
            seg_token_to_segment = []
            token_offset = 0
            for seg_idx, (a_s, a_e) in enumerate(segment_action_boundaries):
                a_s, a_e = int(a_s), int(a_e)
                seg_prefix = prefix_embed[:, seg_idx]
                seg_actions = action_embed[:, a_s:a_e]
                packed_parts.append(torch.cat([seg_prefix, seg_actions], dim=1))
                seg_prefix_len = int(seg_prefix.shape[1])
                seg_action_len = int(a_e - a_s)
                seg_action_token_spans.append(
                    (
                        token_offset + seg_prefix_len,
                        token_offset + seg_prefix_len + seg_action_len,
                    )
                )
                seg_group_len = seg_prefix_len + seg_action_len
                seg_group_lens.append(seg_group_len)
                seg_token_to_segment.extend([seg_idx] * seg_group_len)
                token_offset += seg_group_len
            a = self.proj_in(torch.cat(packed_parts, dim=1))
        elif action_history is not None:
            history_future_action_embed = torch.cat(
                [action_history_embed, action_embed], dim=1
            )  # [B_action, N_state+T, action_embed_dim]
            a = self.proj_in(history_future_action_embed)  # [B_action, N_state+T, dim]
        else:
            state_action_embed = torch.cat(
                [state_embed, action_embed], dim=1
            )  # [B_action, N_state+T, action_embed_dim]
            a = self.proj_in(state_action_embed)  # [B_action, N_state+T, dim]

        def _action_tokens_from_sequence(tokens: torch.Tensor) -> torch.Tensor:
            if _seg_action and seg_action_token_spans is not None:
                return torch.cat(
                    [
                        tokens[:, int(start) : int(end)]
                        for start, end in seg_action_token_spans
                    ],
                    dim=1,
                )
            return tokens[:, prefix_len:, :]

        # seg-isolated state: only when we are in a real multi-seg packed batch AND
        # per-segment proprio was actually provided. Guards every per-seg-state path
        # below; non-seg / single-seg / inference / missing-proprio keep the original
        # single global state behavior bit-for-bit.
        _seg_state = (
            _seg_action
            and self.state_attn
            and agent_pos_per_segment is not None
            and len(segment_action_boundaries) == agent_pos_per_segment.shape[1]
        )
        if self.local_alignment_pe:
            # Add time PE to action tokens (for cross-attn alignment)
            if _seg_action:
                action_time_ids = self._get_packed_seg_action_time_ids(
                    segment_action_boundaries, prefix_len, device
                )
            else:
                action_time_ids = self._get_action_time_ids(
                    T, device, n_state=prefix_len
                )
            a = a + self._abs_time_pe_checked(
                action_time_ids, "action"
            )  # broadcast: [B, N_state+T, dim] + [N_state+T, dim]

        # Extract state tokens for explicit cross-attention.
        #   non-seg/single-seg: ONE global state block [B_action, N_state, dim] (seg0's proprio).
        #   seg-isolated: K state blocks concat'd -> [B_action, K*N_state, dim]; action->state
        #   cross-attn is block-diagonalised (seg_cu_seqlens_state below) so seg i reads only seg i's state.
        state_tokens = None
        seg_cu_seqlens_state = None
        seg_max_seqlen_state = None
        if self.state_attn:
            if _seg_action:
                # agent_pos_per_segment: [B_action, K, N_state, action_dim]. Encode
                # every segment's state with the SAME encoder/proj_in path used
                # for the global state, then flatten K blocks onto the seq axis.
                if _seg_state:
                    aps = agent_pos_per_segment.to(dtype=noisy_actions.dtype)
                    K = aps.shape[1]
                    aps_flat = aps.reshape(B_action, K * N_state, -1)
                    state_encoder = (
                        self.action_encoder
                        if self.share_state_action_encoder
                        else self.state_encoder
                    )
                    seg_state_embed = state_encoder(aps_flat)
                else:
                    K = len(segment_action_boundaries)
                    seg_state_embed = (
                        state_embed.unsqueeze(1)
                        .expand(-1, K, -1, -1)
                        .reshape(B_action, K * N_state, -1)
                    )
                if action_history is None:
                    # Match the non-packed no-history path exactly: explicit
                    # state-attn keys/values are the state prefix tokens from
                    # `a` after local_alignment_pe has been applied.
                    state_parts = []
                    for action_start, _ in seg_action_token_spans:
                        prefix_start = int(action_start) - int(N_state)
                        state_parts.append(
                            a[:, prefix_start : int(action_start)].contiguous()
                        )
                    state_tokens = torch.cat(state_parts, dim=1)
                else:
                    state_tokens = self.proj_in(seg_state_embed)
                # cu_k: K independent state groups, each N_state long, repeated once
                # per B_action sample to mirror seg_cu_seqlens' num_repeats.
                seg_cu_seqlens_state, seg_max_seqlen_state = build_cu_seqlens(
                    [N_state] * K, B_action, device
                )
            elif action_history is not None:
                state_tokens = self.proj_in(state_embed)
            else:
                state_tokens = a[:, :N_state, :].clone()  # [B_action, N_state, dim]

        # RoPE for action tokens (for self-attn position)
        head_dim = self.dim // self.blocks[0].self_attn.num_heads
        # Build cos/sin freqs for xcompute rope kernel directly on action device
        if _seg_action:
            action_position_ids = self._get_packed_seg_position_ids(
                seg_group_lens, device
            )
            rope_end = int(max(seg_group_lens))
        else:
            action_position_ids = None
            rope_end = int(a.shape[1])
        cos_action, sin_action = precompute_freqs_cis(
            head_dim, end=rope_end, device=device
        )
        if action_position_ids is not None:
            cos_action = cos_action[action_position_ids]
            sin_action = sin_action[action_position_ids]
        cos_action = cos_action.view(1, a.shape[1], -1)
        sin_action = sin_action.view(1, a.shape[1], -1)
        freqs_action = (cos_action, sin_action)

        # seg-isolated: block-diagonal action self-attention metadata. In packed
        # mode the sequence is [prefix0 + seg0, prefix1 + seg1, ...], so every
        # segment owns the same prefix/state/history surface it would see as an
        # independent single-event sample.
        seg_cu_seqlens = None
        seg_max_seqlen = None
        if _seg_action:
            seg_cu_seqlens, seg_max_seqlen = build_cu_seqlens(
                seg_group_lens, B_action, device
            )

        # Project timestep modulation from dit_dim to action_transformer_dim
        if self.t_mod_proj is not None:
            t_mod = self.t_mod_proj(t_mod)

        # Per-segment action timestep: t_mod arrives as [B, K, 6, dim] (one per
        # packed segment). Scatter each segment's modulation onto every token in
        # its [prefix_i + action_i] group. 3D t_mod (global) is left untouched.
        if t_mod.dim() == 4:
            _Kt = t_mod.shape[1]
            _tok2seg = torch.zeros(a.shape[1], dtype=torch.long, device=device)
            if _seg_action and len(segment_action_boundaries) == _Kt:
                _tok2seg = torch.tensor(
                    seg_token_to_segment, dtype=torch.long, device=device
                )
            t_mod = t_mod[:, _tok2seg]  # [B, N_state+T, 6, dim]

        # Iterate blocks
        for blk_idx, blk in enumerate(self.blocks):
            video_blk_idx = self.video_block_mapping[blk_idx]
            vt = video_features_per_block[
                min(video_blk_idx, len(video_features_per_block) - 1)
            ]
            _seg_video = _seg_action and (
                segment_latent_boundaries is not None
                and len(segment_latent_boundaries) > 1
            )
            # Project video features from dit_dim to action_transformer_dim
            if self.video_proj is not None:
                vt = self.video_proj(vt)
            B_video, f, h, w, dim_feat = vt.shape
            hw = h * w
            if B_video % runtime_num_views != 0:
                raise ValueError(
                    "[WALLX_VIEW_MISMATCH] video feature batch dim="
                    f"{B_video} is not divisible by runtime num_views="
                    f"{runtime_num_views}; configured_num_views="
                    f"{configured_num_views}; view_as_tokens={self.view_as_tokens}"
                )
            B_data = B_video // runtime_num_views
            view_as_tokens = getattr(self.blocks[0].cross_attn, "view_as_tokens", False)

            if self.local_alignment_pe:
                # Add time PE to video tokens before flattening
                if (
                    segment_latent_boundaries is not None
                    and len(segment_latent_boundaries) > 1
                ):
                    video_time_ids = self._get_seg_video_time_ids(
                        segment_latent_boundaries, hw, device
                    )
                else:
                    video_time_ids = self._get_video_time_ids(f, hw, device)  # [f*hw]
                video_time_pe = self._abs_time_pe_checked(
                    video_time_ids, "video"
                )  # [f*hw, dim]

                # Flatten: [B_video, f, h, w, dim] -> [B_video, f*hw, dim]
                vt_flat = vt.reshape(B_video, f * hw, dim_feat)
                vt_flat = vt_flat + video_time_pe  # add time PE

                # Reshape to [B_data, num_views, f*hw, dim]
                vt_flat = vt_flat.reshape(B_data, runtime_num_views, f * hw, dim_feat)
                if view_as_tokens:
                    vt_flat = vt_flat.reshape(
                        B_data, runtime_num_views * f * hw, dim_feat
                    )
                else:
                    # Concat views in channel dim: [B_data, f*hw, dim*num_views]
                    vt_flat = vt_flat.permute(0, 2, 1, 3).reshape(
                        B_data, f * hw, dim_feat * runtime_num_views
                    )
            else:
                # Flatten spatial-temporal features: [B*num_views, f, h, w, dim] -> [B, f*h*w, dim*num_views]
                vt_flat = vt.reshape(B_data, runtime_num_views, f * h * w, dim_feat)
                if view_as_tokens:
                    vt_flat = vt_flat.reshape(
                        B_data, runtime_num_views * f * h * w, dim_feat
                    )
                else:
                    vt_flat = vt_flat.permute(0, 2, 1, 3).reshape(
                        B_data, f * h * w, dim_feat * runtime_num_views
                    )

            # seg-isolated video cross-attention metadata. Each video segment i
            # owns (e_i-s_i) latent frames * hw spatial tokens; with view_as_tokens
            # the segment's tokens are scattered once per view, so vt_flat is
            # reordered to make each segment (all views) contiguous, matching the
            # K action groups built above. Gated on the SAME _seg_action flag plus
            # presence of >1 latent boundary, so non-seg / single-seg / inference
            # paths keep the original global cross-attention untouched.
            if _seg_video:
                vt_flat, _vid_seg_lens = self._reorder_video_per_segment(
                    vt_flat,
                    segment_latent_boundaries,
                    runtime_num_views,
                    hw,
                    view_as_tokens,
                )

            if B_action > B_data:
                vt_flat = vt_flat.repeat(
                    B_action // B_data, 1, 1
                )  # expand for action_batch_size

            # cu_k must describe the same number of groups as cu_q (seg_cu_seqlens,
            # built with num_repeats=B_action), so build it AFTER the action-batch
            # expand using vt_flat's current leading dim.
            seg_cu_seqlens_video = None
            seg_max_seqlen_video = None
            if _seg_video:
                seg_cu_seqlens_video, seg_max_seqlen_video = build_cu_seqlens(
                    _vid_seg_lens, vt_flat.shape[0], device
                )

            a = blk(
                a,
                state_tokens,
                vt_flat,
                t_mod,
                freqs_action,
                seg_cu_seqlens=seg_cu_seqlens,
                seg_max_seqlen=seg_max_seqlen,
                seg_cu_seqlens_video=seg_cu_seqlens_video,
                seg_max_seqlen_video=seg_max_seqlen_video,
                seg_cu_seqlens_state=seg_cu_seqlens_state,
                seg_max_seqlen_state=seg_max_seqlen_state,
            )

        a_normed = self.norm_out(a)
        a_action = _action_tokens_from_sequence(a_normed)

        def _decode_action_tokens(head: nn.Module, decoder: nn.Module) -> torch.Tensor:
            return decoder(head(a_action))

        if self.dual_head:
            # Dual-head mode: compute only the requested head(s) to save compute
            if active_head != "both":
                # Inference: run only the requested head
                # Determine which physical head matches the requested pred type
                # primary head = action_pred_type without _uni suffix,
                # second head = the other pred type
                _primary_type = self._primary_pred_type
                if active_head == _primary_type:
                    out = _decode_action_tokens(self.head, self.action_decoder)
                else:
                    out = _decode_action_tokens(
                        self.head_second, self.action_decoder_second
                    )
                return out
            else:
                # Training: compute both heads, return (primary_out, second_out)
                out_primary = _decode_action_tokens(self.head, self.action_decoder)
                out_second = _decode_action_tokens(
                    self.head_second, self.action_decoder_second
                )
                return out_primary, out_second

        # Single-head mode (non-_uni): always use primary head
        out = _decode_action_tokens(self.head, self.action_decoder)
        return out


class ActionConditioner(nn.Module):
    """Encode ground-truth actions into context tokens for DiT cross-attention."""

    def __init__(
        self,
        dim=1536,
        checkpoint_path=None,
        device=None,
        calib_json_path=None,
        target_height=480,
        target_width=640,
        gripper_in_eef=None,
    ):
        super().__init__()

        from x2robot_tokenizer.x2robot_tokenizer_v3_1_delta.api import (
            X2RobotTokenizerV3_1,
        )

        self.action_tokenizer = X2RobotTokenizerV3_1(
            checkpoint_path=checkpoint_path,
            device=device,
        )
        ACTION_TOKEN_DIM = 1024  # should match tokenizer's output dimension
        INFO2D_DIM = 8  # should match projector's output dimension
        self.proj1 = nn.Linear(ACTION_TOKEN_DIM, dim)
        self.proj2 = nn.Linear(INFO2D_DIM, dim)

        self.projector_2d = None
        if calib_json_path is not None:
            self.projector_2d = ActionProjector2D(
                calib_json_path,
                target_height=target_height,
                target_width=target_width,
                gripper_in_eef=gripper_in_eef,
            )

    def _apply(self, fn, recurse=True):
        """
        Override `_apply` to also migrate `action_tokenizer`, which is not an nn.Module.

        PyTorch's recursive device migration (triggered by .to()/.cuda()/accelerator.prepare())
        calls `_apply(fn)` on each registered nn.Module — but skips plain Python objects.
        X2RobotTokenizerV3_1 is a plain class holding internal torch modules, so we must
        manually forward the _apply call to its internals.
        """
        ret = super()._apply(fn, recurse=recurse)

        tok = getattr(self, "action_tokenizer", None)
        if tok is not None:
            if hasattr(tok, "model") and tok.model is not None:
                tok.model._apply(fn)
            if hasattr(tok, "vision_projector") and tok.vision_projector is not None:
                tok.vision_projector._apply(fn)
            tok.device = self.proj1.weight.device

        projector_2d = getattr(self, "projector_2d", None)
        if projector_2d is not None and hasattr(projector_2d, "_apply"):
            projector_2d._apply(fn)

        return ret

    def forward(self, actions, agent_pos=None, dof_mask=None):
        """
        Args:
            actions: [B, T, action_dim]
            agent_pos: [B, 1, action_dim] or None
            dof_mask: [B, T, action_dim] or None
        Returns:
            [B, token_num, dim] - action context tokens for DiT cross-attention
        """
        # test
        # self.test_reconstruct(actions, agent_pos, dof_mask)

        result = self.action_tokenizer.encode(
            actions=actions,
            obs_state=agent_pos,
            dof_mask=dof_mask,
        )
        tokens = result["quantized_features"]
        action_context = self.proj1(tokens)
        context2d = self.project2d(actions, agent_pos)
        return torch.cat([action_context, context2d], dim=1)

    def test_reconstruct(self, actions, agent_pos, dof_mask):
        results = self.action_tokenizer.reconstruct(
            actions=actions,
            obs_state=agent_pos,
            dof_mask=dof_mask,
        )
        reconstructed_actions = results["reconstructed"]
        L1_loss = torch.abs(reconstructed_actions - actions).mean()
        THRESHOLD = 5e-2
        if L1_loss > THRESHOLD:
            print(
                f"Reconstruction Test Failed: {L1_loss.item():.4f} exceeds threshold {THRESHOLD}"
            )
        else:
            print("Reconstruction Test Passed")

    def project2d(self, actions: torch.Tensor, agent_pos: torch.Tensor) -> dict:
        """Project absolute 14-dim actions to per-camera 2-D pixel coordinates.

        Args:
            abs_actions: [B, T, action_dim], delta action
            agent_pos: [B, 1, action_dim], agent position
            cameras: currently face-only projection

        Returns:
            dict:
                "face_view":        [B, T, 4]  (left_u, left_v, right_u, right_v)
                "left_wrist_view":  [B, T, 2]  (left_u, left_v)
                "right_wrist_view": [B, T, 2]  (right_u, right_v)
        """
        if self.projector_2d is None:
            raise RuntimeError(
                "ActionProjector2D not initialised. "
                "Call init_projector(calib_json_path) first."
            )
        abs_actions = _relative2absolute(actions, agent_pos)
        result = self.projector_2d.project(abs_actions, return_eef=2)
        gripper = result["gripper"]["face_view"]
        eef = result["eef"]["face_view"]
        info2d = torch.cat([gripper, eef], dim=-1)
        context2d = self.proj2(info2d)
        return context2d
