"""One joint softmax over Text + the original logical IVAVA sequence."""
from copy import deepcopy
import torch
from torch.nn import functional as F
from wm_infer.models.vap.base.attention import VAPJointAttention, _compiled_flex_attention, _flex_kernel_options
from wm_infer.models.vap.base.rope import apply_rope_4d

class JointTextIVAVAAttention(VAPJointAttention):
    """Text[B,L,Dv], Video[B,Sv,Dv], Action[B,Sa,Da]; one packed Q/K/V sequence."""
    @classmethod
    def from_existing(cls, base):
        base.__class__ = cls
        for suffix in ("q", "k", "v", "o", "norm_q", "norm_k"):
            setattr(base, f"text_{suffix}", deepcopy(getattr(base, f"video_{suffix}")))
        return base

    def forward(self, text, video, action, *, text_position_ids,
                video_position_ids, action_position_ids, joint_layout, capture_prefix=False):
        layout = joint_layout.base
        self._check_inputs(video, action, video_position_ids, action_position_ids, layout)
        if text.shape != (video.shape[0], joint_layout.text_len, self.video_dim):
            raise ValueError("Text must be [B,L,Dvideo] matching joint layout")
        qs, ks, values = [], [], []
        for stream, tensor, positions in (
            ("text", text, text_position_ids), ("video", video, video_position_ids),
            ("action", action, action_position_ids),
        ):
            q = self._heads(getattr(self, f"{stream}_norm_q")(getattr(self, f"{stream}_q")(tensor)))
            k = self._heads(getattr(self, f"{stream}_norm_k")(getattr(self, f"{stream}_k")(tensor)))
            v = self._heads(getattr(self, f"{stream}_v")(tensor))
            q, k = apply_rope_4d(q, k, positions, axes_dim=self.rope_axes_dim)
            qs.append(q.transpose(1, 2))
            ks.append(k.transpose(1, 2))
            values.append(v.transpose(1, 2))
        def pack(parts):
            return torch.cat((parts[0], layout.pack(parts[1], parts[2])), dim=-2)
        q, k, v = pack(qs), pack(ks), pack(values)
        if self.attention_backend == "flex_attention":
            if q.device.type != "cuda":
                raise RuntimeError("VAP FlexAttention requires CUDA")
            output = _compiled_flex_attention()(
                q, k, v, block_mask=joint_layout.flex_block_mask(q.device),
                score_mod=joint_layout.flex_score_mod, kernel_options=_flex_kernel_options(),
            )
        else:
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=joint_layout.attention_mask(q.device)[:, None],
                dropout_p=self.dropout if self.training else 0.0,
            )
        t = output[:, :, :joint_layout.text_len]
        vo, ao = layout.unpack(output[:, :, joint_layout.text_len:])
        outputs = tuple(
            getattr(self, f"{stream}_o")(tensor.transpose(1, 2).flatten(2))
            for stream, tensor in (("text", t), ("video", vo), ("action", ao))
        )
        if not capture_prefix:
            return outputs
        from wm_infer.models.vap.base.kv_cache import VAPAttentionKVCache
        active = layout.action_tokens_per_chunk
        # Active action is the logical tail. Cache post-RoPE K and V, never
        # the sigma-dependent tail; allocate its scratch space just once.
        cache = VAPAttentionKVCache(k[..., :-active, :].detach(),
                                    v[..., :-active, :].detach(), active)
        return outputs, cache

    def forward_cached_action(self, action, *, positions, cache, key_valid):
        q = self._heads(self.action_norm_q(self.action_q(action)))
        k = self._heads(self.action_norm_k(self.action_k(action)))
        v = self._heads(self.action_v(action))
        q, k = apply_rope_4d(q, k, positions, axes_dim=self.rope_axes_dim)
        k, v = cache.update_active(k.transpose(1, 2), v.transpose(1, 2))
        q = q.transpose(1, 2)
        # All valid prefix/active tokens are visible to active action. There
        # is ONE softmax over both, with Qwen padding excluded as in forward.
        if self.attention_backend == "flex_attention":
            def score_mod(score, b, h, qi, ki):
                return torch.where(key_valid[b, ki], score, float("-inf"))
            output = _compiled_flex_attention()(
                q, k, v, score_mod=score_mod, kernel_options=_flex_kernel_options())
        else:
            output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=key_valid[:, None, None, :], dropout_p=0.0)
        return self.action_o(output.transpose(1, 2).flatten(2))
