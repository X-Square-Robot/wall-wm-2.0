"""VAP-only joint block: no legacy text cross-attention or extra self-attn."""
import torch
from torch import nn
from wm_infer.models.vap.base.block import VAPBlock, _modulate
from .joint import JointTextIVAVAAttention

class VAPJointBlock(nn.Module):
    def __init__(self, base_block):
        super().__init__()
        if base_block.first_frame_memory_reader:
            raise ValueError("VAP accepts prefix Memory, not cross-attention Anchor Banks")
        self.video_dim, self.action_dim = base_block.video_dim, base_block.action_dim
        # Transfer ownership; never register a second alias of the same module.
        self.attention = JointTextIVAVAAttention.from_existing(base_block.attention)
        for name in (
            "video_norm1", "video_norm2", "action_norm1", "action_norm2",
            "video_ffn", "action_ffn", "video_modulation", "action_modulation",
        ):
            setattr(self, name, getattr(base_block, name))
        self.first_frame_memory_reader = False

    def forward(self, video, action, context, *, video_time_mod, action_time_mod,
                text_time_mod, video_position_ids, action_position_ids,
                text_position_ids, joint_layout, capture_prefix=False,
                fuse_pointwise=False, action_only=False):
        """Serving flags apply only to no-grad prefix capture.

        action_only keeps attention and KV intact and omits unused terminal
        Video/Text updates. Their returned inputs are placeholders for the
        internal Graph tensor contract; the model exposes video_hidden=None.
        Ordinary training/video forwards use the original operations.
        """
        if (fuse_pointwise or action_only) and (
                self.training or torch.is_grad_enabled() or not capture_prefix
                or joint_layout.memory_valid is not None):
            raise ValueError('Prefill optimizations require no-grad cached action inference without memory')
        fused = (fuse_pointwise and action.is_cuda and action.dtype == torch.bfloat16
                 and action.shape[0] == 1)
        if fused:
            from wm_infer.models.vap.acceleration.pointwise import modulate as fused_modulate, residual
        def modulate(x, shift, scale):
            return fused_modulate(x, shift, scale) if fused and x.is_contiguous() else _modulate(x, shift, scale)
        def add(x, gate, branch):
            return residual(x, gate, branch) if fused and x.is_contiguous() and branch.is_contiguous() else x + gate * branch
        resolve = VAPBlock._resolve_modulation_parameters
        vs, vc, vg, vfs, vfc, vfg = resolve(self.video_modulation, video_time_mod, video.shape[1])
        ass, ac, ag, afs, afc, afg = resolve(self.action_modulation, action_time_mod, action.shape[1])
        ts, tc, tg, tfs, tfc, tfg = resolve(self.video_modulation, text_time_mod, context.shape[1])
        attention_result = self.attention(
            modulate(self.video_norm1(context), ts, tc),
            modulate(self.video_norm1(video), vs, vc),
            modulate(self.action_norm1(action), ass, ac),
            text_position_ids=text_position_ids, video_position_ids=video_position_ids,
            action_position_ids=action_position_ids, joint_layout=joint_layout,
            capture_prefix=capture_prefix,
        )
        if capture_prefix:
            attention_result, cache = attention_result
        ta, va, aa = attention_result
        if not action_only:
            context, video = add(context, tg, ta), add(video, vg, va)
        action = add(action, ag, aa)
        # Text shares video-width FFN, with fixed-clean AdaLN. One invocation
        # maintains an unambiguous DMuon/FSDP boundary; no duplicate text FFN.
        if not action_only:
            inputs = torch.cat((
                modulate(self.video_norm2(context), tfs, tfc),
                modulate(self.video_norm2(video), vfs, vfc),
            ), dim=1)
            tf, vf = self.video_ffn(inputs).split((context.shape[1], video.shape[1]), dim=1)
            context, video = add(context, tfg, tf), add(video, vfg, vf)
        action = add(action, afg, self.action_ffn(modulate(self.action_norm2(action), afs, afc)))
        if not action_only:
            context = context.masked_fill(~joint_layout.text_valid[..., None], 0)
        if joint_layout.memory_valid is not None:
            m = joint_layout.memory_valid.shape[1]
            video = torch.cat((
                video[:, :m].masked_fill(~joint_layout.memory_valid[..., None], 0), video[:, m:],
            ), dim=1)
        if capture_prefix:
            return video, action, context, cache
        return video, action, context

    def forward_cached_action(self, action, *, time_mod, positions, cache, key_valid):
        ass, ac, ag, afs, afc, afg = VAPBlock._resolve_modulation_parameters(
            self.action_modulation, time_mod, action.shape[1])
        attended = self.attention.forward_cached_action(
            _modulate(self.action_norm1(action), ass, ac), positions=positions,
            cache=cache, key_valid=key_valid)
        action = action + ag * attended
        return action + afg * self.action_ffn(_modulate(self.action_norm2(action), afs, afc))
