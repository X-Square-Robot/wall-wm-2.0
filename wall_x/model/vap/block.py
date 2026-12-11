"""VAP-only joint block: no legacy text cross-attention or extra self-attn."""
import torch
from torch import nn
from wall_x.model.vap.runtime.block import VAPBlock as RuntimeVAPBlock
from wall_x.model.vap.runtime.block import _modulate
from .joint import JointTextIVAVAAttention

class VAPBlock(nn.Module):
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
                text_position_ids, joint_layout, rope_cache=None):
        resolve = RuntimeVAPBlock._resolve_modulation_parameters
        vs, vc, vg, vfs, vfc, vfg = resolve(self.video_modulation, video_time_mod, video.shape[1])
        ass, ac, ag, afs, afc, afg = resolve(self.action_modulation, action_time_mod, action.shape[1])
        ts, tc, tg, tfs, tfc, tfg = resolve(self.video_modulation, text_time_mod, context.shape[1])
        ta, va, aa = self.attention(
            _modulate(self.video_norm1(context), ts, tc),
            _modulate(self.video_norm1(video), vs, vc),
            _modulate(self.action_norm1(action), ass, ac),
            text_position_ids=text_position_ids, video_position_ids=video_position_ids,
            action_position_ids=action_position_ids, joint_layout=joint_layout,
            rope_cache=rope_cache,
        )
        context, video, action = context + tg * ta, video + vg * va, action + ag * aa
        # Text shares video-width FFN, with fixed-clean AdaLN. One invocation
        # maintains an unambiguous DMuon/FSDP boundary; no duplicate text FFN.
        inputs = torch.cat((
            _modulate(self.video_norm2(context), tfs, tfc),
            _modulate(self.video_norm2(video), vfs, vfc),
        ), dim=1)
        tf, vf = self.video_ffn(inputs).split((context.shape[1], video.shape[1]), dim=1)
        context, video = context + tfg * tf, video + vfg * vf
        action = action + afg * self.action_ffn(_modulate(self.action_norm2(action), afs, afc))
        context = context.masked_fill(~joint_layout.text_valid[..., None], 0)
        if joint_layout.memory_valid is not None:
            m = joint_layout.memory_valid.shape[1]
            video = torch.cat((
                video[:, :m].masked_fill(~joint_layout.memory_valid[..., None], 0), video[:, m:],
            ), dim=1)
        return video, action, context
