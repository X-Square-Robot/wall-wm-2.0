"""One joint softmax over Text + the original logical IVAVA sequence."""
from copy import deepcopy
import os
import torch
from torch.nn import functional as F
from wall_x.model.vap.runtime.attention import VAPJointAttention, _compiled_flex_attention, _flex_kernel_options
from wall_x.model.vap.runtime.rope import apply_rope_4d

class JointTextIVAVAAttention(VAPJointAttention):
    """Text[B,L,Dv], Video[B,Sv,Dv], Action[B,Sa,Da]; one packed Q/K/V sequence."""
    @classmethod
    def from_existing(cls, base):
        base.__class__ = cls
        for suffix in ("q", "k", "v", "o", "norm_q", "norm_k"):
            setattr(base, f"text_{suffix}", deepcopy(getattr(base, f"video_{suffix}")))
        return base

    def forward(self, text, video, action, *, text_position_ids,
                video_position_ids, action_position_ids, joint_layout, rope_cache=None):
        layout = joint_layout.base
        self._check_inputs(video, action, video_position_ids, action_position_ids, layout)
        if text.shape != (video.shape[0], joint_layout.text_len, self.video_dim):
            raise ValueError("Text must be [B,L,Dvideo] matching joint layout")
        qs, ks, values = [], [], []
        grouped_qkv = os.environ.get("VAP_GROUPED_QKV", "0").strip().lower()
        if grouped_qkv not in {"0", "1", "false", "true", "off", "on"}:
            raise ValueError("VAP_GROUPED_QKV must be 0/1, false/true or off/on")
        fused_linear_qkv = os.environ.get("VAP_FUSED_LINEAR_QKV", "0").strip().lower()
        if fused_linear_qkv not in {"0", "1", "false", "true", "off", "on"}:
            raise ValueError("VAP_FUSED_LINEAR_QKV must be 0/1, false/true or off/on")
        fused_rope = os.environ.get("VAP_FUSED_ROPE", "0").strip().lower()
        if fused_rope not in {"0", "1", "false", "true", "off", "on"}:
            raise ValueError("VAP_FUSED_ROPE must be 0/1, false/true or off/on")
        fused_rope = (
            fused_rope in {"1", "true", "on"}
            and joint_layout.physical
            and rope_cache is None
        )
        for stream, tensor, positions in (
            ("text", text, text_position_ids), ("video", video, video_position_ids),
            ("action", action, action_position_ids),
        ):
            if fused_linear_qkv in {"1", "true", "on"} and tensor.device.type == "cuda":
                projections = [getattr(self, f"{stream}_{part}") for part in ("q", "k", "v")]
                weight = torch.cat([projection.weight for projection in projections], dim=0)
                bias = None
                if any(projection.bias is not None for projection in projections):
                    bias = torch.cat([
                        projection.bias
                        if projection.bias is not None
                        else torch.zeros(
                            projection.weight.shape[0],
                            device=weight.device, dtype=weight.dtype,
                        )
                        for projection in projections
                    ])
                projected = F.linear(tensor, weight, bias)
                q, k, v = projected.split(projected.shape[-1] // 3, dim=-1)
                v = self._heads(v)
                if stream == "action":
                    q = self._heads(self.action_norm_q(q))
                    k = self._heads(self.action_norm_k(k))
                elif stream == "video":
                    q = self._heads(self.video_norm_q(q))
                    k = self._heads(self.video_norm_k(k))
                else:
                    q = self._heads(self.text_norm_q(q))
                    k = self._heads(self.text_norm_k(k))
            elif grouped_qkv in {"1", "true", "on"} and tensor.device.type == "cuda":
                projections = [getattr(self, f"{stream}_{part}") for part in ("q", "k", "v")]
                weights = torch.stack(
                    [projection.weight.transpose(0, 1) for projection in projections]
                )
                flat = tensor.reshape(-1, tensor.shape[-1])
                projected = torch._grouped_mm(
                    flat.unsqueeze(0).expand(3, -1, -1), weights
                )
                if any(projection.bias is not None for projection in projections):
                    biases = [
                        projection.bias
                        if projection.bias is not None
                        else torch.zeros(
                            weights.shape[-1], device=weights.device, dtype=weights.dtype
                        )
                        for projection in projections
                    ]
                    projected = projected + torch.stack(biases).unsqueeze(1)
                if stream == "action":
                    q, k, v = projected
                    q = self._heads(self.action_norm_q(q.unflatten(0, tensor.shape[:2])))
                    k = self._heads(self.action_norm_k(k.unflatten(0, tensor.shape[:2])))
                    v = self._heads(v.unflatten(0, tensor.shape[:2]))
                elif stream == "video":
                    q, k, v = projected
                    q = self._heads(self.video_norm_q(q.unflatten(0, tensor.shape[:2])))
                    k = self._heads(self.video_norm_k(k.unflatten(0, tensor.shape[:2])))
                    v = self._heads(v.unflatten(0, tensor.shape[:2]))
                else:
                    q, k, v = projected
                    q = self._heads(self.text_norm_q(q.unflatten(0, tensor.shape[:2])))
                    k = self._heads(self.text_norm_k(k.unflatten(0, tensor.shape[:2])))
                    v = self._heads(v.unflatten(0, tensor.shape[:2]))
            else:
                q = self._heads(getattr(self, f"{stream}_norm_q")(getattr(self, f"{stream}_q")(tensor)))
                k = self._heads(getattr(self, f"{stream}_norm_k")(getattr(self, f"{stream}_k")(tensor)))
                v = self._heads(getattr(self, f"{stream}_v")(tensor))
            if fused_rope:
                qs.append(q)
                ks.append(k)
                values.append(v)
            else:
                phase_cache = (
                    None if rope_cache is None
                    else rope_cache.for_stream(stream, q, k, positions)
                )
                q, k = apply_rope_4d(
                    q, k, positions, axes_dim=self.rope_axes_dim, phase_cache=phase_cache
                )
                qs.append(q.transpose(1, 2))
                ks.append(k.transpose(1, 2))
                values.append(v.transpose(1, 2))
        def pack(parts):
            return torch.cat((parts[0], layout.pack(parts[1], parts[2])), dim=-2)
        fused_pack = os.environ.get("VAP_FUSED_QKV_PACK", "0").strip().lower()
        if fused_pack not in {"0", "1", "false", "true", "off", "on"}:
            raise ValueError("VAP_FUSED_QKV_PACK must be 0/1, false/true or off/on")
        if fused_rope:
            q = torch.cat(qs, dim=1)
            k = torch.cat(ks, dim=1)
            v = torch.cat(values, dim=1)
            positions = torch.cat(
                (text_position_ids, video_position_ids, action_position_ids), dim=1
            )
            q, k = apply_rope_4d(
                q, k, positions, axes_dim=self.rope_axes_dim, phase_cache=None
            )
            q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        elif joint_layout.physical:
            # Attention is permutation-invariant when the mask uses the same
            # coordinates. Keep physical V/A storage and avoid every Q/K/V
            # permutation and the matching output permutation.
            q, k, v = (torch.cat(parts, dim=-2) for parts in (qs, ks, values))
        elif fused_pack in {"1", "true", "on"}:
            # Q/K/V share the exact same token permutation. Stack them once so
            # layout.pack performs one index_select instead of three, without
            # changing token order, dtype, attention inputs or gradient routes.
            parts = [torch.stack(tensors, dim=0) for tensors in zip(qs, ks, values)]
            packed = torch.cat(
                (parts[0], layout.pack(parts[1], parts[2])), dim=-2
            )
            q, k, v = packed.unbind(dim=0)
        else:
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
        if joint_layout.physical:
            generated = output[:, :, joint_layout.text_len:]
            vo = generated[:, :, :layout.num_video_tokens]
            ao = generated[:, :, layout.num_video_tokens:]
        else:
            vo, ao = layout.unpack(output[:, :, joint_layout.text_len:])
        return tuple(
            getattr(self, f"{stream}_o")(tensor.transpose(1, 2).flatten(2))
            for stream, tensor in (("text", t), ("video", vo), ("action", ao))
        )
