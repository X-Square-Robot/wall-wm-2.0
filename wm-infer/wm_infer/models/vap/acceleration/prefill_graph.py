"""Capture only the prepared joint block stack, after all value checks/time setup.

All Tensor inputs, phases and text validity are refreshed. Returned hidden
states and per-layer K/V own their storage; no semantic prefix crosses requests.
"""
from wm_infer.models.vap.base.kv_cache import VAPAttentionKVCache
from wm_infer.models.vap.base.rope import RoPE4DPhaseCache, build_rope_4d_cache
from wm_infer.models.vap.layout import JointConditionLayout
from wm_infer.runtime.graphs import GraphCache

from .tensor_graph import weight_signature


class PrefillGraph:
    def __init__(self, core, adapter, *, include_ar=False, batch_copy=True):
        self.core, self.adapter = core, adapter
        self.graphs = GraphCache(max_entries=4, batch_copy=batch_copy)
        self.signature = None
        if getattr(core, '_serving_prefill_blocks', None) is not None:
            raise RuntimeError('Prefill block runner already installed')
        core._serving_prefill_blocks = self.run
        core._serving_prefill_graph_chunks = (0,1) if include_ar else (0,)

    def clear(self):
        self.graphs.clear()
        self.signature = None

    def disable(self):
        self.clear()
        del self.core._serving_prefill_blocks
        del self.core._serving_prefill_graph_chunks

    def run(self, video, action, context, *, video_mod, action_mod, text_mod,
            video_positions, action_positions, text_positions, joint_layout):
        if not self.adapter._active or self.core.training or joint_layout.memory_valid is not None:
            raise ValueError('Prefill Graph requires the validated action-only adapter without memory')
        signature = weight_signature(self.core)
        if signature != self.signature:
            self.graphs.clear(); self.signature = signature
        axes = tuple(self.core.blocks[0].attention.rope_axes_dim)
        if any(tuple(b.attention.rope_axes_dim) != axes for b in self.core.blocks):
            raise ValueError('Prefill Graph requires shared RoPE axes')
        phases = [build_rope_4d_cache(p,head_dim=sum(axes),axes_dim=axes,dtype=video.dtype)
                  for p in (text_positions, video_positions, action_positions)]
        tensors = [video, action, context, video_mod, action_mod, text_mod,
                   video_positions, action_positions, text_positions,
                   joint_layout.text_valid, joint_layout.valid]
        tensors.extend(t for p in phases for t in (p.cos,p.sin))
        base = joint_layout.base
        # Structural masks compile before any CUDA capture.
        joint_layout.flex_block_mask(video.device)
        def factory(x):
            local = JointConditionLayout(base, x[9])
            x[9], x[10] = local.text_valid, local.valid
            local.flex_block_mask(x[0].device)
            static_phases = {name:RoPE4DPhaseCache(x[i],x[i+1],axes)
                             for name,i in (('text',11),('video',13),('action',15))}
            def forward():
                v,a,t = x[:3]
                caches = []
                self.adapter._graph_phases = static_phases
                try:
                    for index, block in enumerate(self.core.blocks):
                        v,a,t,cache = block(v,a,t,video_time_mod=x[3],action_time_mod=x[4],text_time_mod=x[5],
                            video_position_ids=x[6],action_position_ids=x[7],text_position_ids=x[8],
                            joint_layout=local,capture_prefix=True,
                            fuse_pointwise=getattr(self.core,'_serving_prefill_pointwise',False),
                            action_only=(index == len(self.core.blocks) - 1
                                and getattr(self.core,'_serving_prefill_action_only',False)
                                and getattr(self.core,'_serving_skip_video_head',False)))
                        caches.extend((cache.key,cache.value))
                    return (v,a,t,*caches)
                finally:
                    self.adapter._graph_phases = None
            return forward
        result = self.graphs.run(base, factory, tensors)
        caches = [VAPAttentionKVCache(k,v,base.action_tokens_per_chunk)
                  for k,v in zip(result[3::2],result[4::2])]
        return result[0], result[1], result[2], caches

    def metadata(self):
        return self.graphs.metadata()
