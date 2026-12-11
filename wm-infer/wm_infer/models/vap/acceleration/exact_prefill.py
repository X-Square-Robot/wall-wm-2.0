"""Optional, instance-local RoPE adapter for the joint action prefill.

Optional exact norm fusion preserves the native mean/cast order; no QKV weight,
cross-window KV/phase reuse or training changes. Text/video/action are [B,S,D],
Q/K [B,S,H,d] CUDA BF16, phases
[B,S,d/2]. Only positions are reused across layers within one prefill call.
The original joint causal mask, valid-text mask and sigma semantics remain.
"""
from collections import Counter
from dataclasses import fields
from functools import partial
from threading import Lock, get_ident
import weakref

import torch
from torch.nn import functional as F
from wm_infer.models.vap.base.attention import _compiled_flex_attention, _flex_kernel_options
from wm_infer.models.vap.base.kv_cache import VAPAttentionKVCache
from wm_infer.models.vap.base.layout import ActionStageLayout
from wm_infer.models.vap.base.rope import build_rope_4d_cache
from wm_infer.models.vap.kv_cache import JointActionPrefixCache
from wm_infer.models.vap.acceleration.exact_rope import exact_rope
from wm_infer.models.vap.acceleration.layout_cache import LayoutIndexCache
from wm_infer.models.vap.acceleration.joint_layout import write_joint, unpack_joint
from wm_infer.models.vap.acceleration.pointwise import normalize


class PrefillRoPE:
    def __init__(self, core, *, cache_layout=True, fuse_layout=False):
        if {f.name for f in fields(JointActionPrefixCache)} != {'layers','positions','key_valid','owner'}:
            raise ValueError('Prefill RoPE requires the frozen compact V2 cache contract')
        p=next(core.parameters())
        if core.training or core.state_film is not None or not p.is_cuda or p.dtype!=torch.bfloat16:
            raise ValueError('Prefill RoPE requires CUDA BF16 eval without State-FiLM')
        self._core=weakref.ref(core)
        self._reference=core.forward_action_stage_with_prefix_cache
        self._core_had_override='forward_action_stage_with_prefix_cache' in core.__dict__
        self._attention_refs=[(b.attention,b.attention.forward,'forward' in b.attention.__dict__)
                              for b in core.blocks]
        self._reference_by_id={id(module):reference for module,reference,_ in self._attention_refs}
        self._lock=Lock()
        self._thread=None
        self._active=False
        self.enabled=False
        self._phases={}
        self._graph_phases = None
        self.text_bucket = 512
        self._layouts = LayoutIndexCache() if cache_layout else None
        self.fuse_layout = bool(fuse_layout and cache_layout)
        self.fuse_rms = False
        self.stats=Counter()

    @property
    def core(self):
        core=self._core()
        if core is None:
            raise RuntimeError('Model released')
        return core

    def enable(self):
        if self.enabled:
            return
        if self._active or getattr(self.core,'_prefill_rope_adapter',None) is not None:
            raise RuntimeError('Concurrent or duplicate prefill adapter')
        if self.core.forward_action_stage_with_prefix_cache != self._reference:
            raise RuntimeError('Prefill entry changed after adapter construction')
        for module, reference, _ in self._attention_refs:
            if module.forward != reference:
                raise RuntimeError('Attention entry changed after adapter construction')
        for module, _, _ in self._attention_refs:
            module.forward=partial(self.attention_forward,module)
        self.core.forward_action_stage_with_prefix_cache=self.prefill
        self.core._prefill_rope_adapter=self
        self.enabled=True

    def disable(self):
        if self._active:
            raise RuntimeError('Cannot disable during prefill')
        if not self.enabled:
            return
        for module, reference, had_override in self._attention_refs:
            if had_override:
                module.forward=reference
            else:
                del module.forward
        if self._core_had_override:
            self.core.forward_action_stage_with_prefix_cache=self._reference
        else:
            del self.core.forward_action_stage_with_prefix_cache
        self.core._prefill_rope_adapter=None
        self.enabled=False
        self._phases.clear()
        if self._layouts is not None:
            self._layouts.clear()

    @torch.no_grad()
    def prefill(self,*args,**kwargs):
        if self.core.training:
            raise RuntimeError('Prefill RoPE is inference-only')
        if self._thread not in (None,get_ident()):
            raise RuntimeError('Prefill RoPE must stay on one inference worker')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant prefill is unsupported')
        self._thread=get_ident()
        self._active=True
        self._phases.clear()
        self.stats['prefill_calls']+=1
        try:
            if self.text_bucket < 512:
                valid = kwargs['text_valid_mask']
                if not bool(valid[:, self.text_bucket:].any()):
                    kwargs['text_context'] = kwargs['text_context'][:, :self.text_bucket]
                    kwargs['text_valid_mask'] = valid[:, :self.text_bucket]
            return self._reference(*args,**kwargs)
        finally:
            self._phases.clear()  # Never reuse across observations/instructions/windows.
            self._active=False
            self._lock.release()

    def phase(self,stream,positions,q,axes):
        if self._graph_phases is not None:
            return self._graph_phases[stream]
        if torch.is_inference(positions):
            return build_rope_4d_cache(positions, head_dim=q.shape[-1], axes_dim=axes, dtype=q.dtype)
        key=(stream,tuple(axes),q.dtype,q.device,tuple(q.shape[:2]))
        version=positions._version
        entry=self._phases.get(key)
        if entry is not None and entry[0] is positions and entry[1]==version:
            self.stats['phase_hits']+=1
            return entry[2]
        phase=build_rope_4d_cache(positions,head_dim=q.shape[-1],axes_dim=axes,dtype=q.dtype)
        self._phases[key]=(positions,version,phase)
        self.stats['phase_builds']+=1
        self.stats['peak_phase_entries']=max(self.stats['peak_phase_entries'],len(self._phases))
        return phase

    def attention_forward(self,module,text,video,action,*,text_position_ids,
                          video_position_ids,action_position_ids,joint_layout,capture_prefix=False):
        if not self._active:
            return self._reference_by_id[id(module)](text,video,action,
                text_position_ids=text_position_ids,video_position_ids=video_position_ids,
                action_position_ids=action_position_ids,joint_layout=joint_layout,
                capture_prefix=capture_prefix)
        if get_ident()!=self._thread or module.training or torch.is_grad_enabled():
            raise RuntimeError('Prefill attention adapter requires its request-local inference context')
        if not capture_prefix:
            raise ValueError('This adapter is only for cached action prefill, not general model forward')
        layout=joint_layout.base
        module._check_inputs(video,action,video_position_ids,action_position_ids,layout)
        fused = (self.fuse_layout and type(layout) is ActionStageLayout
                 and text.shape[0] == 1 and text.shape[1] in (64, 128, 256, 512)
                 and module.num_heads == 24 and module.head_dim == 128
                 and layout.num_chunks == 2 and layout.active_action_chunk in (0, 1)
                 and layout.condition_video_tokens == 240
                 and layout.video_tokens_per_chunk == 960 and layout.action_tokens_per_chunk == 32)
        packed_layout = (layout if fused or self._layouts is None
                         else self._layouts.get(layout, video.device))
        if text.shape!=(video.shape[0],joint_layout.text_len,module.video_dim):
            raise ValueError('Text must match the joint prefill layout')
        qs,ks,values=[],[],[]
        packed = None
        for number, (stream,tensor,positions) in enumerate((
                ('text',text,text_position_ids),('video',video,video_position_ids),
                ('action',action,action_position_ids))):
            q = module._heads(normalize(getattr(module, f'{stream}_norm_q'),
                getattr(module, f'{stream}_q')(tensor), fused=self.fuse_rms))
            k = module._heads(normalize(getattr(module, f'{stream}_norm_k'),
                getattr(module, f'{stream}_k')(tensor), fused=self.fuse_rms))
            v=module._heads(getattr(module,f'{stream}_v')(tensor))
            phase=self.phase(stream,positions,q,module.rope_axes_dim)
            if fused:
                if packed is None:
                    shape = (q.shape[0], q.shape[2], joint_layout.text_len + layout.sequence_length, q.shape[3])
                    packed = tuple(torch.empty(shape, device=q.device, dtype=q.dtype) for _ in range(3))
                write_joint(q, k, v, phase.cos, phase.sin, packed, number, joint_layout.text_len, layout)
            else:
                q,k=exact_rope(q,k,phase.cos,phase.sin)
                qs.append(q.transpose(1,2))
                ks.append(k.transpose(1,2))
                values.append(v.transpose(1,2))
        def pack(parts):
            return torch.cat((parts[0],packed_layout.pack(parts[1],parts[2])),dim=-2)
        q,k,v=packed if fused else (pack(qs),pack(ks),pack(values))
        if module.attention_backend=='flex_attention':
            output=_compiled_flex_attention()(
                q,k,v,block_mask=joint_layout.flex_block_mask(q.device),
                score_mod=joint_layout.flex_score_mod,kernel_options=_flex_kernel_options())
        else:
            output=F.scaled_dot_product_attention(q,k,v,
                attn_mask=joint_layout.attention_mask(q.device)[:,None],dropout_p=0.0)
        if fused:
            streams = unpack_joint(output, joint_layout.text_len, layout)
            self.stats['fused_layout_calls'] += 1
        else:
            t=output[:,:,:joint_layout.text_len]
            vo,ao=packed_layout.unpack(output[:,:,joint_layout.text_len:])
            streams = tuple(x.transpose(1,2).flatten(2) for x in (t,vo,ao))
        outputs=tuple(getattr(module,f'{stream}_o')(tensor)
                      for stream,tensor in zip(('text','video','action'), streams))
        active=layout.action_tokens_per_chunk
        cache=VAPAttentionKVCache(k[...,:-active,:].detach(),v[...,:-active,:].detach(),active)
        return outputs,cache

    def metadata(self):
        return dict(enabled=self.enabled,scope='prefill_only',cross_window_reuse=False,
                    phase_entries=len(self._phases),
                    layout_entries=len(self._layouts) if self._layouts is not None else 0,
                    layout_cache=self._layouts is not None,fused_layout=self.fuse_layout,
                    stats=dict(self.stats))
