"""Explicit inference options; approximate text shapes always require opt-in."""
from collections import OrderedDict
from dataclasses import dataclass, fields
import os

import torch

from .tensor_graph import weight_signature


@dataclass(frozen=True)
class InferenceOptions:
    batch_copy: bool = True
    rms_norm: bool = True
    pointwise: bool = True
    prefill_pointwise: bool = True
    prefill_action_only: bool = True
    vae_channels_last: bool = True
    vae_graph: bool = True
    vae_fuse_io: bool = True
    prefill_graph: bool = True
    prefill_graph_ar: bool = False
    streaming: bool = True
    skip_video_head: bool = True
    schedule_cache: bool = False
    text_cache: bool = False
    clean_time_cache: bool = False
    cudnn_benchmark: bool = False
    text_bucket: int = 512
    allow_approximate_text: bool = False

    def __post_init__(self):
        if self.text_bucket not in (64,128,256,512):
            raise ValueError('Text bucket must be 64/128/256/512')
        if self.text_bucket != 512 and not self.allow_approximate_text:
            raise ValueError('Text bucketing changes BF16 results; set VAP_ALLOW_APPROXIMATE_TEXT=true explicitly')

    @classmethod
    def reference(cls):
        return cls(**{f.name:False for f in fields(cls) if f.type is bool})

    @classmethod
    def from_env(cls):
        values={}
        for f in fields(cls):
            key='VAP_'+f.name.upper()
            raw=os.environ.get(key)
            if raw is None:continue
            if f.type is int:values[f.name]=int(raw);continue
            if raw.lower() not in ('1','true','yes','on','0','false','no','off'):
                raise ValueError(f'{key} must be true/false')
            values[f.name]=raw.lower() in ('1','true','yes','on')
        return cls(**values)


class TensorMemo:
    def __init__(self, module, method, *, by_value=False):
        self.module,self.method,self.by_value=module,method,by_value
        self.original=getattr(module,method);self.own=method in module.__dict__
        self.entries=OrderedDict();setattr(module,method,self.call)

    def call(self, x, *args, **kwargs):
        if torch.is_grad_enabled() or self.module.training:
            raise RuntimeError('Serving memoization requires eval/no_grad')
        tensors=(x,)+tuple(t for t in args if isinstance(t,torch.Tensor))
        if self.by_value:
            identity=(tuple(x.shape),x.dtype,x.device,tuple(x.detach().cpu().reshape(-1).tolist()))
        else:
            identity=tuple((t.data_ptr(),t._version,tuple(t.shape),t.dtype,t.device) for t in tensors)
        key=(weight_signature(self.module),identity,tuple(sorted(kwargs.items())))
        if key not in self.entries:
            if len(self.entries)==4:self.entries.popitem(last=False)
            self.entries[key]=(tensors,self.original(x,*args,**kwargs))
        self.entries.move_to_end(key)
        return self.entries[key][1]

    def clear(self):self.entries.clear()

    def disable(self):
        self.clear()
        if self.own:setattr(self.module,self.method,self.original)
        else:delattr(self.module,self.method)


@dataclass(frozen=True)
class ScheduleKey:
    owner: int
    schedule: tuple
    step: int


class InferenceExtras:
    def __init__(self, runtime, accelerator, options):
        self.options,self.accelerator,self.runtime=options,accelerator,runtime
        self.children=[]
        core=runtime.model.core
        if options.prefill_graph and getattr(core,'_serving_prefill_blocks',None) is not None:
            raise RuntimeError('Prefill block runner already installed')
        self.vae=self.prefill=None
        self.previous_benchmark=torch.backends.cudnn.benchmark
        if options.cudnn_benchmark:torch.backends.cudnn.benchmark=True
        if options.vae_graph or options.vae_fuse_io or options.streaming or options.vae_channels_last:
            from .vae_acceleration import VAEAcceleration
            self.vae=VAEAcceleration(runtime,graph=options.vae_graph,fuse_io=options.vae_fuse_io,
                                     channels_last=options.vae_channels_last, batch_copy=options.batch_copy)
            self.children.append(self.vae)
        if options.prefill_graph:
            from .prefill_graph import PrefillGraph
            self.prefill=PrefillGraph(core,accelerator.prefill_rope,include_ar=options.prefill_graph_ar,
                                     batch_copy=options.batch_copy)
            self.children.append(self.prefill)
        accelerator.prefill_rope.text_bucket=options.text_bucket
        core._serving_skip_video_head=options.skip_video_head
        core._serving_prefill_pointwise=options.prefill_pointwise
        core._serving_prefill_action_only=options.prefill_action_only
        if options.schedule_cache:core._serving_schedule_key=self.schedule_key
        for enabled,module,method,by_value in (
            (options.text_cache,core.text_input_projector,'forward',False),
            (options.clean_time_cache,core.video_time,'embed',True),
            (options.clean_time_cache,core.video_time,'project',False)):
            if enabled:self.children.append(TensorMemo(module,method,by_value=by_value))

    def schedule_key(self, *, steps, shift, train_timesteps, step):
        schedule=(int(steps),float(shift),float(train_timesteps))
        if schedule != self.current_schedule() or not 0 < step < steps:
            raise ValueError('Action schedule changed during sampling')
        return ScheduleKey(id(self),schedule,step)

    def current_schedule(self):
        cfg=self.runtime.model.config.action_flow
        return (int(cfg['inference_steps']),float(cfg['shift']),float(cfg['train_timesteps']))

    def clear(self):
        for child in self.children:child.clear()

    def disable(self):
        for child in reversed(self.children):child.disable()
        core=self.runtime.model.core
        for name in ('_serving_skip_video_head','_serving_schedule_key',
                     '_serving_prefill_pointwise','_serving_prefill_action_only'):
            if name in core.__dict__:delattr(core,name)
        torch.backends.cudnn.benchmark=self.previous_benchmark

    def metadata(self):
        return dict(options={f.name:getattr(self.options,f.name) for f in fields(self.options)},
                    vae=None if self.vae is None else self.vae.metadata(),
                    prefill_graph=None if self.prefill is None else self.prefill.metadata())
