"""CUDA Graph for the deployed compact VAP decoder, NOT the newer core.

Mode graph captures reference decode blocks. Mode exact additionally caches
RoPE phases, fuses only exact BF16 rotations and caches time embeddings by their
actual values. Optional norm fusion preserves native mean/cast order; GEMMs stay
unchanged. Time embedding runs outside capture
(its scalar CPU->CUDA creation is not capture-safe). The graph
owns storage, never semantic history: every new prefix refreshes KV, positions
and Qwen validity. Prefill, RNG, flow updates, VAE, physical conversion and the
robot protocol stay outside capture. CUDA BF16, eval/no_grad, one worker only.
"""
from collections import OrderedDict, Counter
from dataclasses import fields, replace
from threading import Lock, get_ident
import weakref
import math

import torch

from wm_infer.runtime.tensors import refresh


class _Bucket:
    def __init__(self, owner, action, pair, source):
        from wm_infer.models.vap.base.kv_cache import VAPAttentionKVCache

        self.action = action.clone()
        self.pair = tuple(t.clone() for t in pair)
        self.cache = replace(
            source,
            layers=tuple(VAPAttentionKVCache(c.key.clone(), c.value.clone(), c.active_capacity)
                         for c in source.layers),
            positions=source.positions.clone(), key_valid=source.key_valid.clone(),
        )
        self.source = source
        self.phase = owner.make_phase(source.positions, action.dtype) if owner.mode == 'exact' else None
        self.graph = torch.cuda.CUDAGraph()
        options = self.kernel_options = owner.decode_options(action, source)

        def forward():
            core = owner.core
            # Identical compact decode operations/shapes. Only time preparation
            # moved outside capture; no module/global monkey-patching.
            action = core.action_identity(core.action_encoder(self.action))
            time, mod = self.pair
            for block, cache in zip(core.blocks, self.cache.layers):
                if owner.mode == 'exact':
                    action = owner.exact_forward_block(
                        block, action, time_mod=mod, cache=cache,
                        key_valid=self.cache.key_valid, phase=self.phase,
                        kernel_options=options, fuse_pointwise=owner.fuse_pointwise and action.shape[0] == 1,
                        fuse_rms=owner.fuse_rms)
                else:
                    action = block.forward_cached_action(
                        action, time_mod=mod, positions=self.cache.positions,
                        cache=cache, key_valid=self.cache.key_valid)
            return core.action_head(action, time)

        # Compile FlexAttention outside capture on a private side stream.
        stream = torch.cuda.Stream(device=action.device)
        stream.wait_stream(torch.cuda.current_stream(action.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.output = forward()
        torch.cuda.current_stream(action.device).wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = forward()
        owner.stats['captures'] += 1

    def run(self, owner, action, pair, source):
        if self.source is not source:
            destination = [(layer.key, layer.value) for layer in self.cache.layers]
            inputs = [(layer.key, layer.value) for layer in source.layers]
            destination.append((self.cache.positions, self.cache.key_valid))
            inputs.append((source.positions, source.key_valid))
            # Refresh storage in place: captured attention retains these tensors.
            refresh(destination, inputs, batched=owner.batch_copy)
            if self.phase is not None:
                fresh = owner.make_phase(source.positions, action.dtype)
                refresh((self.phase.cos, self.phase.sin), (fresh.cos, fresh.sin),
                        batched=owner.batch_copy)
            self.source = source
            owner.stats['prefix_refreshes'] += 1
        refresh((self.action, self.pair), (action, pair), batched=owner.batch_copy)
        self.graph.replay()
        owner.stats['replays'] += 1
        return self.output.clone()  # no alias into the next request's output


class LegacyActionGraph:
    """Instance-local wrapper; disable() restores the original method exactly.

The old JointActionPrefixCache has four fields. New full-layout cache formats
must use their own accelerator, not silently fall back to compact attention.
Weights cannot be mutated through .data while enabled. Call clear() explicitly
after any out-of-band weight change; load_state_dict invalidates automatically.
"""
    def __init__(self, core, *, max_graphs=2, mode='graph', max_time_entries=128,
                 tune_attention=True, cache_layout=True, fuse_layout=True, fuse_pointwise=False,
                 fuse_rms=False, batch_copy=False):
        from wm_infer.models.vap.kv_cache import JointActionPrefixCache

        if {f.name for f in fields(JointActionPrefixCache)} != {
                'layers', 'positions', 'key_valid', 'owner'}:
            raise ValueError('Legacy graph requires the deployed compact VAP cache format')
        parameter = next(core.parameters())
        if core.training or core.state_film is not None:
            raise ValueError('Legacy graph requires eval and no State-FiLM')
        if not parameter.is_cuda or parameter.dtype != torch.bfloat16:
            raise ValueError('Legacy graph requires CUDA BF16')
        if max_graphs < 1 or getattr(core, '_legacy_action_graph', None) is not None:
            raise ValueError('Invalid graph capacity or accelerator already installed')
        if mode not in ('graph', 'exact') or max_time_entries < 1:
            raise ValueError('Invalid acceleration mode or time-cache capacity')
        self.mode, self.max_time_entries = mode, max_time_entries
        # This precision-preserving tile was validated on the reference
        # stack. Other software/hardware combinations retain the reference tile.
        import triton
        validated_stack = bool(
            torch.cuda.get_device_capability(parameter.device) == (8, 0)
            and torch.__version__.split('+')[0] == '2.12.1'
            and torch.version.cuda == '13.0'
            and triton.__version__ == '3.7.1'
        )
        self.tune_attention = bool(tune_attention and mode == 'exact' and validated_stack)
        self.fuse_pointwise = bool(fuse_pointwise and mode == 'exact' and validated_stack)
        self.fuse_rms = bool(fuse_rms and mode == 'exact' and validated_stack)
        self.batch_copy = bool(batch_copy and mode == 'exact' and validated_stack)
        self.extras = None
        self.time_pairs = OrderedDict()
        self.prefill_rope = None
        if mode == 'exact':
            from .exact_decode import forward_block
            from .exact_prefill import PrefillRoPE
            self.exact_forward_block = forward_block
            self.prefill_rope = PrefillRoPE(core, cache_layout=cache_layout,
                                           fuse_layout=fuse_layout and validated_stack)
            self.prefill_rope.fuse_rms = self.fuse_rms
            self.prefill_rope.enable()
        self._core = weakref.ref(core)
        self.reference = core.forward_active_action_with_prefix_cache
        self._had_override = 'forward_active_action_with_prefix_cache' in core.__dict__
        self.max_graphs = max_graphs
        self.graphs, self.stats = OrderedDict(), Counter()
        self._lock, self._thread = Lock(), None
        self._source = self._signature = None
        self._hook = core.register_load_state_dict_post_hook(lambda *_: self.clear())
        core.forward_active_action_with_prefix_cache = self.decode
        core._legacy_action_graph = self

    @property
    def core(self):
        core = self._core()
        if core is None:
            raise RuntimeError('Model released')
        return core

    def clear(self):
        if self._lock.locked():
            raise RuntimeError('Cannot invalidate during graph replay')
        self.graphs.clear()
        self.time_pairs.clear()
        self._source = self._signature = None
        if self.extras is not None:self.extras.clear()
        self.stats['invalidations'] += 1

    def disable(self):
        self.clear()
        if self.extras is not None:self.extras.disable()
        if self.prefill_rope is not None:
            self.prefill_rope.disable()
        self._hook.remove()
        if self._had_override:
            self.core.forward_active_action_with_prefix_cache = self.reference
        else:
            del self.core.forward_active_action_with_prefix_cache
        self.core._legacy_action_graph = None

    def metadata(self):
        return dict(mode=self.mode, implementation='legacy_compact_exact_decode',
                    prefill=(self.prefill_rope.metadata() if self.prefill_rope else None),
                    graphs=len(self.graphs), stats=dict(self.stats),
                    components=dict(kv_cache=True, cuda_graph=True,
                                    rope_cache_fused=self.mode == 'exact',
                                    time_cache=self.mode == 'exact',
                                    tuned_attention=self.tune_attention,
                                    rms_norm=self.fuse_rms, batch_copy=self.batch_copy),
                    time_entries=len(self.time_pairs),
                    extras=None if self.extras is None else self.extras.metadata(),
                    decode_kernel_options=[bucket.kernel_options for bucket in self.graphs.values()],
                    prefix_rebuilt_each_window=True)

    def decode_options(self, action, source):
        """Tune action-only decode; never change prefill or the KV reduction tile."""
        from wm_infer.models.vap.base.attention import _flex_kernel_options
        options = _flex_kernel_options()
        prefix = source.layers[0]
        # Public key is prefix-only; update_active() appends the reserved tail.
        kv_length = prefix.key.shape[-2] + prefix.active_capacity
        if (self.tune_attention and options == {'BLOCK_M': 64, 'BLOCK_N': 64, 'num_stages': 1}
                and self.core.action_dim == 1024 and self.core.video_dim == 3072
                and tuple(action.shape[:2]) == (1, 32)
                and prefix.active_capacity == 32
                and tuple(prefix.key.shape[:2]) == (1, 24) and prefix.key.shape[-1] == 128
                and (kv_length in (784, 1776) or
                     (getattr(self,'extras',None) is not None and self.extras.options.text_bucket != 512))
                and tuple(source.key_valid.shape) == (1, kv_length)):
            return dict(options, BLOCK_M=8)
        return options

    def make_phase(self, positions, dtype):
        from wm_infer.models.vap.base.rope import build_rope_4d_cache
        axes = tuple(self.core.blocks[0].attention.rope_axes_dim)
        if any(tuple(block.attention.rope_axes_dim) != axes for block in self.core.blocks):
            raise ValueError('Exact serving requires shared 4D RoPE axes')
        return build_rope_4d_cache(positions, head_dim=sum(axes), axes_dim=axes, dtype=dtype)

    def time_pair(self, timestep, dtype, schedule_key=None):
        # Full values, not ordinal/shape alone: changing sigma or the sampling
        # schedule cannot silently hit stale entries. D2H cost is intentional.
        key = None
        if schedule_key is not None:
            from .options import ScheduleKey
            if (self.extras is None or not isinstance(schedule_key,ScheduleKey)
                    or schedule_key.owner != id(self.extras)
                    or schedule_key.schedule != self.extras.current_schedule()):
                raise ValueError('Invalid or stale schedule key')
            key=(schedule_key,tuple(timestep.shape),timestep.dtype,timestep.device,dtype)
            if key in self.time_pairs:
                self.time_pairs.move_to_end(key);self.stats['time_hits']+=1
                return self.time_pairs[key]
        if self.mode == 'exact':
            values = tuple(timestep.detach().cpu().reshape(-1).tolist())
            if not all(math.isfinite(value) for value in values):
                raise ValueError('Non-finite action timestep')
            if key is None:key = (tuple(timestep.shape), timestep.dtype, timestep.device, dtype, values)
            pair = self.time_pairs.get(key)
            if pair is not None:
                self.time_pairs.move_to_end(key)
                self.stats['time_hits'] += 1
                return pair
        time = self.core.action_time.embed(timestep, dtype=dtype)
        pair = (time, self.core.action_time.project(time, dtype=dtype))
        if key is not None:
            self.time_pairs[key] = pair
            self.stats['time_misses'] += 1
            if len(self.time_pairs) > self.max_time_entries:
                self.time_pairs.popitem(last=False)
                self.stats['time_evictions'] += 1
        return pair

    @torch.no_grad()
    def decode(self, action, *, action_timestep, prefix_cache, state_condition=None, schedule_key=None):
        from wm_infer.models.vap.kv_cache import JointActionPrefixCache

        core, source, timestep = self.core, prefix_cache, action_timestep
        if core.training or state_condition is not None or core.state_film is not None:
            raise ValueError('Legacy graph is inference-only without State-FiLM')
        if not isinstance(source, JointActionPrefixCache) or source.owner != id(core):
            raise ValueError('Prefix belongs to a different model or format')
        if (not action.is_cuda or action.dtype != torch.bfloat16
                or action.ndim != 3 or action.shape[-1] != core.action_input_dim
                or action.shape[:2] != source.positions.shape[:2]
                or len(source.layers) != len(core.blocks)
                or timestep.shape not in (action.shape[:1], action.shape[:2])
                or timestep.device != action.device):
            raise ValueError('Invalid CUDA BF16 action/timestep/prefix contract')
        if self._thread not in (None, get_ident()):
            raise RuntimeError('Graph replay must remain on one inference worker')
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('Concurrent/reentrant graph replay is unsupported')
        self._thread = get_ident()
        try:
            if self._source is not source:
                signature = tuple((p.data_ptr(), p._version, p.dtype, p.device)
                                  for p in core.parameters())
                if self._signature != signature:
                    if self._signature is not None and self.extras is not None:self.extras.clear()
                    self.graphs.clear()
                    self.time_pairs.clear()
                    self._signature = signature
                self._source = source
            key = (tuple(action.shape), action.dtype, action.device,
                   tuple(timestep.shape), timestep.dtype,
                   tuple(source.positions.shape), source.positions.dtype,
                   tuple(source.key_valid.shape), source.key_valid.dtype,
                   tuple((tuple(c.key.shape), c.key.dtype, c.active_capacity)
                         for c in source.layers))
            pair = self.time_pair(timestep, action.dtype, schedule_key)
            bucket = self.graphs.get(key)
            if bucket is None:
                if len(self.graphs) >= self.max_graphs:
                    self.graphs.popitem(last=False)
                    self.stats['evictions'] += 1
                bucket = _Bucket(self, action, pair, source)
                self.graphs[key] = bucket
            self.graphs.move_to_end(key)
            return bucket.run(self, action, pair, source)
        finally:
            self._lock.release()


def enable_inference_graph(runtime, mode, *, tune_attention=True, cache_layout=True, fuse_layout=True, options=None):
    if mode == 'off':
        return None
    if mode not in ('graph', 'exact') or not runtime.use_kv_cache:
        raise ValueError('Graph acceleration requires mode=graph/exact and prefix KV cache')
    from .options import InferenceOptions, InferenceExtras
    options = InferenceOptions.from_env() if options is None else options
    if mode != 'exact' or not cache_layout:options=InferenceOptions.reference()
    accelerator = LegacyActionGraph(runtime.model.core, mode=mode,
        tune_attention=tune_attention, cache_layout=cache_layout, fuse_layout=fuse_layout,
        fuse_pointwise=options.pointwise, fuse_rms=options.rms_norm, batch_copy=options.batch_copy)
    if mode == 'exact' and accelerator.tune_attention:
        try:accelerator.extras=InferenceExtras(runtime,accelerator,options)
        except BaseException:
            accelerator.disable()
            raise
    return accelerator
