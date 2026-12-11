"""Optional single-device inference acceleration; no checkpoint or training state.

Caches contain only deterministic conditioning. CUDA graphs capture the existing
block math, with tensor inputs copied on every replay and owned output snapshots.
Explicit backend switches retain a PyTorch/SDPA numerical reference.
"""
from collections import OrderedDict
from dataclasses import replace
from functools import partial, wraps
from types import SimpleNamespace

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from wm_infer.ops.norm import use_rmsnorm
from wm_infer.runtime.graphs import GraphCache

from . import pointwise
from .inference_attention import SDPAAttention, make_attention, video_mask_rule


def _with_rmsnorm_backend(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        with use_rmsnorm(self.ops.rmsnorm if self.ops else None):
            return function(self, *args, **kwargs)
    return call


def cached(cache, key, inputs, factory):
    return factory() if cache is None else cache.get(key, inputs, factory)


class ConditioningCache:
    """Bounded cache keyed by live tensor storage, layout and mutation version."""

    def __init__(self, max_entries=128):
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key, inputs, factory):
        # Inference tensors have no mutation counter. Never treat their pointer
        # as proof that their contents are unchanged.
        if any(t.is_inference() for t in inputs):
            return factory()
        signatures = tuple((t.data_ptr(), t._version, tuple(t.shape),
                            tuple(t.stride()), t.dtype, t.device) for t in inputs)
        key = (key, signatures)
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][1]
        self.misses += 1
        value = factory()
        # Retain inputs so a recycled allocation cannot produce a false hit.
        self.entries[key] = (inputs, value)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
        return value

    def clear(self):
        self.entries.clear()


def _clone(value):
    leaves, spec = tree_flatten(value)
    tensors = [x for x in leaves if isinstance(x, torch.Tensor)]
    if (torch.is_grad_enabled() or len(tensors) < 2
            or any(not x.is_cuda or x.layout != torch.strided for x in tensors)):
        return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, value)
    copies = [torch.empty_like(x, memory_format=torch.preserve_format) for x in tensors]
    torch._foreach_copy_(copies, tensors)
    copies = iter(copies)
    return tree_unflatten([next(copies) if isinstance(x, torch.Tensor) else x
                           for x in leaves], spec)


def _copy_tensors(destinations, sources):
    compatible = (len(destinations) > 1 and all(
        d.is_cuda and s.is_cuda and d.device == s.device and d.dtype == s.dtype
        and d.layout == s.layout == torch.strided for d, s in zip(destinations, sources)))
    if compatible:
        storage = {x.untyped_storage().data_ptr() for x in destinations}
        # Preserve sequential copy semantics when external inputs alias graph buffers.
        if all(x.untyped_storage().data_ptr() not in storage for x in sources):
            torch._foreach_copy_(destinations, sources)
            return
    for destination, source in zip(destinations, sources):
        destination.copy_(source)


def _weights_signature(models):
    tensors = [t for model in models for t in (*model.parameters(), *model.buffers())]
    return tuple((id(t), t._version, t.data_ptr(), t.dtype, t.device) for t in tensors)


class CudaGraphs:
    """Capture and replay in inference mode to share CUDA Graph RNG state."""

    def __init__(self, max_entries=4):
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.captures = 0
        self.replays = 0
        self.input_copies = 0
        self.input_copy_skips = 0

    @torch.inference_mode()
    def run(self, key, function, inputs, *, reuse_inputs=(), capture_priority=None):
        leaves, spec = tree_flatten(inputs)
        reusable = [index in reuse_inputs
                    for index, value in enumerate(inputs)
                    for _ in tree_flatten(value)[0]]
        signature = tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device)
                          if isinstance(x, torch.Tensor) else x for x in leaves)
        first = next((x for x in leaves if isinstance(x, torch.Tensor)), None)
        if first is None or not first.is_cuda:
            raise ValueError("CUDA graph inputs must be CUDA tensors")
        current = torch.cuda.current_stream(first.device)
        priority = current.priority if capture_priority is None else capture_priority
        key = (key, spec, signature, tuple(reuse_inputs), priority)
        entry = self.entries.get(key)
        if entry is None:
            tensors = [x for x in leaves if isinstance(x, torch.Tensor)]
            if not tensors or any(x.device.type != "cuda" for x in tensors):
                raise ValueError("CUDA graph inputs must be CUDA tensors")
            if any(x.device != tensors[0].device for x in tensors):
                raise ValueError("CUDA graph inputs must share one device")
            static = _clone(inputs)
            # PyTorch instantiates with UseNodePriority: replay-stream priority
            # cannot override the priorities recorded during capture.
            stream = torch.cuda.Stream(device=tensors[0].device, priority=priority)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                reference = _clone(function(*static))
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = function(*static)
            graph.replay()
            current.synchronize()
            expected, expected_spec = tree_flatten(reference)
            actual, actual_spec = tree_flatten(output)
            if expected_spec != actual_spec or not all(
                torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
                for a, b in zip(expected, actual)
            ):
                graph.reset()
                raise RuntimeError("MoT CUDA graph failed exact eager/replay parity")
            # Strong references prevent allocator reuse from matching an old
            # source. Version counters also detect writes through tensor views.
            versions = [self._version(value) if reuse else None
                        for value, reuse in zip(leaves, reusable)]
            previous = [value if reuse else None for value, reuse in zip(leaves, reusable)]
            entry = (graph, static, output, previous, versions)
            self.entries[key] = entry
            self.captures += 1
            while len(self.entries) > self.max_entries:
                _, old = self.entries.popitem(last=False)
                old[0].reset()
        else:
            graph, static, output, previous, versions = entry
            self.entries.move_to_end(key)
            destinations, _ = tree_flatten(static)
            copy_destinations, copy_sources = [], []
            for index, (destination, source) in enumerate(zip(destinations, leaves)):
                if isinstance(source, torch.Tensor):
                    version = self._version(source) if reusable[index] else None
                    if (reusable[index] and version is not None
                            and versions[index] == version
                            and self._same_view(previous[index], source)):
                        self.input_copy_skips += 1
                        continue
                    copy_destinations.append(destination)
                    copy_sources.append(source)
                    self.input_copies += 1
                    if reusable[index]:
                        previous[index], versions[index] = source, version
            _copy_tensors(copy_destinations, copy_sources)
            graph.replay()
        self.replays += 1
        return _clone(entry[2])

    @staticmethod
    def _same_view(previous, source):
        if previous is source:
            return True
        if previous is None:
            return False
        previous_root = previous._base if previous._base is not None else previous
        source_root = source._base if source._base is not None else source
        # True views share their root's mutation counter. Merely sharing an
        # address or StorageImpl is insufficient for independently wrapped data.
        return previous_root is source_root and previous.data_ptr() == source.data_ptr()

    @staticmethod
    def _version(value):
        if not isinstance(value, torch.Tensor):
            return None
        if value.is_inference():
            return None
        try:
            return value._version
        except RuntimeError:
            # Inference tensors cannot prove that their contents are unchanged.
            return None

    def clear(self):
        for graph, *_ in self.entries.values():
            graph.reset()
        self.entries.clear()


class FusedPointwise:
    """Fuse residual kernels without replacing the normalization reduction."""

    def __init__(self):
        options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
        for name in ("gated_residual", "residual"):
            original = getattr(pointwise, name).__wrapped__
            setattr(self, name, torch.compile(original, fullgraph=True,
                                              dynamic=True, options=options))

    def modulated_norm(self, x, norm, shift, scale):
        # Inductor's LayerNorm reduction changed the real checkpoint's BF16
        # outputs. Keep the original normalization and modulation together.
        return pointwise.modulated_norm(x, norm, shift, scale)


class MotInferenceRuntime:
    """Owned by the engine and shared by its sequential policy sessions.

    Weights are checked once per policy call. A reload/move invalidates packed
    projections, conditioning and captured graphs together. Episode reset does
    not discard these artifacts; observation/history state remains in the policy.
    FA4 uses checked visibility rules for video/history masks. RMSNorm
    retains the native PyTorch reduction.
    """

    @classmethod
    def for_model(cls, dit, action_tower):
        """Enable supported CUDA inference by default; retain other model paths."""
        if (not action_tower.uses_content_memory
                or next(dit.parameters()).device.type != "cuda"):
            return None
        return cls(dit, action_tower)

    def __init__(self, dit, action_tower, *, cache=True, cuda_graph=True,
                 fuse_qkv=True, compile_pointwise=True, fuse_attention_inputs=True,
                 fast_patchify=True, vae_cuda_graph=True, cache_rope_anchor=True,
                 flash_attention4=True, flash_attention4_video=None, fuse_ops=True,
                 prepack_memory=True):
        if flash_attention4_video is None:
            flash_attention4_video = flash_attention4
        options = dict(cache=cache, cuda_graph=cuda_graph, fuse_qkv=fuse_qkv,
                       compile_pointwise=compile_pointwise,
                       fuse_attention_inputs=fuse_attention_inputs,
                       fast_patchify=fast_patchify, vae_cuda_graph=vae_cuda_graph,
                       cache_rope_anchor=cache_rope_anchor,
                       flash_attention4=flash_attention4, flash_attention4_video=flash_attention4_video,
                       fuse_ops=fuse_ops, prepack_memory=prepack_memory)
        if any(type(value) is not bool for value in options.values()):
            raise TypeError("MoT inference optimization switches must be bool")
        self.attention = make_attention(flash_attention4, next(dit.parameters()).device)
        self.video_attention = self.attention if flash_attention4_video else SDPAAttention()
        self.models = (dit, action_tower)
        self.options = options
        self.cache = ConditioningCache() if cache else None
        self.anchor_cache = ConditioningCache(max_entries=8) if cache_rope_anchor else None
        # Valid-history bounds distinguish rule-based video graphs.
        self.graphs = CudaGraphs(max_entries=12) if cuda_graph else None
        self.memory_prefix_cache = (ConditioningCache(max_entries=128)
            if cache and cuda_graph and fuse_attention_inputs and prepack_memory else None)
        self.vae_graphs = GraphCache(max_entries=8) if vae_cuda_graph else None
        self._vae_signature = self._vae_scale = None
        self.pointwise = FusedPointwise() if compile_pointwise else pointwise
        self.ops = None
        if fuse_ops and next(dit.parameters()).device.type == "cuda":
            from .inference_ops import InferenceOps

            self.ops = InferenceOps(next(dit.parameters()).device)
            self.pointwise = SimpleNamespace(
                gated_residual=self.pointwise.gated_residual, residual=self.pointwise.residual,
                modulated_norm=self.ops.modulated_norm)
        self.pack_attention = None
        if fuse_attention_inputs:
            from .content_memory import pack_content_memory_inputs

            self.pack_attention = torch.compile(
                pack_content_memory_inputs, fullgraph=True, dynamic=False,
                options={"triton.cudagraphs": False})
        self.projections = {}
        self.prompts = OrderedDict()
        self.schedules = {}
        self._signature = None
        self.fast_patchify_calls = 0

    def begin_call(self):
        parameters = tuple(p for model in self.models for p in model.parameters())
        if any(model.training for model in self.models) or (
            torch.is_grad_enabled() and any(p.requires_grad for p in parameters)
        ):
            raise ValueError("MoT optimizations require eval mode and disabled gradients")
        signature = _weights_signature(self.models)
        if signature != self._signature:
            self.clear()
            self._signature = signature

    def clear(self):
        if self.cache is not None:
            self.cache.clear()
        if self.anchor_cache is not None:
            self.anchor_cache.clear()
        if self.memory_prefix_cache is not None:
            self.memory_prefix_cache.clear()
        if self.graphs is not None:
            self.graphs.clear()
        if self.vae_graphs is not None:
            self.vae_graphs.clear()
        self._vae_signature = self._vae_scale = None
        self.projections.clear()
        self.prompts.clear()
        self.schedules.clear()

    def patchify(self, dit, pixels):
        """Replace ATen's BF16 NCDHW slow convolution with its equivalent GEMM."""
        layer = dit.patch_embedding
        pixels = pixels.to(device=layer.weight.device, dtype=layer.weight.dtype)
        if not (
            self.options["fast_patchify"] and pixels.device.type == "cuda"
            and pixels.dtype == torch.bfloat16 and pixels.is_contiguous()
            and tuple(pixels.shape) == (1, 48, 17, 24, 20)
            and tuple(layer.weight.shape) == (3072, 48, 1, 2, 2)
            and layer.stride == (1, 2, 2) and layer.padding == (0, 0, 0)
            and layer.dilation == (1, 1, 1) and layer.groups == 1
            and layer.bias is not None
            and torch.__version__ == "2.9.1+cu130"
            and torch.backends.cudnn.version() == 91300
            and not torch.backends.cudnn.benchmark
            and torch._C._select_conv_backend(
                pixels, layer.weight, layer.bias, layer.stride, layer.padding,
                layer.dilation, False, layer.output_padding, layer.groups,
            ) == torch._C._ConvBackend.SlowDilated3d
        ):
            return dit.patchify(pixels, None)
        # Channels-last history takes a different cuDNN reduction and must keep
        # the original convolution. NCDHW's native path fills 3072 bias slices
        # separately before this same matrix multiplication. Newer cuDNN/Torch
        # versions can choose a different reduction; retain their native path.
        batch, channels, frames, height, width = pixels.shape
        columns = pixels.unfold(3, 2, 2).unfold(4, 2, 2).permute(0, 1, 5, 6, 2, 3, 4).reshape(
            batch, channels * 4, frames * (height // 2) * (width // 2))
        output = torch.addmm(layer.bias[:, None], layer.weight.flatten(1), columns[0])
        self.fast_patchify_calls += 1
        return output.reshape(batch, layer.out_channels, frames, height // 2, width // 2)

    @_with_rmsnorm_backend
    def encode_video(self, vae, pixels, device):
        from ..modeling.wan_vae import WanVideoVAE38

        if self.vae_graphs is None or not isinstance(vae, WanVideoVAE38):
            return vae.encode(pixels, device=device)
        pixels = pixels.to(device)
        if pixels.device.type != "cuda":
            return vae.encode(pixels, device=device)
        if vae.training or (torch.is_grad_enabled() and any(p.requires_grad for p in vae.parameters())):
            raise ValueError("VAE CUDA graphs require eval mode and disabled gradients")
        signature = (vae, _weights_signature((vae,)),
                     tuple((s.data_ptr(), s._version, s.dtype, s.device) for s in vae.scale),
                     pixels.device)
        if signature != self._vae_signature:
            self.vae_graphs.clear()
            # Preserve source precision; model.encode casts to the actual latent
            # dtype. No CPU transfers or shared-module mutation during capture.
            self._vae_scale = [s.to(pixels.device) for s in vae.scale]
            self._vae_signature = signature
        with torch.inference_mode():
            return self.vae_graphs.run(
                ("vae", id(vae)),
                lambda static: lambda: vae.single_encode(static, device, scale=self._vae_scale), pixels,
                capture_priority=0)

    def projection(self, block):
        if not self.options["fuse_qkv"]:
            return None
        if block not in self.projections:
            layers = (block.self_attn.q, block.self_attn.k, block.self_attn.v)
            if (len({layer.out_features for layer in layers}) != 1
                    or len({layer.bias is None for layer in layers}) != 1):
                raise ValueError("Packed QKV requires equal projection widths and matching biases")
            weight = torch.cat([layer.weight for layer in layers])
            bias = (torch.cat([layer.bias for layer in layers])
                    if layers[0].bias is not None else None)
            self.projections[block] = (weight, bias)
        return self.projections[block]

    @_with_rmsnorm_backend
    def video(self, dit, x, t, context, grid):
        from .forward import _run_video_block

        mask_rule = None
        if self.video_attention.name == "fa4" and x.shape[0] == 1:
            mask = context.self_attention_mask
            mode = "history" if mask is not None else context.video_attention_mask_mode
            if mask is None:
                mask = context.history_attention_mask
            if mask is not None:
                mask_rule = cached(self.cache, ("video_mask", mode, context.tokens_per_frame),
                                   (mask,), lambda: video_mask_rule(
                                       mask, tokens_per_frame=context.tokens_per_frame, mode=mode))
        attention_fn = (partial(self.video_attention, mask_rule=mask_rule)
                        if mask_rule is not None else self.video_attention)
        names = ("freqs", "context", "t_mod", "history_kv",
                 "history_attention_mask", "self_attention_mask")
        values = tuple(getattr(context, name) for name in names)
        metadata = replace(context, **dict.fromkeys(names))
        projections = tuple(self.projection(block) for block in dit.blocks)
        cross_kv = None
        if self.cache is not None:
            def project(block):
                attention = block.cross_attn
                return attention.norm_k(attention.k(context.context)), attention.v(context.context)
            cross_kv = tuple(cached(self.cache, (block, "text_kv"), (context.context,),
                                    lambda block=block: project(block)) for block in dit.blocks)

        def core(x, t, values, cross_kv):
            ctx = replace(metadata, **dict(zip(names, values)))
            rope_fn = self.ops.rope_for(ctx.freqs) if self.ops else None
            layers = []
            for i, block in enumerate(dit.blocks):
                x, k, v = _run_video_block(
                    block, x, ctx, i, projection=projections[i],
                    context_kv=None if cross_kv is None else cross_kv[i], ops=self.pointwise,
                    attention_fn=attention_fn, rope_fn=rope_fn)
                layers.append((k, v))
            output = None if grid is None else dit.unpatchify(dit.head(x, t), grid)
            return output, tuple(layers)

        key = ("video", id(dit), grid, metadata.num_frames, metadata.tokens_per_frame, metadata.img_seq_len,
               metadata.video_attention_mask_mode, metadata.export_content_keys, mask_rule)
        inputs = (x, t, values, cross_kv)
        return core(*inputs) if self.graphs is None else self.graphs.run(
            key, core, inputs, reuse_inputs=(2, 3))

    @_with_rmsnorm_backend
    def action(self, tower, x, context, video_kv, tokens_per_frame, pre_state):
        from .forward import _run_action_block, _select_action_video_kv_window

        if (context.obs_tokens is not None or context.proprio_context is not None
                or not tower.uses_content_memory):
            raise ValueError("Optimized MoT actions require base content-memory conditioning")
        names = ("freqs", "context", "t_mod", "attention_mask")
        values = tuple(getattr(context, name) for name in names)
        history = tuple(context.history_memory.layers)
        metadata = replace(context, **dict.fromkeys((*names, "history_memory")))
        projections = tuple(self.projection(block) for block in tower.blocks)
        pre_meta = dict(pre_state["meta"])
        # Inspect the actual mask outside capture. Only an all-True mask can
        # omit its auxiliary reads; holes and padded history use the original
        # kernel. The graph key includes this decision on every replay.
        fully_visible = (self.attention.name == "fa4"
                         and context.attention_mask is not None
                         and cached(self.cache, "action_mask_all_visible", (context.attention_mask,),
                                    lambda: bool(context.attention_mask.all().item())))
        action_attention = (SimpleNamespace(packed=partial(
            self.attention.packed, fully_visible=True)) if fully_visible else self.attention)
        packed_memory = None
        if self.memory_prefix_cache is not None:
            from .packed_content_memory import pack_memory_prefix

            packed = []
            for i, block in enumerate(tower.blocks):
                k, v = _select_action_video_kv_window(
                    *video_kv[i], tokens_per_frame, metadata.action_video_kv_window)
                hk, hv = history[i]
                packed.append(self.memory_prefix_cache.get(
                    (i, block.num_heads, x.shape[1]), (k, v, hk, hv),
                    lambda k=k, v=v, hk=hk, hv=hv, heads=block.num_heads:
                        pack_memory_prefix(k, v, hk, hv, heads, x.shape[1])))
            packed_memory = tuple(packed)

        def core(x, values, video_kv, history, packed_memory):
            ctx = replace(metadata, **dict(zip(names, values)),
                          history_memory=SimpleNamespace(layers=history))
            rope_fn = self.ops.rope_for(ctx.freqs) if self.ops else None
            for i, block in enumerate(tower.blocks):
                if packed_memory is None:
                    k, v = _select_action_video_kv_window(
                        *video_kv[i], tokens_per_frame, metadata.action_video_kv_window)
                else:
                    k = v = None
                x = _run_action_block(tower, block, x, ctx, k, v, layer_idx=i,
                                      projection=projections[i], ops=self.pointwise,
                                      pack=self.pack_attention if x.is_cuda else None,
                                      attention_fn=action_attention, rope_fn=rope_fn,
                                      packed_memory=None if packed_memory is None else packed_memory[i])
            return tower.post_forward(x, {"meta": pre_meta})

        key = ("action", id(tower), tokens_per_frame, tuple(pre_meta.items()),
               metadata.action_video_kv_window, metadata.num_candidates,
               metadata.chunk_causal, metadata.clean_seq_len, fully_visible, packed_memory is not None)
        inputs = (x, values, tuple(video_kv) if packed_memory is None else (),
                  history if packed_memory is None else (), packed_memory)
        return core(*inputs) if self.graphs is None else self.graphs.run(
            key, core, inputs, reuse_inputs=(1, 2, 3, 4))

    def schedule(self, scheduler, steps, device, dtype, shift_override=None):
        if not self.options["cache"]:
            return scheduler.build_inference_schedule(steps, device, dtype, shift_override)
        shift = scheduler.shift if shift_override is None else float(shift_override)
        key = (type(scheduler), scheduler.num_train_timesteps, shift, steps, device, dtype)
        if key not in self.schedules:
            self.schedules[key] = scheduler.build_inference_schedule(
                steps, device, dtype, shift_override)
        return self.schedules[key]

    @_with_rmsnorm_backend
    def encode_prompt(self, prompter, instructions, device, dtype):
        if not self.options["cache"]:
            return prompter.encode_prompt(instructions, device=device).to(dtype=dtype)
        # This runtime only serves the base text-only T5 route. Image-conditioned
        # encoders cannot use a text-only cache key.
        if getattr(prompter, "use_qwen25", False) or getattr(prompter, "use_qwen35", False):
            raise ValueError("MoT prompt caching requires the text-only T5 encoder")
        if getattr(prompter, "refiners", ()):
            raise ValueError("MoT prompt caching does not support dynamic prompt refiners")
        encoder = getattr(prompter, "text_encoder", None)
        if encoder is not None and encoder.training:
            raise ValueError("MoT prompt caching requires an eval text encoder")
        encoder_key = () if encoder is None else _weights_signature((encoder,))
        key = (id(prompter), tuple([instructions] if isinstance(instructions, str)
                                   else instructions), device, dtype, encoder_key,
               id(getattr(prompter, "tokenizer", None)))
        if key not in self.prompts:
            self.prompts[key] = prompter.encode_prompt(instructions, device=device).to(dtype=dtype)
            while len(self.prompts) > 8:
                self.prompts.popitem(last=False)
        self.prompts.move_to_end(key)
        return self.prompts[key]

    @property
    def metadata(self):
        return {**self.options,
                "rmsnorm_backend": "pytorch_fused" if self.ops else "pytorch",
                "attention_backend": self.attention.name,
                "video_attention_backend": self.video_attention.name,
                "fa4_calls": self.attention.calls,
                "fa4_video_rule_calls": getattr(self.video_attention, "video_rule_calls", 0),
                "fa4_fallbacks": self.attention.fallbacks,
                "cache_hits": self.cache.hits if self.cache else 0,
                "cache_misses": self.cache.misses if self.cache else 0,
                "memory_prefix_hits": self.memory_prefix_cache.hits if self.memory_prefix_cache else 0,
                "memory_prefix_misses": self.memory_prefix_cache.misses if self.memory_prefix_cache else 0,
                "anchor_cache_hits": self.anchor_cache.hits if self.anchor_cache else 0,
                "graph_captures": self.graphs.captures if self.graphs else 0,
                "graph_replays": self.graphs.replays if self.graphs else 0,
                "graph_capture_priorities": sorted({key[-1] for key in self.graphs.entries})
                    if self.graphs else [],
                "vae_capture_priorities": sorted({key[-1] for key in self.vae_graphs.entries})
                    if self.vae_graphs else [],
                "graph_input_copies": self.graphs.input_copies if self.graphs else 0,
                "graph_input_copy_skips": self.graphs.input_copy_skips if self.graphs else 0,
                "vae_graph_captures": self.vae_graphs.stats["captures"] if self.vae_graphs else 0,
                "vae_graph_replays": self.vae_graphs.stats["replays"] if self.vae_graphs else 0,
                "fast_patchify_calls": self.fast_patchify_calls,
                "packed_projections": len(self.projections)}
