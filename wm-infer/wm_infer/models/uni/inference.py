"""Inference-only reuse of request-constant Uni computations.

Request-constant computations are reused within one route. Bounded CUDA
Graph storage is refreshed for every request; only identical tokenized prompts
reuse T5 outputs across requests. The reference sample loop, RNG domains,
schedules and rounding operations are unchanged.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from importlib.util import find_spec

import torch
from einops import rearrange

from .core.models.wan_video_dit import flash_attention, sinusoidal_embedding_1d

from wm_infer.runtime.graphs import GraphCache
from wm_infer.runtime.tensors import own as _own_tree

DEFAULT_ENGINE = "auto"


@dataclass
class InferenceOptions:
    engine: str = "cached"
    max_graphs: int = 4
    graphs: OrderedDict = field(default_factory=OrderedDict)
    prompts: OrderedDict = field(default_factory=OrderedDict)
    codecs: GraphCache = field(default_factory=lambda: GraphCache(max_entries=4))
    histories: OrderedDict = field(default_factory=OrderedDict)
    prefills: OrderedDict = field(default_factory=OrderedDict)
    fused_ops: object = None
    projected_text: OrderedDict = field(default_factory=OrderedDict)
    fuse_norm_rope: bool = True
    optimize_vae: bool = True
    cache_attention_masks: bool = True
    ordered_norms: bool = False
    ordered_layernorm: bool = False
    fused_modulation_add: bool = False
    fused_ordered_rope: bool = False
    fused_decode_pixels: bool = False

    def __post_init__(self):
        if self.fused_ordered_rope and not self.ordered_norms:
            raise ValueError("fused_ordered_rope requires ordered_norms=True")

    @torch.inference_mode()
    def prefill(self, plan):
        if self.engine != "graph_fused" or plan.model.device.type != "cuda":
            return plan._prefill_video()
        key = (
            plan.route,
            plan.read_history,
            _signature(plan.v_template),
            _signature(plan.history),
            tuple(p.data_ptr() for p in plan.video.parameters()),
        )
        graph = self.prefills.pop(key, None)
        if graph is None:
            graph = PrefillGraph(plan)
        else:
            graph.refresh(plan)
        self.prefills[key] = graph
        while len(self.prefills) > 2:
            self.prefills.popitem(last=False)
        graph.graph.replay()
        plan.buffers = graph.plan.buffers
        return graph.output

    @torch.inference_mode()
    def history(self, model, video, valid, ops):
        inputs = (video, valid)

        def fn(x):
            return model.mot.prefill_history(x[0], x[1], ops=ops)

        if self.engine != "graph_fused" or model.device.type != "cuda":
            return fn(inputs)
        key = (
            _signature(inputs),
            model.mot.history_attention_mode,
            model.history_trainable,
            tuple(p.data_ptr() for p in model.video_expert.parameters()),
        )
        graph = self.histories.pop(key, None)
        if graph is None:
            graph = TreeGraph(inputs, fn, model.device)
        self.histories[key] = graph
        while len(self.histories) > 2:
            self.histories.popitem(last=False)
        return graph(inputs)

    def prompt_key(self, model, ids, mask):
        # Key the actual tokens, including padding, rather than a lossy prompt
        # normalization. Version counters invalidate in-place weight updates.
        return (
            tuple(ids.shape),
            ids.numpy().tobytes(),
            mask.numpy().tobytes(),
            model.device,
            model.torch_dtype,
            tuple((p.data_ptr(), p._version) for p in model.text_encoder.parameters()),
        )

    def get_prompt(self, key):
        if key not in self.prompts:
            return None
        context, mask = self.prompts.pop(key)
        self.prompts[key] = (context, mask)
        context, mask = context.clone(), mask.clone()
        self.tag_context(context, key)
        return context, mask

    def put_prompt(self, key, context, mask):
        self.prompts[key] = (context.clone(), mask.clone())
        while len(self.prompts) > 8:
            self.prompts.popitem(last=False)
        self.tag_context(context, key)

    def tag_context(self, context, key):
        # External/modified contexts remain valid inputs; they simply bypass
        # this cache. Inference tensors have no mutation counter, so skip them.
        if not context.is_inference():
            context._uni_prompt_key = (
                id(self),
                context.data_ptr(),
                context._version,
                tuple(context.shape),
                context.dtype,
                key,
            )

    def context_key(self, context):
        tag = getattr(context, "_uni_prompt_key", None)
        if context.is_inference() or tag is None:
            return None
        if tag[:5] != (
            id(self),
            context.data_ptr(),
            context._version,
            tuple(context.shape),
            context.dtype,
        ):
            return None
        return tag[-1]

    def text_kv(self, expert, prompt_key, build):
        modules = [expert.text_embedding]
        for block in expert.blocks:
            modules.extend(
                (block.cross_attn.k, block.cross_attn.v, block.cross_attn.norm_k)
            )
        key = (
            id(expert),
            prompt_key,
            tuple((p.data_ptr(), p._version) for m in modules for p in m.parameters()),
        )
        value = self.projected_text.pop(key, None)
        if value is None:
            value = build()
        self.projected_text[key] = value
        while len(self.projected_text) > 4:
            self.projected_text.popitem(last=False)
        # Graph refresh writes conditioning into stable storage. Never expose
        # the cache's own tensors as those writable graph destinations.
        return [(k.clone(), v.clone()) for k, v in value]

    def codec(self, model, name, value, fn):
        if self.engine != "graph_fused" or value.device.type != "cuda":
            return fn(value)
        # Clone in the caller's context: sample() may write its conditioning
        # latent after this call, including outside torch.inference_mode().
        if self.optimize_vae:
            from . import inference_vae

            with inference_vae.enabled():
                return self._codec_graph(model, name, value, fn).clone()
        return self._codec_graph(model, name, value, fn).clone()

    @torch.inference_mode()
    def _codec_graph(self, model, name, value, fn):
        key = (
            name,
            tuple(value.shape),
            tuple(value.stride()),
            value.dtype,
            value.device,
            model.vae_encode_batched,
            model.vae_encode_batch_size,
            tuple((p.data_ptr(), p._version) for p in model.vae.parameters()),
            tuple((b.data_ptr(), b._version) for b in model.vae.buffers()),
        )
        return self.codecs.run(key, lambda static: lambda: fn(static), value, clone_output=False)

    @torch.inference_mode()
    def ops(self):
        if self.engine in ("fused", "graph_fused"):
            from . import inference_ops

            if self.engine == "graph_fused":
                if self.fused_ops is None:
                    if (
                        self.ordered_norms
                        or self.ordered_layernorm
                        or self.fused_modulation_add
                        or self.fused_ordered_rope
                    ):
                        self.fused_ops = inference_ops.OrderedVideoOps(
                            fuse_norm_rope=self.fuse_norm_rope,
                            cache_attention_masks=self.cache_attention_masks,
                            ordered_norms=self.ordered_norms,
                            ordered_layernorm=self.ordered_layernorm,
                            fused_modulation_add=self.fused_modulation_add,
                            fused_ordered_rope=self.fused_ordered_rope,
                        )
                    else:
                        self.fused_ops = inference_ops.PackedVideoOps(
                            fuse_norm_rope=self.fuse_norm_rope,
                            cache_attention_masks=self.cache_attention_masks,
                        )
                self.fused_ops.refresh()
                return self.fused_ops
            return inference_ops
        return None

    def new_request(self, model):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError("Inference acceleration requires eval and no_grad")
        return Request(model, self)


def accelerate(model, engine=DEFAULT_ENGINE, *, ordered_kernels=None):
    """Configure sample-only acceleration without changing checkpoint keys.

    auto selects graph_fused on CUDA with Triton, graph without Triton, and
    cached on CPU. graph_fused enables guarded native-order BF16 norm/RoPE
    specializations by default; ordered_kernels=False disables those alone.
    Guards retain existing operators outside the validated ordered-kernel stack/layouts.
    """
    if engine == "auto":
        device = torch.device(model.device)
        engine = (
            ("graph_fused" if find_spec("triton") is not None else "graph")
            if device.type == "cuda" and torch.cuda.is_available()
            else "cached"
        )
    if engine not in ("eager", "cached", "graph", "fused", "graph_fused"):
        raise ValueError(f"Unknown inference engine: {engine}")
    if ordered_kernels is None:
        ordered_kernels = engine == "graph_fused"
    if ordered_kernels and engine != "graph_fused":
        raise ValueError('ordered_kernels requires engine="graph_fused"')
    options = (
        None
        if engine == "eager"
        else InferenceOptions(
            engine=engine,
            ordered_norms=ordered_kernels,
            ordered_layernorm=ordered_kernels,
            fused_modulation_add=ordered_kernels,
            fused_ordered_rope=ordered_kernels,
            fused_decode_pixels=ordered_kernels,
        )
    )
    object.__setattr__(model, "_inference_options", options)
    return model


class Request:
    def __init__(self, model, options):
        self.model = model
        self.options = options
        self.route = None
        self.plan = None

    @torch.inference_mode()
    def forward(self, payload):
        route = payload["roles"]["tasks"][0]
        if route != self.route:
            plan = Plan(
                self.model, payload, route, ops=self.options.ops(), options=self.options
            )
            if plan.static_video:
                plan.video_kv = self.options.prefill(plan)
            if self.options.engine.startswith("graph"):
                if self.model.device.type != "cuda":
                    raise ValueError("The graph engine requires CUDA")
                # Graphs own parameter addresses. A replaced/moved parameter
                # produces a new key; in-place weight updates remain visible.
                key = (
                    route,
                    self.model.action_video_read_mode,
                    tuple(
                        (tuple(payload[n].shape), payload[n].dtype, payload[n].device)
                        for n in ("video", "action", "context")
                    ),
                    0 if plan.history is None else plan.history[0]["k"].shape[1],
                    tuple(p.data_ptr() for p in self.model.mot.parameters()),
                )
                graphs = self.options.graphs
                if key in graphs:
                    self.plan = graphs.pop(key)
                    self.plan.refresh(plan, payload)
                else:
                    self.plan = GraphPlan(plan, payload)
                graphs[key] = self.plan
                while len(graphs) > self.options.max_graphs:
                    graphs.popitem(last=False)
            else:
                self.plan = plan
            self.route = route
        return self.plan.forward(payload)


class Plan:
    """One fixed route: immutable text/positions/masks, fresh noisy inputs."""

    def __init__(self, model, p, route, ops=None, options=None):
        self.model, self.route = model, route
        self.ops = ops
        self.options = options
        self.prompt_key = (
            options.context_key(p["context"]) if options is not None else None
        )
        self.video, self.action, self.core = (
            model.video_expert,
            model.action_expert,
            model.mot,
        )
        self.static_video = route in ("ti2a", "tiv2a")
        self.skip_action = route == "ti2v"
        self.predict_video = not self.static_video
        self.predict_action = route in ("ti2a", "ti2va", "tiv2a")
        # Use the reference preparers once, including all their validation and
        # position conventions. Only timestep/input-dependent fields change later.
        self.v_template = self.video.pre_dit(
            x=p["video"],
            timestep=p["video_time"],
            context=p["context"],
            context_mask=p["context_mask"],
            action=None,
            fuse_vae_embedding_in_latents=True,
            clean_prefix_frames=1,
            temporal_position_ids=p["video_positions"],
        )
        self.a_template = self.action.pre_dit(
            action_tokens=p["action"],
            timestep=p["action_time"],
            context=p["context"],
            context_mask=p["context_mask"],
            obs_context=None,
            obs_context_mask=None,
            clean_action_tokens=None,
            clean_timestep=None,
            chunk_size=32,
            noisy_position_offset=0,
            single_branch_chunk_causal=True,
            obs_chunk_offset=0,
            obs_context_causal=True,
            obs_proprio_tokens_per_chunk=1,
            rope_position_ids=p["action_positions"],
        )
        self.history = p.get("history_cache")
        self.read_history = model.action_video_read_mode == "history_current"
        self.v_mask, self.a_mask = self._masks(p)
        self.mask_tail_removed = False
        if self.ops is not None:
            if (
                self.ops.cache_attention_masks
                and self.ops.validated_ordered(p["video"])
                and (self.static_video or self.skip_action)
            ):
                self.v_mask = self.v_mask[:, :, :-32]
                self.mask_tail_removed = True
            self.v_mask = self.ops.attention_mask(self.v_mask, p["video"].dtype)
            self.a_mask = self.ops.attention_mask(self.a_mask, p["action"].dtype)
            for template in (self.v_template, self.a_template):
                template["context_mask"] = self.ops.attention_mask(
                    template["context_mask"], p["video"].dtype
                )
        self.v_text = self._text_kv(self.video, self.v_template)
        self.a_text = (
            self._text_kv(self.action, self.a_template)
            if not self.skip_action
            else None
        )
        self.buffers = self._make_buffers()
        self.video_kv = None

    def _make_buffers(self):
        # Keep immutable history/current-video prefixes in place. The shape,
        # order, strides and masked tail match the reference concatenation.
        x = self.v_template["tokens"]
        self.video_length = x.shape[1]
        self.history_length = (
            0 if self.history is None else self.history[0]["k"].shape[1]
        )
        width = self.video.num_heads * self.video.attn_head_dim
        result = []
        for i in range(len(self.video.blocks)):
            k = x.new_zeros(
                x.shape[0], self.history_length + self.video_length + 32, width
            )
            v = torch.zeros_like(k)
            if self.history is not None:
                k[:, : self.history_length].copy_(self.history[i]["k"])
                v[:, : self.history_length].copy_(self.history[i]["v"])
            if self.history is None or self.read_history:
                ak, av = k, v
            else:
                ak = x.new_zeros(x.shape[0], self.video_length + 32, width)
                av = torch.zeros_like(ak)
            result.append((k, v, ak, av))
        return result

    def _text_kv(self, expert, template):
        context = template["context"]
        norm = (
            (lambda module, value: module(value))
            if self.ops is None
            else self.ops.rms_norm
        )

        def build():
            return [
                (
                    norm(b.cross_attn.norm_k, b.cross_attn.k(context)),
                    b.cross_attn.v(context),
                )
                for b in expert.blocks
            ]

        return (
            self.options.text_kv(expert, self.prompt_key, build)
            if self.prompt_key is not None
            else build()
        )

    def _masks(self, p):
        b, sv = self.v_template["tokens"].shape[:2]
        sa = self.a_template["tokens"].shape[1]
        first = int(self.v_template["meta"]["tokens_per_frame"])
        assert sv == 3 * first and sa == 32
        mask = torch.zeros(
            b, sv + sa, sv + sa, device=p["video"].device, dtype=torch.bool
        )
        mask[:, :sv, :sv] = self.video.build_video_to_video_mask(
            video_seq_len=sv, video_tokens_per_frame=first, device=p["video"].device
        )
        roles, action_valid = p["roles"], p["action_valid"]
        mask[:, first:sv, sv:] = (
            roles["video_reads_action"][:, None, None] & action_valid[:, None, :]
        )
        visible = p["video_valid"].repeat_interleave(first, dim=1) & (
            roles["action_reads_full_video"][:, None]
            | (torch.arange(sv, device=p["video"].device)[None] < first)
        )
        mask[:, sv:, :sv] = visible[:, None, :]
        mask[:, sv:, sv:] = action_valid[:, None, :]
        vm, am = mask[:, :sv].contiguous(), mask[:, sv:].contiguous()
        if self.history is not None:
            if len(self.history) != len(self.video.blocks):
                raise ValueError(
                    "History cache layer count does not match Uni core"
                )
            key_valid = p["history_key_valid"]
            assert tuple(key_valid.shape) == (b, self.history[0]["k"].shape[1])
            vm = torch.cat(
                (key_valid[:, None, :].expand(-1, sv, -1), vm), dim=2
            ).contiguous()
            if self.read_history:
                am = torch.cat(
                    (key_valid[:, None, :].expand(-1, sa, -1), am), dim=2
                ).contiguous()
        return vm, am

    def _post(self, block, mixed, residual, text_kv, context_mask):
        return self.core._post_attention(
            block,
            mixed,
            residual,
            None,
            context_mask,
            False,
            ops=self.ops,
            text_kv=text_kv,
        )

    def _combine(self, index, kv, vv, ka, va, prefill=False):
        k, v, ak, av = self.buffers[index]
        groups = [(k, v, self.history_length)]
        if self.history is not None and not self.read_history:
            groups.append((ak, av, 0))
        for keys, values, offset in groups:
            end = offset + self.video_length
            if not self.static_video or prefill:
                keys[:, offset:end].copy_(kv)
                values[:, offset:end].copy_(vv)
            if not self.skip_action and not prefill:
                keys[:, end:].copy_(ka)
                values[:, end:].copy_(va)
        return k, v, ak, av

    def _prefill_video(self):
        # Both action-only routes have video_reads_action=False. Preserve the
        # original K/V sequence length/order and mask; the masked action tail
        # can contain zeros without changing visible attention arithmetic.
        state = self.v_template
        x = state["tokens"]
        zero = torch.zeros(
            x.shape[0],
            32,
            self.video.num_heads * self.video.attn_head_dim,
            device=x.device,
            dtype=x.dtype,
        )
        result = []
        for i, block in enumerate(self.video.blocks):
            q, k, v, residual = self.core._attention_io(
                block, x, state["freqs"], state["t_mod"], ops=self.ops
            )
            result.append((k, v))
            kk, vv, _, _ = self._combine(i, k, v, zero, zero, prefill=True)
            mask = self.v_mask
            if self.ops is not None and self.ops.validated_ordered(x):
                # These routes never read action. Remove only the fully
                # masked trailing block; retain all visible key positions.
                kk, vv = kk[:, :-32], vv[:, :-32]
                if not self.mask_tail_removed:
                    mask = mask[:, :, :-32]
            mixed = flash_attention(q, kk, vv, num_heads=block.num_heads, ctx_mask=mask)
            x = self._post(
                block, mixed, residual, self.v_text[i], state["context_mask"]
            )
        return result

    def _prepare_video(self, p):
        state = dict(self.v_template)
        b, _, f, _, _ = p["video"].shape
        first = state["meta"]["tokens_per_frame"]
        times = torch.ones(
            (b, f, first), device=p["video_time"].device, dtype=p["video_time"].dtype
        ) * p["video_time"].view(b, 1, 1)
        times[:, :1, :] = 0
        t = self.video.time_embedding(
            sinusoidal_embedding_1d(self.video.freq_dim, times.reshape(-1))
        ).reshape(b, -1, self.video.hidden_dim)
        state["t"], state["t_mod"] = (
            t,
            self.video.time_projection(t).unflatten(2, (6, self.video.hidden_dim)),
        )
        x = self.video.patchify(p["video"], None)
        state["tokens"] = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
        return state

    def _prepare_action(self, p):
        if not self.predict_action:
            return self.a_template
        state = dict(self.a_template)
        state["tokens"] = self.action.action_encoder(p["action"])
        t = self.action.time_embedding(
            sinusoidal_embedding_1d(self.action.freq_dim, p["action_time"])
        )
        state["t"], state["t_mod"] = (
            t,
            self.action.time_projection(t).unflatten(1, (6, self.action.hidden_dim)),
        )
        return state

    def forward(self, p):
        vs = self.v_template if self.static_video else self._prepare_video(p)
        ac = self._prepare_action(p)
        xv = vs["tokens"]
        xa = ac["tokens"] + self.core.action_branch_embedding[1].to(ac["tokens"]).view(
            1, 1, -1
        )
        for i, (vb, ab) in enumerate(zip(self.video.blocks, self.action.blocks)):
            if self.static_video:
                kv, vv = self.video_kv[i]
            else:
                qv, kv, vv, rv = self.core._attention_io(
                    vb, xv, vs["freqs"], vs["t_mod"], ops=self.ops
                )
            if self.skip_action:
                ka = va = torch.zeros(
                    kv.shape[0], 32, kv.shape[2], device=kv.device, dtype=kv.dtype
                )
            else:
                qa, ka, va, ra = self.core._attention_io(
                    ab, xa, ac["freqs"], ac["t_mod"], ops=self.ops
                )
            vk, vvalue, ak, avalue = self._combine(i, kv, vv, ka, va)
            if not self.static_video:
                mask = self.v_mask
                if (
                    self.skip_action
                    and self.ops is not None
                    and self.ops.validated_ordered(xv)
                ):
                    vk, vvalue = vk[:, :-32], vvalue[:, :-32]
                    if not self.mask_tail_removed:
                        mask = mask[:, :, :-32]
                mixed = flash_attention(
                    qv, vk, vvalue, num_heads=vb.num_heads, ctx_mask=mask
                )
                xv = self._post(vb, mixed, rv, self.v_text[i], vs["context_mask"])
            if not self.skip_action:
                mixed = flash_attention(
                    qa, ak, avalue, num_heads=ab.num_heads, ctx_mask=self.a_mask
                )
                xa = self._post(ab, mixed, ra, self.a_text[i], ac["context_mask"])
        return dict(
            video=self.video.post_dit(xv, vs) if self.predict_video else None,
            action=self.action.post_dit(xa, ac) if self.predict_action else None,
        )


def _copy_tree(destination, source):
    if isinstance(destination, torch.Tensor):
        if (
            destination.shape != source.shape
            or destination.dtype != source.dtype
            or destination.device != source.device
        ):
            raise ValueError("CUDA Graph static tensor signature changed")
        # Expanded text masks alias the same row. Preserve their original
        # strides (and SDPA dispatch) while copying the unique storage once.
        for axis in reversed(range(destination.ndim)):
            if destination.stride(axis) == 0 and destination.shape[axis] > 1:
                if source.stride(axis) != 0:
                    raise ValueError("CUDA Graph broadcast pattern changed")
                destination, source = (
                    destination.select(axis, 0),
                    source.select(axis, 0),
                )
        destination.copy_(source)
    elif isinstance(destination, dict):
        if destination.keys() != source.keys():
            raise ValueError("CUDA Graph static dictionary changed")
        for key in destination:
            _copy_tree(destination[key], source[key])
    elif isinstance(destination, (list, tuple)):
        if len(destination) != len(source):
            raise ValueError("CUDA Graph static sequence changed")
        for left, right in zip(destination, source):
            _copy_tree(left, right)
    elif destination != source:
        raise ValueError("CUDA Graph static metadata changed")


def _signature(value):
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
    if isinstance(value, dict):
        return tuple((k, _signature(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_signature(v) for v in value)
    return value


def _capture(fn, device):
    """Warm and capture on one side stream; all callers own stable inputs."""
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    return graph, output


class TreeGraph:
    def __init__(self, value, fn, device):
        self.input = _own_tree(value)
        self.graph, self.output = _capture(lambda: fn(self.input), device)

    def __call__(self, value):
        _copy_tree(self.input, value)
        self.graph.replay()
        return self.output


class GraphPlan:
    """Stable graph addresses, with all conditioning refreshed per request."""

    def __init__(self, plan, payload):
        self.plan = plan
        self.inputs = {
            key: payload[key].clone()
            for key in ("video", "action", "video_time", "action_time")
        }
        self.graph, self.output = _capture(
            lambda: plan.forward(self.inputs), plan.model.device
        )

    def refresh(self, fresh, payload):
        for name in (
            "v_template",
            "a_template",
            "v_text",
            "a_text",
            "history",
            "v_mask",
            "a_mask",
            "video_kv",
            "buffers",
        ):
            _copy_tree(getattr(self.plan, name), getattr(fresh, name))

    def forward(self, payload):
        for key, value in self.inputs.items():
            value.copy_(payload[key])
        self.graph.replay()
        return self.output


class PrefillGraph:
    """Recompute fixed-video K/V for each observation with one GPU launch."""

    def __init__(self, plan):
        self.plan = plan
        self.graph, self.output = _capture(plan._prefill_video, plan.model.device)

    def refresh(self, fresh):
        for name in ("v_template", "v_text", "history", "v_mask", "buffers"):
            _copy_tree(getattr(self.plan, name), getattr(fresh, name))
