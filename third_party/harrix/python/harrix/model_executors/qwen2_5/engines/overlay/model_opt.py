"""
Optimized inference subclass for Qwen2_5_VLMoEForAction.

This file is an optional high-performance path. Delete this file (along with
modeling_qwen2_5_vl_act.py, modeling_qwen2_5_vl.py, weight_loader.py,
convert.py, and cudagraph_wrapper.py) when preparing a trimmed distribution.
The base Qwen2_5_VLMoEForAction falls back to the standard inference path
automatically when this file is absent.
"""

import os
from collections import OrderedDict

import torch

from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl_act import Qwen2_5_VLMoEForAction
from wall_x.model.qact.qwen2_5.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from harrix.model_executors.qwen2_5.engines.overlay.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModelOpt,
)
from wall_x.utils.cudagraph_wrapper import CUDAGraph_Wrapper
from wall_x.utils.weight_convert.weight_loader import WeightLoader

MAX_RTC_DELAY = int(os.getenv("WALLX_MAX_RTC_DELAY", "16"))
MAX_RTC_GRAPH_DELAY_CACHE = int(os.getenv("WALLX_RTC_GRAPH_DELAY_CACHE", "4"))


class Qwen2_5_VLMoEForActionOpt(Qwen2_5_VLMoEForAction):
    """The harrix-owned optimized inference backend for Qwen2.5.

    Always on. It used to be gated behind an ``enable_optimized_engine``
    argument defaulting to an ``ENABLE_EXPERIMENTAL_INFERENCE_ENGINE``
    environment variable, and every gated branch fell back to wall-x. The gate
    was already dead: the one construction site (``OverlayEngine``) passed
    True unconditionally, so the serving config field that fed the variable
    could be set either way with no effect. Both are gone.

    Provides:
    - a pre-allocated KV-cache shared by the prefill and decode sub-models
    - flow-action generation through _generate_flow_action_optimized
    - harrix's own decode models and vision tower
    - a weight conversion hook (load_optimized_weights)

    RTC sampling lives here too. Wall-X stays on its scalar-timestep model
    API, while harrix pins the executed prefix and decodes prefix and suffix
    with their respective times.
    """

    # -------------------------------------------------------------------------
    # Template Method overrides
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def generate_flow_action(
        self,
        *args,
        prefix_actions=None,
        inference_delay=0,
        **kwargs,
    ):
        """Run the optimized path for every request, RTC or not.

        This used to return to ``super()`` whenever ``inference_delay <= 0``,
        which meant the optimized backend -- its own decode models, the
        pre-transposed linear layers, the optimized vision tower, the CUDA
        graph -- ran only for RTC requests. A plain request executed wall-x's
        implementation, so the "optimized" track was optimized for one request
        shape and identical to the vanilla track for the other.

        Nothing below required RTC. ``_generate_flow_action_optimized``
        already reads ``inference_delay`` as 0 by default and leaves its
        prefix buffer and delay mask zeroed, which is exactly "pin no steps";
        only the input preparation insisted on a prefix.
        """

        inference_delay = int(inference_delay or 0)
        if args:
            raise TypeError("Harrix flow inference requires keyword arguments")

        ctx = self._prepare_flow_action_inputs_opt(
            prefix_actions=prefix_actions,
            inference_delay=inference_delay,
            **kwargs,
        )
        action_trajectory, attention_maps = self._execute_flow_action(ctx)
        output = self._finalize_flow_action_output(action_trajectory, ctx)
        if ctx["output_attentions"]:
            output["attention_maps"] = attention_maps
        return output

    def _prepare_flow_action_inputs_opt(
        self,
        *,
        prefix_actions,
        inference_delay,
        **kwargs,
    ):
        """Build the optimized path's context; pin an RTC prefix if there is one.

        Everything up to the prefix pinning is what any request needs. The
        pinning below is the only RTC-specific part, and it is skipped when
        ``inference_delay`` is 0 -- which is what lets a plain request use
        this backend instead of falling back to wall-x.
        """

        prepare_keys = (
            "input_ids",
            "action_horizon",
            "action_dim",
            "num_inference_timesteps",
            "prefix_length",
            "attention_mask",
            "position_ids",
            "past_key_values",
            "inputs_embeds",
            "moe_token_types",
            "positional_masks",
            "labels",
            "use_cache",
            "output_attentions",
            "output_hidden_states",
            "return_dict",
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
            "action_chunk",
            "proprioception",
            "unnorm_proprioception",
            "rope_deltas",
            "cache_position",
            "second_per_grid_ts",
            "dataset_names",
            "dof_mask",
            "agent_pos_mask",
        )
        ctx = super()._prepare_flow_action_inputs(
            **{key: kwargs.get(key) for key in prepare_keys}
        )

        action_horizon = int(ctx["action_horizon"])
        action_dim = int(ctx["action_dim"])

        if inference_delay <= 0:
            # No prefix to pin. The downstream optimized path reads
            # inference_delay as 0 and leaves its prefix buffer and delay mask
            # zeroed, so it needs nothing else from here.
            if prefix_actions is not None:
                raise ValueError(
                    "prefix_actions was given without an inference_delay; the "
                    "prefix would be silently ignored"
                )
            ctx["inference_delay"] = 0
            return ctx

        if inference_delay > action_horizon:
            raise ValueError(
                "inference_delay must be in [1, action_horizon], "
                f"got delay={inference_delay}, horizon={action_horizon}"
            )
        if bool(self.config.use_adarms):
            raise ValueError("Harrix Qwen2.5 RTC requires use_adarms=False")
        if prefix_actions is None:
            raise ValueError("RTC inference requires prefix_actions")

        prefix_actions = torch.as_tensor(
            prefix_actions,
            device=ctx["noisy_action"].device,
            dtype=ctx["noisy_action"].dtype,
        )
        if prefix_actions.dim() == 2:
            prefix_actions = prefix_actions.unsqueeze(0)
        expected_batch = int(ctx["batch_size"])
        if prefix_actions.dim() != 3:
            raise ValueError(
                "prefix_actions must have shape [B,T,D] or [T,D], "
                f"got {tuple(prefix_actions.shape)}"
            )
        if prefix_actions.shape[0] == 1 and expected_batch > 1:
            prefix_actions = prefix_actions.expand(expected_batch, -1, -1)
        if prefix_actions.shape[0] != expected_batch:
            raise ValueError(
                "prefix_actions batch size must match model input: "
                f"{prefix_actions.shape[0]} != {expected_batch}"
            )
        if prefix_actions.shape[1] < inference_delay:
            raise ValueError(
                f"prefix_actions has {prefix_actions.shape[1]} steps, "
                f"fewer than inference_delay={inference_delay}"
            )
        if prefix_actions.shape[2] != action_dim:
            raise ValueError(
                "prefix_actions action dim must match model action_dim: "
                f"{prefix_actions.shape[2]} != {action_dim}"
            )
        prefix_actions = prefix_actions[:, :inference_delay].contiguous()

        ctx["noisy_action"] = ctx["noisy_action"].clone()
        ctx["noisy_action"][:, :inference_delay] = prefix_actions
        positional_masks = dict(ctx.get("positional_masks") or {})
        if int(positional_masks.get("rtc_rope_gap", 0) or 0) > 0:
            ctx["position_ids"] = self._update_position_ids(
                ctx["position_ids"],
                ctx["moe_token_types"],
                positional_masks,
            )
            positional_masks.pop("rtc_rope_gap", None)
        ctx["positional_masks"] = positional_masks
        ctx["prefix_actions"] = prefix_actions
        ctx["inference_delay"] = inference_delay
        return ctx

    def _build_visual(self, config: Qwen2_5_VLConfig, use_selective_recompute: bool):
        return Qwen2_5_VisionTransformerPretrainedModelOpt(
            config=config.vision_config,
            use_selective_recompute=use_selective_recompute,
        )

    def _post_init_engine(self, config: Qwen2_5_VLConfig):
        """Allocate the shared KV-cache used by prefill and decode sub-models."""
        batch_size = 128  # assume max batch size = 128
        self.kvcache = torch.zeros(
            [
                2,
                config.num_hidden_layers,
                batch_size,
                1024,  # assume max len = 1024, otherwise easy to OOM
                config.num_key_value_heads,
                config.hidden_size // config.num_attention_heads,
            ],
            device="cuda",
            dtype=torch.bfloat16,
        ).contiguous()

    def _execute_flow_action(self, ctx):
        """Route to the optimized flow-action backend."""
        if int(ctx.get("inference_delay", 0)) > MAX_RTC_DELAY:
            raise ValueError(
                f"RTC inference_delay ({ctx['inference_delay']}) exceeds "
                f"MAX_RTC_DELAY ({MAX_RTC_DELAY})"
            )
        if int(ctx.get("inference_delay", 0)) > 0 and bool(
            self.config.causal_action_attention_mask
        ):
            raise ValueError(
                "Optimized Qwen2.5 RTC requires noncausal action attention"
            )
        action_trajectory = self._generate_flow_action_optimized(ctx)
        # The optimized path does not produce attention maps.
        return action_trajectory, None

    # -------------------------------------------------------------------------
    # Weight loading hook
    # -------------------------------------------------------------------------

    def load_optimized_weights(self, state_dict: dict):
        """Convert weights, eagerly build optimized prefill/decode sub-models,
        and reclaim the duplicated decoder weights held by self.model.


        Memory ordering rationale
        -------------------------
        The prefill/decode sub-models are GPU-resident duplicates of
        ``self.model.layers`` (just with merged QKV + pre-transposed linear
        layouts), so holding both at once doubles decoder memory — on
        Qwen2.5-VL 3B this is ~6 GB. To avoid a transient peak we do the work
        in this order:

            1. Free ``self.model.layers`` / ``self.model.norms`` first.
               They are ~6 GB of bf16 decoder parameters that the optimized
               flow path (``_generate_flow_action_optimized``) does not use.
               ``load_optimized_weights`` itself only reads the CPU
               ``state_dict`` argument and ``self.config`` / ``self.kvcache``,
               so freeing now is safe.
            2. ``torch.cuda.empty_cache()`` to actually return the memory.
            3. Convert CPU weights (merge QKV + gate_up per expert).
            4. Construct prefill_model + dcd_model on GPU (~6 GB back).
            5. Drop the CPU conversion caches as locals (no ``self.*`` retention).

        Net effect: steady-state GPU usage stays roughly the same as before
        this call; the previously observed 6 GB spike at "first CUDA graph
        capture" is eliminated because that spike was actually the lazy
        construction of these two sub-models.

        ``self.model.layers`` is destroyed; any inference path other than the
        optimized flow path (vanilla flow / AR / VQA / DLLM / subtask) will
        now fail. That matches the intent of enabling the experimental
        inference engine — it is a flow-only optimized path.
        """
        # 1-2. Reclaim the duplicated decoder weights BEFORE allocating the new
        #      sub-models to keep the transient peak flat.
        self._reclaim_base_decoder_weights()

        # 3. Convert CPU weights for each expert. Kept as locals so they are
        #    released as soon as the sub-models have consumed them.
        prefill_converted = WeightLoader(
            config=self.config,
            source_weights=state_dict,
            expert_index=0,  # prefill expert (VLM side)
            verbose=True,
        ).convert()
        decode_converted = WeightLoader(
            config=self.config,
            source_weights=state_dict,
            expert_index=1,  # decode expert (action side)
            verbose=True,
        ).convert()

        # 4. Eagerly build prefill/decode sub-models. Doing this at checkpoint
        #    load time moves the allocation off the first inference call so
        #    there is no surprising memory jump when the first CUDA graph is
        #    captured.
        self._build_optimized_decode_models(
            prefill_state_dict=prefill_converted,
            decode_state_dict=decode_converted,
        )

        # 5. Explicit cleanup (locals would be released at function return, but
        #    being explicit keeps the memory curve easy to reason about).
        del prefill_converted, decode_converted
        torch.cuda.empty_cache()

    def _build_optimized_decode_models(
        self, prefill_state_dict: dict, decode_state_dict: dict
    ):
        """Construct the prefill and decode sub-models and load their weights.

        Extracted so the sub-model construction logic lives in one place
        rather than being duplicated across the lazy-build paths in
        ``_generate_flow_action_optimized`` and ``decode``.

        GPU transient peak avoidance
        ----------------------------
        ``Qwen2_5_VL_ACT_Decode`` constructs its ``nn.Linear`` / ``nn.Embedding``
        parameters in fp32 on CPU by default. A naive sequence of
        ``.to("cuda")`` → ``load_state_dict`` → ``to_bfloat16_for_selected_params``
        would first allocate ~11 GB of fp32 weights on GPU (for prefill on
        Qwen2.5-VL 3B) and only then halve them to bf16 — PyTorch's caching
        allocator holds that peak until the next ``empty_cache``, so
        ``nvidia-smi`` would spike to ~17 GB during init.

        We avoid the spike by:
            1. Casting the model to bf16 **on CPU** before moving to GPU
               (CPU memory absorbs the fp32 copy instead of GPU).
            2. ``.to("cuda")`` now allocates only ~5.5 GB of bf16 weights.
            3. Manually building the ``weight_t`` views that
               ``to_bfloat16_for_selected_params`` would normally build —
               we can't just call that method because its first line
               (``self.to(dtype=torch.float32)``) would undo step 1 and
               bring the fp32 spike right back.
        """
        from harrix.model_executors.qwen2_5.engines.overlay.modeling_qwen2_5_vl_act import (
            Qwen2_5_VL_ACT_Decode,
            LinearWithPreTranspose,
        )

        def _build_one(expert_index: int, state_dict: dict):
            model = Qwen2_5_VL_ACT_Decode(self.config, expert_index, self.kvcache)
            model.eval()
            # Step 1: downcast to bf16 while still on CPU — keeps the fp32
            # copy off the GPU entirely.
            model.to(torch.bfloat16)
            # Step 2: now move the bf16 model to CUDA (half the allocation).
            model.to("cuda")
            # Step 3: load the (already bf16) converted weights in place.
            model.load_state_dict(state_dict, strict=False)
            # Step 4: build the pre-transposed weight views directly. This is
            # the non-dtype half of ``to_bfloat16_for_selected_params``; we
            # skip the dtype round-trip that method performs.
            for module in model.modules():
                if isinstance(module, LinearWithPreTranspose):
                    wt = module._c_weight.t()
                    module.weight_t = wt
                    object.__setattr__(module, "_c_weight_t", wt)
            return model

        self.prefill_model = _build_one(0, prefill_state_dict)
        self.dcd_model = _build_one(1, decode_state_dict)

    def _reclaim_base_decoder_weights(self):
        """Free ``self.model.layers`` (and per-expert norms) from the base model.

        These are GPU-resident duplicates of the weights that will live in
        ``self.prefill_model`` / ``self.dcd_model`` (just with a different
        linear layout). The optimized flow path never touches them.

        Kept intact: ``self.model.embed_tokens`` (used by prefix embedding
        in ``_prepare_flow_action_inputs``), ``self.visual`` (vision
        encoder), ``self.lm_head`` and ``self.action_preprocessor``.
        """
        inner = self.model  # Qwen2_5_VLMoEModel
        if hasattr(inner, "layers"):
            del inner.layers
        # ``norms`` is the per-expert RMSNorm list used only by the vanilla
        # decoder loop; safe to drop when layers are gone. ``norm`` is a
        # single tensor and negligible — keep it to avoid surprising anyone.
        if getattr(inner, "norms", None) is not None:
            del inner.norms
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Optimized generation (moved from Qwen2_5_VLMoEForAction)
    # -------------------------------------------------------------------------

    #: Whether the denoise step is captured into a CUDA graph. True by
    #: default because that is what this track has always done: the switch
    #: used to be an ENABLE_CUDA_GRAPH environment variable read at import
    #: time, defaulting to on, which meant a config asking for it to be off
    #: could not turn it off.
    _harrix_enable_cuda_graph = True

    def set_harrix_inference_options(self, *, enable_cuda_graph: bool) -> None:
        """Same entry point the qwen3.5 native track uses for this switch."""

        self._harrix_enable_cuda_graph = bool(enable_cuda_graph)

    def _get_or_create_graph_wrapper(self, cache_attr, key, build_wrapper):
        cache = getattr(self, cache_attr, None)
        if cache is None:
            cache = OrderedDict()
            setattr(self, cache_attr, cache)
        wrapper = cache.get(key)
        if wrapper is not None:
            cache.move_to_end(key)
            return wrapper
        wrapper = build_wrapper()
        cache[key] = wrapper
        while len(cache) > max(1, MAX_RTC_GRAPH_DELAY_CACHE):
            _, evicted = cache.popitem(last=False)
            for attr in (
                "graphs",
                "static_inputs_map",
                "static_output_tensor",
                "graph_vars",
            ):
                value = getattr(evicted, attr, None)
                if hasattr(value, "clear"):
                    value.clear()
            if hasattr(evicted, "graph_pool"):
                evicted.graph_pool = None
        return wrapper

    def _generate_flow_action_optimized(self, ctx):
        # Both ``prefill_model`` and ``dcd_model`` are built eagerly by
        # ``load_optimized_weights``; see that method for the memory ordering
        # rationale. No lazy-build fallback lives here anymore.

        batch_size = int(ctx["batch_size"])
        prefix_length = int(ctx["prefix_length"])

        # Stable-state cache key: batch_size, prefix_length, and padding signature
        if ctx.get("attention_mask") is not None:
            _prefix_attn_mask_1d = ctx["attention_mask"][:, :prefix_length]
            _pad_sig = tuple(_prefix_attn_mask_1d.sum(dim=1).tolist())
        else:
            _pad_sig = (prefix_length,) * batch_size
        _prefill_cache_key = (batch_size, prefix_length, _pad_sig)
        _pc = self._infer_stable_cache.get("prefill")

        if _pc is None or _pc["key"] != _prefill_cache_key:
            # (A) Compute prefix_padding_mask (needed for mask construction)
            if ctx.get("attention_mask") is not None:
                # attention_mask: 1 for real tokens, 0 for padding
                prefix_attention_mask = ctx["attention_mask"][
                    :, :prefix_length
                ]  # [batch_size, prefix_length]
                prefix_padding_mask = (
                    ~prefix_attention_mask.bool()
                )  # True for padding, False for real tokens
            else:
                # Fallback to input_ids (input_ids should always exist, see line 1941)
                assert (
                    ctx.get("input_ids") is not None
                ), "input_ids must exist when attention_mask is None"
                pad_token_id = self.processor.tokenizer.pad_token_id
                if pad_token_id is None:
                    pad_token_id = self.processor.tokenizer.eos_token_id
                prefix_input_ids = ctx["input_ids"][
                    :, :prefix_length
                ]  # [batch_size, prefix_length]
                prefix_padding_mask = (
                    prefix_input_ids == pad_token_id
                )  # True for padding

            # (B) Build prefix attention mask
            # Create postfix attention mask with lower triangular pattern
            _prefix_attention_mask = torch.tril(
                torch.ones(
                    (batch_size, prefix_length, prefix_length),
                    dtype=torch.bool,
                    device=ctx["inputs_embeds"].device,
                )
            )

            # Mask out padding positions in attention mask
            # prefix_padding_mask: [B, prefix_length], True where padding
            # Set rows (query positions) to False where there's padding
            _prefix_attention_mask.masked_fill_(prefix_padding_mask.unsqueeze(2), False)
            # Set columns (key positions) to False where there's padding
            _prefix_attention_mask.masked_fill_(prefix_padding_mask.unsqueeze(1), False)

            self.prefill_model.preprocess_attn_mask(_prefix_attention_mask)

            # (C) prefill 阶段 cache 长度为 0
            cache_seqlens_prefill = torch.zeros(
                batch_size, dtype=torch.int32, device="cuda"
            )

            # (D) 计算每个 batch 中第一个非 padding 的位置
            has_nonpad_prefix = (~prefix_padding_mask).any(dim=1)  # [B]
            first_nonpad = (~prefix_padding_mask).to(torch.int32).argmax(dim=1)  # [B]
            cache_leftpad = torch.where(
                has_nonpad_prefix,
                first_nonpad,
                torch.full_like(first_nonpad, prefix_length),
            ).to(torch.int32)

            # Save to stable-state cache
            self._infer_stable_cache["prefill"] = {
                "key": _prefill_cache_key,
                "cache_seqlens_prefill": cache_seqlens_prefill,
                "cache_leftpad": cache_leftpad,
            }
        else:
            cache_seqlens_prefill = _pc["cache_seqlens_prefill"]
            cache_leftpad = _pc["cache_leftpad"]

        cache_seqlens_prefill.zero_()
        self.prefill_model(
            input_embeds=ctx["inputs_embeds"][:, :prefix_length],
            position_ids=ctx["position_ids"][:, :, :prefix_length],
            cache_seqlens=cache_seqlens_prefill,
            cache_leftpad=cache_leftpad,
            causal_override=True,
        )

        # Cache postfix structures (all except postfix_inputs_embeds which changes each call)
        _postfix_key = (
            _prefill_cache_key,
            ctx["input_ids"].shape,
            int(ctx.get("inference_delay", 0)),
        )
        _postfix_cache = self._infer_stable_cache.get("postfix")
        if _postfix_cache is None or _postfix_cache["key"] != _postfix_key:
            (
                postfix_position_ids,
                postfix_inputs_embeds,
                _postfix_attention_mask,
                postfix_moe_token_types,
                postfix_input_ids,
                *_,
            ) = self._prepare_flow_postfix(ctx)
            self._infer_stable_cache["postfix"] = {
                "key": _postfix_key,
                "postfix_position_ids": postfix_position_ids,
                "_postfix_attention_mask": _postfix_attention_mask,
                "postfix_moe_token_types": postfix_moe_token_types,
                "postfix_input_ids": postfix_input_ids,
            }
        else:
            _pc2 = _postfix_cache
            postfix_position_ids = _pc2["postfix_position_ids"]
            _postfix_attention_mask = _pc2["_postfix_attention_mask"]
            postfix_moe_token_types = _pc2["postfix_moe_token_types"]
            postfix_input_ids = _pc2["postfix_input_ids"]
            # postfix_inputs_embeds is a VIEW of inputs_embeds (changes each call with new action tokens)
            # so it must always be recomputed — only cache the non-data structures
            postfix_inputs_embeds = ctx["inputs_embeds"][:, ctx["prefix_length"] :, :]

        # Cache transformed_times (fixed for given batch_size and num_inference_timesteps)
        _times_key = (batch_size, ctx["times"].shape[0])
        if self._infer_stable_cache.get("transformed_times_key") != _times_key:
            transformed_times = ctx["times"].unsqueeze(0).repeat(batch_size, 1)
            self._infer_stable_cache["transformed_times_key"] = _times_key
            self._infer_stable_cache["transformed_times"] = transformed_times
        else:
            transformed_times = self._infer_stable_cache["transformed_times"]

        # Cache action_mask (shape: [B, postfix_length], all True — fixed structure)
        _amask_key = postfix_input_ids.shape
        if self._infer_stable_cache.get("action_mask_key") != _amask_key:
            action_mask = torch.ones_like(postfix_input_ids).bool()
            self._infer_stable_cache["action_mask_key"] = _amask_key
            self._infer_stable_cache["action_mask"] = action_mask
        else:
            action_mask = self._infer_stable_cache["action_mask"]

        inference_delay = int(ctx.get("inference_delay", 0))
        prefix_actions = ctx.get("prefix_actions")
        pin_width = min(MAX_RTC_DELAY, int(ctx["action_horizon"]))
        prefix_buf = torch.zeros(
            (batch_size, pin_width, int(ctx["action_dim"])),
            device=ctx["noisy_action"].device,
            dtype=ctx["noisy_action"].dtype,
        )
        delay_mask = torch.zeros(
            (batch_size, pin_width),
            device=ctx["noisy_action"].device,
            dtype=ctx["noisy_action"].dtype,
        )
        if inference_delay > 0:
            prefix_buf[:, :inference_delay] = prefix_actions[:, :inference_delay]
            delay_mask[:, :inference_delay] = 1.0

        padding_action = ctx.get("padding_action")
        if padding_action is not None and not ctx["dof_mask"].all():
            v_padding = (
                padding_action.to(
                    device=ctx["noisy_action"].device,
                    dtype=ctx["noisy_action"].dtype,
                )
                - ctx["noisy_action"]
            )
        else:
            v_padding = torch.zeros_like(ctx["noisy_action"])

        if inference_delay > 0 and not bool(
            self.config.causal_action_attention_mask
        ):
            action_trajectory = self._decode_two_pass(
                ctx["noisy_action"],
                transformed_times,
                ctx["dof_mask"],
                postfix_inputs_embeds,
                postfix_position_ids,
                cache_leftpad,
                ctx["action_horizon"],
                ctx["action_dim"],
                action_mask,
                v_padding,
                prefix_length,
                inference_delay,
            )
        else:
            action_trajectory = self.decode(
                ctx["noisy_action"],
                transformed_times,
                ctx["dof_mask"],
                postfix_inputs_embeds,
                _postfix_attention_mask,
                postfix_position_ids,
                cache_leftpad,
                ctx["batch_size"],
                ctx["action_horizon"],
                ctx["action_dim"],
                action_mask,
                prefix_buf,
                delay_mask,
                inference_delay,
                v_padding,
            )
        return action_trajectory

    def _decode_two_pass(
        self,
        noisy_action,
        times,
        dof_mask,
        postfix_inputs_embeds,
        postfix_position_ids,
        cache_leftpad,
        action_horizon,
        action_dim,
        action_mask,
        v_padding,
        prefix_length,
        inference_delay,
    ):
        """Emulate Wall-X asymmetric noncausal RTC attention with KV ordering."""

        batch_size = noisy_action.shape[0]
        suffix_len = action_horizon - inference_delay
        device = noisy_action.device

        prefix_noisy = noisy_action[:, :inference_delay].contiguous()
        prefix_dof_mask = (
            dof_mask[:, :inference_delay].contiguous()
            if dof_mask.dim() == 3
            else dof_mask
        )
        prefix_inputs_base = postfix_inputs_embeds[:, :inference_delay].contiguous()
        prefix_action_mask = action_mask[:, :inference_delay].contiguous()
        prefix_position_ids = (
            postfix_position_ids[:, :, :inference_delay].contiguous()
            if postfix_position_ids.dim() == 3
            else postfix_position_ids[:, :inference_delay].contiguous()
        )
        prefix_cache_seqlens = torch.full(
            (batch_size,),
            prefix_length,
            dtype=torch.int32,
            device=device,
        )
        prefix_timestep = torch.ones(
            batch_size,
            dtype=times.dtype,
            device=device,
        )
        prefix_embed, _ = self.action_preprocessor.step(
            timestep=prefix_timestep,
            noisy_action=prefix_noisy,
            dof_mask=prefix_dof_mask,
        )
        prefix_embed = prefix_embed.reshape(
            batch_size,
            inference_delay,
            postfix_inputs_embeds.shape[-1],
        ).to(prefix_inputs_base.dtype)
        prefix_inputs = torch.where(
            prefix_action_mask.unsqueeze(-1),
            prefix_embed,
            prefix_inputs_base,
        )
        self.dcd_model(
            input_embeds=prefix_inputs,
            position_ids=prefix_position_ids,
            cache_seqlens=prefix_cache_seqlens,
            cache_leftpad=cache_leftpad,
            causal_override=False,
        )

        suffix_inputs_base = postfix_inputs_embeds[:, inference_delay:].contiguous()
        suffix_position_ids = (
            postfix_position_ids[:, :, inference_delay:].contiguous()
            if postfix_position_ids.dim() == 3
            else postfix_position_ids[:, inference_delay:].contiguous()
        )
        suffix_action_mask = action_mask[:, inference_delay:].contiguous()
        suffix_cache_seqlens = torch.full(
            (batch_size,),
            prefix_length + inference_delay,
            dtype=torch.int32,
            device=device,
        )
        suffix_dof_mask = (
            dof_mask[:, inference_delay:].contiguous()
            if dof_mask.dim() == 3
            else dof_mask
        )
        v_padding_suffix = v_padding[:, inference_delay:].contiguous()
        dt_all = times[:, 1:] - times[:, :-1]
        action_trajectory = []

        for step_idx in range(times.shape[-1] - 1):
            timestep = times[:, step_idx]
            suffix_noisy = noisy_action[:, inference_delay:]
            suffix_embed, _ = self.action_preprocessor.step(
                timestep=timestep,
                noisy_action=suffix_noisy,
                dof_mask=suffix_dof_mask,
            )
            suffix_embed = suffix_embed.reshape(
                batch_size,
                suffix_len,
                postfix_inputs_embeds.shape[-1],
            ).to(suffix_inputs_base.dtype)
            suffix_inputs = torch.where(
                suffix_action_mask.unsqueeze(-1),
                suffix_embed,
                suffix_inputs_base,
            )
            hidden_states = self.dcd_model(
                input_embeds=suffix_inputs,
                position_ids=suffix_position_ids,
                cache_seqlens=suffix_cache_seqlens,
                cache_leftpad=cache_leftpad,
                causal_override=False,
            )
            action_hidden_states = (
                hidden_states * suffix_action_mask.unsqueeze(-1)
            ).to(torch.float32)
            suffix_v = self.action_preprocessor.action_proj_back(
                action_hidden_states[..., : self.action_preprocessor.action_hidden_size]
            ).reshape(batch_size, suffix_len, action_dim)
            if getattr(self.config, "use_x_pred", False):
                suffix_v = (suffix_v - suffix_noisy) / torch.clamp(
                    1 - timestep.view(-1, 1, 1),
                    min=0.05,
                )
            suffix_v = (
                v_padding_suffix * (1.0 - suffix_dof_mask)
                + suffix_v * suffix_dof_mask
            )
            noisy_action[:, inference_delay:].add_(
                dt_all[:, step_idx].view(-1, 1, 1) * suffix_v
            )
            action_trajectory.append(noisy_action.clone())

        return action_trajectory

    def decode(
        self,
        noisy_action,
        times,
        dof_mask,
        suffix_inputs_embeds,
        suffix_attn_mask,
        suffix_position_ids,
        cache_leftpad,  # used for flash_attn_with_kvcache
        batch_size,
        action_horizon,
        action_dim,
        action_mask,
        prefix_buf,
        delay_mask,
        inference_delay=0,
        v_padding=None,
    ):
        # ``dcd_model`` is built eagerly by ``load_optimized_weights``.

        prefix_length = (
            suffix_attn_mask.shape[2] - suffix_attn_mask.shape[1]
        )  # deduce seq len from suffix_attn_mask
        # self.dcd_model.preprocess_kvcache(prefix_length)

        self.dcd_model.preprocess_attn_mask(suffix_attn_mask)

        batch_size = suffix_inputs_embeds.shape[0]
        # cache_seqlens 是 (batch_size,) 形状，每个元素是该样本的 cache 长度
        _cs_key = (batch_size, prefix_length)
        _cs = self._infer_stable_cache.get("decode_cache_seqlens")
        if (
            _cs is None
            or self._infer_stable_cache.get("decode_cache_seqlens_key") != _cs_key
        ):
            cache_seqlens = torch.full(
                (batch_size,), prefix_length, dtype=torch.int32, device="cuda"
            )
            self._infer_stable_cache["decode_cache_seqlens"] = cache_seqlens
            self._infer_stable_cache["decode_cache_seqlens_key"] = _cs_key
        else:
            cache_seqlens = _cs

        def _step_with_kvcache(
            timestep,
            noisy_action,
            cache_seqlens,
            cache_leftpad,
            dof_mask,
            suffix_inputs_embeds,
            suffix_position_ids,
            action_mask,
            dt,  # ← new: shape [B], the dt for this step
            prefix_buf,
            delay_mask,
            v_padding,
        ):
            pin_mask = delay_mask.unsqueeze(-1).to(noisy_action.dtype)
            noisy_action[:, : prefix_buf.shape[1]] = (
                pin_mask * prefix_buf
                + (1.0 - pin_mask) * noisy_action[:, : prefix_buf.shape[1]]
            )
            action_embed, adarms_cond = self.action_preprocessor.step(
                timestep=timestep,
                noisy_action=noisy_action,
                dof_mask=dof_mask,
            )
            batch_size = suffix_inputs_embeds.shape[0]
            action_embed = action_embed.reshape(
                batch_size, -1, suffix_inputs_embeds.shape[-1]
            )

            action_embed_casted = action_embed.to(suffix_inputs_embeds.dtype)
            suffix_inputs_embeds_masked = torch.where(
                action_mask.unsqueeze(-1),
                action_embed_casted,  # true
                suffix_inputs_embeds,  # false
            )

            hidden_states = self.dcd_model(
                input_embeds=suffix_inputs_embeds_masked,
                position_ids=suffix_position_ids,
                cache_seqlens=cache_seqlens,
                cache_leftpad=cache_leftpad,
            )
            action_hidden_states = (hidden_states * action_mask.unsqueeze(-1)).to(
                torch.float32
            )

            v_t = self.action_preprocessor.action_proj_back(
                action_hidden_states[:, : self.action_preprocessor.action_hidden_size]
            )
            v_t = v_t.reshape(batch_size, action_horizon, action_dim)
            if getattr(self.config, "use_x_pred", False):
                v_t = (v_t - noisy_action) / torch.clamp(
                    1 - timestep.view(-1, 1, 1), min=0.05
                )
            v_t = v_padding * (1.0 - dof_mask) + v_t * dof_mask

            # Inplace euler update (captured inside the CUDA graph)
            noisy_action.add_(dt.view(-1, 1, 1) * v_t)
            noisy_action[:, : prefix_buf.shape[1]] = (
                pin_mask * prefix_buf
                + (1.0 - pin_mask) * noisy_action[:, : prefix_buf.shape[1]]
            )
            return noisy_action

        wrapper_key = (
            int(inference_delay),
            tuple(int(value) for value in suffix_inputs_embeds.shape[1:]),
            int(action_horizon),
            int(action_dim),
        )
        step_with_kvcache_wrapper = self._get_or_create_graph_wrapper(
            "_rtc_step_graph_cache",
            wrapper_key,
            lambda: CUDAGraph_Wrapper(
                _step_with_kvcache, enable=self._harrix_enable_cuda_graph
            ),
        )

        # Pre-compute all dt values (fixed for given num_inference_timesteps)
        # times shape: [B, T], dt shape: [B, T-1]
        dt_all = times[:, 1:] - times[:, :-1]  # [B, T-1]

        action_trajectory = []
        for i in range(times.shape[-1] - 1):
            noisy_action = step_with_kvcache_wrapper.forward(
                timestep=times[:, i],
                noisy_action=noisy_action,
                cache_seqlens=cache_seqlens,
                cache_leftpad=cache_leftpad,
                dof_mask=dof_mask,
                suffix_inputs_embeds=suffix_inputs_embeds,
                suffix_position_ids=suffix_position_ids,
                action_mask=action_mask,
                dt=dt_all[:, i],  # ← new: [B]
                prefix_buf=prefix_buf,
                delay_mask=delay_mask,
                v_padding=v_padding,
            )
            action_trajectory.append(noisy_action)

        return action_trajectory
