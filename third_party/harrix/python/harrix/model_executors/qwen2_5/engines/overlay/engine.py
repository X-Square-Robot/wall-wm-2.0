"""Track B engine: harrix-optimized execution (wall-x subclass overlay).

RTC sampling lives only on this track; the optimized model subclass keeps
wall-x's scalar-timestep API untouched. A later wall-x-free ``native``
package can replace the overlay without changing this engine's contract.
"""

from __future__ import annotations
from harrix.model_executors.qwen_vlact import ACTION_SPACE_CHECKPOINT

import dataclasses

import torch

from harrix.model_executors.config import get_wallx_rtc_rope_gap
from harrix.model_executors.qwen2_5.engines.common import (
    TorchPreparedBatch,
    compute_padding_action,
    finalize_model,
    load_checkpoint_state_dict,
    unpack_model_outputs,
)
from harrix.model_executors.qwen2_5.preprocessing import Qwen2_5PreparedInput
from harrix.model_executors.qwen_vlact.rtc_prefix import prepare_action_prefix_batch
from harrix.model_executors.rtc import (
    PreparedActionPrefix,
    RtcBatch,
)
from wall_x.utils.timers import ScopeTimer
from harrix.model_executors.qwen2_5.contract import Qwen2_5Engine


@dataclasses.dataclass(frozen=True)
class QwenRtcModelContext:
    """Qwen-only token layout derived from a prepared RTC prefix."""

    prefix: PreparedActionPrefix
    positional_masks: dict


class OverlayEngine(Qwen2_5Engine):
    """Execute Qwen2.5 through the harrix-optimized model subclass."""

    #: The overlay subclasses wall_x's model class and inherits its
    #: conversion, so it delivers the same space the vanilla track does.
    action_space = ACTION_SPACE_CHECKPOINT

    implementation = "optimized"

    def __init__(self, config, *, processor, tokenizer_mixin, normalizers, logger):
        self.config = config
        self.processor = processor
        self.tokenizer_mixin = tokenizer_mixin
        self.normalizers = normalizers
        self.logger = logger
        self._load_model()
        self._load_checkpoint()

    def _load_model(self):
        from wall_x.trainer.adapters import resolve_adapter_for_model

        model_type = self.config.train_config["model_type"]
        adapter_cls = resolve_adapter_for_model(model_type)
        if model_type != "qwen2_5":
            raise ValueError(f"Qwen2.5 engine received model_type={model_type!r}")
        from harrix.model_executors.qwen2_5.engines.overlay.model_opt import (
            Qwen2_5_VLMoEForActionOpt,
        )

        self.model_class = Qwen2_5_VLMoEForActionOpt
        self.model = self.model_class(
            self.config.model_config,
            self.processor,
            self.tokenizer_mixin,
        )
        # This track captures graphs unless the deployment says otherwise --
        # which is what the ENABLE_CUDA_GRAPH environment variable used to
        # mean, except that it could only ever turn them on.
        enable_cuda_graph = self.config.enable_cuda_graph
        self.model.set_harrix_inference_options(
            enable_cuda_graph=True if enable_cuda_graph is None else enable_cuda_graph
        )
        adapter_cls.log_attention_implementation(self.logger, self.model)
        self.model.resize_token_embeddings(len(self.processor.tokenizer))
        self.model.to_bfloat16_for_selected_params()

    def _load_checkpoint(self):
        state_dict = load_checkpoint_state_dict(self.config.checkpoint_path)
        finalize_model(
            self.model,
            self.model_class,
            state_dict,
            normalizers=self.normalizers,
            device=self.config.model_device,
            logger=self.logger,
        )

    def sample(self, prepared: TorchPreparedBatch):
        model_input = dict(prepared.model_input)
        model_kwargs = {}
        if prepared.rtc is not None:
            model_input["positional_masks"] = prepared.rtc.positional_masks
            model_kwargs.update(
                prefix_actions=prepared.rtc.prefix.actions,
                inference_delay=prepared.rtc.prefix.inference_delay,
            )
        with ScopeTimer("generate_flow_action"):
            return self.model.generate_flow_action(
                action_horizon=self.config.action_horizon,
                action_dim=self.config.action_dim,
                num_inference_timesteps=prepared.num_inference_timesteps,
                padding_action=prepared.padding_action,
                **model_kwargs,
                **model_input,
            )

    def _pack_batch(self, prepared: Qwen2_5PreparedInput):
        model_input = prepared.model_input
        padding_action = compute_padding_action(self.normalizers, model_input)
        rtc_batch = prepared.rtc_batch
        rtc = None
        if rtc_batch is not None:
            prefix = self._prepare_action_prefix_batch(rtc_batch, model_input)
            rtc = self._build_rtc_model_context(prefix, model_input)
        num_steps = self.config.num_inference_timesteps
        if rtc_batch is not None:
            num_steps = rtc_batch.num_steps or num_steps
        return TorchPreparedBatch(
            batch_size=prepared.batch_size,
            model_input=model_input,
            padding_action=padding_action,
            num_inference_timesteps=num_steps,
            rtc=rtc,
        )

    def _prepare_action_prefix_batch(self, batch: RtcBatch, model_input):
        return prepare_action_prefix_batch(
            batch,
            normalizers=self.normalizers,
            dataset_names=model_input["dataset_names"],
            device=model_input["input_ids"].device,
        )

    def _build_rtc_model_context(self, prefix, model_input):
        delay = prefix.inference_delay
        flow_mask = model_input["moe_token_types"] == 1
        positional_masks = dict(model_input.get("positional_masks", {}) or {})
        positional_masks["flow_block_id"] = torch.where(
            flow_mask,
            torch.zeros_like(flow_mask, dtype=torch.long),
            torch.full_like(flow_mask, -1, dtype=torch.long),
        )
        pinned = torch.zeros_like(flow_mask)
        for row in range(flow_mask.shape[0]):
            positions = torch.where(flow_mask[row])[0]
            pinned[row, positions[:delay]] = True
        positional_masks["rtc_pinned"] = pinned
        rope_gap = get_wallx_rtc_rope_gap(self.config.train_config)
        if rope_gap > 0:
            positional_masks["rtc_rope_gap"] = rope_gap
        return QwenRtcModelContext(
            prefix=prefix,
            positional_masks=positional_masks,
        )

    def infer_batch(self, prepared: Qwen2_5PreparedInput) -> list[dict]:
        """Pack, execute and unpack one Qwen2.5 batch."""

        native_batch = self._pack_batch(prepared)
        model_output = self.sample(native_batch)
        return unpack_model_outputs(model_output, native_batch.batch_size)

    def reset(self):
        pass

    @property
    def metadata(self):
        return {
            "engine": self.implementation,
            "checkpoint_path": self.config.checkpoint_path,
            "features": {"flow": True},
            "capabilities": {"rtc": True},
        }


__all__ = ["OverlayEngine", "QwenRtcModelContext"]
