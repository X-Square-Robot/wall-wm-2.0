"""Run Qwen3.5 inference with the Wall-X model class."""

from __future__ import annotations
from harrix.model_executors.qwen_vlact import ACTION_SPACE_CHECKPOINT

import torch

from harrix.model_executors.qwen3_5.engines.common import (
    TorchPreparedBatch,
    finalize_model,
    load_checkpoint_state_dict,
    unpack_model_outputs,
    validate_action_layout,
)
from harrix.model_executors.qwen3_5.preprocessing import Qwen3_5PreparedInput
from wall_x.utils.timers import ScopeTimer
from harrix.model_executors.qwen3_5.contract import Qwen3_5Engine


class WallxEngine(Qwen3_5Engine):
    """Execute Qwen3.5 through the wall-x training model ABI."""

    #: wall_x's model code converts; following it is this track's purpose.
    action_space = ACTION_SPACE_CHECKPOINT

    implementation = "vanilla"

    def __init__(self, config, *, processor, tokenizer_mixin, normalizers, logger):
        self.config = config
        if config.enable_cuda_graph:
            raise ValueError(
                "Qwen3.5 requires model.enable_cuda_graph=false"
            )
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
        if model_type != "qwen3_5":
            raise ValueError(f"Qwen3.5 engine received model_type={model_type!r}")
        self.model_class = adapter_cls.model_class()
        self.model = self.model_class(
            self.config.model_config,
            self.processor,
            self.tokenizer_mixin,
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
        # Qwen3.5 derives its own zero start state, so no padding_action is
        # passed. Training runs under bf16 autocast and the model keeps selected
        # normalization parameters in fp32; calling it without autocast raises a
        # bf16/float LayerNorm dtype mismatch.
        generate_kwargs = {
            "action_horizon": self.config.action_horizon,
            "action_dim": self.config.action_dim,
            "num_inference_timesteps": prepared.num_inference_timesteps,
            **prepared.model_input,
        }
        device_type = str(self.config.model_device).split(":", 1)[0]
        with ScopeTimer("generate_flow_action"):
            if device_type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return self.model.generate_flow_action(**generate_kwargs)
            return self.model.generate_flow_action(**generate_kwargs)

    def _pack_batch(self, prepared: Qwen3_5PreparedInput):
        model_input = prepared.model_input
        validate_action_layout(model_input)
        rtc_batch = prepared.rtc_batch
        if rtc_batch is not None:
            raise ValueError("Qwen3.5 requires a synchronous action request")
        return TorchPreparedBatch(
            batch_size=prepared.batch_size,
            model_input=model_input,
            num_inference_timesteps=self.config.num_inference_timesteps,
        )

    def infer_batch(self, prepared: Qwen3_5PreparedInput) -> list[dict]:
        """Pack, execute and unpack one Qwen3.5 batch."""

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
            "capabilities": {"rtc": False},
        }


__all__ = ["WallxEngine"]
