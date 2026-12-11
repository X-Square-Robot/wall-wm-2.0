"""Track A engine: follow the wall-x training model class verbatim.

Algorithm-side changes land in wall_x and take effect here on the next
deployment without any harrix change. Capabilities this track cannot serve
are declared false in ``metadata`` and rejected fail-loud, never silently.
"""

from __future__ import annotations
from harrix.model_executors.qwen_vlact import ACTION_SPACE_CHECKPOINT

from harrix.model_executors.qwen2_5.engines.common import (
    TorchPreparedBatch,
    compute_padding_action,
    finalize_model,
    load_checkpoint_state_dict,
    unpack_model_outputs,
)
from harrix.model_executors.qwen2_5.preprocessing import Qwen2_5PreparedInput
from wall_x.utils.timers import ScopeTimer
from harrix.model_executors.qwen2_5.contract import Qwen2_5Engine


class WallxEngine(Qwen2_5Engine):
    """Execute Qwen2.5 through the wall-x training model ABI."""

    #: wall_x's model code converts; following it is this track's purpose.
    action_space = ACTION_SPACE_CHECKPOINT

    implementation = "vanilla"

    def __init__(self, config, *, processor, tokenizer_mixin, normalizers, logger):
        self.config = config
        if config.enable_cuda_graph:
            raise ValueError(
                "the vanilla Qwen2.5 track does not capture CUDA graphs; set "
                "model.enable_cuda_graph to false or unset, or use "
                "engine='optimized'"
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
        if model_type != "qwen2_5":
            raise ValueError(f"Qwen2.5 engine received model_type={model_type!r}")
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
        with ScopeTimer("generate_flow_action"):
            return self.model.generate_flow_action(
                action_horizon=self.config.action_horizon,
                action_dim=self.config.action_dim,
                num_inference_timesteps=prepared.num_inference_timesteps,
                padding_action=prepared.padding_action,
                **prepared.model_input,
            )

    def _pack_batch(self, prepared: Qwen2_5PreparedInput):
        model_input = prepared.model_input
        padding_action = compute_padding_action(self.normalizers, model_input)
        rtc_batch = prepared.rtc_batch
        if rtc_batch is not None:
            raise ValueError("Qwen2.5 RTC requires the optimized Harrix engine")
        return TorchPreparedBatch(
            batch_size=prepared.batch_size,
            model_input=model_input,
            padding_action=padding_action,
            num_inference_timesteps=self.config.num_inference_timesteps,
        )

    def infer_batch(self, prepared: Qwen2_5PreparedInput) -> list[dict]:
        """Pack, execute and unpack one Qwen2.5 batch."""

        if prepared.batch_size > 1:
            # The wall-x flow path produces bad actions at batch_size > 1
            # rather than failing, so the batch has to be refused before it
            # executes. This engine is the whole vanilla track, which is why
            # the check needs no test on which implementation is running.
            raise ValueError(
                "Qwen2.5 vanilla inference does not support batch_size > 1; "
                "use engine='optimized' or configure "
                "replica.batching.max_batch_size=1"
            )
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
