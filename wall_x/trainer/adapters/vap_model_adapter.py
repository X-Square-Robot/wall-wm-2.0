"""FSDP adapter for the opt-in VAP model type."""

import inspect
import os

import torch

from wall_x.model.vap.runtime.backbone import load_wan22_5b_video_base
from wall_x.trainer.adapters.vap_base_adapter import VAPBaseAdapter

from wall_x.model.vap.training import VAPTrainingModel
from wall_x.model.vap.metrics import output_metrics_level, reduce_vap_output_metrics


class VAPAdapter(VAPBaseAdapter):
    MODEL_TYPE = "vap"

    def collect_output_stats(
        self, outputs, step_stats, reduce_tensor_fn, true_gather_fn,
        tokenizer_mixin=None,
    ):
        level = output_metrics_level()
        setting = os.environ.get("VAP_PACKED_LOG_METRICS", "0")
        if setting not in {"0", "1"}:
            raise ValueError("VAP_PACKED_LOG_METRICS must be 0 or 1")
        if setting == "0":
            return super().collect_output_stats(
                outputs, step_stats, reduce_tensor_fn, true_gather_fn, tokenizer_mixin
            )
        step_stats.update(reduce_vap_output_metrics(
            outputs, num_chunks=self.cfg.model.num_interleave_chunks,
            reduce_tensor_fn=reduce_tensor_fn,
            level=level,
        ))

    def _validate_config_contract(self, *, validate_checkpoint_initialization=True):
        if validate_checkpoint_initialization:
            from wall_x.model.vap.configure import validate_checkpoint_architecture
            from wall_x.model.vap.runtime.text_conditioning import text_init_missing_keys

            config = {
                "model": vars(self.cfg.model),
                "checkpoint": vars(self.cfg.checkpoint),
            }
            validate_checkpoint_architecture(config)
            # Older VAP adapters only check cache-backed text, not online
            # Qwen. VAP owns its checkpoint/text contract on both versions.
            required = text_init_missing_keys(config)
            allowed = self.cfg.checkpoint.model_init_allowed_missing_keys
            if not set(required).issubset(allowed):
                raise ValueError(
                    "VAP checkpoint is missing an explicit text initialization allowance"
                )
        parent_validate = super()._validate_config_contract
        if (
            "validate_checkpoint_initialization"
            in inspect.signature(parent_validate).parameters
        ):
            parent_validate(
                validate_checkpoint_initialization=validate_checkpoint_initialization
            )
        elif validate_checkpoint_initialization:
            # The stable legacy VAP adapter has a no-argument validator.
            # Do not alter that shared implementation to support this model.
            parent_validate()
        else:
            raise NotImplementedError(
                "Installed VAPBaseAdapter cannot skip checkpoint initialization validation"
            )

    def create_model(
        self,
        processor,
        tokenizer_mixin,
        model_config,
        *,
        validate_checkpoint_initialization=True
    ):
        del processor, tokenizer_mixin
        self._validate_config_contract(
            validate_checkpoint_initialization=validate_checkpoint_initialization
        )
        from wall_x.model.fp8_core.fp8_switch import (
            PATH_MXFP8,
            describe,
            mxfp8_backend,
            mxfp8_block,
            require_mxfp8_support,
            resolve_precision_path,
        )
        path = resolve_precision_path()
        if path == PATH_MXFP8:
            require_mxfp8_support()
        pipeline = load_wan22_5b_video_base(
            model_config, device="cpu", torch_dtype=torch.bfloat16
        )
        model = VAPTrainingModel.from_wan_pipeline(
            pipeline,
            model_config,
            action_dim=self.cfg.action_dim,
            state_dim=self.cfg.propri_dim,
        )
        # Precision path switch: bf16 (default) or mxfp8 (DeepGEMM).
        # Both stay reachable in the original checkout; a bad value raises instead of guessing.
        # Conversion is reached only when the original full implementation is present.
        print(describe(), flush=True)
        if path == PATH_MXFP8:
            from wall_x.model.fp8_core.vap_integration import (
                build_fp8_config,
                convert_vap_model_to_fp8,
            )

            _cfg = build_fp8_config(
                fwd_backend=mxfp8_backend(),
                mx_block=mxfp8_block(),
            )
            convert_vap_model_to_fp8(model, _cfg, verbose=True)
        return model

    def get_transformer_layer_cls(self):
        from wall_x.model.vap.block import VAPBlock

        return VAPBlock
