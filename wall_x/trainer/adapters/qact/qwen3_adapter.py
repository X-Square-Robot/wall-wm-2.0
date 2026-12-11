"""Qwen3 VLA adapter with variant-specific overrides on top of VLAdapter."""

from wall_x.trainer.adapters.vla_model_adapter import VLAdapter


class Qwen3Adapter(VLAdapter):
    MODEL_TYPE = "qwen3"

    @classmethod
    def model_class(cls):
        from wall_x.model.qact.qwen3 import Qwen3_VLMoEForAction

        return Qwen3_VLMoEForAction

    @classmethod
    def config_class(cls):
        from wall_x.model.qact.qwen3 import Qwen3VLConfig

        return Qwen3VLConfig

    def get_transformer_layer_cls(self):
        layer_classes = set()
        try:
            from wall_x.model.qact.qwen3.modeling_qwen_3_vl import (
                Qwen3DecoderLayer,
            )

            layer_classes.add(Qwen3DecoderLayer)
        except ImportError:
            pass
        return layer_classes if layer_classes else None

    @staticmethod
    def log_attention_implementation(logger, model):
        logger.info(
            f"*** model attention implementation: "
            f"{model.model.language_model.config._attn_implementation} ***"
        )
        logger.info(
            f"*** model.visual attention implementation: "
            f"{model.model.visual.config._attn_implementation} ***"
        )
