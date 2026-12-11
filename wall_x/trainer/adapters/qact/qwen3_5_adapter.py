"""Qwen3.5 VLA adapter with variant-specific overrides on top of VLAdapter."""

from wall_x.trainer.adapters.vla_model_adapter import VLAdapter


class Qwen3_5Adapter(VLAdapter):
    MODEL_TYPE = "qwen3_5"

    @classmethod
    def model_class(cls):
        from wall_x.model.qact.qwen3_5 import Qwen3_5_VLAForConditionalGeneration

        return Qwen3_5_VLAForConditionalGeneration

    @classmethod
    def config_class(cls):
        from wall_x.model.qact.qwen3_5 import Qwen3_5Config

        return Qwen3_5Config

    @property
    def default_action_lr_keywords(self) -> list[str]:
        # qwen3_5 has its own action-expert naming scheme (vs qwen2_5/qwen3).
        return [
            "action_preprocessor",
            "action_processor",
            "q_proj_action",
            "k_proj_action",
            "v_proj_action",
            "o_proj_action",
            "mlp_action_expert",
            "input_layernorm_action",
            "post_attention_layernorm_action",
            "norm_action",
        ]

    def get_transformer_layer_cls(self):
        layer_classes = set()
        try:
            from wall_x.model.qact.qwen3_5.modeling_qwen3_5_act import (
                Qwen3_5VLADecoderLayer,
            )

            layer_classes.add(Qwen3_5VLADecoderLayer)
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
