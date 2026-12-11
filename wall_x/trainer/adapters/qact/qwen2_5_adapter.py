"""Qwen2.5 VLA adapter — variant-specific overrides on top of VLAdapter."""

from wall_x.trainer.adapters.vla_model_adapter import VLAdapter


class Qwen2_5Adapter(VLAdapter):
    MODEL_TYPE = "qwen2_5"

    @classmethod
    def model_class(cls):
        from wall_x.model.qact.qwen2_5 import Qwen2_5_VLMoEForAction

        return Qwen2_5_VLMoEForAction

    @classmethod
    def config_class(cls):
        from wall_x.model.qact.qwen2_5 import Qwen2_5_VLConfig

        return Qwen2_5_VLConfig

    @classmethod
    def inference_model_class(cls):
        # 推理 opt 引擎（KV cache + CUDA Graph）由 harrix 提供，推理走 harrix adapter。
        # 这里绝不回退 vanilla：vanilla 在 batch>1 flow 推理下产坏动作，
        # 静默降级会把断裂伪装成精度问题。
        raise RuntimeError(
            "wall_x 不再内置推理 opt 引擎，请走 harrix 推理路径"
            "（引擎在 harrix.model_executors.qwen2_5.engines）"
        )

    def get_transformer_layer_cls(self):
        layer_classes = set()
        try:
            from transformers.models.qwen2_vl.modeling_qwen2_vl import (
                Qwen2VLDecoderLayer,
            )

            layer_classes.add(Qwen2VLDecoderLayer)
        except ImportError:
            pass
        try:
            from wall_x.model.qact.qwen2_5.modeling_qwen2_5_vl import (
                Qwen2_5_VLDecoderLayer,
            )

            layer_classes.add(Qwen2_5_VLDecoderLayer)
        except ImportError:
            pass
        return layer_classes if layer_classes else None

    @staticmethod
    def log_attention_implementation(logger, model):
        logger.info(
            f"*** model attention implementation: "
            f"{model.model._attn_implementation} ***"
        )
        logger.info(
            f"*** model.visual attention implementation: "
            f"{model.visual.config._attn_implementation} ***"
        )
