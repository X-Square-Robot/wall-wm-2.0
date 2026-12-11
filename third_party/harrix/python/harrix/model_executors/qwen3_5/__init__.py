"""Build a Qwen3.5 executor around the Wall-X model."""

from __future__ import annotations


def create_executor(model_config, *, engine=None):
    if engine not in (None, "vanilla"):
        raise ValueError(f"Qwen3.5 requires engine='vanilla', got {engine!r}")
    from harrix.model_executors.base import ComposedExecutor
    from harrix.model_executors.qwen_vlact.spec import QwenVLActModelSpec
    from harrix.model_executors.config import InferConfig
    from harrix.model_executors.qwen3_5.engines.wallx import WallxEngine
    from harrix.model_executors.qwen3_5.postprocessing import Qwen3_5OutputPostprocessor
    from harrix.model_executors.qwen3_5.preprocessing import (
        Qwen3_5InputPreprocessor,
        Qwen3_5NormalizerBundle,
    )
    from harrix.utils.infer_logger import InferLogger
    from wall_x.trainer.trainer_utils import load_wallx_processors
    from wall_x.utils.constant import (
        action_statistic_dof as default_action_statistic_dof,
    )

    # Explicit rather than projected: this is the whole of what the launch
    # section hands the family, and the two spellings that differ -- device /
    # model_device, training_config_path / train_config_path -- are visible
    # here instead of in an alias table one layer away.
    config = InferConfig(
        checkpoint_path=model_config.checkpoint_path,
        train_config_path=model_config.training_config_path,
        # The eval adapter builds this section too, and has no device of its
        # own to name -- it always runs on the accelerator it was started on.
        model_device=getattr(model_config, "device", None) or "cuda",
        # Only when the deployment named one: InferConfig assigns whatever it
        # is given, so passing None here would replace its default list with
        # nothing and the preprocessor would fail on tuple(None).
        **(
            {"cam_names": model_config.cam_names}
            if getattr(model_config, "cam_names", None)
            else {}
        ),
        # Same rule as cam_names: InferConfig owns the default, so an unset
        # one must not arrive as None.
        **({"norm_key": model_config.norm_key} if model_config.norm_key else {}),
        action_horizon=model_config.action_horizon,
        action_dim=model_config.action_dim,
        delta_action=model_config.delta_action,
        num_inference_timesteps=model_config.num_inference_timesteps,
        enable_cuda_graph=model_config.enable_cuda_graph,
    )
    model_type = config.train_config.get("model_type")
    if model_type != "qwen3_5":
        raise ValueError(
            "qwen3_5 family executor requires a qwen3_5 checkpoint, got "
            f"model_type={model_type!r}"
        )
    logger = InferLogger.get_model_logger(WallxEngine.__name__)
    normalizers = Qwen3_5NormalizerBundle.load(config, logger)
    processors = load_wallx_processors(
        config.train_config,
        action_statistic_dof=default_action_statistic_dof,
        device=getattr(config, "model_device", "cuda"),
    )
    preprocessor = Qwen3_5InputPreprocessor(
        config,
        processor=processors["processor"],
        normalizers=normalizers,
        logger=logger,
    )
    torch_engine = WallxEngine(
        config,
        processor=processors["processor"],
        tokenizer_mixin=processors.get("tokenizer_mixin"),
        normalizers=normalizers,
        logger=logger,
    )
    return ComposedExecutor(
        family="qwen3_5",
        preprocessor=preprocessor,
        engine=torch_engine,
        postprocessor=Qwen3_5OutputPostprocessor(
            QwenVLActModelSpec.load(config),
            normalizers=normalizers,
            # The engine states which space it returns; the decoder converts
            # only if it must. Read here rather than inside the decoder so a
            # track and its consumer cannot drift apart unnoticed.
            action_space=torch_engine.action_space,
            delta_action=config.delta_action,
        ),
    )


__all__ = ["create_executor"]
