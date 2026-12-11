"""VGA model-family executor package."""

from __future__ import annotations

from harrix.model_executors.vga.request import VGARequest

_ENGINE_TRACKS = ("native",)


def create_executor(model_config, *, engine):
    """Build the VGA family lifecycle around one explicit engine.

    Takes the launch config's VGA section and assembles the deployment from
    it. A caller already holding a VGAInferConfig passes it straight through:
    that is the resolved form, and the offline scripts build one directly.
    """

    if engine not in _ENGINE_TRACKS:
        raise ValueError(
            f"Unknown VGA engine {engine!r}; expected one of {_ENGINE_TRACKS}"
        )

    from harrix.model_executors.vga.postprocessing import VGAOutputPostprocessor
    from harrix.model_executors.vga.config import VGAInferConfig
    from harrix.model_executors.vga.engines.native.engine import NativeEngine
    from harrix.model_executors.vga.executor import VGAExecutor
    from harrix.model_executors.vga.preprocessing import VGAInputPreprocessor
    from harrix.model_executors.vga.spec import VGAModelSpec
    from harrix.utils.infer_logger import InferLogger

    if not isinstance(model_config, VGAInferConfig):
        if not hasattr(model_config, "__dict__"):
            raise TypeError(
                "VGA create_executor requires VGAInferConfig or a launch "
                f"config with named fields; got {type(model_config).__name__}"
            )
        from harrix.utils.config_paths import harrix_root

        # The section, in the nested shape the deployment parser reads. It was
        # a yaml of its own until the settings moved into the serving config;
        # the parser did not need to change, only where it is handed the same
        # mapping from.
        # Only what the deployment actually said. The parser distinguishes a
        # missing key from a null one: an omitted prompt_template defaults to
        # "{instruction}", while a present-but-None one fails its type check --
        # so forwarding every Optional field as-is turned "not written" into
        # "written wrong", and a config that used to be legal stopped loading.
        def _section(**values):
            return {
                name: value for name, value in values.items() if value is not None
            }

        model_config = VGAInferConfig(
            inference={
                "version": 2,
                "deployment": _section(manifest=model_config.deployment_manifest),
                "runtime": _section(
                    num_frames=model_config.num_frames,
                    skip_interval=model_config.skip_interval,
                    height=model_config.height,
                    width=model_config.width,
                    seed=model_config.seed,
                    action_sampling_steps=model_config.action_sampling_steps,
                    sync_action_denoising=model_config.sync_action_denoising,
                    enable_cuda_graph=model_config.enable_cuda_graph,
                ),
                "output": _section(video=model_config.output_video),
                "input": _section(
                    views=model_config.views,
                    prompt_template=model_config.prompt_template,
                ),
            },
            inference_base_dir=harrix_root(),
            checkpoint_path=model_config.checkpoint_path,
            model_device=model_config.device,
        )
    if model_config.output_video is not None and not isinstance(
        model_config.output_video, bool
    ):
        raise TypeError("VGA output_video must be a boolean")

    logger = InferLogger.get_model_logger("VGAExecutor")
    model_spec = VGAModelSpec.load(model_config, logger=logger)
    native_engine = NativeEngine(model_spec)
    default_decode_video = model_config.output_video
    if default_decode_video is None:
        default_decode_video = False
    return VGAExecutor(
        model_spec=model_spec,
        preprocessor=VGAInputPreprocessor(
            model_spec,
            default_action_sampling_steps=native_engine.action_sampling_steps,
            default_decode_video=default_decode_video,
        ),
        engine=native_engine,
        postprocessor=VGAOutputPostprocessor(model_spec),
    )


__all__ = ["VGARequest", "create_executor"]
