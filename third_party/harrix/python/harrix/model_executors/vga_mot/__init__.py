"""vga_mot model-family executor package.

``create_executor`` is the family's only public entry point. It is a new
family, not a second VGA track: VGA's postprocessor does one
``action_normalizer.unnormalize_data(...)`` with no chunk-relative or
per-chunk-anchor concept, while MoT's engine returns per-chunk deltas
relative to each chunk's own start plus an anchor to reconstruct absolute
pose (see ``postprocessing.py``) -- a different numeric conversion, which is
harrix's own criterion for a new family (``model_executors/base.py``'s
module docstring). That conversion can also carry a
non-linear step: a checkpoint trained on the shared physical scale predicts a
translation delta whose LENGTH was companded through ``a*asinh(r/a)``, and
``postprocessing.py`` expands it back before anything treats it as a
displacement. Anyone decoding a vga_mot action outside that postprocessor
(an offline open-loop harness, a debugging script) has to do the same --
``unnormalize_data`` alone is no longer the whole decode.

The one track today is ``wallx`` (config value and directory both -- a
single-track family has no choice to name, so the config value falls back
to naming the lineage, same as VGA's own ``native``). It wraps wall_x's
``MotChunkARPolicy`` verbatim. A future harrix-owned ``native`` track can
land beside it without moving anything preprocessing/postprocessing/spec/
deployment already own -- those four vary per family, not per track.
"""

from __future__ import annotations

from harrix.model_executors.vga_mot.request import VgaMotRequest

_ENGINE_TRACKS = ("wallx",)


def create_executor(model_config, *, engine):
    """Build the vga_mot family lifecycle around one explicit engine.

    The engine is built from ``model_spec.checkpoint_path`` via
    ``WallxEngine.from_checkpoint``.
    """

    if engine not in _ENGINE_TRACKS:
        raise ValueError(
            f"Unknown vga_mot engine {engine!r}; expected one of {_ENGINE_TRACKS}"
        )

    # serving's shared ModelServingConfig names this field `device`; every
    # other family (vga, qwen2_5, qwen3_5 -- see their own __init__.py)
    # projects it to `model_device` at this same create_executor boundary
    # before handing the config on to spec resolution. vga_mot has no
    # separate InferConfig layer of its own to do that projection in (spec.py
    # reads `model_config` directly), so it happens here instead. A config
    # that already names `model_device` (offline scripts, this family's own
    # tests) is left alone.
    if not hasattr(model_config, "model_device") and hasattr(model_config, "device"):
        model_config.model_device = model_config.device

    # Imports stay inside the factory so a consumer of a submodule alone
    # (e.g. this family's deployment/spec parsing) never pulls torch/wall_x
    # transitively -- see this package's import-boundary test.
    from harrix.model_executors.base import ComposedExecutor
    from harrix.model_executors.vga_mot.postprocessing import VgaMotOutputPostprocessor
    from harrix.model_executors.vga_mot.preprocessing import VgaMotInputPreprocessor
    from harrix.model_executors.vga_mot.spec import VgaMotModelSpec
    from harrix.utils.infer_logger import InferLogger

    logger = InferLogger.get_model_logger("VgaMotExecutor")
    model_spec = VgaMotModelSpec.load(model_config, logger=logger)

    from harrix.model_executors.vga_mot.engines.wallx import WallxEngine

    wallx_engine = WallxEngine.from_checkpoint(model_spec)

    return ComposedExecutor(
        family="vga_mot",
        preprocessor=VgaMotInputPreprocessor(model_spec),
        engine=wallx_engine,
        postprocessor=VgaMotOutputPostprocessor(model_spec),
    )


__all__ = ["VgaMotRequest", "create_executor"]
