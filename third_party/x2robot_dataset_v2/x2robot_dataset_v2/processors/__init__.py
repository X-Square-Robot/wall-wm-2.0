"""Processors package -- pipeline-based data processing.

All processor configs live under the ``processors:`` namespace in YAML::

    dataset:
      processors:
        vision:    {type: default, params: {...}}
        text:      {type: embodied, params: {...}}
        action:    {type: default, params: {...}}
        grounding: {enabled: true}
        epilogue:  {type: vla, params: {...}}

The factory registry allows processors to self-register so that
``X2RobotDataset.from_config`` can build any processor from YAML::

    from x2robot_dataset_v2.processors import register_processor_factory

    register_processor_factory("my_proc", MyProcessor.from_config)

Globals: each processor config receives ``_globals`` from ``from_config``.
Processor params can explicitly reference shared values with
``params.use_globals``; ``resolve_params_with_globals`` resolves those
references into constructor params.
"""

from x2robot_dataset_v2.processors.base import Processor

# ---------------------------------------------------------------------------
# Unified processor factory registry (self-registration by sub-packages)
# ---------------------------------------------------------------------------

_PROCESSOR_FACTORY_REGISTRY = {}


def register_processor_factory(yaml_key, builder):
    """Register a processor builder for a YAML config key.

    After registration, ``X2RobotDataset.from_config`` will automatically
    pick up any YAML key matching *yaml_key* and build the processor via
    *builder(cfg_dict)*.

    Parameters
    ----------
    yaml_key :
        YAML config key (e.g. ``"action"``, ``"vision"``).
    builder :
        Callable that takes a config dict and returns a Processor instance.
    """
    _PROCESSOR_FACTORY_REGISTRY[yaml_key] = builder


# ---------------------------------------------------------------------------
# Import sub-packages (triggers self-registration via register_processor_factory)
# ---------------------------------------------------------------------------

from x2robot_dataset_v2.processors.vision import (  # noqa: E402
    VISION_PROCESSOR_REGISTRY,
    BaseVisionProcessor,
    MultimodalJsonlVisionProcessor,
    MultimodalVisionProcessor,
    VideoVisionProcessor,
    VisionProcessor,
    register_vision_processor,
    smart_resize,
)
from x2robot_dataset_v2.processors.text import (  # noqa: E402
    TEXT_PROCESSOR_REGISTRY,
    BaseTextProcessor,
    MultimodalJsonlTextProcessor,
    MultimodalTextProcessor,
    WallxSubtaskTextProcessor,
    TextProcessor,
    WallxTextProcessor,
    register_text_processor,
)
from x2robot_dataset_v2.processors.action import (  # noqa: E402
    ACTION_PROCESSOR_REGISTRY,
    ActionProcessor,
    BaseActionProcessor,
    register_action_processor,
)
from x2robot_dataset_v2.processors.grounding import (  # noqa: E402
    GROUNDING_PROCESSOR_REGISTRY,
    BaseGroundingProcessor,
    GroundingProcessor,
    register_grounding_processor,
)

try:
    from x2robot_dataset_v2.processors.epilogue import (  # noqa: E402
        EPILOGUE_REGISTRY,
        EpilogueProcessor,
        MultimodalEpilogueProcessor,
        VGAEpiloguePackingProcessor,
        VGAEpilogueProcessor,
        VGEpilogueProcessor,
        VLAEpilogueProcessor,
        WallxEpilogueProcessor,
        register_epilogue,
    )
    _has_epilogue = True
except ImportError:
    _has_epilogue = False

__all__ = [
    # Registry
    "Processor",
    "_PROCESSOR_FACTORY_REGISTRY",
    "register_processor_factory",
    # Vision
    "VisionProcessor",
    "VideoVisionProcessor",
    "MultimodalJsonlVisionProcessor",
    "MultimodalVisionProcessor",
    "BaseVisionProcessor",
    "VISION_PROCESSOR_REGISTRY",
    "register_vision_processor",
    "smart_resize",
    # Text
    "TextProcessor",
    "BaseTextProcessor",
    "MultimodalJsonlTextProcessor",
    "MultimodalTextProcessor",
    "WallxTextProcessor",
    "WallxSubtaskTextProcessor",
    "TEXT_PROCESSOR_REGISTRY",
    "register_text_processor",
    # Action
    "ActionProcessor",
    "BaseActionProcessor",
    "ACTION_PROCESSOR_REGISTRY",
    "register_action_processor",
    # Grounding
    "GroundingProcessor",
    "BaseGroundingProcessor",
    "GROUNDING_PROCESSOR_REGISTRY",
    "register_grounding_processor",
]

if _has_epilogue:
    __all__.extend([
        "EpilogueProcessor",
        "WallxEpilogueProcessor",
        "VLAEpilogueProcessor",
        "VGEpilogueProcessor",
        "VGAEpilogueProcessor",
        "VGAEpiloguePackingProcessor",
        "MultimodalEpilogueProcessor",
        "EPILOGUE_REGISTRY",
        "register_epilogue",
    ])
