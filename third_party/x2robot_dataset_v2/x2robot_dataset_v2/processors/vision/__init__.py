"""Vision processor package."""

from importlib import import_module

from x2robot_dataset_v2.processors.vision.base import (
    VISION_PROCESSOR_REGISTRY,
    BaseVisionProcessor,
    VisionProcessorMixin,
    register_vision_processor,
    smart_resize,
)
from x2robot_dataset_v2.processors.vision.video_vision_processor import (
    VideoVisionProcessor,
    VisionProcessor,
)
from x2robot_dataset_v2.processors.vision.multimodal_vision_processor import (
    MultimodalVisionProcessor,
)
from x2robot_dataset_v2.processors.vision.multimodal_jsonl_vision_processor import (
    MultimodalJsonlVisionProcessor,
)

_LAZY_EXPORTS = {
    "Pi05VideoVisionProcessor": (
        "x2robot_dataset_v2.processors.vision.pi05_video_vision_processor",
        "Pi05VideoVisionProcessor",
    ),
    "Qwen3_5VideoVisionProcessor": (
        "x2robot_dataset_v2.processors.vision.qwen3_5_vision_processor",
        "Qwen3_5VideoVisionProcessor",
    ),
    "FastWAMVideoProcessor": (
        "x2robot_dataset_v2.processors.vision.fastwam_video_processor",
        "FastWAMVideoProcessor",
    ),
    "VGGTVisionProcessor": (
        "x2robot_dataset_v2.processors.vision.vggt_vision_processor",
        "VGGTVisionProcessor",
    ),
}


def __getattr__(name):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value

# Self-register into the unified factory registry
from x2robot_dataset_v2.processors import register_processor_factory
register_processor_factory("vision", BaseVisionProcessor.from_config)


def _build_vggt_vision_processor(cfg):
    from x2robot_dataset_v2.processors.vision.vggt_vision_processor import (
        VGGTVisionProcessor,
    )

    return VGGTVisionProcessor.from_config(cfg)


register_processor_factory("vggt_vision", _build_vggt_vision_processor)

__all__ = [
    "VISION_PROCESSOR_REGISTRY",
    "BaseVisionProcessor",
    "VisionProcessorMixin",
    "register_vision_processor",
    "smart_resize",
    "VideoVisionProcessor",
    "VisionProcessor",
    "MultimodalVisionProcessor",
    "MultimodalJsonlVisionProcessor",
    "Pi05VideoVisionProcessor",
    "Qwen3_5VideoVisionProcessor",
    "FastWAMVideoProcessor",
    "VGGTVisionProcessor",
]
