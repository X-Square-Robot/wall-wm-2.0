"""x2robot_dataset_v2 - Random-access robot dataset for distributed embodied AI training.

Each YAML entry maps to a **DataSource**.
"""

__version__ = "0.1.0"

from x2robot_dataset_v2.log import set_log_level

from x2robot_dataset_v2.cache import EpisodeCache
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.common.torch_multiprocessing import (
    configure_file_descriptor_limit,
    configure_torch_multiprocessing_sharing,
)
from x2robot_dataset_v2.common.window_config import WindowConfig
from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
from x2robot_dataset_v2.filters import (
    FILTER_PRIORITY,
    AngleOutlierFilter,
    BaseFilter,
    EventClipFilter,
    FilterChain,
    RejectFilter,
    ReportFilter,  # backward-compat alias of RejectFilter
    StaticFrameFilter,
    TakeoverFilter,
)
from x2robot_dataset_v2.generators import (
    CFGMaskGenerator,
    DDPMTimeGenerator,
    FlowTimeGenerator,
    Generator,
    NoiseGenerator,
)
from x2robot_dataset_v2.processors.base import Processor
from x2robot_dataset_v2.processors.action import ActionProcessor, RLActionProcessor
from x2robot_dataset_v2.processors.epilogue import (
    EPILOGUE_REGISTRY,
    EpilogueProcessor,
    MultimodalEpilogueProcessor,
    VGEpilogueProcessor,
    VLAEpilogueProcessor,
    WallxEpilogueProcessor,
    register_epilogue,
)
from x2robot_dataset_v2.processors.grounding import GroundingProcessor
from x2robot_dataset_v2.processors.vision import (
    VisionProcessor,
    BaseVisionProcessor,
    VISION_PROCESSOR_REGISTRY,
    register_vision_processor,
)
from x2robot_dataset_v2.processors.text import (
    TEXT_PROCESSOR_REGISTRY,
    BaseTextProcessor,
    MultimodalTextProcessor,
    TextProcessor,
    register_text_processor,
)
from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from x2robot_dataset_v2.samplers.frame_sampler import (
    BaseSampler,
    SAMPLER_REGISTRY,
    SamplerContext,
    register_sampler,
    X2RobotSampler,
)
from x2robot_dataset_v2.samplers.task_balance import (
    TASK_BALANCE_REGISTRY,
    CosineWarmupBalance,
    PowerLawBalance,
    StaticCountBalance,
    TaskBalanceStrategy,
)
from x2robot_dataset_v2.strategies.window_strategy import (
    STRATEGY_REGISTRY,
    ActionChunkStrategy,
    FixedWindowStrategy,
    WindowStrategy,
    RTCStrategy,
    register_strategy,
)

from x2robot_dataset_v2 import examples  # noqa: F401 -- built-in YAML configs

# RL data sources（buffers/ReplayBuffer 等已迁出到 wall_x.rl.buffers，本库只留数据源）
from x2robot_dataset_v2.rl_sources import (
    RLDataSource,
    RLDataSourceError,
    RawEpisode,
    EpisodeMetainfo,
    ConsistencyVerdict,
    MarkConsumedResult,
)

__all__ = [
    "set_log_level",
    "configure_file_descriptor_limit",
    "configure_torch_multiprocessing_sharing",
    "examples",
    "EpisodeCache",
    "Episode",
    "WindowConfig",
    "X2RobotDataset",
    "X2RobotFrameDecoder",
    "DataSource",
    "X2RobotFrameIndex",
    "BaseSampler",
    "SAMPLER_REGISTRY",
    "register_sampler",
    "X2RobotSampler",
    # Filters
    "BaseFilter",
    "FilterChain",
    "RejectFilter",
    "ReportFilter",  # alias of RejectFilter
    "StaticFrameFilter",
    "TakeoverFilter",
    "AngleOutlierFilter",
    "EventClipFilter",
    "FILTER_PRIORITY",
    # Processors
    "Processor",
    "VisionProcessor",
    "BaseVisionProcessor",
    "VISION_PROCESSOR_REGISTRY",
    "register_vision_processor",
    "TextProcessor",
    "BaseTextProcessor",
    "MultimodalTextProcessor",
    "TEXT_PROCESSOR_REGISTRY",
    "register_text_processor",
    "ActionProcessor",
    "RLActionProcessor",
    "GroundingProcessor",
    "EpilogueProcessor",
    "WallxEpilogueProcessor",
    "VLAEpilogueProcessor",
    "VGEpilogueProcessor",
    "MultimodalEpilogueProcessor",
    "EPILOGUE_REGISTRY",
    "register_epilogue",
    # Generators
    "Generator",
    "FlowTimeGenerator",
    "DDPMTimeGenerator",
    "NoiseGenerator",
    "CFGMaskGenerator",
    # Sampling
    "SamplerContext",
    # Task balance strategies
    "TaskBalanceStrategy",
    "PowerLawBalance",
    "CosineWarmupBalance",
    "StaticCountBalance",
    "TASK_BALANCE_REGISTRY",
    "WindowStrategy",
    "FixedWindowStrategy",
    "ActionChunkStrategy",
    "RTCStrategy",
    "STRATEGY_REGISTRY",
    "register_strategy",
    # RL data sources（buffers 已迁出到 wall_x.rl.buffers）
    "RLDataSource",
    "RLDataSourceError",
    "RawEpisode",
    "EpisodeMetainfo",
    "ConsistencyVerdict",
    "MarkConsumedResult",
]
