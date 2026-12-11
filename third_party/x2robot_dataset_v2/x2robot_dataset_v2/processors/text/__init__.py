"""Text processor sub-package."""

from x2robot_dataset_v2.processors.text.base import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.multimodal_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.multimodal_jsonl_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.wallx_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.wallx_subtask_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.wallx_task_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.latent_wam_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.fastwam_t5_cache import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.vg_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.vg_window_caption_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.vg_event_task_caption_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.vg_task_state_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.vg_fixed_caption_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.vg_mixed_caption_text_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.text.unified import *  # noqa: F401,F403

# Self-register into the unified factory registry
from x2robot_dataset_v2.processors import register_processor_factory
from x2robot_dataset_v2.processors.text.unified import TextProcessor
register_processor_factory("text", TextProcessor.from_config)
