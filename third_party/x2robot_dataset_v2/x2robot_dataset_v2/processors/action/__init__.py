"""Action processor package."""

from x2robot_dataset_v2.processors.action.base import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.action.action_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.action.vga_event_action_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.action.chunk_relative_ee20_action_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.action.mixed_ee20_action_processor import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.action.rl_action_processor import *  # noqa: F401,F403

# Self-register into the unified factory registry
from x2robot_dataset_v2.processors import register_processor_factory
from x2robot_dataset_v2.processors.action.base import BaseActionProcessor

register_processor_factory("action", BaseActionProcessor.from_config)
