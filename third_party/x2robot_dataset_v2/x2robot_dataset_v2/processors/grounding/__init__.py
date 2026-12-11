"""Grounding processor package."""

from x2robot_dataset_v2.processors.grounding.base import *  # noqa: F401,F403
from x2robot_dataset_v2.processors.grounding.grounding_processor import *  # noqa: F401,F403

# Self-register into the unified factory registry
from x2robot_dataset_v2.processors import register_processor_factory
from x2robot_dataset_v2.processors.grounding.base import BaseGroundingProcessor
register_processor_factory("grounding", BaseGroundingProcessor.from_config)
