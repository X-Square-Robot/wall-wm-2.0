"""generators -- data-independent random quantity generators.

YAML-driven construction::

    dataset:
      generators:
        - type: flow_time
          output_key: sample_time
          requires_key: action_chunk
          params:
            schedule: beta
            alpha: 1.5
        - type: noise
          output_key: noise
          requires_key: action_chunk
          params:
            shape: [32, 14]

Programmatic usage::

    from x2robot_dataset_v2.generators import Generator

    generators = Generator.build_generators(cfg["dataset"]["generators"])
"""

from x2robot_dataset_v2.generators.base import (
    GENERATOR_REGISTRY,
    Generator,
    register_generator,
)
from x2robot_dataset_v2.generators.cfg_mask import CFGMaskGenerator
from x2robot_dataset_v2.generators.ddpm_time import DDPMTimeGenerator
from x2robot_dataset_v2.generators.flow_time import FlowTimeGenerator
from x2robot_dataset_v2.generators.noise import NoiseGenerator

__all__ = [
    "Generator",
    "GENERATOR_REGISTRY",
    "register_generator",
    "FlowTimeGenerator",
    "DDPMTimeGenerator",
    "NoiseGenerator",
    "CFGMaskGenerator",
]
