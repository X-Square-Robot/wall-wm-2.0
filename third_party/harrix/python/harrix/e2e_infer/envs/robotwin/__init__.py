"""RoboTwin simulator package.

Layout (the per-simulator contract):
  params.py  eval-config subsection, dependency-free
  env.py     ``RobotwinEnv`` -- the registered ``BaseEnv``
  utils.py   RoboTwin observation encoding and rotation-format helpers

Params register unconditionally so a host without RoboTwin can still parse a
RoboTwin YAML; the env class registers behind ``load_env_module``'s ImportError
guard.
"""

from harrix.e2e_infer.envs.registry import load_env_module, register_env_params
from harrix.e2e_infer.envs.robotwin.params import RobotwinEnvParams

register_env_params("robotwin", RobotwinEnvParams)
load_env_module("robotwin", f"{__name__}.env")

__all__ = ["RobotwinEnvParams"]
