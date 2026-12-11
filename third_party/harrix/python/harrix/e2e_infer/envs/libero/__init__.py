"""LIBERO simulator package.

Layout (the per-simulator contract):
  params.py  eval-config subsection, dependency-free
  env.py     ``LiberoEnv`` -- the registered ``BaseEnv``
  sim.py     LIBERO benchmark / robosuite engine helpers
  codec.py   env<->adapter payload encoding (NumPy only)

Params register unconditionally so a host without LIBERO can still parse a
LIBERO YAML; the env class registers behind ``load_env_module``'s ImportError
guard.
"""

from harrix.e2e_infer.envs.libero.params import LiberoEnvParams
from harrix.e2e_infer.envs.registry import load_env_module, register_env_params

register_env_params("libero", LiberoEnvParams)
load_env_module("libero", f"{__name__}.env")

__all__ = ["LiberoEnvParams"]
