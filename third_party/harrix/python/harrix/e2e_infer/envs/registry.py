"""Environment registry and factory.

A simulator registers two things under one name:

- its **config params dataclass** (``register_env_params``), from the package
  ``__init__`` so it is always available -- the shared config schema resolves
  ``env.<name>`` through it, and a host that cannot import the simulator must
  still be able to parse a YAML that targets it.
- its **env class** (``@register_env``), from the package's ``env`` module,
  imported through ``load_env_module`` so missing simulator deps degrade to a
  warning instead of taking the params registration down with them.

Nothing here enumerates simulators: ``envs/__init__.py`` discovers the packages.
"""

from __future__ import annotations

import importlib
import logging
from typing import Optional, Type

from harrix.e2e_infer.config import EvalConfig
from harrix.e2e_infer.envs.base import BaseEnv

logger = logging.getLogger(__name__)


_REGISTRY: dict[str, Type[BaseEnv]] = {}
_PARAMS_REGISTRY: dict[str, type] = {}


def register_env(name: str):
    def deco(cls: Type[BaseEnv]):
        if name in _REGISTRY:
            raise ValueError(
                f"env {name!r} already registered (cls={_REGISTRY[name].__name__})"
            )
        _REGISTRY[name] = cls
        return cls

    return deco


def register_env_params(name: str, params_cls: type) -> None:
    """Bind the ``env.<name>`` YAML subsection to ``params_cls``.

    Call this from the simulator package ``__init__`` (which must stay free of
    simulator imports): the config schema needs the params class even on a host
    where the env class itself cannot be imported.
    """
    registered = _PARAMS_REGISTRY.get(name)
    if registered is not None and registered is not params_cls:
        raise ValueError(
            f"env params for {name!r} already registered "
            f"(cls={registered.__name__})"
        )
    _PARAMS_REGISTRY[name] = params_cls


def load_env_module(name: str, module: str) -> None:
    """Import the module holding a simulator's ``@register_env`` class.

    Missing simulator deps (LIBERO/robosuite, RoboTwin/SAPIEN, ...) are expected
    on a host that only runs the other simulator, so ImportError is narrowed to a
    warning naming the sim: a *present-but-broken* module still surfaces its real
    traceback, and a skipped registration stays discoverable in the log instead
    of resurfacing later as a confusing "unknown env type".
    """
    try:
        importlib.import_module(module)
    except ImportError as exc:
        logger.warning(
            "%s env not registered (%s failed to import, simulator deps "
            "missing?): %s",
            name,
            module,
            exc,
        )


def env_params_class(name: str) -> Optional[type]:
    """Return the params dataclass registered for ``name``, else None."""
    return _PARAMS_REGISTRY.get(name)


def registered_env_params() -> list[str]:
    """Return the env names that carry a config params dataclass."""
    return sorted(_PARAMS_REGISTRY)


def known_env_names() -> list[str]:
    """Return every simulator name this process knows of.

    The union of the class and params registries: a host missing one simulator's
    deps still knows its params, and config validation must accept that name --
    it is there to catch typos, not to require the simulator to be installed.
    """
    return sorted(set(_REGISTRY) | set(_PARAMS_REGISTRY))


def _get_class(cfg: EvalConfig) -> Type[BaseEnv]:
    t = cfg.env.type
    cls = _REGISTRY.get(t)
    if cls is None:
        raise ValueError(
            f"unknown env type={t!r}, registered: {sorted(_REGISTRY)}"
        )
    return cls


def build_env(cfg: EvalConfig, worker_id: int) -> BaseEnv:
    return _get_class(cfg)(cfg, worker_id)



def enumerate_episodes_for(cfg: EvalConfig) -> list[tuple]:
    return _get_class(cfg).enumerate_episodes(cfg)


def encode_observation_for(cfg: EvalConfig, raw_obs: dict) -> dict:
    return _get_class(cfg).encode_observation(raw_obs)


def max_infer_rounds_for(cfg: EvalConfig) -> int:
    return _get_class(cfg).max_infer_rounds(cfg)


def registered_envs() -> list[str]:
    return sorted(_REGISTRY)
