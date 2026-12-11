"""Discover simulator packages to trigger their registration side effects.

One subpackage per simulator (``envs/libero/``, ``envs/robotwin/``, ...), each
registering its config params and -- when the simulator deps are importable --
its env class. Adding a simulator is additive: drop the package in, nothing here
changes.

Importing a package only runs registration side effects; the heavy simulator
deps (LIBERO/robosuite, RoboTwin/SAPIEN) load lazily when an env is actually
instantiated, so a robotwin-only eval can import this package without LIBERO
installed and vice versa. ImportError is therefore narrowed and logged rather
than swallowed: a *present-but-broken* package must surface its real traceback,
and a skipped registration must stay discoverable in the log instead of
resurfacing later as a confusing "unknown env type 'libero'/'robotwin'".
"""

import importlib
import logging
import pkgutil

logger = logging.getLogger(__name__)


for _module_info in pkgutil.iter_modules(__path__):
    # Simulators are packages; base.py/registry.py are the shared contract.
    if _module_info.name.startswith("_") or not _module_info.ispkg:
        continue
    try:
        importlib.import_module(f"{__name__}.{_module_info.name}")
    except ImportError as exc:
        logger.warning(
            "%s env package not registered (deps missing?): %s",
            _module_info.name,
            exc,
        )
