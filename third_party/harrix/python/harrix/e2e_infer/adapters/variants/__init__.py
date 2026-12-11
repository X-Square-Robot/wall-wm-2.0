"""Register inference adapter variants through import side effects.

A variant may legitimately be unavailable: an OSS split ships without some
wall-x model families, so ImportError is narrowed to a warning rather than
propagated. The warning names the variant and carries the original error,
because a swallowed import produces an empty registry whose only downstream
symptom is "unknown architecture" -- which says nothing about the cause.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil

logger = logging.getLogger(__name__)

#: Variant name -> the ImportError that kept it out of the registry.
IMPORT_ERRORS: dict[str, str] = {}


for module_info in pkgutil.iter_modules(__path__):
    if module_info.name.startswith("_"):
        continue
    try:
        importlib.import_module(f"{__name__}.{module_info.name}")
    except ImportError as exc:
        IMPORT_ERRORS[module_info.name] = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "adapter variant %r not registered (%s.%s failed to import): %s",
            module_info.name,
            __name__,
            module_info.name,
            exc,
        )
