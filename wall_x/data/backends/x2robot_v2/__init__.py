"""x2robot_dataset_v2 backend registration.

Registers the whole module (via ``register_module``) so consumers can reach
both the trainer entry ``build(cfg, ctx)`` and the openloop verb
``data_backend().OpenLoopDataset(...)``. The external ``x2robot_dataset_v2``
package is imported lazily — ``build`` imports it inside
``load_x2robot_v2``, and the ``OpenLoopDataset`` class verb is resolved on
first access via PEP 562 ``__getattr__`` — so importing this module only
requires the intra-repo chain, not the heavy dependency.
"""

from __future__ import annotations

import sys


# Class-shaped verbs — resolved lazily so the closed-source import only fires
# the first time a consumer accesses the attribute (then cached on the module).
_LAZY_CLASS_VERBS = {
    "OpenLoopDataset": (
        "wall_x.data.backends.x2robot_v2.openloop",
        "OpenLoopDataset",
    ),
    "OpenLoopDatasetV2": (
        "wall_x.data.backends.x2robot_v2.openloop",
        "OpenLoopDatasetV2",
    ),
}


def __getattr__(name):
    """Lazy attribute resolution for class-shaped verbs (PEP 562)."""
    if name in _LAZY_CLASS_VERBS:
        import importlib

        mod_path, attr = _LAZY_CLASS_VERBS[name]
        cls = getattr(importlib.import_module(mod_path), attr)
        globals()[name] = cls  # cache so subsequent lookups skip __getattr__
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(_LAZY_CLASS_VERBS))


try:
    from wall_x.data._registry import register_module

    # ``build`` must be a module attribute for register_module's contract.
    # ``build_vga_train_data`` is the VGA(wan) op probed by
    # ``VGAAdapter.load_dataset`` via ``backend.supports(...)``.
    from wall_x.data.backends.x2robot_v2.build import (  # noqa: F401
        build,
        build_vga_train_data,
    )

    # The "vga_mot" epilogue (MotHistoryEpilogueProcessor) lives in
    # x2robot_dataset_v2 itself (processors/epilogue/vga_mot_epilogue.py,
    # registered via that package's own @register_epilogue decorator) and
    # self-registers as an ordinary import-time side effect of importing
    # x2robot_dataset_v2 (its processors/epilogue/__init__.py imports it) --
    # nothing wall-x-side needs to trigger that registration explicitly.

    register_module("x2robot_v2", sys.modules[__name__])
except ImportError as _e:
    from wall_x.data._registry import record_import_error

    record_import_error("x2robot_v2", _e)


__all__ = [
    "build",
    "build_vga_train_data",
    "OpenLoopDataset",
    "OpenLoopDatasetV2",
]
