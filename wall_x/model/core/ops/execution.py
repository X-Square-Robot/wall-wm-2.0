"""Scoped eager execution for forward-mode AD and numerical reference checks."""
from contextlib import contextmanager
from threading import local

_native = local()
_native.enabled = False


def native_ops_enabled():
    # Dynamo can guard thread-local attributes; ContextVar.get breaks fullgraph.
    return getattr(_native, "enabled", False)


@contextmanager
def native_torch_ops():
    previous = native_ops_enabled()
    _native.enabled = True
    try:
        yield
    finally:
        _native.enabled = previous
