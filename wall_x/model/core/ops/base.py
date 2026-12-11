"""Base class for public operator implementations with lazy resolution."""

import threading
from .execution import native_ops_enabled


class OpsProxy:
    """Resolve only to the bundled PyTorch implementation.

    Public training must not change kernels because a private module happens to
    be installed. The former optional CUDA-inline sources are not bundled, so
    ``cuda_inline`` remains an explicit capability error rather than an import
    from an external source directory.
    """

    def __init__(self):
        self._resolved_fn = None
        self._backend = None
        self._resolve_lock = threading.Lock()

    def _resolve(self):
        """Bind the bundled reference implementation once, thread-safely."""
        if self._resolved_fn is not None:
            return
        with self._resolve_lock:
            if self._resolved_fn is None:
                self._backend = "pytorch"
                self._resolved_fn = self._pytorch_fallback

    def _pytorch_fallback(self, *args, **kwargs):
        raise NotImplementedError(f"{self.__class__.__name__} has no PyTorch fallback")

    def __call__(self, *args, **kwargs):
        # Keep the explicit forward-mode AD/reference execution boundary.
        if native_ops_enabled():
            return self._pytorch_fallback(*args, **kwargs)
        if self._resolved_fn is None:
            self._resolve()
        return self._resolved_fn(*args, **kwargs)

    @property
    def backend(self) -> str:
        if self._resolved_fn is None:
            self._resolve()
        return self._backend

    def available_backends(self):
        """Return implementations actually bundled in the public source."""
        return ["pytorch"]

    def call_with_backend(self, backend, *args, **kwargs):
        """Explicitly select the public implementation for reference checks."""
        if backend != "pytorch":
            raise RuntimeError(
                f"{self.__class__.__name__}: backend '{backend}' not available. "
                f"Available: {self.available_backends()}"
            )
        return self._pytorch_fallback(*args, **kwargs)

    def __repr__(self):
        backend = self._backend or "unresolved"
        return f"<{self.__class__.__name__} backend={backend}>"
