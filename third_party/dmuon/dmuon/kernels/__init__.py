"""CuteDSL kernels for dmuon.

Requires nvidia-cutlass-dsl >= 4.4.2 and apache-tvm-ffi.
Install via: pip install dmuon[syrk]
"""

try:
    from dmuon.kernels.syrk_cute import syrk_cute

    __all__ = ["syrk_cute"]
except ImportError:
    __all__ = []
