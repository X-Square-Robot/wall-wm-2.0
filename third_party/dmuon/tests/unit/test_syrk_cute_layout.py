"""Static regression for the architecture-neutral shared-memory atom selector.

No CuTe import, kernel compilation or accelerator execution is required. The
runtime kernel is covered separately by its opt-in accelerator tests.
"""
import ast
import enum
from pathlib import Path
import types


SOURCE = Path(__file__).parents[2] / "dmuon/kernels/syrk_cute.py"


class _Kind(enum.Enum):
    K_INTER = enum.auto()
    K_SW32 = enum.auto()
    K_SW64 = enum.auto()
    K_SW128 = enum.auto()


class _DType:
    def __init__(self, width):
        self.width = width


def _selector():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_row_major_smem_atom_kind"
    )
    namespace = {"warpgroup": types.SimpleNamespace(SmemLayoutAtomKind=_Kind)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace[function.name]


def _reference(width, tile_k):
    major_mode_size_bits = tile_k * width
    if major_mode_size_bits % 1024 == 0:
        return _Kind.K_SW128
    if major_mode_size_bits % 512 == 0:
        return _Kind.K_SW64
    if major_mode_size_bits % 256 == 0:
        return _Kind.K_SW32
    return _Kind.K_INTER


def test_row_major_atom_selection_matches_contract():
    select = _selector()
    for width in (8, 16, 32, 64):
        for tile_k in range(8, 4097, 8):
            assert select(_DType(width), tile_k) is _reference(width, tile_k)


def test_selector_rejects_unsupported_major_mode_size():
    select = _selector()
    for tile_k in (1, 7, 9, -4):
        try:
            select(_DType(16), tile_k)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"tile_k={tile_k} must be rejected")
