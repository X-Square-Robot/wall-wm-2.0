from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from wall_x.model.core.ops.base import OpsProxy
from wall_x.model.core.ops.execution import native_ops_enabled, native_torch_ops


def test_nested_native_scope_restores_after_exception():
    assert not native_ops_enabled()
    with native_torch_ops():
        with pytest.raises(RuntimeError):
            with native_torch_ops():
                assert native_ops_enabled()
                raise RuntimeError("forward failed")
        assert native_ops_enabled()
    assert not native_ops_enabled()


def test_native_scope_isolated_from_input_worker():
    def worker():
        assert not native_ops_enabled()
        with native_torch_ops():
            assert native_ops_enabled()
        return native_ops_enabled()

    with ThreadPoolExecutor(max_workers=1) as pool, native_torch_ops():
        assert not pool.submit(worker).result()
        assert native_ops_enabled()
    assert not native_ops_enabled()


def test_compiled_ops_dispatch_guards_native_scope():
    class Operator(OpsProxy):
        def _pytorch_fallback(self, value):
            return value + 1

    op = Operator()
    op._resolved_fn = lambda value: value + 2
    compiled = torch.compile(lambda value: op(value), backend="eager", fullgraph=True)
    value = torch.ones(2)
    assert torch.equal(compiled(value), value + 2)
    with native_torch_ops():
        assert torch.equal(compiled(value), value + 1)
    assert torch.equal(compiled(value), value + 2)
