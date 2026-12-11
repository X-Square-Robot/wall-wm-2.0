import os
import pytest

from wall_x.data._registry import _reset_data_backend


@pytest.fixture(autouse=True)
def isolate_data_backend_registry():
    """Keep strict backend selection from leaking between test cases."""

    _reset_data_backend()
    yield
    _reset_data_backend()


@pytest.fixture(autouse=True)
def skip_flex_when_compile_is_disabled(request):
    if os.environ.get("TORCH_COMPILE_DISABLE") == "1" and "flex" in request.node.name:
        pytest.skip("FlexAttention requires torch.compile")
