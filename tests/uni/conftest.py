import pytest

from wall_x.data._registry import _reset_data_backend


@pytest.fixture(autouse=True)
def isolate_data_backend_registry():
    """Keep strict backend selection from leaking between test cases."""

    _reset_data_backend()
    yield
    _reset_data_backend()
