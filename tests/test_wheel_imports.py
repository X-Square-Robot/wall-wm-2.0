"""Installed-wheel tests must not resolve bundled packages from the source tree."""
from pathlib import Path
import pytest
import sys


def test_bundled_packages_resolve_from_environment_not_checkout():
    if sys.prefix == sys.base_prefix:
        pytest.skip("source-tree regression uses the host interpreter")
    if not sys.flags.isolated:
        pytest.skip("bundled-package check requires python -I and installed wheels")
    import dmuon
    import harrix
    import tools
    import wall_x
    import x2robot_dataset_v2
    import x2robot_utils

    environment = Path(sys.prefix).resolve()
    for module in (wall_x, tools, dmuon, x2robot_dataset_v2, harrix, x2robot_utils):
        location = Path(next(iter(module.__path__))).resolve()
        assert location.is_relative_to(environment), (module.__name__, location)
