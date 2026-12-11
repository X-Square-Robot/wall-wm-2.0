import json
from pathlib import Path

from setuptools import find_namespace_packages, setup


release_excludes = json.loads(
    (Path(__file__).parent / "docs/release_excludes.json").read_text()
)


setup(
    packages=(
        find_namespace_packages(
            include=(
                ["wall_x", "wall_x.*"]
                + release_excludes["wheel_package_includes"]
            ),
            exclude=release_excludes["wheel_package_excludes"],
        )
        + ["wall_x.model.fp8_core"]
        + find_namespace_packages(include=["tools", "tools.*"])
        + find_namespace_packages("third_party/x2robot_dataset_v2", include=["x2robot_dataset_v2", "x2robot_dataset_v2.*"])
        + find_namespace_packages("third_party/dmuon", include=["dmuon", "dmuon.*"])
        + find_namespace_packages("third_party/harrix/python", include=["harrix", "harrix.*"])
        + find_namespace_packages("third_party/x2robot_utils/python", include=["x2robot_utils", "x2robot_utils.*"])
    ),
    package_dir={
        "wall_x": "wall_x",
        "x2robot_utils": "third_party/x2robot_utils/python/x2robot_utils",
        "x2robot_dataset_v2": "third_party/x2robot_dataset_v2/x2robot_dataset_v2",
        "harrix": "third_party/harrix/python/harrix",
        "dmuon": "third_party/dmuon/dmuon",
    },
    package_data={
        "harrix.e2e_infer.envs.robotwin": ["curobo_yml_overrides/*/*.yml"],
        "dmuon": ["csrc/*.cu"],
        "wall_x.model.fp8_core": ["fp8_switch.py"],
        **release_excludes["wheel_excluded_package_data"],
    },
)
