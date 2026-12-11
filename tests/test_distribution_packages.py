from pathlib import Path
import runpy

import tomllib
from unittest.mock import patch

from setuptools import find_namespace_packages


def test_direct_default_training_dependencies_are_declared():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    direct = set(project["dependencies"])
    assert {"opencv-python-headless", "numba", "triton", "packaging", "tqdm"} <= direct
    assert "numpydantic" not in direct
    assert not {"accelerate", "deepspeed", "rich", "sentencepiece"} & direct
    extras = project["optional-dependencies"]
    assert set(extras["profiling"]) == {"deepspeed", "rich"}
    assert extras["evaluation"] == ["accelerate"]
    assert extras["dataset-tokenizer"] == ["sentencepiece"]

    locked = {
        line.partition("==")[0]
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if "==" in line and not line.startswith("#")
    }
    missing = {
        name for group in (direct, *extras.values())
        for name in group if name.replace("_", "-").lower() not in locked
    }
    assert not missing
    assert "nvidia-ml-py" in locked, "DeepSpeed's CUDA-built runtime dependency must be pinned"


def test_optional_dmuon_cuda_source_is_declared_as_package_data():
    with patch('setuptools.setup') as setup:
        runpy.run_path(str(ROOT / 'setup.py'), run_name='__main__')
    package_data = setup.call_args.kwargs['package_data']
    assert 'csrc/*.cu' in package_data['dmuon']
    assert (ROOT / 'third_party/dmuon/dmuon/csrc/fast_clip_kernel.cu').is_file()


ROOT = Path(__file__).resolve().parents[1]
BUNDLED_PACKAGES = {
    'wall_x': ROOT,
    'tools': ROOT,
    'x2robot_dataset_v2': ROOT / 'third_party/x2robot_dataset_v2',
    'dmuon': ROOT / 'third_party/dmuon',
    'harrix': ROOT / 'third_party/harrix/python',
    'x2robot_utils': ROOT / 'third_party/x2robot_utils/python',
}


def test_dataset_example_configurations_are_not_public_package_data():
    with patch('setuptools.setup') as setup:
        runpy.run_path(str(ROOT / 'setup.py'), run_name='__main__')
    package_data = setup.call_args.kwargs['package_data']
    assert 'x2robot_dataset_v2.examples' not in package_data


def test_every_python_package_directory_is_discovered():
    missing = {}
    for package, where in BUNDLED_PACKAGES.items():
        discovered = set(find_namespace_packages(
            where=str(where), include=[package, f'{package}.*'],
        ))
        expected = {
            package if directory == where / package
            else package + '.' + directory.relative_to(where / package).as_posix().replace('/', '.')
            for directory in {
                path.parent for path in (where / package).rglob('*.py')
                if '__pycache__' not in path.parts
            }
        }
        omitted = sorted(expected - discovered)
        if omitted:
            missing[package] = omitted
    assert not missing, missing


def test_implicit_runtime_packages_are_explicitly_discovered():
    discovered = set(find_namespace_packages(
        where=str(ROOT), include=['wall_x', 'wall_x.*'],
    ))
    assert {
        'wall_x.trainer.scheduler',
        'wall_x.model.uni.runtime.core.models.schedulers',
    } <= discovered
