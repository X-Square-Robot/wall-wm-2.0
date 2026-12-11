"""Synthetic deployment domain for streaming tests with implicit metadata."""

import json

import pytest

from x2robot_utils.constants.registry import REGISTRY_ENV, clear_registry_cache


@pytest.fixture(autouse=True)
def synthetic_default_domain(tmp_path, monkeypatch):
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps({
            "default_dataset_type": "domain_default",
            "raw_to_canonical_dataset_type": {"SYNTH_RT": "domain_a"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(REGISTRY_ENV, str(registry))
    clear_registry_cache()
    yield
    clear_registry_cache()
