"""External multimodal cache-path markers: cache identity follows the registry."""

from __future__ import annotations

import json

import pytest

from x2robot_dataset_v2.cache import _cache_key_train_ratio
from x2robot_utils.constants.registry import (
    REGISTRY_ENV,
    clear_registry_cache,
    pretrain_multimodal_cache_path_markers,
)


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    clear_registry_cache()
    yield
    clear_registry_cache()


def _write_registry(tmp_path, markers) -> str:
    path = tmp_path / "domains.json"
    path.write_text(
        json.dumps({"pretrain_multimodal_cache_path_markers": markers}),
        encoding="utf-8",
    )
    return str(path)


def test_unset_registry_has_no_markers() -> None:
    assert pretrain_multimodal_cache_path_markers() == []


def test_without_markers_the_config_ratio_is_used(tmp_path) -> None:
    topic = tmp_path / "pretrain_pool" / "topic"
    topic.mkdir(parents=True)
    assert _cache_key_train_ratio(str(topic), 1.0) == 1.0


def test_marked_topic_pins_the_cache_key_ratio(tmp_path, monkeypatch) -> None:
    topic = tmp_path / "pretrain_pool" / "topic"
    topic.mkdir(parents=True)
    monkeypatch.setenv(REGISTRY_ENV, _write_registry(tmp_path, ["/pretrain_pool/"]))
    clear_registry_cache()
    assert _cache_key_train_ratio(str(topic), 1.0) == 0.95
    assert _cache_key_train_ratio(str(topic), 0.5) == 0.95


def test_unmarked_topic_keeps_its_ratio(tmp_path, monkeypatch) -> None:
    topic = tmp_path / "action_pool" / "topic"
    topic.mkdir(parents=True)
    monkeypatch.setenv(REGISTRY_ENV, _write_registry(tmp_path, ["/pretrain_pool/"]))
    clear_registry_cache()
    assert _cache_key_train_ratio(str(topic), 1.0) == 1.0


def test_markers_must_be_strings(tmp_path, monkeypatch) -> None:
    path = tmp_path / "domains.json"
    path.write_text(
        json.dumps({"pretrain_multimodal_cache_path_markers": [1]}),
        encoding="utf-8",
    )
    monkeypatch.setenv(REGISTRY_ENV, str(path))
    clear_registry_cache()
    with pytest.raises(ValueError, match="a list of strings"):
        pretrain_multimodal_cache_path_markers()
