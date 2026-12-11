"""Tests for path-layout identity, UID, and robot embodiment resolution."""

from __future__ import annotations

import json
import os
import random

import pytest

from third_party.x2robot_dataset_v2.tests.conftest import make_episode
from x2robot_dataset_v2.common.episode_identity import (
    EpisodeIdentityError,
    build_episode_uid,
    canonicalize_dataset_type,
    resolve_episode_identity,
    resolve_topic_identity,
    robot_type_map_file_from_config,
)
from x2robot_dataset_v2.processors.metadata_processor import MetadataProcessor
from x2robot_dataset_v2.processors.text.wallx_text_processor import (
    WallxTextProcessor,
)


COLLECTION_TOPIC = os.path.join(
    "data", "x2robot_data", "collection", "888888", "SYNTH_RT",
    "SYNTH01", "20260702221847-Play_ramdon_actions",
)
COLLECTION_EPISODE = (
    f"{COLLECTION_TOPIC}/"
    "20260702221847-Play_ramdon_actions@MASTER_SLAVE_MODE@2026_07_02_22_35_50"
)
LEGACY_EPISODE = os.path.join(
    "data", "legacy", "operator", "10035",
    "20251124-day-Adjust_brightness_of_desk_lamp", "legacy_episode",
)
OPEN_EPISODE = os.path.join(
    "public_data", "Open_Action_datasets_as_mp4",
    "AgiBotWorld-Alpha-v2", "413", "413_656792",
)
LEGACY_COLLECTION_TOPIC_EPISODE = os.path.join(
    "data", "legacy", "operator", "10035", "collection", "legacy_episode",
)


def test_collection_identity_is_independent_of_mount_prefix() -> None:
    topic = resolve_topic_identity(COLLECTION_TOPIC, robot_type_map={})
    episode = resolve_episode_identity(COLLECTION_EPISODE, robot_type_map={})

    assert topic.layout == "collection"
    assert topic.collection_id == "888888"
    assert topic.robot_type == "SYNTH_RT"
    assert topic.robot_id == "SYNTH01"
    assert topic.topic_id == "20260702221847-Play_ramdon_actions"
    assert episode.uid_prefix == "SYNTH01"
    assert episode.episode_id.endswith("2026_07_02_22_35_50")


def test_unanchored_collection_component_stays_legacy() -> None:
    identity = resolve_episode_identity(
        LEGACY_COLLECTION_TOPIC_EPISODE,
        robot_type_map={"10035": "SYNTH_RT"},
    )

    assert identity.layout == "legacy"
    assert identity.robot_id == "10035"
    assert identity.robot_type == "SYNTH_RT"
    assert identity.topic_id == "collection"


def test_legacy_identity_uses_robot_id_mapping() -> None:
    identity = resolve_episode_identity(
        LEGACY_EPISODE,
        robot_type_map={"10035": "SYNTH_RT"},
    )

    assert identity.layout == "legacy"
    assert identity.robot_id == "10035"
    assert identity.robot_type == "SYNTH_RT"
    assert identity.topic_id == "20251124-day-Adjust_brightness_of_desk_lamp"


def test_legacy_identity_does_not_assume_a_private_metadata_mount(
    monkeypatch,
) -> None:
    monkeypatch.delenv("ROBOT_TYPE_MAP_FILE", raising=False)
    import x2robot_dataset_v2.common.episode_identity as identity_module

    monkeypatch.setattr(identity_module, "DEFAULT_ROBOT_TYPE_MAP_FILE", None)
    assert robot_type_map_file_from_config({}) is None
    identity = resolve_episode_identity(LEGACY_EPISODE)
    assert identity.robot_type is None
    assert identity.uid_prefix == "10035"


def test_legacy_identity_uses_deployment_mapping(tmp_path, monkeypatch, request) -> None:
    mapping = tmp_path / "robot_types.json"
    mapping.write_text(json.dumps({"10035": "SYNTH_RT"}))
    monkeypatch.setenv("ROBOT_TYPE_MAP_FILE", str(mapping))
    import x2robot_dataset_v2.common.episode_identity as identity_module

    monkeypatch.setattr(
        identity_module, "DEFAULT_ROBOT_TYPE_MAP_FILE",
        os.environ["ROBOT_TYPE_MAP_FILE"],
    )
    identity_module.load_robot_type_map.cache_clear()
    request.addfinalizer(identity_module.load_robot_type_map.cache_clear)
    assert robot_type_map_file_from_config({}) == str(mapping)
    assert resolve_episode_identity(LEGACY_EPISODE).robot_type == "SYNTH_RT"


def test_open_action_identity_preserves_historical_uid_prefix() -> None:
    identity = resolve_episode_identity(OPEN_EPISODE, robot_type_map={})

    assert identity.layout == "open_action"
    assert identity.robot_type == "AgiBotWorld-Alpha-v2"
    assert identity.robot_id is None
    assert identity.topic_id == "413"
    assert build_episode_uid(OPEN_EPISODE) == (
        "AgiBotWorld-Alpha-v2_413_656792"
    )


@pytest.mark.parametrize(
    ("raw_type", "expected"),
    [
        ("agibotworld_alpha", "agibotworld_alpha"),
        ("not_registered", None),
    ],
)
def test_public_dataset_type_canonicalization(raw_type, expected) -> None:
    assert canonicalize_dataset_type(raw_type) == expected


def test_dataset_type_canonicalization_uses_deployment_registry(
    tmp_path, monkeypatch
) -> None:
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps(
            {
                "raw_to_canonical_dataset_type": {
                    "RAW_A": "domain_a",
                    "RAW_B": "domain_b",
                },
                "action_dataset_names": ["domain_a", "domain_b"],
            }
        ),
        encoding="utf-8",
    )
    from x2robot_utils.constants.registry import clear_registry_cache

    monkeypatch.setenv("X2ROBOT_DOMAIN_REGISTRY_PATH", str(registry))
    clear_registry_cache()
    try:
        assert canonicalize_dataset_type("RAW_A") == "domain_a"
        assert canonicalize_dataset_type("RAW_B") == "domain_b"
        assert canonicalize_dataset_type("domain_a") == "domain_a"
        assert canonicalize_dataset_type("RAW_UNKNOWN") is None
    finally:
        monkeypatch.delenv("X2ROBOT_DOMAIN_REGISTRY_PATH", raising=False)
        clear_registry_cache()


@pytest.mark.parametrize(
    ("path", "expected_uid"),
    [
        (LEGACY_EPISODE, "10035_legacy_episode"),
        (
            COLLECTION_EPISODE,
            "SYNTH01_"
            "20260702221847-Play_ramdon_actions@MASTER_SLAVE_MODE@"
            "2026_07_02_22_35_50",
        ),
        (OPEN_EPISODE, "AgiBotWorld-Alpha-v2_413_656792"),
        (LEGACY_COLLECTION_TOPIC_EPISODE, "10035_legacy_episode"),
    ],
)
def test_metadata_uid_is_backward_compatible(path, expected_uid) -> None:
    episode = make_episode(path)
    result = MetadataProcessor()({"_episode": episode, "_frame_local_idx": 0})

    assert result["uid"] == expected_uid


def test_wallx_collection_robot_type_controls_embodiment() -> None:
    episode = make_episode(
        COLLECTION_EPISODE,
        episode_type="synthetic_domain",
        instruction="play random actions",
    )
    processor = WallxTextProcessor(
        use_embodied_prompt_ratio=1.0,
        robot_name_mapping={
            "synthetic_domain": "Synthetic Robot",
            "SYNTH_RT": "Synthetic Desktop",
        },
        robot_type_lookup_datasets=["synthetic_domain"],
    )

    result = processor.process(episode, rng=random.Random(0), is_train=False)

    assert "Embodiment: Synthetic Desktop" in result["prefix_text"]


def test_malformed_recognized_layout_fails_with_contract_error() -> None:
    with pytest.raises(EpisodeIdentityError, match="Malformed collection path"):
        resolve_topic_identity(
            os.path.join("data", "x2robot_data", "collection", "888888", "SYNTH_RT"),
            robot_type_map={},
        )


def test_instruction_template_accepts_collection_identity_fields(tmp_path) -> None:
    instruction_file = (
        tmp_path
        / "888888"
        / "SYNTH_RT"
        / "SYNTH01"
        / "20260702221847-Play_ramdon_actions.json"
    )
    instruction_file.parent.mkdir(parents=True)
    instruction_file.write_text(
        json.dumps({"instruction": "resolved from collection identity"}),
        encoding="utf-8",
    )
    template = str(
        tmp_path
        / "{collection_id}"
        / "{robot_type}"
        / "{robot_id}"
        / "{topic_id}.json"
    )
    processor = WallxTextProcessor(instruction_path=[template])
    episode = make_episode(COLLECTION_EPISODE, instruction=None)

    info = processor._get_instruction_info(episode)

    assert info["instruction"] == "resolved from collection identity"
