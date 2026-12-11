"""External domain registry: schema validation and constant merging."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from x2robot_utils.constants.registry import (
    REGISTRY_ENV,
    clear_registry_cache,
    domain_registry,
    load_domain_registry,
)


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    clear_registry_cache()
    yield
    clear_registry_cache()


def test_unset_registry_is_empty() -> None:
    assert domain_registry() == {}


def test_missing_registry_file_fails(tmp_path, monkeypatch) -> None:
    missing = tmp_path / "missing.json"
    monkeypatch.setenv(REGISTRY_ENV, str(missing))
    clear_registry_cache()
    with pytest.raises(ValueError, match="does not exist"):
        domain_registry()


def test_unknown_key_is_rejected(tmp_path) -> None:
    path = tmp_path / "domains.json"
    path.write_text(json.dumps({"unexpected": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_domain_registry(path)


def test_wrong_value_type_is_rejected(tmp_path) -> None:
    path = tmp_path / "domains.json"
    path.write_text(
        json.dumps({"robot_name_mapping": {"domain_a": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="robot_name_mapping"):
        load_domain_registry(path)


def test_valid_registry_sections(tmp_path) -> None:
    payload = {
        "robot_name_mapping": {"domain_a": "Robot A"},
        "freq_mapping": {"domain_a": 7},
        "robot_type_mapping": {"RAW_A": "type_a"},
        "action_dataset_names": ["domain_a"],
        "x2_dataset_names": ["RAW_X2"],
        "rd_dataset_names": ["RAW_RD"],
        "ex_dataset_names": ["RAW_EX"],
        "raw_to_canonical_dataset_type": {"RAW_X2": "domain_x2"},
        "robot_type_lookup_datasets": ["domain_a"],
        "text_template_robot_type_lookup_datasets": ["domain_a"],
        "vga_camera_backends": {"domain_a": "bimanual_3views"},
        "serving_robot_type_aliases": {"site_robot": "mobile_pose"},
        "default_dataset_type": "domain_a",
        "rl_default_dataset_type": "domain_rl",
        "vr_command_controller": "teleop_controller",
    }
    path = tmp_path / "domains.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert load_domain_registry(path) == payload


def test_constants_merge_deployment_registry(tmp_path) -> None:
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps(
            {
                "robot_name_mapping": {"domain_a": "Robot A"},
                "freq_mapping": {"domain_a": 7},
                "robot_type_mapping": {"RAW_A": "type_a"},
                "action_dataset_names": ["domain_a"],
            }
        ),
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env[REGISTRY_ENV] = str(registry)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "third_party/x2robot_utils/python")]
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = (
        "from x2robot_utils.constants import ("
        "ACTION_DATASET_NAMES, FREQ_MAPPING, ROBOT_NAME_MAPPING, "
        "ROBOT_TYPE_MAPPING);"
        "print(ROBOT_NAME_MAPPING.get('domain_a'),"
        " FREQ_MAPPING.get('domain_a'),"
        " ROBOT_TYPE_MAPPING.get('RAW_A'),"
        " 'domain_a' in ACTION_DATASET_NAMES)"
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert completed.stdout.strip() == "Robot A 7 type_a True"


def test_public_constants_do_not_ship_deployment_names() -> None:
    from x2robot_utils.constants import (
        ACTION_DATASET_NAMES,
        FREQ_MAPPING,
        ROBOT_NAME_MAPPING,
        ROBOT_TYPE_MAPPING,
    )

    assert ROBOT_TYPE_MAPPING == {}
    assert "domain_a" not in ROBOT_NAME_MAPPING
    assert "domain_a" not in FREQ_MAPPING
    assert "domain_a" not in ACTION_DATASET_NAMES


def _fresh_import_env(registry: Path) -> dict[str, str]:
    root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env[REGISTRY_ENV] = str(registry)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "third_party/x2robot_utils/python")]
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def test_text_template_uses_external_robot_id_lookup(tmp_path) -> None:
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps(
            {
                "robot_name_mapping": {"domain_a": "Robot A"},
                "freq_mapping": {"domain_a": 7},
                "robot_type_mapping": {"RAW_A": "Robot A"},
                "text_template_robot_type_lookup_datasets": ["domain_a"],
            }
        ),
        encoding="utf-8",
    )
    code = """
import json
import tempfile
from types import SimpleNamespace
from x2robot_utils import constants
with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as handle:
    json.dump({"robot-a": "RAW_A"}, handle)
    handle.flush()
    constants.X2ROBOT_ID_TO_NAME.update(
        constants.load_x2robot_id_to_name(handle.name)
    )
    from x2robot_utils.text_templates import get_prologue_with_embodied_information
    text = get_prologue_with_embodied_information(
        "domain_a", {}, "robot-a", "synthetic-uid", SimpleNamespace()
    )
assert "Embodiment: X2 Robot A" in text
assert "Frequency: 7HZ" in text
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_fresh_import_env(registry),
        check=True,
    )


def test_vga_camera_dispatch_is_external_and_fail_closed(tmp_path) -> None:
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps({"vga_camera_backends": {"domain_a": "bimanual_3views"}}),
        encoding="utf-8",
    )
    code = """
from wall_x.model.vga import utils_camera as camera
assert camera.MAPPING_DATASET_TO_CAMERA["domain_a"] is camera.read_cameras_for_bimanual_3views
assert camera.MAPPING_DATASET_TO_SIGHTCONE["domain_a"] is camera.BimanualCameraSightCones
assert camera.MAPPING_ACTUATIONS["domain_a"] is camera.bimanual_3views_actuation
assert len(camera.MAPPING_DATASET_TO_CAMERA) == 1
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=_fresh_import_env(registry),
        check=True,
    )
    registry.write_text(
        json.dumps({"vga_camera_backends": {"domain_a": "unsupported"}}),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-c", "from wall_x.model.vga import utils_camera"],
        env=_fresh_import_env(registry),
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "unknown VGA camera backends" in completed.stderr


def test_default_domain_is_explicit_for_streaming_and_probes(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    clear_registry_cache()
    from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe

    with pytest.raises(ValueError, match="default_dataset_type"):
        X2EpisodeProbe(cam_mapping={})

    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps({"default_dataset_type": "domain_default"}),
        encoding="utf-8",
    )
    monkeypatch.setenv(REGISTRY_ENV, str(registry))
    clear_registry_cache()
    probe = X2EpisodeProbe(cam_mapping={})
    assert probe._episode_type == "domain_default"
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    clear_registry_cache()
    assert X2EpisodeProbe(
        cam_mapping={}, episode_type="domain_explicit"
    )._episode_type == "domain_explicit"


def test_rl_default_is_distinct_from_legacy_default(tmp_path, monkeypatch) -> None:
    from x2robot_dataset_v2.rl_sources.rl_data_source import RLDataSource

    monkeypatch.setattr(RLDataSource, "_build_frame_decoder", lambda self: None)
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps({
            "default_dataset_type": "domain_a",
            "rl_default_dataset_type": "domain_rl",
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv(REGISTRY_ENV, str(registry))
    clear_registry_cache()

    def build():
        return RLDataSource(
            data_service_url="http://synthetic.invalid",
            tag="test",
            trainer_encoder_version="test",
            trainer_pi0_model_hash="test",
            trainer_data_pipeline_version="test",
        )

    source = build()
    assert source.episode_type == "domain_rl"
    registry.write_text(
        json.dumps({"default_dataset_type": "domain_a"}), encoding="utf-8"
    )
    clear_registry_cache()
    with pytest.raises(ValueError, match="rl_default_dataset_type"):
        build()
    assert RLDataSource(
        data_service_url="http://synthetic.invalid", tag="test",
        trainer_encoder_version="test", trainer_pi0_model_hash="test",
        trainer_data_pipeline_version="test", episode_type="domain_explicit",
    ).episode_type == "domain_explicit"
    # An explicit None is passed through; only an omitted argument takes the
    # registry default.
    assert RLDataSource(
        data_service_url="http://synthetic.invalid", tag="test",
        trainer_encoder_version="test", trainer_pi0_model_hash="test",
        trainer_data_pipeline_version="test", episode_type=None,
    ).episode_type is None


def test_rl_offline_task_id_comes_from_registry(tmp_path, monkeypatch) -> None:
    from x2robot_utils.constants.registry import rl_offline_task_id

    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    clear_registry_cache()
    assert rl_offline_task_id() == "offline"
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps({"rl_offline_task_id": "domain_task"}), encoding="utf-8"
    )
    monkeypatch.setenv(REGISTRY_ENV, str(registry))
    clear_registry_cache()
    assert rl_offline_task_id() == "domain_task"


def test_remaining_domain_fallbacks_are_configured_or_fail_closed(
    tmp_path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from x2robot_dataset_v2.common.episode import Episode
    from x2robot_dataset_v2.filters.static_frame_filter import StaticFrameFilter
    from x2robot_dataset_v2.processors.action.action_processor import ActionProcessor
    from x2robot_dataset_v2.processors.action.numeric_policy import (
        build_action_numeric_policy,
    )
    from wall_x.data.backends.x2robot_v2 import openloop as openloop_v2
    from wall_x.eval import openloop as evaluation
    from wall_x.model.vga import openloop_visualization

    episode = Episode(
        path="/synthetic/ep", num_frames=1, st_frame=0, ed_frame=1, length=1,
        episode_type="",
    )
    monkeypatch.setattr(
        openloop_v2, "canonicalize_dataset_type", lambda value: value
    )
    static_filter = object.__new__(StaticFrameFilter)
    static_filter.action_keys = ["obs.state"]
    static_filter._key_dims = {}
    static_filter._is_relative_mask = np.zeros(1, dtype=bool)
    static_filter.scene_change_dims = None
    monkeypatch.setattr(static_filter, "_load_keyed_action_data", lambda episode: {})
    monkeypatch.setattr(
        static_filter, "_stack_raw_actions",
        lambda *args: np.zeros((1, 1), dtype=np.float32),
    )
    monkeypatch.setattr(
        static_filter, "_greedy_select",
        lambda frame_indices, *args, **kwargs: (frame_indices, []),
    )

    processor = object.__new__(ActionProcessor)
    processor._numeric_policy = build_action_numeric_policy("native_v2")
    processor.obs_action_keys = ["obs.state"]
    processor._augmentor = None
    processor._normalizer = None

    class Normalizer:
        def __init__(self):
            self.names = []

        def normalize(self, values, keys, dataset_name, **kwargs):
            self.names.append(dataset_name)
            return np.asarray(values, dtype=np.float32)

        def unnormalize_data(self, values, names):
            self.names.extend(names)
            return values

    static_filter._normalizer = Normalizer()
    processor._normalizer = Normalizer()
    normalizer = Normalizer()

    for call in (
        lambda: static_filter._compute_with_normalizer(episode, [0]),
        lambda: openloop_v2._infer_episode_type("/synthetic"),
        lambda: processor._process_proprioception([0.0]),
        lambda: evaluation._extract_state_for_decode(
            {"proprioception": np.array([[[0.0]]], dtype=np.float32)}, 1,
            normalizer_propri=normalizer,
        ),
    ):
        with pytest.raises(ValueError, match="default_dataset_type"):
            call()

    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps({"default_dataset_type": "domain_default"}), encoding="utf-8"
    )
    monkeypatch.setenv(REGISTRY_ENV, str(registry))
    clear_registry_cache()
    assert static_filter._compute_with_normalizer(episode, [0]) == ([0], [])
    assert openloop_v2._infer_episode_type("/synthetic") == "domain_default"
    # The registry default only fills in a missing attribute; a value recorded
    # on the episode is passed through unchanged.
    assert openloop_v2._episode_to_metadata(episode)["episode_type"] == ""
    untyped = SimpleNamespace(path="/synthetic/ep", num_frames=1)
    assert openloop_v2._episode_to_metadata(untyped)["episode_type"] == "domain_default"
    assert processor._process_proprioception([0.0])["unnorm_proprioception"].tolist() == [0.0]
    assert evaluation._extract_state_for_decode(
        {"proprioception": np.array([[[0.0]]], dtype=np.float32)}, 1,
            normalizer_propri=normalizer,
    ).tolist() == [[0.0]]
    assert processor._normalizer.names == ["domain_default"]
    assert normalizer.names == ["domain_default"]

    class Processor:
        def check_episode(self, item):
            assert item["type"] in (None, "domain_default")
            return []

    class Backend:
        def make_vg_processor(self, *args, **kwargs):
            return Processor()

        def load_x2r_data_config_from_yaml_dict(self, config):
            return type("Config", (), {
                "agent_pos_config": {}, "dof_config": {},
            })()

    monkeypatch.setattr("wall_x.data.data_backend", lambda: Backend())
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    clear_registry_cache()
    with pytest.raises(ValueError, match="default_dataset_type"):
        openloop_visualization.OpenLoopDataset(
            {"data": {}}, episodes_path="/synthetic"
        )
    monkeypatch.setenv(REGISTRY_ENV, str(registry))
    clear_registry_cache()
    with pytest.raises(IndexError):
        openloop_visualization.OpenLoopDataset(
            {"data": {}}, episodes_path="/synthetic"
        )
    episode = dataclasses.replace(
        episode, episode_type="domain_explicit"
    )
    assert static_filter._compute_with_normalizer(episode, [0]) == ([0], [])
    assert static_filter._normalizer.names[-1] == "domain_explicit"
