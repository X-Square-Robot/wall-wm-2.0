"""Tests for X2RobotFrameIndex -- global frame index resolution."""

import json
import os
from typing import List

import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import (
    UnknownDatasetTypeError,
    X2RobotFrameIndex,
    _apply_window_anchor_margins,
    _build_episode_raw_dict,
    _classify_dataset_type,
    set_discovery_error_collector,
)
from x2robot_dataset_v2.samplers.shared_episode_catalog import (
    _is_range_sequence,
    make_episode_catalog_key,
)
from third_party.x2robot_dataset_v2.tests.conftest import make_episode


@pytest.fixture(autouse=True)
def _domain_registry(tmp_path, monkeypatch):
    registry = tmp_path / "domains.json"
    registry.write_text(
        json.dumps(
            {
                "raw_to_canonical_dataset_type": {
                    "SYNTH_RT": "domain_ex",
                    "RAW_X2": "domain_x2",
                    "RAW_RD": "domain_rd",
                },
                "action_dataset_names": [
                    "domain_x2",
                    "domain_ex",
                    "domain_rd",
                ],
                "x2_dataset_names": ["RAW_X2"],
                "rd_dataset_names": ["RAW_RD"],
                "ex_dataset_names": ["SYNTH_RT"],
                "default_dataset_type": "domain_default",
            }
        ),
        encoding="utf-8",
    )
    from x2robot_utils.constants.registry import clear_registry_cache

    monkeypatch.setenv("X2ROBOT_DOMAIN_REGISTRY_PATH", str(registry))
    clear_registry_cache()
    yield
    monkeypatch.delenv("X2ROBOT_DOMAIN_REGISTRY_PATH", raising=False)
    clear_registry_cache()


class TestFrameIndexBasic:
    def test_total_frames(self, frame_index: X2RobotFrameIndex) -> None:
        assert frame_index.total_frames == 60  # 10 + 20 + 30

    def test_len(self, frame_index: X2RobotFrameIndex) -> None:
        assert len(frame_index) == 60

    def test_episodes_preserved(
        self, frame_index: X2RobotFrameIndex, three_episodes: List[Episode]
    ) -> None:
        assert frame_index.episodes == three_episodes

    def test_empty_index(self) -> None:
        idx = X2RobotFrameIndex([])
        assert idx.total_frames == 0
        assert len(idx) == 0

    def test_window_anchor_margin_preserves_context_frames(self) -> None:
        ep = make_episode(
            num_frames=61,
            st_frame=0,
            ed_frame=100,
            length=100,
            no_static_frames=list(range(61)),
            source_type="action",
        )
        data_config = {
            "window": {
                "action_horizon": 32,
                "right_padding": False,
            }
        }

        result = _apply_window_anchor_margins([ep], data_config)

        assert len(result) == 1
        trimmed = result[0]
        assert trimmed.no_static_frames == list(range(61))
        assert trimmed.iter_st == 0
        assert trimmed.iter_ed == 29
        assert trimmed.num_frames == 29

    def test_window_anchor_margin_skips_multimodal(self) -> None:
        ep = make_episode(
            num_frames=10,
            st_frame=0,
            ed_frame=10,
            length=10,
            source_type="multimodal",
            episode_type="multimodal_pixmo",
        )
        data_config = {
            "window": {
                "action_horizon": 32,
                "right_padding": False,
            }
        }

        result = _apply_window_anchor_margins([ep], data_config)

        assert result == [ep]


class TestFrameIndexResolve:
    def test_first_frame_first_episode(self, frame_index: X2RobotFrameIndex) -> None:
        ep, local = frame_index.resolve(0)
        assert ep.path == "/data/ep0"
        assert local == 0

    def test_last_frame_first_episode(self, frame_index: X2RobotFrameIndex) -> None:
        ep, local = frame_index.resolve(9)
        assert ep.path == "/data/ep0"
        assert local == 9

    def test_first_frame_second_episode(self, frame_index: X2RobotFrameIndex) -> None:
        ep, local = frame_index.resolve(10)
        assert ep.path == "/data/ep1"
        assert local == 0

    def test_last_frame_second_episode(self, frame_index: X2RobotFrameIndex) -> None:
        ep, local = frame_index.resolve(29)
        assert ep.path == "/data/ep1"
        assert local == 19

    def test_first_frame_third_episode(self, frame_index: X2RobotFrameIndex) -> None:
        ep, local = frame_index.resolve(30)
        assert ep.path == "/data/ep2"
        assert local == 0

    def test_last_frame_third_episode(self, frame_index: X2RobotFrameIndex) -> None:
        ep, local = frame_index.resolve(59)
        assert ep.path == "/data/ep2"
        assert local == 29

    def test_out_of_range_high(self, frame_index: X2RobotFrameIndex) -> None:
        with pytest.raises(IndexError, match="out of range"):
            frame_index.resolve(60)

    def test_out_of_range_negative(self, frame_index: X2RobotFrameIndex) -> None:
        with pytest.raises(IndexError, match="out of range"):
            frame_index.resolve(-1)

    def test_single_episode(self) -> None:
        ep = make_episode(num_frames=5)
        idx = X2RobotFrameIndex([ep])
        for i in range(5):
            resolved_ep, local = idx.resolve(i)
            assert resolved_ep is ep
            assert local == i

    def test_all_indices_covered(self, frame_index: X2RobotFrameIndex) -> None:
        """Every global index in [0, total_frames) resolves without error."""
        for g in range(frame_index.total_frames):
            ep, local = frame_index.resolve(g)
            assert 0 <= local < ep.num_frames


class TestFrameIndexSerialization:
    def test_shared_catalog_range_detection_is_constant_time_for_long_ranges(self):
        class CountingSequence:
            def __init__(self, n: int):
                self.n = n
                self.iterated = False

            def __len__(self):
                return self.n

            def __getitem__(self, idx):
                if idx < 0:
                    idx += self.n
                if idx < 0 or idx >= self.n:
                    raise IndexError(idx)
                return idx

            def __iter__(self):
                self.iterated = True
                raise AssertionError("long range detection should not iterate")

        seq = CountingSequence(10_000)

        assert _is_range_sequence(seq)
        assert not seq.iterated

    def test_shared_catalog_range_detection_keeps_sparse_sequences_sparse(self):
        assert not _is_range_sequence([0, 2, 3, 4])

    def test_shared_catalog_key_tracks_persisted_episode_metadata(self):
        base = make_episode(
            "/data/ep0",
            num_frames=10,
            st_frame=0,
            ed_frame=10,
            length=10,
            task_name="old_task",
            cam_mapping={"cam0": "front"},
            instruction="old instruction",
            action_key_mapping={"x": "raw_x"},
        )
        changed = make_episode(
            "/data/ep0",
            num_frames=10,
            st_frame=0,
            ed_frame=10,
            length=10,
            task_name="new_task",
            cam_mapping={"cam0": "wrist"},
            instruction="new instruction",
            action_key_mapping={"x": "new_raw_x"},
        )

        assert make_episode_catalog_key(
            [base],
            namespace="same-config:train",
            source_name="source",
        ) != make_episode_catalog_key(
            [changed],
            namespace="same-config:train",
            source_name="source",
        )

    def test_state_dict_roundtrip(
        self, frame_index: X2RobotFrameIndex, three_episodes: List[Episode]
    ) -> None:
        state = frame_index.state_dict()
        restored = X2RobotFrameIndex.from_state_dict(state)
        assert restored.total_frames == frame_index.total_frames
        assert len(restored.episodes) == len(three_episodes)
        # Verify resolution is identical
        for g in range(frame_index.total_frames):
            ep1, l1 = frame_index.resolve(g)
            ep2, l2 = restored.resolve(g)
            assert ep1 == ep2
            assert l1 == l2

    def test_shared_episode_catalog_roundtrip(self, tmp_path) -> None:
        episodes = [
            make_episode(
                "/data/ep0",
                num_frames=5,
                st_frame=0,
                ed_frame=5,
                length=5,
                no_static_frames=[0, 1, 2, 3, 4],
                task_name="range_task",
            ),
            make_episode(
                "/data/ep1",
                num_frames=3,
                st_frame=10,
                ed_frame=20,
                length=20,
                no_static_frames=[10, 12, 15],
                task_name="sparse_task",
                action_key_mapping={"x": "raw_x"},
                instruction="pick",
            ),
        ]
        idx = X2RobotFrameIndex(episodes)
        manifest = idx.share_episode_catalog(
            namespace="pytest",
            source_name="source",
            root_dir=str(tmp_path),
        )

        assert manifest is not None
        assert manifest["num_episodes"] == 2
        assert manifest["range_no_static_episodes"] == 1
        assert manifest["sparse_no_static_episodes"] == 1
        assert manifest["sparse_no_static_values"] == 3

        ep0, local0 = idx.resolve(2)
        assert ep0.path == "/data/ep0"
        assert ep0.task_name == "range_task"
        assert ep0.no_static_frames[local0] == 2

        ep1, local1 = idx.resolve(6)
        assert ep1.path == "/data/ep1"
        assert list(ep1.no_static_frames) == [10, 12, 15]
        assert ep1.no_static_frames[local1] == 12
        assert ep1.action_key_mapping == {"x": "raw_x"}
        assert ep1.instruction == "pick"

        reopened = X2RobotFrameIndex.from_shared_catalog(manifest["root"])
        assert reopened.num_episodes == 2
        assert reopened.total_frames == idx.total_frames
        assert [ep.path for ep in reopened.iter_episodes()] == [
            "/data/ep0",
            "/data/ep1",
        ]
        reopened_ep, reopened_local = reopened.resolve(6)
        assert reopened_ep.path == "/data/ep1"
        assert reopened_local == 1

    def test_dataset_opens_shared_catalog_manifest_without_rebuilding(
        self, tmp_path, monkeypatch
    ) -> None:
        topic = _make_topic_dir(str(tmp_path), "topic_a", num_episodes=2)
        episodes = [
            {"path": os.path.join(topic, "ep0000"), "task_name": "task_a"},
            {"path": os.path.join(topic, "ep0001"), "task_name": "task_b"},
        ]
        manifest_path = tmp_path / "shared_manifest.json"
        base_config = {
            "dataset": {
                "pipeline": [],
                "processors": {},
                "action_horizon": 10,
                "shared_episode_catalog": {
                    "enabled": True,
                    "root_dir": str(tmp_path / "catalogs"),
                    "namespace": "pytest-open-only",
                    "manifest_path": str(manifest_path),
                },
                "sources": [
                    {
                        "name": "source",
                        "source_type": "action",
                        "paths": [{"episodes": episodes, "split": "both"}],
                    }
                ],
                "sampler": {
                    "type": "pretrain_streaming",
                    "batch_size": 2,
                    "seed": 7,
                },
            }
        }

        dataset, sampler = X2RobotDataset.from_config(base_config)
        assert manifest_path.exists()
        assert dataset.sources[0].num_episodes == 2
        assert len(sampler) > 0

        def _raise_from_config(*args, **kwargs):
            raise AssertionError("DataSource.from_config should not rebuild episodes")

        monkeypatch.setattr(DataSource, "from_config", _raise_from_config)

        open_config = json.loads(json.dumps(base_config))
        open_config["dataset"]["shared_episode_catalog"]["open_manifest_only"] = True
        reopened, reopened_sampler = X2RobotDataset.from_config(open_config)

        assert reopened.sources[0].num_episodes == 2
        assert reopened.sources[0].total_frames == dataset.sources[0].total_frames
        ep, local = reopened.sources[0].frame_index.resolve(0)
        assert ep.path == os.path.join(topic, "ep0000")
        assert local == 0
        assert len(reopened_sampler) == len(sampler)


def _make_topic_dir(root: str, name: str, num_episodes: int = 1) -> str:
    """Create a topic directory under *root* with valid episode subdirs."""
    topic = os.path.join(root, name)
    os.makedirs(topic, exist_ok=True)
    for i in range(num_episodes):
        ep_name = f"ep{i:04d}"
        ep_dir = os.path.join(topic, ep_name)
        os.makedirs(ep_dir, exist_ok=True)
        # A minimal JSON with total > action_horizon (10)
        json_path = os.path.join(ep_dir, f"{ep_name}.json")
        with open(json_path, "w") as f:
            json.dump({"total": 50}, f)
    return topic


class TestFromYamlDatasetType:
    def test_collection_path_without_report_maps_registered_type(self, tmp_path):
        robot_root = (
            tmp_path / "x2robot_data" / "collection" / "123456"
            / "SYNTH_RT" / "XRZM0001"
        )
        topic = _make_topic_dir(str(robot_root), "collection_topic")

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            data_config={"train_test_split": 1.0},
        )

        assert len(idx.episodes) == 1
        assert idx.episodes[0].episode_type == "domain_ex"

    def test_report_type_has_priority_over_collection_robot_type(self, tmp_path):
        robot_root = (
            tmp_path / "x2robot_data" / "collection" / "123456"
            / "SYNTH_RT" / "XRZM0001"
        )
        topic = _make_topic_dir(str(robot_root), "collection_topic")
        with open(os.path.join(topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "RAW_X2"}, f)

        assert _classify_dataset_type(topic) == "domain_x2"

    def test_legacy_robot_id_mapping_is_configurable(self, tmp_path):
        topic = _make_topic_dir(
            str(tmp_path / "owner" / "robot42"), "legacy_topic"
        )
        mapping_file = tmp_path / "robot_types.json"
        mapping_file.write_text(
            json.dumps({"robot42": "SYNTH_RT"}), encoding="utf-8"
        )

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            data_config={
                "train_test_split": 1.0,
                "identity": {"robot_type_map_file": str(mapping_file)},
            },
        )

        assert idx.episodes[0].episode_type == "domain_ex"

    def test_open_action_path_uses_report_type(self, tmp_path):
        topic = _make_topic_dir(
            str(
                tmp_path
                / "Open_Action_datasets_as_mp4"
                / "AgiBotWorld-Alpha-v2"
            ),
            "413",
        )
        with open(os.path.join(topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "agibotworld_alpha"}, f)

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            data_config={"train_test_split": 1.0},
        )

        assert idx.episodes[0].episode_type == "agibotworld_alpha"

    def test_cache_hit_reclassifies_collection_episode_type(self, tmp_path):
        from x2robot_dataset_v2.cache import EpisodeCache

        robot_root = (
            tmp_path / "x2robot_data" / "collection" / "123456"
            / "SYNTH_RT" / "XRZM0001"
        )
        topic = _make_topic_dir(str(robot_root), "collection_topic")
        episode_path = os.path.join(topic, "ep0000")
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"))
        key = cache.compute_key(topic, [], 1.0)
        cache.save(
            key,
            [make_episode(episode_path, episode_type="domain_x2")],
            [],
        )

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            data_config={"train_test_split": 1.0},
            episode_cache=cache,
        )

        assert idx.episodes[0].episode_type == "domain_ex"

    def test_parent_directory_is_not_auto_expanded(self, tmp_path):
        """Configured paths must be topic dirs; parent dirs are not expanded."""
        _make_topic_dir(str(tmp_path), "topic_a")
        _make_topic_dir(str(tmp_path), "topic_b")

        errors = []
        set_discovery_error_collector(errors)
        try:
            idx = X2RobotFrameIndex.from_yaml([{"path": str(tmp_path)}])
        finally:
            set_discovery_error_collector(None)

        assert idx.episodes == []
        assert len(errors) == 1
        assert errors[0]["error_type"] == "ValueError"
        assert "No valid episodes discovered" in errors[0]["error_msg"]

    def test_unknown_dataset_type_raises_and_does_not_cache(self, tmp_path):
        """Unknown report.json dataset_type is a data-contract error."""
        from x2robot_dataset_v2.cache import EpisodeCache

        topic = _make_topic_dir(str(tmp_path), "topic_unknown")
        with open(os.path.join(topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "new_unregistered_type"}, f)

        cache_dir = tmp_path / "cache"
        cache = EpisodeCache(cache_dir=str(cache_dir))

        with pytest.raises(
            UnknownDatasetTypeError,
            match="Unknown dataset_type in report.json",
        ):
            X2RobotFrameIndex.from_yaml(
                [{"path": topic}],
                split="train",
                episode_cache=cache,
            )

        assert list(cache_dir.iterdir()) == []

    def test_registered_report_type_maps_to_canonical_domain(self, tmp_path):
        """Registered report labels are canonicalized to their domain."""
        topic = _make_topic_dir(str(tmp_path), "topic_rd")
        with open(os.path.join(topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "RAW_RD"}, f)

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            data_config={"train_test_split": 1.0},
        )

        assert len(idx.episodes) == 1
        assert idx.episodes[0].episode_type == "domain_rd"

    def test_robomind_v2_ark_dataset_type_is_registered(self, tmp_path):
        """RoboMIND v2 Ark report labels are accepted as action episodes."""
        topic = _make_topic_dir(str(tmp_path), "topic_ark")
        with open(os.path.join(topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "robomind_v2_0_ark"}, f)

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            data_config={"train_test_split": 1.0},
        )

        assert len(idx.episodes) == 1
        assert idx.episodes[0].episode_type == "robomind_v2_0_ark"

    def test_failed_topic_does_not_write_cache(self, tmp_path, monkeypatch):
        """Runtime discovery failures are reported but not cached."""
        from x2robot_dataset_v2.cache import EpisodeCache
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        topic = tmp_path / "empty_topic"
        topic.mkdir()
        cache_dir = tmp_path / "cache"
        cache = EpisodeCache(cache_dir=str(cache_dir))

        errors = []
        set_discovery_error_collector(errors)
        try:
            idx = X2RobotFrameIndex.from_yaml(
                [{"path": str(topic)}],
                split="train",
                episode_cache=cache,
            )
        finally:
            set_discovery_error_collector(None)

        assert idx.episodes == []
        assert len(errors) == 1
        assert errors[0]["error_type"] == "ValueError"
        assert list(cache_dir.iterdir()) == []

        rediscover_calls = []

        def _rediscover(*args, **kwargs):
            rediscover_calls.append((args, kwargs))
            return []

        monkeypatch.setattr(
            frame_index_mod,
            "_discover_episodes_default",
            _rediscover,
        )
        errors = []
        set_discovery_error_collector(errors)
        try:
            idx = X2RobotFrameIndex.from_yaml(
                [{"path": str(topic)}],
                split="train",
                episode_cache=cache,
            )
        finally:
            set_discovery_error_collector(None)

        assert idx.episodes == []
        assert len(rediscover_calls) == 1
        assert len(errors) == 1
        assert errors[0]["error_type"] == "ValueError"
        assert "from_cache" not in errors[0]

    def test_cache_skip_miss_skips_topic_without_discovery(
        self, tmp_path, monkeypatch
    ):
        """Cache-only mode drops cache-miss topics instead of rebuilding."""
        from x2robot_dataset_v2.cache import EpisodeCache
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        topic = _make_topic_dir(str(tmp_path), "topic_a")
        cache_dir = tmp_path / "cache"
        cache = EpisodeCache(cache_dir=str(cache_dir), skip_miss=True)

        discover_calls = []

        def _discover(*args, **kwargs):
            discover_calls.append((args, kwargs))
            raise AssertionError("cache miss should have been skipped")

        monkeypatch.setattr(
            frame_index_mod,
            "_discover_topic_episode_lists",
            _discover,
        )

        idx = X2RobotFrameIndex.from_yaml(
            [{"path": topic}],
            split="train",
            episode_cache=cache,
        )

        assert idx.episodes == []
        assert discover_calls == []
        assert list(cache_dir.iterdir()) == []

    def test_cache_skip_miss_from_config(self, tmp_path):
        """YAML cache.skip_miss is parsed onto EpisodeCache."""
        from x2robot_dataset_v2.cache import EpisodeCache

        cache = EpisodeCache.from_config(
            {
                "enabled": True,
                "dir": str(tmp_path / "cache"),
                "skip_miss": True,
            }
        )

        assert cache is not None
        assert cache.skip_miss is True

    def test_episode_list_cache_skip_miss_skips_build(
        self, tmp_path, monkeypatch
    ):
        """Curated episode-list cache misses also honor cache-only mode."""
        from x2robot_dataset_v2.cache import EpisodeCache
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        ep_dir = tmp_path / "topic_a" / "ep0000"
        ep_dir.mkdir(parents=True)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"), skip_miss=True)

        build_calls = []

        def _build(*args, **kwargs):
            build_calls.append((args, kwargs))
            raise AssertionError("episode list cache miss should be skipped")

        monkeypatch.setattr(frame_index_mod, "_build_episode_raw_dict", _build)

        idx = X2RobotFrameIndex.from_episode_list(
            [{"path": str(ep_dir)}],
            split="train",
            episode_cache=cache,
        )

        assert idx.episodes == []
        assert build_calls == []

    def test_distributed_cache_hits_are_loaded_only_by_owner_rank(
        self, monkeypatch
    ):
        """Distributed cache-hit payloads are sharded instead of loaded by every rank."""
        import torch.distributed as dist
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        config_paths = [
            {"path": f"/data/topic_{i}", "task_name": f"task_{i}"}
            for i in range(4)
        ]
        load_calls = []

        def _ep(topic_idx: int, task_name: str = "stale") -> Episode:
            return Episode(
                path=f"/data/topic_{topic_idx}/ep0",
                num_frames=1,
                st_frame=0,
                ed_frame=1,
                length=1,
                episode_type="domain_x",
                task_name=task_name,
            )

        class DummyCache:
            rebuild = False

            @staticmethod
            def compute_key(topic_path, filter_configs, train_ratio, topic_slice_identity=None):
                return topic_path

            def load_with_status(self, key):
                load_calls.append(key)
                topic_idx = int(key.rsplit("_", 1)[1])
                return "hit", ([_ep(topic_idx)], []), {}

        def fake_all_gather_object(gathered, payload):
            gathered[0] = payload
            gathered[1] = {
                "results": {
                    1: ([_ep(1, "task_1")], []),
                    3: ([_ep(3, "task_3")], []),
                },
                "contract_errors": {},
            }

        monkeypatch.setattr(
            frame_index_mod, "get_rank_and_world_size", lambda **_kw: (0, 2)
        )
        monkeypatch.setattr(
            frame_index_mod, "distributed_collectives_available", lambda: True
        )
        monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)

        idx = X2RobotFrameIndex.from_yaml(
            config_paths,
            split="train",
            episode_cache=DummyCache(),
        )

        assert load_calls == ["/data/topic_0", "/data/topic_2"]
        assert [ep.path for ep in idx.episodes] == [
            "/data/topic_0/ep0",
            "/data/topic_1/ep0",
            "/data/topic_2/ep0",
            "/data/topic_3/ep0",
        ]
        assert [ep.task_name for ep in idx.episodes] == [
            "task_0",
            "task_1",
            "task_2",
            "task_3",
        ]

    def test_legacy_distributed_unknown_dataset_type_raises_after_gather(
        self, tmp_path, monkeypatch
    ):
        """Legacy distributed path gathers contract errors before raising."""
        import torch.distributed as dist
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        bad_topic = _make_topic_dir(str(tmp_path), "topic_unknown")
        with open(os.path.join(bad_topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "new_unregistered_type"}, f)
        other_topic = _make_topic_dir(str(tmp_path), "topic_other")

        gathered_called = []

        def fake_all_gather_object(gathered, payload):
            gathered_called.append(payload)
            assert "results" in payload
            assert "contract_errors" in payload
            assert 0 in payload["contract_errors"]
            gathered[0] = payload
            gathered[1] = {
                "results": {1: ([], [])},
                "contract_errors": {},
            }

        monkeypatch.setattr(
            frame_index_mod, "get_rank_and_world_size", lambda **_kw: (0, 2)
        )
        monkeypatch.setattr(
            frame_index_mod, "distributed_collectives_available", lambda: True
        )
        monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)

        with pytest.raises(
            UnknownDatasetTypeError,
            match="Unknown dataset_type in report.json",
        ):
            X2RobotFrameIndex.from_yaml(
                [{"path": bad_topic}, {"path": other_topic}],
                split="train",
                episode_cache=None,
            )

        assert len(gathered_called) == 1


# ---------------------------------------------------------------------------
# Tests for _build_episode_raw_dict (shared by topic-scan and episode-list paths)
# ---------------------------------------------------------------------------


class TestBuildEpisodeRawDict:
    def test_valid_episode_no_cam_check(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "topic_a", num_episodes=1)
        ep_dir = os.path.join(topic, "ep0000")
        raw = _build_episode_raw_dict(ep_dir, cam_mapping={}, action_horizon=10)
        assert raw is not None
        assert raw["path"] == ep_dir
        # total=50 → ed_frame=50 (exclusive), st_frame=0, num_frames=50
        assert raw["num_frames"] == 50
        assert raw["ed_frame"] == 50
        assert raw["length"] == 50

    def test_missing_json_returns_none(self, tmp_path):
        ep_dir = tmp_path / "ep_no_json"
        ep_dir.mkdir()
        raw = _build_episode_raw_dict(
            str(ep_dir), cam_mapping={}, action_horizon=10
        )
        assert raw is None

    def test_not_a_directory_returns_none(self, tmp_path):
        file_path = tmp_path / "a_file.txt"
        file_path.write_text("hi")
        raw = _build_episode_raw_dict(
            str(file_path), cam_mapping={}, action_horizon=10
        )
        assert raw is None

    def test_missing_camera_returns_none(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=1)
        ep_dir = os.path.join(topic, "ep0000")
        raw = _build_episode_raw_dict(
            ep_dir, cam_mapping={"hand": "leftImg"}, action_horizon=10
        )
        # _make_topic_dir does not create mp4 files → missing cam → None
        assert raw is None

    def test_insufficient_frames_returns_none(self, tmp_path):
        ep_dir = tmp_path / "short"
        ep_dir.mkdir()
        with open(ep_dir / "short.json", "w") as f:
            json.dump({"total": 5}, f)  # <= action_horizon
        raw = _build_episode_raw_dict(
            str(ep_dir), cam_mapping={}, action_horizon=10
        )
        assert raw is None


# ---------------------------------------------------------------------------
# Tests for X2RobotFrameIndex.from_episode_list
# ---------------------------------------------------------------------------


class TestFromEpisodeList:
    @staticmethod
    def _make_entries(tmp_path, num: int):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=num)
        return topic, [
            {"path": os.path.join(topic, f"ep{i:04d}")} for i in range(num)
        ]

    def test_basic_inline_entries_default_both(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=3)
        for i, e in enumerate(entries):
            e["task_name"] = f"t{i}"
        fi = X2RobotFrameIndex.from_episode_list(entries, split="train")
        assert len(fi.episodes) == 3
        assert sorted(ep.task_name for ep in fi.episodes) == ["t0", "t1", "t2"]

    def test_mixed_layout_entries_share_dataset_type_classifier(self, tmp_path):
        collection_topic = _make_topic_dir(
            str(
                tmp_path / "x2robot_data" / "collection" / "123"
                / "SYNTH_RT" / "XRZM0001"
            ),
            "collection_topic",
        )
        open_topic = _make_topic_dir(
            str(
                tmp_path
                / "Open_Action_datasets_as_mp4"
                / "AgiBotWorld-Alpha-v2"
            ),
            "413",
        )
        with open(os.path.join(open_topic, "report.json"), "w") as f:
            json.dump({"dataset_type": "agibotworld_alpha"}, f)
        entries = [
            {"path": os.path.join(collection_topic, "ep0000")},
            {"path": os.path.join(open_topic, "ep0000")},
        ]

        idx = X2RobotFrameIndex.from_episode_list(entries, split="train")

        assert [ep.episode_type for ep in idx.episodes] == [
            "domain_ex",
            "agibotworld_alpha",
        ]

    def test_trainable_frames_limit_episode_list_samples(self, tmp_path):
        topic, entries = self._make_entries(tmp_path, num=1)
        entries[0]["trainable_frames"] = [5, 2, 5, 8]

        fi = X2RobotFrameIndex.from_episode_list(entries, split="train")

        assert fi.total_frames == 3
        assert len(fi.episodes) == 1
        ep = fi.episodes[0]
        assert ep.path == os.path.join(topic, "ep0000")
        assert ep.no_static_frames == [2, 5, 8]
        assert ep.num_frames == 3
        assert [ep.no_static_frames[fi.resolve(i)[1]] for i in range(3)] == [2, 5, 8]

    def test_episode_list_window_margin_trims_anchor_count_only(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=1)

        fi = X2RobotFrameIndex.from_episode_list(
            entries,
            split="train",
            data_config={
                "window": {
                    "action_horizon": 10,
                    "right_padding": False,
                }
            },
        )

        # total=50 frames, action_horizon=10, right_padding=False →
        # right_margin=10 trims the last 10 anchors. ed_frame is the readable
        # bound (=total=50, last frame stays readable); only the anchor range
        # iter_ed shrinks to 50-10=40. (Was 39 under the old ed_frame=total-1
        # convention; ed_frame=total makes 40 the correct anchor count.)
        assert fi.total_frames == 40
        ep = fi.episodes[0]
        assert ep.no_static_frames is None
        assert ep.iter_st == 0
        assert ep.iter_ed == 40
        assert ep.num_frames == 40

    def test_trainable_frames_reject_out_of_bounds(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=1)
        entries[0]["trainable_frames"] = [999]

        with pytest.raises(ValueError, match="trainable_frames frame index out of bounds"):
            X2RobotFrameIndex.from_episode_list(entries, split="train")

    def test_trainable_frames_cache_key_is_distinct(self, tmp_path):
        from x2robot_dataset_v2.cache import EpisodeCache

        _, entries = self._make_entries(tmp_path, num=1)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"))
        entries_a = [{**entries[0], "trainable_frames": [1, 2]}]
        entries_b = [{**entries[0], "trainable_frames": [3, 4]}]

        X2RobotFrameIndex.from_episode_list(
            entries_a, split="train", episode_cache=cache,
        )
        X2RobotFrameIndex.from_episode_list(
            entries_b, split="train", episode_cache=cache,
        )

        assert len(list((tmp_path / "cache").glob("*.json.gz"))) == 2

    @pytest.mark.parametrize("cached", [False, True])
    def test_explicit_val_only_never_enters_train(self, tmp_path, cached):
        from x2robot_dataset_v2.cache import EpisodeCache
        _, entries = self._make_entries(tmp_path, num=3)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache")) if cached else None
        if cached:
            X2RobotFrameIndex.from_episode_list(entries, split="train", episode_cache=cache, split_spec="train")
        val = X2RobotFrameIndex.from_episode_list(entries, split="val", split_spec="val_only", episode_cache=cache)
        train = X2RobotFrameIndex.from_episode_list(entries, split="train", split_spec="val_only", episode_cache=cache)
        assert {e.path for e in val.episodes} == {e["path"] for e in entries}
        assert not train.episodes

    def test_episode_list_is_train_only_even_when_split_spec_both(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=3)
        train = X2RobotFrameIndex.from_episode_list(
            entries, split="train", split_spec="both"
        )
        val = X2RobotFrameIndex.from_episode_list(
            entries, split="val", split_spec="both"
        )
        assert len(train.episodes) == 3
        assert len(val.episodes) == 0

    def test_split_train_only_empties_val(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=3)
        train = X2RobotFrameIndex.from_episode_list(
            entries, split="train", split_spec="train"
        )
        val = X2RobotFrameIndex.from_episode_list(
            entries, split="val", split_spec="train"
        )
        assert len(train.episodes) == 3
        assert len(val.episodes) == 0

    def test_split_val_spec_is_treated_as_train_selection(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=3)
        train = X2RobotFrameIndex.from_episode_list(
            entries, split="train", split_spec="val"
        )
        val = X2RobotFrameIndex.from_episode_list(
            entries, split="val", split_spec="val"
        )
        assert len(train.episodes) == 3
        assert len(val.episodes) == 0

    def test_split_ratio_is_treated_as_train_selection(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=10)
        train = X2RobotFrameIndex.from_episode_list(
            entries, split="train", split_spec=0.8
        )
        val = X2RobotFrameIndex.from_episode_list(
            entries, split="val", split_spec=0.8
        )
        assert len(train.episodes) == 10
        assert len(val.episodes) == 0
        train2 = X2RobotFrameIndex.from_episode_list(
            entries, split="train", split_spec=0.8
        )
        assert [ep.path for ep in train.episodes] == [
            ep.path for ep in train2.episodes
        ]

    def test_cache_key_reflects_train_test_split_under_ratio(self, tmp_path):
        """When split_spec='ratio', bumping data_config.train_test_split must
        change the cache key so the cache is rebuilt (and not silently reused
        with stale splits)."""
        from x2robot_dataset_v2.cache import EpisodeCache

        _, entries = self._make_entries(tmp_path, num=10)
        cache_dir = tmp_path / "cache"
        cache = EpisodeCache(cache_dir=str(cache_dir))

        # Run once with ratio=0.9 via data_config.
        X2RobotFrameIndex.from_episode_list(
            entries, split="train",
            data_config={"train_test_split": 0.9},
            episode_cache=cache, split_spec="ratio",
        )
        files_at_0p9 = sorted(os.listdir(str(cache_dir)))

        # Run with a different ratio.
        X2RobotFrameIndex.from_episode_list(
            entries, split="train",
            data_config={"train_test_split": 0.7},
            episode_cache=cache, split_spec="ratio",
        )
        files_at_both = sorted(os.listdir(str(cache_dir)))

        # Two distinct cache files should exist -- the key changed.
        assert len(files_at_both) == 2
        assert set(files_at_0p9).issubset(set(files_at_both))

    def test_unknown_split_spec_raises(self, tmp_path):
        _, entries = self._make_entries(tmp_path, num=1)
        with pytest.raises(ValueError, match="Unknown split_spec"):
            X2RobotFrameIndex.from_episode_list(
                entries, split="train", split_spec="bogus"
            )

    def test_skips_invalid_entries(self, tmp_path):
        topic, valid = self._make_entries(tmp_path, num=1)
        entries = valid + [{"path": str(tmp_path / "does_not_exist")}]
        fi = X2RobotFrameIndex.from_episode_list(entries, split="train")
        assert len(fi.episodes) == 1
        assert fi.episodes[0].path == os.path.join(topic, "ep0000")

    def test_per_episode_metadata_override(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=2)
        entries = [
            {
                "path": os.path.join(topic, "ep0000"),
                "task_name": "grasp",
                "instruction": "pick up the cup",
            },
            {"path": os.path.join(topic, "ep0001"), "task_name": "push"},
        ]
        fi = X2RobotFrameIndex.from_episode_list(entries, split="train")
        by_task = {ep.task_name: ep for ep in fi.episodes}
        assert by_task["grasp"].instruction == "pick up the cup"
        assert by_task["push"].instruction is None

    def test_topic_cache_train_hit_reused_for_episode_list(self, tmp_path):
        from x2robot_dataset_v2.cache import EpisodeCache

        topic, entries = self._make_entries(tmp_path, num=2)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"))
        key = cache.compute_key(topic, [], 0.95)
        cache.save(
            key,
            [make_episode(entries[0]["path"], task_name="stale_task")],
            [],
        )

        entries[0]["task_name"] = "fresh_task"
        fi = X2RobotFrameIndex.from_episode_list(
            [entries[0]],
            split="train",
            episode_cache=cache,
        )

        assert [ep.path for ep in fi.episodes] == [entries[0]["path"]]
        assert fi.episodes[0].task_name == "fresh_task"

    def test_topic_cache_val_hit_reused_as_episode_list_train(self, tmp_path):
        from x2robot_dataset_v2.cache import EpisodeCache

        topic, entries = self._make_entries(tmp_path, num=2)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"))
        key = cache.compute_key(topic, [], 0.95)
        cache.save(
            key,
            [],
            [make_episode(entries[1]["path"], task_name="cached_val")],
        )

        train = X2RobotFrameIndex.from_episode_list(
            [entries[1]],
            split="train",
            episode_cache=cache,
        )
        val = X2RobotFrameIndex.from_episode_list(
            [entries[1]],
            split="val",
            episode_cache=cache,
        )

        assert [ep.path for ep in train.episodes] == [entries[1]["path"]]
        assert val.episodes == []

    def test_topic_cache_partial_hit_builds_remaining_entries(self, tmp_path):
        from x2robot_dataset_v2.cache import EpisodeCache

        topic, entries = self._make_entries(tmp_path, num=2)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"))
        key = cache.compute_key(topic, [], 0.95)
        cache.save(key, [make_episode(entries[0]["path"])], [])

        fi = X2RobotFrameIndex.from_episode_list(
            entries,
            split="train",
            episode_cache=cache,
        )

        assert [ep.path for ep in fi.episodes] == [
            entries[0]["path"],
            entries[1]["path"],
        ]

    def test_topic_cache_hit_reinjects_episode_entry_metadata(self, tmp_path):
        from x2robot_dataset_v2.cache import EpisodeCache

        topic, entries = self._make_entries(tmp_path, num=1)
        cache = EpisodeCache(cache_dir=str(tmp_path / "cache"))
        key = cache.compute_key(topic, [], 0.95)
        cache.save(key, [make_episode(entries[0]["path"])], [])
        entry = {
            "path": entries[0]["path"],
            "task_name": "override_task",
            "instruction": "pick",
            "cam_mapping": {"hand": "leftImg"},
        }

        fi = X2RobotFrameIndex.from_episode_list(
            [entry],
            split="train",
            episode_cache=cache,
        )

        assert fi.episodes[0].task_name == "override_task"
        assert fi.episodes[0].instruction == "pick"
        assert fi.episodes[0].cam_mapping == {"hand": "leftImg"}

    def test_topic_cache_reclassification_is_memoized_per_topic(
        self, tmp_path, monkeypatch
    ):
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        topic, entries = self._make_entries(tmp_path, num=3)
        cached = [make_episode(entry["path"]) for entry in entries]
        type_calls = []
        eet_calls = []

        def classify(topic_path, data_config=None):
            type_calls.append(topic_path)
            return "domain_x"

        def read_eet(topic_path):
            eet_calls.append(topic_path)
            return "gripper"

        monkeypatch.setattr(
            frame_index_mod, "_classify_dataset_type", classify
        )
        monkeypatch.setattr(frame_index_mod, "_read_report_eet", read_eet)

        class DummyCache:
            @staticmethod
            def compute_key(topic_path, filter_configs, train_test_split, topic_slice_identity=None):
                return topic_path

            @staticmethod
            def load(cache_key):
                return cached, []

        matched, remaining, stats = (
            frame_index_mod._load_episode_entries_from_topic_cache(
                episode_entries=entries,
                episode_cache=DummyCache(),
                filter_configs=[],
                train_test_split=0.95,
            )
        )

        assert len(matched) == 3
        assert remaining == []
        assert stats["topic_hits"] == 1
        assert type_calls == [topic]
        assert eet_calls == [topic]

    def test_episode_list_cache_reclassification_is_memoized_per_topic(
        self, tmp_path, monkeypatch
    ):
        import x2robot_dataset_v2.samplers.frame_index as frame_index_mod

        topic, entries = self._make_entries(tmp_path, num=3)
        cached = [make_episode(entry["path"]) for entry in entries]
        type_calls = []
        eet_calls = []

        def classify(topic_path, data_config=None):
            type_calls.append(topic_path)
            return "domain_x"

        def read_eet(topic_path):
            eet_calls.append(topic_path)
            return "gripper"

        monkeypatch.setattr(
            frame_index_mod, "_classify_dataset_type", classify
        )
        monkeypatch.setattr(frame_index_mod, "_read_report_eet", read_eet)

        selected = frame_index_mod._select_cached_episode_entries(
            cached, entries
        )

        assert len(selected) == 3
        assert type_calls == [topic]
        assert eet_calls == [topic]


# ---------------------------------------------------------------------------
# Tests for DataSource.from_config dispatch between topic / episode-list modes
# ---------------------------------------------------------------------------


class TestDataSourceEpisodeListDispatch:
    def test_inline_episodes_entry(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=2)
        src_cfg = {
            "paths": [
                {
                    "episodes": [
                        {
                            "path": os.path.join(topic, f"ep{i:04d}"),
                            "task_name": f"t{i}",
                        }
                        for i in range(2)
                    ],
                    "split": "both",
                }
            ]
        }
        ds = DataSource.from_config(name="curated", source_config=src_cfg)
        assert len(ds.frame_index.episodes) == 2

    def test_episodes_file_jsonl(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=3)
        jsonl_path = tmp_path / "curated.jsonl"
        with open(jsonl_path, "w") as f:
            for i in range(3):
                entry = {
                    "path": os.path.join(topic, f"ep{i:04d}"),
                    "task_name": f"t{i}",
                }
                f.write(json.dumps(entry) + "\n")
        src_cfg = {
            "paths": [
                {"episodes_file": str(jsonl_path), "split": "train"}
            ]
        }
        ds = DataSource.from_config(
            name="curated", source_config=src_cfg, split="train"
        )
        assert len(ds.frame_index.episodes) == 3
        # split_spec=train → val half is empty
        ds_val = DataSource.from_config(
            name="curated", source_config=src_cfg, split="val"
        )
        assert len(ds_val.frame_index.episodes) == 0

    def test_episodes_file_jsonl_trainable_frames(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=1)
        jsonl_path = tmp_path / "curated_trainable.jsonl"
        with open(jsonl_path, "w") as f:
            f.write(json.dumps({
                "path": os.path.join(topic, "ep0000"),
                "trainable_frames": [4, 7],
            }) + "\n")
        src_cfg = {
            "paths": [
                {"episodes_file": str(jsonl_path), "split": "train"}
            ]
        }

        ds = DataSource.from_config(
            name="curated", source_config=src_cfg, split="train"
        )

        assert ds.frame_index.total_frames == 2
        assert ds.frame_index.episodes[0].no_static_frames == [4, 7]

    def test_episodes_file_json_array(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=2)
        json_path = tmp_path / "curated.json"
        data = [os.path.join(topic, f"ep{i:04d}") for i in range(2)]
        json_path.write_text(json.dumps(data))
        src_cfg = {
            "paths": [{"episodes_file": str(json_path), "task_name": "push"}]
        }
        ds = DataSource.from_config(name="curated", source_config=src_cfg)
        assert len(ds.frame_index.episodes) == 2
        assert all(ep.task_name == "push" for ep in ds.frame_index.episodes)

    def test_string_episode_entries_shorthand(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=2)
        src_cfg = {
            "paths": [
                {
                    "episodes": [
                        os.path.join(topic, f"ep{i:04d}") for i in range(2)
                    ],
                    "task_name": "grasp",
                }
            ]
        }
        ds = DataSource.from_config(name="curated", source_config=src_cfg)
        assert len(ds.frame_index.episodes) == 2
        assert all(ep.task_name == "grasp" for ep in ds.frame_index.episodes)

    def test_mixing_topic_and_episode_list_raises(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=1)
        src_cfg = {
            "paths": [
                {"path": topic},
                {"episodes": [os.path.join(topic, "ep0000")]},
            ]
        }
        with pytest.raises(ValueError, match="mixing"):
            DataSource.from_config(name="bad", source_config=src_cfg)

    def test_unclassified_entry_raises(self):
        src_cfg = {"paths": [{"task_name": "t"}]}
        with pytest.raises(ValueError, match="must contain one of"):
            DataSource.from_config(name="x", source_config=src_cfg)

    def test_source_defaults_propagate_to_each_episode(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=2)
        src_cfg = {
            "task_name": "source_default_task",
            "paths": [
                {
                    "episodes": [
                        os.path.join(topic, f"ep{i:04d}") for i in range(2)
                    ],
                }
            ],
        }
        ds = DataSource.from_config(name="curated", source_config=src_cfg)
        assert all(
            ep.task_name == "source_default_task"
            for ep in ds.frame_index.episodes
        )

    def test_per_episode_overrides_source_defaults(self, tmp_path):
        topic = _make_topic_dir(str(tmp_path), "t", num_episodes=2)
        src_cfg = {
            "task_name": "source_default_task",
            "paths": [
                {
                    "episodes": [
                        {
                            "path": os.path.join(topic, "ep0000"),
                            "task_name": "override",
                        },
                        os.path.join(topic, "ep0001"),
                    ],
                }
            ],
        }
        ds = DataSource.from_config(name="curated", source_config=src_cfg)
        by_name = {ep.task_name: ep for ep in ds.frame_index.episodes}
        assert set(by_name.keys()) == {"override", "source_default_task"}


class TestCacheLookupKeys:
    """Fallback-key policy: primary -> legacy -> env-gated pre-slice."""

    _FC = [{
        "type": "static_frame",
        "params": {"mode": "strict", "threshold": 0.004,
                   "scene_change_dims": {"k": [0]}},
    }]

    def test_pre_slice_key_gated_by_env(self, tmp_path, monkeypatch):
        from x2robot_dataset_v2.cache import EpisodeCache
        from x2robot_dataset_v2.samplers.frame_index import (
            _topic_cache_lookup_keys,
        )

        primary = EpisodeCache.compute_key(str(tmp_path), self._FC, 0.9)
        pre = EpisodeCache.compute_pre_slice_key(str(tmp_path), self._FC, 0.9)

        monkeypatch.delenv("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS", raising=False)
        keys_off = _topic_cache_lookup_keys(
            EpisodeCache, primary, str(tmp_path), self._FC, 0.9
        )
        assert keys_off[0] == primary
        assert pre not in keys_off

        monkeypatch.setenv("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS", "1")
        keys_on = _topic_cache_lookup_keys(
            EpisodeCache, primary, str(tmp_path), self._FC, 0.9
        )
        assert keys_on[0] == primary
        assert keys_on[-1] == pre
        assert len(keys_on) == len(keys_off) + 1

    def test_episode_list_variant_gated_by_env(self, tmp_path, monkeypatch):
        from x2robot_dataset_v2.cache import EpisodeCache
        from x2robot_dataset_v2.samplers.frame_index import (
            _episode_list_cache_lookup_keys,
        )

        paths = [str(tmp_path / "ep0")]
        primary = EpisodeCache.compute_episode_list_key(paths, self._FC, "ratio")
        pre = EpisodeCache.compute_episode_list_pre_slice_key(
            paths, self._FC, "ratio"
        )
        monkeypatch.delenv("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS", raising=False)
        assert pre not in _episode_list_cache_lookup_keys(
            EpisodeCache, primary, paths, self._FC, "ratio"
        )
        monkeypatch.setenv("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS", "1")
        assert pre in _episode_list_cache_lookup_keys(
            EpisodeCache, primary, paths, self._FC, "ratio"
        )

    def test_stub_cache_without_fallback_methods(self, monkeypatch):
        from x2robot_dataset_v2.samplers.frame_index import (
            _topic_cache_lookup_keys,
        )

        class _Stub:
            pass

        monkeypatch.setenv("X2ROBOT_CACHE_ACCEPT_PRE_SLICE_KEYS", "1")
        assert _topic_cache_lookup_keys(
            _Stub(), "primary", "/t", [], 0.9
        ) == ["primary"]


class TestSharedCatalogNamespaceSplit:
    """Explicit catalog namespace must stay split-aware (train/val manifests
    collide on one manifest path otherwise; the consume-side split guard then
    rejects whichever split reads the surviving file)."""

    def _cfg(self, **kw):
        from x2robot_dataset_v2.samplers.shared_episode_catalog_config import (
            SharedEpisodeCatalogConfig,
        )
        return SharedEpisodeCatalogConfig(
            enabled=True, root_dir="/tmp/cat", **kw
        )

    def test_explicit_namespace_is_split_suffixed(self):
        cfg = self._cfg(namespace="my_dataset")
        assert cfg.namespace_for("/cfg.yml", "train") == "my_dataset:train"
        assert cfg.namespace_for("/cfg.yml", "val") == "my_dataset:val"

    def test_explicit_namespace_default_paths_differ_per_split(self):
        cfg = self._cfg(namespace="my_dataset")
        p_train = cfg.default_manifest_path("/cfg.yml", "train")
        p_val = cfg.default_manifest_path("/cfg.yml", "val")
        assert p_train != p_val
        assert p_train.startswith("/tmp/cat/manifests/")

    def test_path_namespace_unchanged(self):
        cfg = self._cfg()
        ns = cfg.namespace_for("/some/cfg.yml", "train")
        assert ns.endswith("cfg.yml:train")
