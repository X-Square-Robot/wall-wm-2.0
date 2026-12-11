"""Tests for X2RobotDataset -- end-to-end integration with mock decoder."""

import json
import numpy as np
import pytest
import torch
from PIL import Image

from x2robot_dataset_v2.common.yaml_env import load_dataset_yaml
from x2robot_dataset_v2.common.torch_multiprocessing import (
    configure_file_descriptor_limit,
    configure_torch_multiprocessing_sharing,
)
from x2robot_dataset_v2.datasets.x2robot_dataset import (
    ALL_BAD_BATCH_KEY,
    X2RobotDataset,
    _BadSample,
    _collate_nested,
    _resolve_vga_packing_contract,
    _resolve_sources_include,
)
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from third_party.x2robot_dataset_v2.tests.conftest import (
    MockDecoder,
    SimpleConfig,
    make_episode,
)


class _FailOnTaggedIdxProcessor:
    def __init__(self, bad_indices):
        self.bad_indices = set(bad_indices)

    def __call__(self, data):
        if data["_tagged_idx"] in self.bad_indices:
            raise RuntimeError(f"synthetic bad sample {data['_tagged_idx']}")
        data["dataset_name"] = "domain_x"
        data["x"] = torch.tensor([data["_tagged_idx"]], dtype=torch.float32)
        return data


def _build_dataset(
    future_image_length: int = 0,
    future_image_interval: int = 1,
) -> X2RobotDataset:
    eps_action = [
        make_episode(f"/data/action/ep{i}", num_frames=10, st_frame=0, ed_frame=10, length=10)
        for i in range(2)
    ]
    eps_mm = [
        make_episode(
            f"/data/mm/ep{i}", num_frames=5, st_frame=0, ed_frame=5, length=5,
            episode_type="x2_multimodal",
        )
        for i in range(2)
    ]
    buffers = [
        DataSource("action", X2RobotFrameIndex(eps_action), ratio=0.7),
        DataSource("multimodal", X2RobotFrameIndex(eps_mm), ratio=0.3),
    ]
    config = SimpleConfig(
        future_image_length=future_image_length,
        future_image_interval=future_image_interval,
        action_horizon=10,
    )
    return X2RobotDataset(
        sources=buffers,
        decoder=MockDecoder(),
        config=config,
    )


def _build_bad_sample_dataset(bad_indices) -> X2RobotDataset:
    ep = make_episode(
        "/data/action/bad_sample_ep",
        num_frames=4,
        st_frame=0,
        ed_frame=4,
        length=4,
    )
    source = DataSource("action", X2RobotFrameIndex([ep]))
    return X2RobotDataset(
        sources=[source],
        decoder=MockDecoder(),
        processors={"sample": _FailOnTaggedIdxProcessor(bad_indices)},
        pipeline=("sample",),
    )


def test_vga_packing_contract_uses_sampler_effective_values() -> None:
    resolved = _resolve_vga_packing_contract(
        {
            "type": "vga_packing",
            "batch_size": 4,
            "segment_pack_budget_frames": 130,
            "consecutive_event_sampling": True,
        },
        {
            "type": "vga_packing",
            "params": {"segment_mode": "segment_isolated"},
        },
    )

    assert resolved["params"] == {
        "segment_mode": "segment_isolated",
        "segment_pack_budget_frames": 130,
        "max_segments_per_sample": 4,
        "consecutive_event_sampling": True,
    }


def test_vga_packing_contract_rejects_epilogue_conflict() -> None:
    with pytest.raises(ValueError, match="max_segments_per_sample"):
        _resolve_vga_packing_contract(
            {
                "type": "vga_packing",
                "batch_size": 4,
                "max_segments_per_sample": 4,
            },
            {
                "type": "vga_packing",
                "params": {"max_segments_per_sample": 3},
            },
        )


class TestDatasetLength:
    def test_total_length(self) -> None:
        ds = _build_dataset()
        # action: 2*10=20, mm: 2*5=10 => 30
        assert len(ds) == 30


class TestCollateNestedImages:
    def test_preserves_ragged_image_lists_with_blank_qa_samples(self) -> None:
        img = Image.new("RGB", (8, 8))
        batch = [[], [[img]], [[img], [img]]]

        collated = _collate_nested(batch)

        assert collated is batch
        assert len(collated) == 3
        assert collated[0] == []


class TestSourcesInclude:

    def test_resolve_sources_include_appends_sources_and_tasks(self, tmp_path):
        include = tmp_path / "included.yml"
        include.write_text(
            """
tasks:
  task_a: 3
sources:
  - name: included_action
    paths: []
"""
        )
        cfg = {
            "sources": [{"name": "inline", "paths": []}],
            "sources_include": ["included.yml"],
            "sampler": {"task_balance": {"type": "episode_scaled"}},
        }

        out = _resolve_sources_include(cfg, str(tmp_path))

        assert [s["name"] for s in out["sources"]] == ["inline", "included_action"]
        assert out["sampler"]["task_balance"]["params"]["counts_per_task"] == {
            "task_a": 3
        }

    def test_resolve_sources_include_expands_deployment_paths(self, tmp_path, monkeypatch):
        include = tmp_path / "included.yml"
        include.write_text(
            "sources:\n  - name: included\n    paths:\n"
            "      - path: ${DATA_ROOT}/robot/task\n"
        )
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "mounted data"))
        out = _resolve_sources_include({"sources_include": [str(include)]}, "/bad")
        assert out["sources"][0]["paths"][0]["path"] == str(
            tmp_path / "mounted data" / "robot" / "task"
        )

    def test_resolve_sources_include_absolute_path(self, tmp_path):
        include = tmp_path / "included.yml"
        include.write_text("sources:\n  - name: included\n    paths: []\n")
        out = _resolve_sources_include({"sources_include": [str(include)]}, "/bad")
        assert out["sources"][0]["name"] == "included"

    def test_include_path_and_content_expand_once(self, tmp_path, monkeypatch):
        monkeypatch.setenv("INCLUDE_ROOT", str(tmp_path))
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
        (tmp_path / "included.yml").write_text(
            "sources:\n  - name: included\n    paths:\n"
            "      - path: ${DATA_ROOT}/robot\n"
            "        instruction: 'literal $DATA_ROOT and regex \\$tail'\n"
        )
        main = tmp_path / "main.yml"
        main.write_text("dataset:\n  sources_include: ${INCLUDE_ROOT}/included.yml\n")
        out = _resolve_sources_include(load_dataset_yaml(main)["dataset"], str(tmp_path))
        assert out["sources"][0]["paths"][0] == {
            "path": str(tmp_path / "data" / "robot"),
            "instruction": "literal $DATA_ROOT and regex \\$tail",
        }

    def test_include_undefined_variable_fails_before_open(self, tmp_path, monkeypatch):
        monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
        main = tmp_path / "main.yml"
        main.write_text(
            "dataset:\n  sources_include: ${UNSET_DATASET_ROOT}/included.yml\n"
        )
        with pytest.raises(ValueError, match="UNSET_DATASET_ROOT"):
            _resolve_sources_include(
                load_dataset_yaml(main)["dataset"], str(tmp_path)
            )

    def test_expanded_include_path_preserves_literal_dollar_braces(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv("INCLUDE_ROOT", str(tmp_path / "literal${UNSET_DATASET_ROOT}"))
        monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
        main = tmp_path / "main.yml"
        main.write_text("dataset:\n  sources_include: ${INCLUDE_ROOT}/included.yml\n")
        include_dir = tmp_path / "literal${UNSET_DATASET_ROOT}"
        include_dir.mkdir()
        (include_dir / "included.yml").write_text(
            "sources:\n  - name: included\n    paths: []\n"
        )
        out = _resolve_sources_include(load_dataset_yaml(main)["dataset"], str(tmp_path))
        assert out["sources"][0]["name"] == "included"


class TestBadSampleToleranceConfig:
    def _build_from_config(
        self, tmp_path, monkeypatch, extra_config="", extra_processors="",
        report_path="bad_samples_runtime.jsonl",
    ):
        from x2robot_dataset_v2.samplers.frame_sampler import BaseSampler

        ep = make_episode(
            str(tmp_path / "topic" / "ep0"),
            num_frames=1,
            st_frame=0,
            ed_frame=1,
            length=1,
        )

        def fake_source_from_config(**kwargs):
            return DataSource(
                kwargs["name"],
                X2RobotFrameIndex([ep]),
                source_type="action",
            )

        class _DummySampler:
            batch_size = 1

        monkeypatch.setattr(
            DataSource,
            "from_config",
            staticmethod(fake_source_from_config),
        )
        monkeypatch.setattr(
            BaseSampler,
            "from_config",
            staticmethod(lambda sources, cfg: _DummySampler()),
        )

        cfg_path = tmp_path / "data.yml"
        cfg_path.write_text(
            f"""
dataset:
  {extra_config}
  pipeline: []
  processors:{extra_processors if extra_processors else " {}"}
  bad_sample_tolerance:
    enabled: true
    report_path: {report_path}
    all_bad_batch_policy: synchronized_skip
  sources:
    - name: action
      paths: []
  sampler:
    type: default
    batch_size: 1
"""
        )

        return X2RobotDataset.from_config(str(cfg_path))[0]

    def test_from_config_resolves_relative_report_path(self, tmp_path, monkeypatch):
        dataset = self._build_from_config(tmp_path, monkeypatch)

        assert dataset._bad_sample_tolerance_enabled is True
        assert dataset._bad_sample_report_path == str(
            tmp_path / "bad_samples_runtime.jsonl"
        )
        assert dataset._bad_sample_all_bad_batch_policy == "synchronized_skip"

    def test_main_config_expands_deployment_asset_paths(self, tmp_path, monkeypatch):
        asset_root = tmp_path / "model assets"
        data_root = tmp_path / "data mount"
        monkeypatch.setenv("WALLX_ASSET_ROOT", str(asset_root))
        monkeypatch.setenv("DATA_ROOT", str(data_root))
        dataset = self._build_from_config(
            tmp_path, monkeypatch,
            extra_config="""
  identity:
    robot_type_map_file: ${WALLX_ASSET_ROOT}/metadata/robots.json
""",
            report_path="${DATA_ROOT}/reports/bad_samples.jsonl",
        )
        identity = dataset.config["dataset"]["identity"]
        assert identity["robot_type_map_file"] == str(
            asset_root / "metadata" / "robots.json"
        )
        assert dataset._bad_sample_report_path == str(
            data_root / "reports" / "bad_samples.jsonl"
        )

    def test_main_config_does_not_expand_literal_dollar_braces_twice(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv("DATA_ROOT", str(tmp_path / "literal${UNSET_DATASET_ROOT}"))
        monkeypatch.delenv("UNSET_DATASET_ROOT", raising=False)
        dataset = self._build_from_config(
            tmp_path, monkeypatch,
            report_path="${DATA_ROOT}/bad_samples.jsonl",
        )
        assert dataset._bad_sample_report_path == str(
            tmp_path / "literal${UNSET_DATASET_ROOT}" / "bad_samples.jsonl"
        )

    def test_example_asset_variables_expand_before_component_loading(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv("WALLX_ASSET_ROOT", str(tmp_path / "assets root"))
        from x2robot_dataset_v2.processors.epilogue.multimodal_epilogue import (
            MultimodalEpilogueProcessor,
        )
        loaded = {}

        def fake_load_processor(processor, path):
            loaded["path"] = path
            processor.tokenizer = object()

        monkeypatch.setattr(
            MultimodalEpilogueProcessor, "_load_processor", fake_load_processor
        )
        dataset = self._build_from_config(
            tmp_path, monkeypatch,
            extra_processors="""
    epilogue:
      type: multimodal
      params:
        processor_path: ${WALLX_ASSET_ROOT}/Models/example
""",
        )
        epilogue = dataset.config["dataset"]["processors"]["epilogue"]
        assert epilogue["params"]["processor_path"] == str(
            tmp_path / "assets root" / "Models" / "example"
        )
        assert loaded["path"] == epilogue["params"]["processor_path"]


class TestTorchMultiprocessingSharing:

    def test_nofile_limit_can_be_disabled_by_env(self, monkeypatch):
        monkeypatch.setenv("X2ROBOT_MIN_NOFILE", "off")

        assert configure_file_descriptor_limit() is None

    def test_nofile_limit_rejects_invalid_env(self, monkeypatch):
        monkeypatch.setenv("X2ROBOT_MIN_NOFILE", "invalid")

        assert configure_file_descriptor_limit() is None

    def test_default_prefers_file_system_when_available(self, monkeypatch):
        import torch.multiprocessing as mp

        if "file_system" not in mp.get_all_sharing_strategies():
            pytest.skip("file_system sharing strategy is unavailable")

        old = mp.get_sharing_strategy()
        try:
            monkeypatch.delenv("X2ROBOT_TORCH_SHARING_STRATEGY", raising=False)
            selected = configure_torch_multiprocessing_sharing()
            assert selected == "file_system"
            assert mp.get_sharing_strategy() == "file_system"
        finally:
            mp.set_sharing_strategy(old)

    def test_env_can_leave_pytorch_default_unchanged(self, monkeypatch):
        import torch.multiprocessing as mp

        old = mp.get_sharing_strategy()
        try:
            monkeypatch.setenv("X2ROBOT_TORCH_SHARING_STRATEGY", "default")
            selected = configure_torch_multiprocessing_sharing()
            assert selected is None
            assert mp.get_sharing_strategy() == old
        finally:
            mp.set_sharing_strategy(old)


class TestDatasetConfigValidation:

    def test_source_level_epilogue_override_raises(self) -> None:
        from x2robot_dataset_v2.datasets.config_validation import (
            validate_source_processor_scope,
        )

        cfg = {
            "sources": [
                {
                    "name": "robot_action",
                    "processors": {
                        "epilogue": {"type": "vla", "params": {"max_seq_length": 128}}
                    },
                }
            ]
        }

        with pytest.raises(ValueError, match="sources\\[0\\].*processors\\.epilogue"):
            validate_source_processor_scope(cfg)

    def test_source_level_epilogue_antidefine_raises(self) -> None:
        from x2robot_dataset_v2.datasets.config_validation import (
            validate_source_processor_scope,
        )

        cfg = {"sources": [{"name": "robot_action", "processors": {"epilogue": None}}]}

        with pytest.raises(ValueError, match="batch-level"):
            validate_source_processor_scope(cfg)


class TestDatasetGetItem:
    def test_first_buffer_first_frame(self) -> None:
        ds = _build_dataset()
        sample = ds[0]
        assert sample["uid"].endswith("ep0")
        assert sample["frame"] == 0
        assert sample["dataset_name"] == "domain_x"

    def test_first_buffer_last_frame(self) -> None:
        ds = _build_dataset()
        sample = ds[19]
        assert sample["uid"].endswith("ep1")
        assert sample["frame"] == 9

    def test_second_buffer_first_frame(self) -> None:
        ds = _build_dataset()
        sample = ds[20]
        assert sample["uid"].endswith("ep0")
        assert sample["dataset_name"] == "x2_multimodal"

    def test_second_buffer_last_frame(self) -> None:
        ds = _build_dataset()
        sample = ds[29]
        assert sample["uid"].endswith("ep1")
        assert sample["frame"] == 4

    def test_out_of_range(self) -> None:
        ds = _build_dataset()
        with pytest.raises(IndexError):
            ds[30]

    def test_returns_required_keys(self) -> None:
        ep = make_episode(
            path="/fake/ep1", num_frames=50, st_frame=0, ed_frame=50,
            length=50, episode_type="domain_x",
            cam_mapping={"hand": "leftImg"},
        )
        buf = DataSource("action", X2RobotFrameIndex([ep]))
        ds = X2RobotDataset(sources=[buf], decoder=MockDecoder(), config=SimpleConfig())
        sample = ds[0]
        assert "uid" in sample
        assert "frame" in sample
        assert "dataset_name" in sample

    def test_getitem_returns_dict(self) -> None:
        ds = _build_dataset()
        sample = ds[0]
        assert isinstance(sample, dict)

    def test_debug_logging_records_sample_duration(self, tmp_path) -> None:
        ds = _build_dataset()
        ds.enable_debug_logging(str(tmp_path), log_sample_starts=True)

        ds[0]

        records = [
            json.loads(line)
            for line in (tmp_path / "worker_0.jsonl").read_text().splitlines()
        ]
        assert [r["event"] for r in records] == ["sample_start", "sample_done"]
        assert records[1]["duration_s"] >= 0.0
        assert records[1]["episode_path"].endswith("/data/action/ep0")

    def test_debug_logging_slow_threshold_suppresses_fast_samples(self, tmp_path) -> None:
        ds = _build_dataset()
        ds.enable_debug_logging(str(tmp_path), slow_sample_threshold_s=999.0)

        ds[0]

        assert not (tmp_path / "worker_0.jsonl").exists()

    def test_sample_errors_raise_by_default(self) -> None:
        ds = _build_bad_sample_dataset({0})

        with pytest.raises(RuntimeError, match="synthetic bad sample 0"):
            ds[0]

    def test_bad_sample_tolerance_retry_recovers_good_sample(self, tmp_path) -> None:
        # Only index 0 is bad; retry should reach a good index and return real
        # data (not a _BadSample). This is the bs=1 resilience path.
        ds = _build_bad_sample_dataset({0})
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        result = ds[0]
        assert not isinstance(result, _BadSample)
        assert "x" in result

    def test_bad_sample_substitution_warns_with_episode_path(
        self, tmp_path, caplog
    ) -> None:
        import logging

        ds = _build_bad_sample_dataset({0})
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        with caplog.at_level(logging.WARNING, logger="x2robot_dataset_v2"):
            result = ds[0]
        assert not isinstance(result, _BadSample)
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "episode=/data/action/bad_sample_ep" in m and "substituted" in m
            for m in msgs
        )
        assert ds._bad_sample_seen == 1
        assert ds._bad_sample_substituted == 1

    def test_bad_sample_warning_rate_limited(self, tmp_path, caplog) -> None:
        import logging

        ds = _build_bad_sample_dataset({0})
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        ds._BAD_SAMPLE_WARN_MAX = 1
        with caplog.at_level(logging.WARNING, logger="x2robot_dataset_v2"):
            ds[0]  # 1st: individual warning
            ds[0]  # 2nd: one-time suppression notice
            ds[0]  # 3rd: silence
        msgs = [r.getMessage() for r in caplog.records]
        assert sum("substituted after" in m for m in msgs) == 1
        assert sum("suppressing further" in m for m in msgs) == 1
        assert ds._bad_sample_seen == 3

    def test_bad_sample_retry_exhaustion_logs_error(self, tmp_path, caplog) -> None:
        import logging

        ds = _build_bad_sample_dataset({0, 1, 2, 3})  # every index bad
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        ds._bad_sample_max_retries = 3
        with caplog.at_level(logging.ERROR, logger="x2robot_dataset_v2"):
            result = ds[0]
        assert isinstance(result, _BadSample)
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "all 3 retries also bad" in m
            and "episode=/data/action/bad_sample_ep" in m
            for m in msgs
        )
        assert ds._bad_sample_substituted == 0

    def test_bad_sample_tolerance_logs_and_collate_drops_sample(self, tmp_path) -> None:
        ds = _build_bad_sample_dataset({0})
        report_path = tmp_path / "bad_samples.jsonl"
        ds.enable_bad_sample_tolerance(str(report_path))
        ds._bad_sample_max_retries = 0  # isolate collate drop: no retry

        bad = ds[0]
        good = ds[1]
        result = ds.collate_fn([bad, good])

        assert result["_batch_sample_count"] == 1
        assert result["_requested_batch_size"] == 2
        assert result["_bad_sample_count"] == 1
        assert result["x"].shape == (1, 1)
        assert torch.equal(result["x"], torch.tensor([[1.0]]))

        # Records land in a per-process shard (<base>.r<rank>.p<pid>.jsonl):
        # concurrent multi-node appends to one cpfs file corrupt lines.
        shards = list(tmp_path.glob("bad_samples.r*.p*.jsonl"))
        assert len(shards) == 1
        records = [json.loads(line) for line in shards[0].read_text().splitlines()]
        assert len(records) == 1
        record = records[0]
        assert record["event"] == "bad_sample"
        assert record["tagged_idx"] == 0
        assert record["source_name"] == "action"
        assert record["episode_path"].endswith("/data/action/bad_sample_ep")
        assert record["error_type"] == "RuntimeError"
        assert "synthetic bad sample 0" in record["error"]
        assert "traceback" in record

    def test_bad_sample_tolerance_all_bad_batch_raises(self, tmp_path) -> None:
        ds = _build_bad_sample_dataset({0})
        report_path = tmp_path / "bad_samples.jsonl"
        ds.enable_bad_sample_tolerance(str(report_path))
        ds._bad_sample_max_retries = 0  # force a _BadSample (no retry)

        bad = ds[0]

        with pytest.raises(RuntimeError, match="all 1 samples"):
            ds.collate_fn([bad])

    def test_all_bad_batch_can_return_distributed_skip_sentinel(self, tmp_path) -> None:
        ds = _build_bad_sample_dataset({0})
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        ds._bad_sample_max_retries = 0
        ds._bad_sample_all_bad_batch_policy = "synchronized_skip"

        result = ds.collate_fn([ds[0]])

        assert result == {
            ALL_BAD_BATCH_KEY: True,
            "_requested_batch_size": 1,
            "_bad_sample_count": 1,
            "_bad_sample_episode_paths": ["/data/action/bad_sample_ep"],
        }

    def test_dataloader_continues_after_all_bad_sentinel(self, tmp_path) -> None:
        ds = _build_bad_sample_dataset({0})
        ds.enable_bad_sample_tolerance(str(tmp_path / "bad_samples.jsonl"))
        ds._bad_sample_max_retries = 0
        ds._bad_sample_all_bad_batch_policy = "synchronized_skip"
        loader = torch.utils.data.DataLoader(
            ds,
            batch_sampler=[[0], [1]],
            collate_fn=ds.collate_fn,
            num_workers=0,
        )

        iterator = iter(loader)
        first = next(iterator)
        second = next(iterator)

        assert first[ALL_BAD_BATCH_KEY] is True
        assert first["_bad_sample_count"] == 1
        assert torch.equal(second["x"], torch.tensor([[1.0]]))


class TestLocalToVideoFrame:
    def test_with_static_frames(self) -> None:
        from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor
        ep = make_episode(
            num_frames=3,
            no_static_frames=[0, 5, 10, 15, 20],
            iter_st=1,
            iter_ed=4,
        )
        result = VideoVisionProcessor._local_to_video_frame(ep, 0)
        assert result == 5

        result = VideoVisionProcessor._local_to_video_frame(ep, 2)
        assert result == 15

    def test_without_static_frames(self) -> None:
        from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor
        ep = make_episode(num_frames=10, st_frame=5)
        result = VideoVisionProcessor._local_to_video_frame(ep, 3)
        assert result == 8

    def test_without_static_frames_respects_iter_st(self) -> None:
        from x2robot_dataset_v2.processors.vision.video_vision_processor import VideoVisionProcessor
        ep = make_episode(num_frames=5, st_frame=5, iter_st=4, iter_ed=9)
        result = VideoVisionProcessor._local_to_video_frame(ep, 0)
        assert result == 9


class TestBufferRouting:
    def test_all_indices_route_correctly(self) -> None:
        ds = _build_dataset()
        for i in range(len(ds)):
            sample = ds[i]
            if i < 20:
                assert sample["dataset_name"] == "domain_x"
            else:
                assert sample["dataset_name"] == "x2_multimodal"


class TestResolveBuffer:
    def test_routes_to_correct_buffer(self) -> None:
        ds = _build_dataset()
        # Indices 0-19 -> buffer 0 (action, 20 frames)
        buf0, local0 = ds._resolve_source(0)
        assert buf0.name == "action"
        assert local0 == 0

        buf0_last, local0_last = ds._resolve_source(19)
        assert buf0_last.name == "action"
        assert local0_last == 19

        # Indices 20-29 -> buffer 1 (multimodal, 10 frames)
        buf1, local1 = ds._resolve_source(20)
        assert buf1.name == "multimodal"
        assert local1 == 0

        buf1_last, local1_last = ds._resolve_source(29)
        assert buf1_last.name == "multimodal"
        assert local1_last == 9

    def test_out_of_range_raises(self) -> None:
        ds = _build_dataset()
        with pytest.raises(IndexError):
            ds._resolve_source(30)


class TestCollateFn:
    def test_collate_tensors(self) -> None:
        batch = [{"x": torch.tensor([1.0, 2.0])}, {"x": torch.tensor([3.0, 4.0])}]
        result = _collate_nested(batch)
        assert torch.equal(result["x"], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    def test_collate_numpy(self) -> None:
        batch = [{"x": np.array([1.0, 2.0])}, {"x": np.array([3.0, 4.0])}]
        result = _collate_nested(batch)
        assert isinstance(result["x"], torch.Tensor)
        assert result["x"].shape == (2, 2)

    def test_collate_dict_recursive(self) -> None:
        batch = [
            {"obs": {"pos": torch.tensor([1.0])}},
            {"obs": {"pos": torch.tensor([2.0])}},
        ]
        result = _collate_nested(batch)
        assert isinstance(result["obs"], dict)
        assert torch.equal(result["obs"]["pos"], torch.tensor([[1.0], [2.0]]))

    def test_collate_strings(self) -> None:
        batch = [{"uid": "a"}, {"uid": "b"}]
        result = _collate_nested(batch)
        assert result["uid"] == ["a", "b"]

    def test_collate_pil_images(self) -> None:
        img1 = Image.new("RGB", (4, 4))
        img2 = Image.new("RGB", (4, 4))
        batch = [{"img": img1}, {"img": img2}]
        result = _collate_nested(batch)
        assert isinstance(result["img"], list)
        assert len(result["img"]) == 2
        assert all(isinstance(x, Image.Image) for x in result["img"])

    def test_collate_empty_batch(self) -> None:
        result = _collate_nested([])
        assert result == []

    def test_collate_ints(self) -> None:
        batch = [{"frame": 0}, {"frame": 5}]
        result = _collate_nested(batch)
        assert result["frame"] == [0, 5]

    def test_collate_fn_records_compact_key_source_rows(self) -> None:
        ds = X2RobotDataset(sources=[], decoder=MockDecoder())
        batch = [
            {
                "dataset_name": "x2_multimodal",
                "prefix_text": "mm",
            },
            {
                "dataset_name": "domain_e",
                "prefix_text": "a",
                "action": torch.ones(2, 3),
                "action_ar": torch.ones(1, 3),
                "proprioception": torch.ones(1, 3),
                "agent_pos_mask": torch.ones(1, 3),
                "generate_subtask": False,
            },
            {
                "dataset_name": "domain_x",
                "prefix_text": "b",
                "action": torch.zeros(2, 3),
                "action_ar": torch.zeros(1, 3),
                "proprioception": torch.zeros(1, 3),
                "agent_pos_mask": torch.zeros(1, 3),
                "generate_subtask": True,
            },
        ]

        result = ds.collate_fn(batch)

        assert result["_batch_sample_count"] == 3
        assert result["_action_sample_indices"] == [1, 2]
        assert result["_action_ar_sample_indices"] == [1, 2]
        assert result["_proprioception_sample_indices"] == [1, 2]
        assert result["_agent_pos_mask_sample_indices"] == [1, 2]
        assert result["_generate_subtask_sample_indices"] == [1, 2]
        assert result["action"].shape[0] == 2
