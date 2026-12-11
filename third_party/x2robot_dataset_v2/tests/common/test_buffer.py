"""Tests for DataSource (formerly X2RobotBuffer) -- named data source."""

import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex
from third_party.x2robot_dataset_v2.tests.conftest import make_episode


def _make_source(
    name: str = "action",
    num_episodes: int = 3,
    frames_per_ep: int = 10,
    ratio: float = 1.0,
    task_weights=None,
) -> DataSource:
    episodes = [
        make_episode(f"/data/{name}/ep{i}", num_frames=frames_per_ep)
        for i in range(num_episodes)
    ]
    return DataSource(
        name=name,
        frame_index=X2RobotFrameIndex(episodes),
        ratio=ratio,
        task_weights=task_weights,
    )


class TestDataSourceBasic:
    def test_total_frames(self) -> None:
        src = _make_source(num_episodes=3, frames_per_ep=10)
        assert src.total_frames == 30

    def test_name_and_ratio(self) -> None:
        src = _make_source(name="multimodal", ratio=0.3)
        assert src.name == "multimodal"
        assert src.ratio == 0.3

    def test_task_weights(self) -> None:
        src = _make_source(task_weights={"pick": 5, "place": 3})
        assert src.task_weights == {"pick": 5, "place": 3}

    def test_set_processor(self) -> None:
        episodes = [make_episode("/data/ep0", num_frames=10)]
        src = DataSource("test", X2RobotFrameIndex(episodes))
        dummy = object()
        src.set_processor("vision_processor", dummy)
        assert src.resolve_processor("vision_processor") is dummy

    def test_no_processors_by_default(self) -> None:
        src = _make_source()
        assert src.resolve_processor("action_processor", "fallback") == "fallback"


class TestDataSourceSerialization:
    def test_state_dict_roundtrip(self) -> None:
        src = _make_source(
            name="sim", ratio=0.2,
            task_weights={"grasp": 10},
        )
        state = src.state_dict()
        assert state["name"] == "sim"
        assert state["ratio"] == 0.2

        restored = DataSource.from_state_dict(state)
        assert restored.name == src.name
        assert restored.ratio == src.ratio
        assert restored.task_weights == src.task_weights
        assert restored.total_frames == src.total_frames

    def test_state_dict_contains_frame_index(self) -> None:
        src = _make_source()
        state = src.state_dict()
        assert "frame_index" in state
        assert "episodes" in state["frame_index"]
