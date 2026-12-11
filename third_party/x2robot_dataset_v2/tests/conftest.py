"""Shared fixtures for x2robot_dataset_v2 tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder
from x2robot_dataset_v2.samplers.data_source import DataSource
from x2robot_dataset_v2.samplers.frame_index import X2RobotFrameIndex


# -- Helper episodes ------------------------------------------------------

def make_episode(
    path: str = "/data/ep0",
    num_frames: int = 100,
    st_frame: int = 0,
    ed_frame: int = 100,
    length: int = 100,
    episode_type: str = "domain_x",
    task_name: str = "others",
    cam_mapping: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> Episode:
    return Episode(
        path=path,
        num_frames=num_frames,
        st_frame=st_frame,
        ed_frame=ed_frame,
        length=length,
        episode_type=episode_type,
        task_name=task_name,
        cam_mapping=cam_mapping or {"cam0": "cam0"},
        **kwargs,
    )


@pytest.fixture
def three_episodes() -> List[Episode]:
    return [
        make_episode("/data/ep0", num_frames=10, st_frame=0, ed_frame=10, length=10),
        make_episode("/data/ep1", num_frames=20, st_frame=0, ed_frame=20, length=20),
        make_episode("/data/ep2", num_frames=30, st_frame=0, ed_frame=30, length=30),
    ]


@pytest.fixture
def frame_index(three_episodes: List[Episode]) -> X2RobotFrameIndex:
    return X2RobotFrameIndex(three_episodes)


# -- Mock decoder ----------------------------------------------------------

class MockDecoder(X2RobotFrameDecoder):
    """Returns deterministic dummy frames keyed by (video_path, frame_idx)."""

    def __init__(self) -> None:
        self.backend = "mock"
        self.device = "cpu"

    def decode_frames(
        self, video_path: str, frame_indices: List[int]
    ) -> List[np.ndarray]:
        return [
            np.full((240, 320, 3), fill_value=idx % 256, dtype=np.uint8)
            for idx in frame_indices
        ]

    def get_frame_count(self, video_path: str) -> int:
        return 100


@pytest.fixture
def mock_decoder() -> MockDecoder:
    return MockDecoder()


# -- Mock config -----------------------------------------------------------

class SimpleConfig:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


@pytest.fixture
def default_config() -> SimpleConfig:
    return SimpleConfig(
        future_image_length=0,
        future_image_interval=1,
        action_horizon=10,
        train_test_split=0.95,
    )
