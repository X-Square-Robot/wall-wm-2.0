"""Tests for Episode dataclass."""

import pytest

from x2robot_dataset_v2.common.episode import Episode
from third_party.x2robot_dataset_v2.tests.conftest import make_episode


class TestEpisodeCreation:
    def test_required_fields(self) -> None:
        ep = Episode(
            path="/data/ep0",
            num_frames=100,
            st_frame=0,
            ed_frame=100,
            length=100,
            episode_type="domain_x",
        )
        assert ep.path == "/data/ep0"
        assert ep.num_frames == 100
        assert ep.task_name == "others"  # default
        assert ep.source_type == "action"

    def test_frozen(self) -> None:
        ep = make_episode()
        with pytest.raises(AttributeError):
            ep.num_frames = 999  # type: ignore[misc]

    def test_defaults(self) -> None:
        ep = make_episode()
        assert ep.task_name == "others"
        assert ep.cam_mapping == {"cam0": "cam0"}
        assert ep.no_static_frames is None
        assert ep.iter_st == 0
        assert ep.iter_ed is None
        assert ep.img_path is None
        assert ep.is_takeover_data is False
        assert ep.instruction is None


class TestEpisodeSerialization:
    def test_roundtrip(self) -> None:
        ep = make_episode(
            path="/data/ep42",
            num_frames=50,
            task_name="pick_and_place",
            no_static_frames=[0, 2, 5, 10],
            iter_st=1,
            iter_ed=3,
            instruction="Pick the red ball",
        )
        d = ep.to_dict()
        assert isinstance(d, dict)
        ep2 = Episode.from_dict(d)
        assert ep == ep2

    def test_dict_keys(self) -> None:
        ep = make_episode()
        d = ep.to_dict()
        assert "path" in d
        assert "num_frames" in d
        assert "episode_type" in d
        assert "source_type" in d
        assert "cam_mapping" in d

    def test_from_dict_infers_multimodal_source_type(self) -> None:
        ep = Episode.from_dict({
            "path": "/data/mm/data.jsonl",
            "num_frames": 1,
            "st_frame": 0,
            "ed_frame": 1,
            "length": 1,
            "episode_type": "multimodal_pixmo",
        })
        assert ep.source_type == "multimodal"

    def test_empty_cam_mapping(self) -> None:
        ep = Episode(
            path="/x", num_frames=1, st_frame=0, ed_frame=1,
            length=1, episode_type="domain_x", cam_mapping={},
        )
        d = ep.to_dict()
        ep2 = Episode.from_dict(d)
        assert ep2.cam_mapping == {}
