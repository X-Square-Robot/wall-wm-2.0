"""RejectFilter.reject_episode_name_regex: drop episodes by directory-name
pattern at discovery (takeover-mode recordings), cache-key aware."""

from __future__ import annotations

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.reject_filter import RejectFilter


def _episode(tmp_path, name):
    topic = tmp_path / "topic"
    ep = topic / name
    ep.mkdir(parents=True, exist_ok=True)
    return Episode(path=str(ep), num_frames=10, st_frame=0, ed_frame=10, length=10,
                   episode_type="domain_x", task_name="t", source_type="action",
                   cam_mapping={}, iter_st=0, iter_ed=None, img_path=None)


def test_name_regex_rejects_matching_episodes_only(tmp_path):
    f = RejectFilter(reject_episode_name_regex=["@TAKE_OVER_MODE@"], require_cams=False,
                     check_metadata_frame_alignment=False)
    takeover = _episode(tmp_path, "topic@TAKE_OVER_MODE@2026_08_01_10_00_00")
    normal = _episode(tmp_path, "topic@MASTER_SLAVE_MODE@2026_08_01_10_00_00")
    assert f.apply(takeover) == []
    assert f.apply(normal) == list(range(10))


def test_name_regex_is_part_of_the_cache_key_only_when_set(tmp_path):
    plain = RejectFilter(require_cams=False, check_metadata_frame_alignment=False)
    with_regex = RejectFilter(reject_episode_name_regex=["@TAKE_OVER_MODE@", "@RL_MODE@"],
                              require_cams=False, check_metadata_frame_alignment=False)
    assert "reject_episode_name_regex" not in plain.to_config()["params"]
    assert with_regex.to_config()["params"]["reject_episode_name_regex"] == ["@TAKE_OVER_MODE@", "@RL_MODE@"]
    assert "_name_patterns" not in with_regex.to_config()["params"]
    assert RejectFilter.cache_key_params(plain.to_config()["params"]) != RejectFilter.cache_key_params(with_regex.to_config()["params"])


def test_name_regex_accepts_a_single_string(tmp_path):
    f = RejectFilter(reject_episode_name_regex="^sample\\d+_", require_cams=False,
                     check_metadata_frame_alignment=False)
    assert f.apply(_episode(tmp_path, "sample000_2024-03-14-17-36-22")) == []
    assert f.apply(_episode(tmp_path, "x@MASTER_SLAVE_MODE@1")) == list(range(10))
