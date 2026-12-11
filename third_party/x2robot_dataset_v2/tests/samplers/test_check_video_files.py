"""Deprecation of the retired ``check_video_files`` flag.

Camera mp4 existence used to be dropped here at build time. It now lives
solely in :class:`RejectFilter` (``require_cams``, default on) -- covered by
``tests/filters/test_filters.py`` -- so DataSource only warns when the retired flag is
still set.
"""

import logging

from x2robot_dataset_v2.samplers.data_source import DataSource


def _warn_records(caplog, source_config, data_config):
    with caplog.at_level(logging.WARNING, logger="x2robot_dataset_v2"):
        DataSource._warn_if_check_video_files_set(source_config, data_config)
    return [
        r.getMessage()
        for r in caplog.records
        if "check_video_files" in r.getMessage()
    ]


class TestCheckVideoFilesRetired:
    def test_no_warning_when_absent(self, caplog):
        assert _warn_records(caplog, {"paths": []}, {"globals": {}}) == []

    def test_warns_on_source_level_flag(self, caplog):
        assert _warn_records(caplog, {"check_video_files": False}, None)

    def test_warns_on_dataset_level_flag(self, caplog):
        assert _warn_records(caplog, {}, {"check_video_files": True})

    def test_warns_on_globals_level_flag(self, caplog):
        assert _warn_records(caplog, {}, {"globals": {"check_video_files": True}})

    def test_flag_no_longer_drops_episodes(self):
        # The retired flag must not remove episodes -- RejectFilter owns that.
        assert not hasattr(DataSource, "_drop_episodes_missing_videos")
        assert not hasattr(DataSource, "_resolve_check_video_files")
