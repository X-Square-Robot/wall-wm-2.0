"""av_sync: a topic the table never saw falls back to its device-month, device, then
domain default (the calibration samples a few episodes per device-month, the table
has to cover every topic of that device); several source anchors may be listed."""
import json

from x2robot_dataset_v2.common.av_sync import (
    AV_SYNC_LAG_CONVENTION,
    resolve_av_sync_lag,
    topic_group_keys,
)


def _config(tmp_path, table, anchor="/primary-volume"):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"_meta": AV_SYNC_LAG_CONVENTION, **table}))
    return {"av_sync": {"table_path": str(path), "source_anchor": anchor, "min_confidence": 0.6}}


def test_topic_group_keys_follow_the_calibration_grouping():
    dm, dev = topic_group_keys("/primary-volume/collection/10/robot-X/synthetic-1/20260512111012-collection-free")
    assert (dm, dev) == ("synthetic-1/202605", "synthetic-1")
    assert topic_group_keys("/a/dev/no-date-topic") == ("dev/unknown", "dev")


def test_topic_entry_wins_then_device_month_then_device_then_domain(tmp_path):
    topic = "/primary-volume/collection/10/robot-X/device-1/20260512-topic"
    other = "/primary-volume/collection/10/robot-X/device-1/20260601-topic"
    stranger = "/primary-volume/collection/10/robot-X/device-9/20260601-topic"
    cfg = _config(tmp_path, {
        "/primary-volume/collection/10/robot-X/device-1/20260512-topic": [-3, 0.9],
        "_defaults": {
            "device_month": {"device-1/202605": [-7, 0.9, 3]},       # never reached: the topic entry wins
            "device": {"device-1": [-2, 0.8, 9]},
            "domain": {"domain_r": [-1, 0.7, 40]},
        },
    })
    assert resolve_av_sync_lag(topic, cfg, episode_type="domain_r") == -3
    assert resolve_av_sync_lag(other, cfg, episode_type="domain_r") == -2       # device-1/202606 absent -> device
    assert resolve_av_sync_lag(stranger, cfg, episode_type="domain_r") == -1    # unknown device -> domain
    assert resolve_av_sync_lag(stranger, cfg, episode_type="domain_x") == 0     # no default for that domain
    assert resolve_av_sync_lag(stranger, cfg) == 0                               # no episode type given


def test_a_low_confidence_topic_entry_falls_back_instead_of_disabling(tmp_path):
    topic = "/primary-volume/collection/10/robot-X/device-1/20260512-topic"
    cfg = _config(tmp_path, {
        "/primary-volume/collection/10/robot-X/device-1/20260512-topic": [-3, 0.2],
        "_defaults": {"device_month": {"device-1/202605": [-4, 0.9, 3]}},
    })
    assert resolve_av_sync_lag(topic, cfg) == -4


def test_several_source_anchors(tmp_path):
    cfg = _config(tmp_path, {
        "/primary-volume/a/DEV/20260501-t": [-3, 0.9],
        "/secondary-volume/pre_train/DEV/20260501-t": [-1, 0.9],
    }, anchor=["/primary-volume", "/secondary-volume"])
    assert resolve_av_sync_lag("/primary-volume/a/DEV/20260501-t", cfg) == -3
    assert resolve_av_sync_lag("/secondary-volume/pre_train/DEV/20260501-t", cfg) == -1
    assert resolve_av_sync_lag("/mount/elsewhere/DEV/20260501-t", cfg) == 0


def test_packaging_metadata_does_not_change_lag_resolution(tmp_path):
    topic = "/primary-volume/a/DEV/20260501-t"
    table = {"/primary-volume/a/DEV/20260501-t": [-3, 0.9]}
    assert resolve_av_sync_lag(topic, _config(tmp_path, table)) == -3
    table["_packaging"] = {"source_file": "${DATALIST_ROOT}/source"}
    assert resolve_av_sync_lag(topic, _config(tmp_path, table)) == -3


def test_a_table_without_defaults_behaves_as_before(tmp_path):
    cfg = _config(tmp_path, {"/primary-volume/a/DEV/20260501-t": [-3, 0.9]})
    assert resolve_av_sync_lag("/primary-volume/a/DEV/20260501-t", cfg) == -3
    assert resolve_av_sync_lag("/primary-volume/a/DEV/20260502-u", cfg, episode_type="domain_x") == 0
