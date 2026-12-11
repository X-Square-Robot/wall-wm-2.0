import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from x2robot_dataset_v2.filters.reject_filter import RejectFilter


def test_online_report_policy_and_parallel_cache(tmp_path):
    good = 'task@MASTER_SLAVE_MODE@good'
    unknown = 'task@TAKE_OVER_MODE@unknown'
    bad = 'task@MASTER_SLAVE_MODE@bad'
    other = 'task@AUTO_MODE@other'
    report = {'report_meta': {'schema_version': 'report-json-v4'},
              'sample_name': [good, unknown, bad, other],
              'quality_unknown': [unknown], 'qc_tag_level1': {'error': [bad]}}
    (tmp_path / 'report.json').write_text(json.dumps(report))
    f = RejectFilter(online_real_robot_qc=True, require_cams=False)
    def rejected(name):
        return f._rejected_by_report_json(SimpleNamespace(
            path=str(tmp_path / name), task_name='real_robot/unit_b'))
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(rejected, [good, unknown, bad, other] * 8)) == [False, True, True, True] * 8
    assert rejected('unlisted')
    assert f.to_config()['params']['online_real_robot_qc'] is True
    assert 'online_real_robot_qc' not in RejectFilter().to_config()['params']


def test_missing_report_fails_closed_only_for_real_robot(tmp_path):
    f = RejectFilter(online_real_robot_qc=True, require_cams=False)
    ep = SimpleNamespace(path=str(tmp_path / 'episode'), task_name='real_robot/unit_b')
    assert f._rejected_by_report_json(ep)
    ep.task_name = 'video_only/collection'
    assert not f._rejected_by_report_json(ep)


def test_online_v3_admits_unflagged_candidates(tmp_path):
    good, bad = 'task@MASTER_SLAVE_MODE@good', 'task@TAKE_OVER_MODE@bad'
    (tmp_path / 'report.json').write_text(json.dumps({
        'report_meta': {'schema_version': 'report-json-v3'},
        'sample_name': [good, bad], 'manual_qc_tag_level1': {'error': [bad]}}))
    f = RejectFilter(online_real_robot_qc=True, require_cams=False)
    for name, rejected in [(good, False), (bad, True), ('not_listed', True)]:
        ep = SimpleNamespace(path=str(tmp_path / name), task_name='real_robot/DESKTOP')
        assert f._rejected_by_report_json(ep) is rejected
    params = f.to_config()['params']
    assert 'online_qc_policy_version' in f.cache_key_params(params)
    assert 'online_qc_policy_version' not in params
