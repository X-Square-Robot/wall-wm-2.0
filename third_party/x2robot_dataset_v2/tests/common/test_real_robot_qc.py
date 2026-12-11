from x2robot_dataset_v2.common.real_robot_qc import classify_report


def test_unknown_and_errors_are_not_passes():
    ns = [f"task@MASTER_SLAVE_MODE@{i}" for i in range(5)]
    report = dict(report_meta=dict(schema_version="report-json-v4"),
                  sample_name=ns, quality_unknown=[ns[1]], No_action=[ns[2]],
                  manual_qc_tag_level1={"error": [ns[3]]})
    names, counts, status = classify_report(report)
    assert names == [ns[0], ns[4]]
    assert counts == {"quality_unknown": 1, "qc_error": 2}
    assert status == "reviewed"


def test_missing_unknown_is_not_empty():
    for version in ("report-json-v3", "report-json-v4"):
        names, _, status = classify_report(dict(
            report_meta=dict(schema_version=version),
            sample_name=["task@MASTER_SLAVE_MODE@1"]))
        assert names == []
        assert status != "reviewed"


def test_modes_and_malformed_lists():
    report = dict(report_meta=dict(schema_version="report-json-v4"),
        sample_name=["task@TAKE_OVER_MODE@1", "task@AUTO_MODE@2"], quality_unknown=[])
    assert classify_report(report)[0] == ["task@TAKE_OVER_MODE@1"]
    report["quality_unknown"] = None
    assert classify_report(report)[2] == "malformed_report"


def test_v3_compatibility_filters_explicit_labels_without_claiming_pass():
    ns = [f'task@MASTER_SLAVE_MODE@{i}' for i in range(6)]
    report = dict(report_meta=dict(schema_version='report-json-v3'), sample_name=ns,
                  No_action=[ns[1]], qc_tag_level1={'error': [ns[2]], 'normal': [ns[0]]},
                  manual_qc_tag_level1={'device_error': [ns[3]], 'not_checked': [ns[4]]})
    names, counts, status = classify_report(report, allow_v3=True)
    assert names == [ns[0], ns[5]]
    assert counts == {'qc_error': 3, 'quality_unknown': 1}
    assert status == 'legacy_qc_partial'
    report['quality_unknown'] = [ns[5]]
    assert classify_report(report, allow_v3=True)[0] == [ns[0]]
    report['quality_unknown'] = None
    assert classify_report(report, allow_v3=True)[2] == 'malformed_report'


def test_unknown_schema_and_malformed_meta_stay_closed():
    for meta, status in [(None, 'malformed_report'), ({'schema_version': 'v2'}, 'legacy_or_unknown_schema')]:
        assert classify_report({'report_meta': meta}, allow_v3=True)[2] == status
