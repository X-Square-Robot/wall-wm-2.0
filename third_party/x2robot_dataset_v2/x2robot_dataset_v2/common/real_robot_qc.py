"""Pure, versioned QC policy shared by offline audits and loader tests."""
import re

POLICY_VERSION = "real_robot_qc_v3_compatible"
INVALID_KEYS = (
    "vague_sample", "out_of_3_sigma", "gripper_fast_oscillations",
    "select_low_quality", "select_not_standard", "No_action",
    "Switch_Over_Range", "rot_out_of_range",
)
MODE = re.compile(r"@(MASTER_SLAVE_MODE|TAKE_OVER_MODE)@")


def classify_report(report, *, allow_v3=False):
    """Return admitted names, disjoint rejection counts, and topic status.

    Offline audits remain strict by default. Online v3 compatibility admits
    unflagged candidates without claiming that they have passed QC. Unknown
    schemas and malformed lists are quarantined; not every tag is an error.
    """
    if not isinstance(report, dict):
        return [], {}, "malformed_report"
    meta = report.get("report_meta", {})
    if not isinstance(meta, dict):
        return [], {}, "malformed_report"
    version = meta.get("schema_version")
    legacy = version == "report-json-v3" and allow_v3
    if version != "report-json-v4" and not legacy:
        return [], {}, "legacy_or_unknown_schema"
    partial_qc = legacy and "quality_unknown" not in report
    if "quality_unknown" not in report and not legacy:
        return [], {}, "missing_quality_unknown"
    def names(value):
        if not isinstance(value, list) or not all(isinstance(n, str) for n in value):
            raise ValueError("QC names must be lists of strings")
        return set(value)
    try:
        samples = names(report.get("sample_name"))
        unknown = names(report.get("quality_unknown", []))
        bad = set()
        for key in INVALID_KEYS:
            bad.update(names(report.get(key, [])))
        for key in ("qc_tag_level1", "manual_qc_tag_level1"):
            tags = report.get(key, {})
            if not isinstance(tags, dict):
                raise ValueError("QC tags must be dictionaries")
            for label in ("error", "device_error"):
                bad.update(names(tags.get(label, [])))
            unknown.update(names(tags.get("not_checked", [])))
    except (ValueError, TypeError):
        return [], {}, "malformed_report"
    counts = {}
    admitted = []
    for name in sorted(samples):
        reason = ("mode" if not MODE.search(name) else
                  "qc_error" if name in bad else
                  "quality_unknown" if name in unknown else None)
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
        else:
            admitted.append(name)
    return admitted, counts, "legacy_qc_partial" if partial_qc else "reviewed"
