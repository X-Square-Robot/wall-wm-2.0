"""TakeoverFilter mode ``only_if_present`` + Episode.context_st_frame: takeover
segments become sub-episodes whose observation history may reach the
preceding autonomous frames; unannotated episodes pass through."""

from __future__ import annotations

import json

from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.takeover_filter import TakeoverFilter
from x2robot_dataset_v2.strategies.window_strategy import SparseHistoryWindowStrategy


def _episode(tmp_path, name, frames=1000, takeover=None):
    ep = tmp_path / "topic" / name
    ep.mkdir(parents=True, exist_ok=True)
    if takeover is not None:
        segs = {}
        cursor = 0
        for start, end in takeover:
            if start > cursor:
                segs[f"{cursor} {start}"] = {"mode_type": "推理", "check_point": ""}
            segs[f"{start} {end}"] = {"mode_type": "接管", "fail_desc": ""}
            cursor = end
        if cursor < frames:
            segs[f"{cursor} {frames}"] = {"mode_type": "推理", "check_point": ""}
        (ep / "diversity.json").write_text(json.dumps({"take_over": segs, "take_over_trim": {}}, ensure_ascii=False))
    return Episode(path=str(ep), num_frames=frames, st_frame=0, ed_frame=frames, length=frames,
                   episode_type="domain_e", task_name="t", source_type="action", cam_mapping={},
                   iter_st=0, iter_ed=None, img_path=None)


def test_only_if_present_slices_annotated_and_passes_others(tmp_path):
    f = TakeoverFilter(mode="only_if_present", read_episode_json_file_list=False)
    annotated = _episode(tmp_path, "t@TAKE_OVER_MODE@2026_09_01", takeover=[(200, 300), (600, 650)])
    plain = _episode(tmp_path, "t@MASTER_SLAVE_MODE@2026_09_01")
    subs = f.slice(annotated)
    assert [(e.st_frame, e.ed_frame) for e in subs] == [(200, 300), (600, 650)]
    assert all(e.is_takeover_data and e.context_st_frame == 0 for e in subs)
    assert f.apply(subs[0]) == list(range(200, 300))
    assert f.slice(plain) == [plain]
    assert f.apply(plain) == list(range(1000))


def test_only_if_present_name_gate_skips_unnamed_annotations(tmp_path):
    f = TakeoverFilter(mode="only_if_present", read_episode_json_file_list=False)
    sneaky = _episode(tmp_path, "t@MASTER_SLAVE_MODE@2026_09_02", takeover=[(100, 300)])
    assert f.slice(sneaky) == [sneaky]
    everything = TakeoverFilter(mode="only_if_present", annotated_name_regex=None, read_episode_json_file_list=False)
    assert [(e.st_frame, e.ed_frame) for e in everything.slice(sneaky)] == [(100, 300)]


def test_only_mode_still_rejects_unannotated(tmp_path):
    f = TakeoverFilter(mode="only", read_episode_json_file_list=False)
    plain = _episode(tmp_path, "t@MASTER_SLAVE_MODE@2026_09_03")
    assert f.slice(plain) == [] and f.apply(plain) == []


def test_min_segment_frames_and_cache_key(tmp_path):
    f = TakeoverFilter(mode="only_if_present", min_segment_frames=64, read_episode_json_file_list=False)
    annotated = _episode(tmp_path, "t@TAKE_OVER_MODE@2026_09_04", takeover=[(200, 240), (600, 700)])
    assert [(e.st_frame, e.ed_frame) for e in f.slice(annotated)] == [(600, 700)]
    cfg = f.to_config()["params"]
    assert cfg["mode"] == "only_if_present" and cfg["min_segment_frames"] == 64
    assert "_annotated_re" not in cfg
    assert cfg != TakeoverFilter(mode="only").to_config()["params"]


def test_sparse_history_reaches_before_a_takeover_segment(tmp_path):
    f = TakeoverFilter(mode="only_if_present", read_episode_json_file_list=False)
    annotated = _episode(tmp_path, "t@TAKE_OVER_MODE@2026_09_05", takeover=[(400, 600)])
    sub = f.slice(annotated)[0]
    strat = SparseHistoryWindowStrategy(params={"history_length": 4, "history_interval": 64, "future_length": 2,
                                                "future_interval": 1, "history_units": "raw", "pin_episode_first_frame": True})
    hist, valid = strat._history_slots(sub, 420)
    assert hist == [0, 228, 292, 356] and valid == [True, True, True, True]   # into the autonomous part; frame 0 pinned
    clamped = Episode(**{**sub.to_dict(), "context_st_frame": None})
    hist2, valid2 = strat._history_slots(clamped, 420)
    assert hist2[-1] == 400 and valid2.count(True) == 1                      # without context: only the segment start


def test_shared_catalog_round_trips_context_st_frame(tmp_path):
    from x2robot_dataset_v2.samplers.shared_episode_catalog import SharedEpisodeCatalog, make_episode_catalog_key

    a = _episode(tmp_path, "a@TAKE_OVER_MODE@1")
    b = Episode(**{**a.to_dict(), "path": a.path + "b", "context_st_frame": 7})
    key = make_episode_catalog_key([a, b], namespace="t")
    cat = SharedEpisodeCatalog.build_or_open([a, b], cache_key=key, root_dir=str(tmp_path / "shm"))
    assert cat.resolve_episode(0).context_st_frame is None
    assert cat.resolve_episode(1).context_st_frame == 7
    assert cat.resolve_episode(1).to_dict()["context_st_frame"] == 7
    assert make_episode_catalog_key([a, a], namespace="t") != make_episode_catalog_key([a, b], namespace="t")
