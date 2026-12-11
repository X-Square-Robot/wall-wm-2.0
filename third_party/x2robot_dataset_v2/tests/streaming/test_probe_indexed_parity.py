"""The live probe builds the same Episode the indexed discovery builds.

One list, one data config, one episode directory: ``X2EpisodeProbe`` (streaming,
live) and ``frame_index`` (indexed) must agree on every Episode field -- the
per-topic attributes (episode_type / cam_mapping / action_key_mapping /
end_effector_type / instruction / hq_caption / no_subtask_generation), the
av_sync lag and the frame geometry it crops -- and the streaming
``sources_include`` reader must inherit dataset / source level attributes with
the indexed reader's rule (``samplers.data_source.topic_configs``).
"""
from __future__ import annotations

import dataclasses
import json
import os

import pytest
import yaml

from x2robot_dataset_v2.common.av_sync import AV_SYNC_LAG_CONVENTION
from x2robot_dataset_v2.common.yaml_env import load_dataset_yaml
from x2robot_dataset_v2.samplers.data_source import topic_configs

from x2robot_dataset_v2.samplers.frame_index import (
    _dict_to_episode,
    _discover_episodes_default,
    apply_topic_episode_fields,
    discovery_split_and_horizon,
    resolve_topic_episode_fields,
)
from x2robot_dataset_v2.streaming.config import parse_streaming_spec
from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe


def _write_topic(root, robot="dev1", topic="20260101-day-pick_cup", n_eps=3, total=61):
    tdir = root / robot / topic
    for i in range(n_eps):
        ep = tdir / f"{topic}@MASTER_SLAVE_MODE@2026_01_01_10_0{i}_00"
        ep.mkdir(parents=True)
        (ep / f"{ep.name}.json").write_text(json.dumps({"total": total}))
        for cam in ("faceImg", "leftImg", "rightImg"):
            (ep / f"{cam}.mp4").write_bytes(b"x")
    (tdir / "report.json").write_text(json.dumps({"end_effector_type": "gripper-X"}))
    return str(tdir)


def _av_sync_table(path, topic_path, lag):
    with open(path, "w") as f:
        json.dump({"_meta": AV_SYNC_LAG_CONVENTION,
                   "/test-volume" + topic_path.split("/test-volume", 1)[1]: [lag, 0.99]}, f)


def _data_config(tmp_path, table):
    return {
        "window": {"action_horizon": 16},
        "av_sync": {"enabled": True, "table_path": table,
                    "source_anchor": ["/test-volume"], "min_confidence": 0.6},
    }


def _source(topic_path, per_topic):
    return {
        "name": "jfs_domain_x", "source_type": "action", "episode_type": "domain_x",
        "cam_mapping": {"faceImg": "face_view", "leftImg": "left_wrist_view",
                        "rightImg": "right_wrist_view"},
        "action_key_mapping": {"follow_left_ee_cartesian_pos": ["left_pos"]},
        "instruction": "pick the cup",
        "paths": [{"path": topic_path, "task_name": "pick_cup", **per_topic}],
    }


def test_live_probe_matches_indexed_discovery(tmp_path):
    root = tmp_path / "test-volume" / "collection"
    topic_path = _write_topic(root)
    table = str(tmp_path / "av_sync.json")
    _av_sync_table(table, topic_path, -3)
    cfg = _data_config(tmp_path, table)
    src = _source(topic_path, {"hq_caption": True, "no_subtask_generation": True})

    (topic_cfg,) = topic_configs(src, cfg)
    fields = resolve_topic_episode_fields(topic_cfg, cfg)
    assert fields["av_sync_lag"] == -3
    assert fields["end_effector_type"] == "gripper-X"          # from report.json
    assert fields["action_key_mapping"] == src["action_key_mapping"]  # inherited

    horizon = discovery_split_and_horizon(cfg)[1]
    indexed = []
    for raw in _discover_episodes_default(topic_path, fields["cam_mapping"], horizon):
        apply_topic_episode_fields(raw, fields)
        indexed.append(_dict_to_episode(raw))
    assert len(indexed) == 3

    probe = X2EpisodeProbe(cam_mapping={"faceImg": "face_view"}, filter_chain=None,
                           topic_cfgs={topic_path: topic_cfg}, data_config=cfg)
    for ep_i in indexed:
        ep_s = probe._discover_named(ep_i.path, "pick_cup")
        assert ep_s is not None
        diffs = {f.name for f in dataclasses.fields(ep_s)
                 if getattr(ep_i, f.name) != getattr(ep_s, f.name)}
        assert not diffs, diffs
        # the crop the lag implies, on both: [3, 61) of 61 frames
        assert (ep_s.st_frame, ep_s.ed_frame, ep_s.num_frames, ep_s.length) == (3, 61, 58, 61)
        assert ep_s.hq_caption is True and ep_s.no_subtask_generation is True
        assert ep_s.instruction == "pick the cup"
        # the probe result: one flat local anchor space over the (here single)
        # post-chain sub-episode, i.e. what X2RobotFrameIndex exposes for it
        pr = probe.probe(ep_i.path, "pick_cup")
        assert not pr.rejected and pr.anchor_ranges.tolist() == [[0, 58]]
        assert pr.meta["anchor_mode"] == "frame" and pr.meta["event_offsets"] == [0]
        (ev,) = pr.meta["events"]
        assert ev["av_sync_lag"] == -3 and (ev["st_frame"], ev["ed_frame"]) == (3, 61)


def test_live_probe_rejects_what_indexed_discovery_skips(tmp_path):
    root = tmp_path / "test-volume" / "collection"
    topic_path = _write_topic(root, n_eps=1, total=16)   # not longer than the horizon
    cfg = {"window": {"action_horizon": 16}}
    (topic_cfg,) = topic_configs(_source(topic_path, {}), cfg)
    ep_dir = os.path.join(topic_path, sorted(os.listdir(topic_path))[0])
    probe = X2EpisodeProbe(cam_mapping={"faceImg": "face_view"}, filter_chain=None,
                           topic_cfgs={topic_path: topic_cfg}, data_config=cfg)
    assert probe.probe(ep_dir, "pick_cup").rejected
    # a missing required camera is a skip on both paths, not a transient error
    topic2 = _write_topic(root, topic="20260102-day-pick_cup", n_eps=1)
    ep2 = os.path.join(topic2, sorted(os.listdir(topic2))[0])
    os.remove(os.path.join(ep2, "leftImg.mp4"))
    (topic_cfg2,) = topic_configs(_source(topic2, {}), cfg)
    probe2 = X2EpisodeProbe(cam_mapping={"faceImg": "face_view"}, filter_chain=None,
                            topic_cfgs={topic2: topic_cfg2}, data_config=cfg)
    assert probe2.probe(ep2, "pick_cup").rejected


def test_sources_include_inherits_like_the_indexed_reader(tmp_path):
    root = tmp_path / "test-volume" / "collection"
    t1 = _write_topic(root, topic="20260101-day-pick_cup")
    t2 = _write_topic(root, topic="20260102-day-pick_cup")
    src = _source(t1, {"hq_caption": True})
    src["paths"].append({"path": t2, "task_name": "pick_cup", "episode_type": "domain_e"})
    inc = tmp_path / "sources.yml"
    inc.write_text(yaml.safe_dump({"sources": [src]}))
    ds_cfg = {
        "globals": {"cam_mapping": {"faceImg": "face_view"}},
        "sampler": {"batch_size": 2},
        "streaming": {
            "sources_include": str(inc), "train_test_split": 0.9,
            "cam_mapping": {"faceImg": "face_view"}, "episode_type": "domain_x",
            "buffer": {"backend": "posix", "size_bytes": 1e9, "est_ep_bytes": 1e6,
                       "src_root": str(root), "buffer_dir": str(tmp_path / "buf")},
            "scheduler": {}, "client": {},
        },
    }
    spec = parse_streaming_spec(ds_cfg, str(tmp_path))
    assert spec.task_names == ["pick_cup"]
    assert spec.topic_cfgs is not None and set(spec.topic_cfgs) == {t1, t2}
    # source level attributes reach every topic; the topic's own win
    assert spec.topic_cfgs[t1]["action_key_mapping"] == src["action_key_mapping"]
    assert spec.topic_cfgs[t1]["cam_mapping"] == src["cam_mapping"]
    assert spec.topic_cfgs[t1]["episode_type"] == "domain_x"
    assert spec.topic_cfgs[t2]["episode_type"] == "domain_e"
    assert spec.topic_cfgs[t1]["hq_caption"] is True and "hq_caption" not in spec.topic_cfgs[t2]
    # identical to what the indexed reader would hand discovery
    assert [spec.topic_cfgs[c["path"]] for c in topic_configs(src, ds_cfg)] == \
        [{**c, "task_name": "pick_cup"} for c in topic_configs(src, ds_cfg)]


def test_sources_include_path_and_contents_follow_indexed_expansion(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("INCLUDE_ROOT", str(tmp_path))
    monkeypatch.setenv("TOPIC_ROOT", str(tmp_path / "data"))
    inc = tmp_path / "sources.yml"
    inc.write_text(
        "sources:\n  - name: action\n    paths:\n"
        "      - path: ${TOPIC_ROOT}/topic\n        task_name: pick\n"
    )
    ds_cfg = {
        "sampler": {"batch_size": 1},
        "streaming": {
            "sources_include": "sources.yml",
            "train_test_split": 1.0,
            "cam_mapping": {"faceImg": "face_view"},
            "buffer": {"backend": "posix", "size_bytes": 1e9, "est_ep_bytes": 1e6},
        }
    }
    main = tmp_path / "main.yml"
    main.write_text("sources_include: ${INCLUDE_ROOT}/sources.yml\n")
    ds_cfg["streaming"]["sources_include"] = load_dataset_yaml(main)["sources_include"]
    spec = parse_streaming_spec(ds_cfg, str(tmp_path))
    assert spec.sources_cfg["topics_by_task"] == {
        "pick": [str(tmp_path / "data" / "topic")]
    }

    monkeypatch.delenv("INCLUDE_ROOT")
    with pytest.raises(ValueError, match="INCLUDE_ROOT"):
        streaming = dict(ds_cfg["streaming"])
        streaming["sources_include"] = load_dataset_yaml(main)["sources_include"]
        parse_streaming_spec({**ds_cfg, "streaming": streaming}, str(tmp_path))


def test_sources_include_expands_episode_list_sources(tmp_path):
    """An episode-list source (paths[].episodes_file, the indexed reader's own
    format, optionally gzipped): every listed episode inherits source / entry
    attributes, its topic directory gets a topic cfg for the probe, and the
    expansion takes the listed paths as they are -- no readdir. A topic a
    topic entry owns whole keeps its readdir result; listed episodes of that
    topic are dropped (first owner wins, as for repeated topics)."""
    import gzip

    from x2robot_dataset_v2.streaming.config import _expand_sources

    root = tmp_path / "test-volume" / "collection"
    t1 = _write_topic(root, topic="20260101-day-pick_cup", n_eps=3)
    t2 = _write_topic(root, topic="20260102-day-fold_towel", n_eps=3)
    eps2 = sorted(os.path.join(t2, e) for e in os.listdir(t2) if e.startswith("2026"))
    eps1 = sorted(os.path.join(t1, e) for e in os.listdir(t1) if e.startswith("2026"))
    ep_file = tmp_path / "event.json.gz"
    with gzip.open(ep_file, "wt") as f:
        json.dump([
            {"path": eps2[0], "task_name": "fold_towel", "hq_caption": True},
            {"path": eps2[2], "task_name": "fold_towel", "hq_caption": True},
            {"path": eps1[1], "task_name": "pick_cup"},          # topic owned by a topic entry
        ], f)
    topic_src = _source(t1, {})
    event_src = {
        "name": "event_x2", "source_type": "action", "episode_type": "domain_e",
        "cam_mapping": {"faceImg": "face_view"},
        "paths": [{"episodes_file": str(ep_file), "end_effector_type": "gripper-X"}],
    }
    inc = tmp_path / "sources.yml"
    inc.write_text(yaml.safe_dump({"sources": [topic_src, event_src]}))
    ds_cfg = {
        "sampler": {"batch_size": 2},
        "streaming": {
            "sources_include": str(inc),
            "cam_mapping": {"faceImg": "face_view"}, "episode_type": "domain_x",
            "buffer": {"backend": "posix", "size_bytes": 1e9, "est_ep_bytes": 1e6,
                       "src_root": str(root), "buffer_dir": str(tmp_path / "buf")},
            "scheduler": {}, "client": {},
        },
    }
    spec = parse_streaming_spec(ds_cfg, str(tmp_path))
    assert spec.task_names == ["fold_towel", "pick_cup"]
    assert set(spec.topic_cfgs) == {t1, t2}
    cfg2 = spec.topic_cfgs[t2]
    assert cfg2["episode_type"] == "domain_e" and cfg2["end_effector_type"] == "gripper-X"
    assert cfg2["hq_caption"] is True and cfg2["task_name"] == "fold_towel"
    assert cfg2["cam_mapping"] == {"faceImg": "face_view"}
    assert spec.sources_cfg["episodes_by_task"] == {"fold_towel": [eps2[0], eps2[2]]}
    expanded = _expand_sources(spec)
    by_task = dict(zip(expanded.task_names, expanded.task_paths))
    assert by_task["fold_towel"] == [eps2[0], eps2[2]]        # listed, not readdir'd
    assert by_task["pick_cup"] == eps1                          # the topic entry's readdir
