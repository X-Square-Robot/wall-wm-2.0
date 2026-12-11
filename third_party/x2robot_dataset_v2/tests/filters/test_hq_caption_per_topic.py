"""Per-topic hq_caption + HQ/LQ template partitioning (v1 vg_processor parity).

Covers the two Layer-1 parity fixes:
  (a) Episode.hq_caption / no_subtask_generation override the EventClipFilter
      constructor default per-topic.
  (b) load_event_instruction_info partitions instruction_path templates by
      HQ/LQ: HQ reads only template[0], LQ reads only template[1:].
"""

import json
import os
from dataclasses import replace

import pytest

from x2robot_dataset_v2.common.caption_utils import load_event_instruction_info
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.filters.event_clip_filter import EventClipFilter


def _episode(tmp_path, n=200, **overrides):
    ep = tmp_path / "10035" / "topicA" / "ep0"
    ep.mkdir(parents=True)
    with open(ep / "ep0.json", "w") as f:
        json.dump({"total": n, "data": [{"x": [0.0]} for _ in range(n)]}, f)
    return Episode(
        path=str(ep), num_frames=n, st_frame=0, ed_frame=n,
        length=n, episode_type="domain_x", **overrides,
    )


def _write_templates(tmp_path, ep_name, hq_events=None, subtask_events=None,
                     distribute_events=None):
    """Three template files mirroring the on-disk layout. Returns the
    instruction_path list (HQ repo first, then subtask, then topic-local)."""
    hq_dir = tmp_path / "cap"
    sub_dir = tmp_path / "sub"
    hq_dir.mkdir(); sub_dir.mkdir()

    hq_payload = {ep_name: {}}
    if hq_events is not None:
        hq_payload[ep_name]["human_segment_caption"] = hq_events
    with open(hq_dir / "instruction.json", "w") as f:
        json.dump(hq_payload, f)

    sub_payload = {ep_name: {}}
    if subtask_events is not None:
        sub_payload[ep_name]["subtask_generation"] = subtask_events
    with open(sub_dir / "instruction.json", "w") as f:
        json.dump(sub_payload, f)

    # topic-local instruction.json holds distribute (matches production)
    return [
        str(hq_dir / "instruction.json"),
        str(sub_dir / "instruction.json"),
        "{topic_path}/instruction.json",
    ], distribute_events


def _write_local(episode, distribute_events):
    topic_dir = os.path.dirname(episode.path)
    ep_name = os.path.basename(episode.path)
    payload = {ep_name: {}}
    if distribute_events is not None:
        payload[ep_name]["distribute"] = distribute_events
    with open(os.path.join(topic_dir, "instruction.json"), "w") as f:
        json.dump(payload, f)


class TestTemplatePartition:
    def test_hq_reads_only_first_template(self, tmp_path):
        ep = _episode(tmp_path)
        name = os.path.basename(ep.path)
        paths, distr = _write_templates(
            tmp_path, name,
            hq_events={"0 100": "grasp the handle"},
            subtask_events={"0 60": "sub a"},
            distribute_events={"0 80": "distr a"},
        )
        _write_local(ep, distr)
        info = load_event_instruction_info(ep, instruction_path=paths,
                                           hq_caption=True)
        assert "human_segment_caption" in info
        # LQ-only sources must be invisible under the HQ partition.
        assert "subtask_generation" not in info
        assert "distribute" not in info

    def test_lq_skips_first_template(self, tmp_path):
        ep = _episode(tmp_path)
        name = os.path.basename(ep.path)
        paths, distr = _write_templates(
            tmp_path, name,
            hq_events={"0 100": "grasp the handle"},
            subtask_events={"0 60": "sub a"},
            distribute_events={"0 80": "distr a"},
        )
        _write_local(ep, distr)
        info = load_event_instruction_info(ep, instruction_path=paths,
                                           hq_caption=False)
        assert "human_segment_caption" not in info
        assert "subtask_generation" in info
        assert "distribute" in info

    def test_none_merges_all_templates(self, tmp_path):
        ep = _episode(tmp_path)
        name = os.path.basename(ep.path)
        paths, distr = _write_templates(
            tmp_path, name,
            hq_events={"0 100": "grasp the handle"},
            subtask_events={"0 60": "sub a"},
            distribute_events={"0 80": "distr a"},
        )
        _write_local(ep, distr)
        info = load_event_instruction_info(ep, instruction_path=paths,
                                           hq_caption=None)
        assert "human_segment_caption" in info
        assert "subtask_generation" in info
        assert "distribute" in info


class TestPerTopicOverride:
    def _paths(self, tmp_path, ep):
        name = os.path.basename(ep.path)
        paths, distr = _write_templates(
            tmp_path, name,
            hq_events={"0 120": "human grasp"},
            subtask_events={"0 100": "do subtask"},
            distribute_events={"0 140": "run distribute"},
        )
        _write_local(ep, distr)
        return paths

    def test_episode_hq_flag_overrides_filter_default(self, tmp_path):
        # filter default LQ, but this topic is flagged HQ -> HQ sources used.
        ep = _episode(tmp_path, hq_caption=True)
        paths = self._paths(tmp_path, ep)
        filt = EventClipFilter(min_clip_length=5, skip_interval=2,
                               hq_caption=False, instruction_path=paths)
        subs = filt.slice(ep)
        assert subs and all(
            s.event_caption_source == "human_segment_caption" for s in subs)

    def test_episode_lq_flag_overrides_hq_default(self, tmp_path):
        # filter default HQ, but this topic is flagged LQ -> distribute used.
        ep = _episode(tmp_path, hq_caption=False)
        paths = self._paths(tmp_path, ep)
        filt = EventClipFilter(min_clip_length=5, skip_interval=2,
                               hq_caption=True, instruction_path=paths)
        subs = filt.slice(ep)
        assert subs and all(
            s.event_caption_source == "distribute" for s in subs)

    def test_unset_uses_filter_default(self, tmp_path):
        ep = _episode(tmp_path)  # hq_caption unset (None)
        paths = self._paths(tmp_path, ep)
        filt = EventClipFilter(min_clip_length=5, skip_interval=2,
                               hq_caption=True, instruction_path=paths)
        subs = filt.slice(ep)
        assert subs and all(
            s.event_caption_source == "human_segment_caption" for s in subs)

    def test_no_subtask_generation_override(self, tmp_path):
        # LQ topic with no distribute; no_subtask flag -> instruction fallback.
        ep = _episode(tmp_path, hq_caption=False, no_subtask_generation=True)
        name = os.path.basename(ep.path)
        paths, _ = _write_templates(
            tmp_path, name, hq_events=None,
            subtask_events={"0 100": "do subtask"}, distribute_events=None)
        # topic-local also carries a plain instruction for the fallback
        with open(os.path.join(os.path.dirname(ep.path),
                               "instruction.json"), "w") as f:
            json.dump({name: {"instruction": "whole clip instruction"}}, f)
        filt = EventClipFilter(min_clip_length=5, skip_interval=2,
                               hq_caption=False, instruction_path=paths)
        subs = filt.slice(ep)
        assert subs and all(
            s.event_caption_source == "instruction" for s in subs)


class TestCacheKeyIdentity:
    def test_slice_identity_changes_key(self):
        from x2robot_dataset_v2.cache import EpisodeCache
        base = EpisodeCache.compute_key("/data/topicA", [], 0.99)
        hq = EpisodeCache.compute_key("/data/topicA", [], 0.99,
                                      {"hq_caption": True})
        lq = EpisodeCache.compute_key("/data/topicA", [], 0.99,
                                      {"hq_caption": False})
        assert base != hq != lq and base != lq
        # Empty identity must not change the key (existing caches stay valid).
        assert EpisodeCache.compute_key("/data/topicA", [], 0.99, {}) == base
