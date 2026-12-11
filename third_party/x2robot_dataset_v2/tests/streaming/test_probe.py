"""X2EpisodeProbe unit tests: directory discovery + rangification + filter-chain seam."""
import json

import numpy as np

from x2robot_dataset_v2.streaming.probe import X2EpisodeProbe, indices_to_ranges


def make_ep_dir(tmp_path, name="ep_0", total=41, with_json=True):
    d = tmp_path / name
    d.mkdir(parents=True)
    (d / "faceImg.mp4").write_bytes(b"x" * 100)
    if with_json:
        (d / f"{name}.json").write_text(json.dumps({"total": total}))
    return str(d)


def make_probe(**kw):
    return X2EpisodeProbe(task_name_fn=lambda ep: "pick",
                          cam_mapping={"faceImg": "face_view"}, **kw)


class TestIndicesToRanges:
    def test_contiguous(self):
        assert indices_to_ranges([0, 1, 2, 3]).tolist() == [[0, 4]]

    def test_gaps_and_dups(self):
        r = indices_to_ranges([5, 0, 1, 1, 2, 7, 8])
        assert r.tolist() == [[0, 3], [5, 6], [7, 9]]

    def test_empty(self):
        assert indices_to_ranges([]).shape == (0, 2)


class TestDiscovery:
    def test_ok(self, tmp_path):
        p = make_ep_dir(tmp_path)
        pr = make_probe()(0, p)
        assert not pr.rejected
        # num_frames == total: discovery is frame_index._build_episode_raw_dict,
        # ed_frame exclusive, same geometry as the indexed path
        assert pr.anchor_ranges.tolist() == [[0, 41]]
        assert pr.meta["task_name"] == "pick"
        assert pr.meta["cam_mapping"] == {"faceImg": "face_view"}
        assert pr.meta["path"] == p

    def test_no_json_rejected(self, tmp_path):
        p = make_ep_dir(tmp_path, with_json=False)
        pr = make_probe()(0, p)
        assert pr.rejected and "discovery" in pr.reason

    def test_too_short_rejected(self, tmp_path):
        p = make_ep_dir(tmp_path, total=5)
        assert make_probe()(0, p).rejected

    def test_report_and_diversity_json_ignored(self, tmp_path):
        d = tmp_path / "ep_1"
        d.mkdir()
        (d / "report.json").write_text("{}")
        (d / "diversity_x.json").write_text("{}")
        assert make_probe()(1, str(d)).rejected

    def test_missing_dir_rejected_not_raised(self, tmp_path):
        pr = make_probe()(0, str(tmp_path / "nope"))
        assert pr.rejected


class _SubsetChain:
    """FilterChain-shaped stub: apply(episode, None) -> frame index list."""

    def __init__(self, frames):
        self._frames = frames

    def apply(self, episode, frame_indices=None):
        return list(self._frames)


class TestFilterChainSeam:
    def test_subset_becomes_local_anchors(self, tmp_path):
        """The chain's kept frames become the sub-episode's no_static_frames
        (compressed to _nsf_ranges); the anchor space is LOCAL over them --
        the indexed frame-index model, not the absolute frame numbers."""
        p = make_ep_dir(tmp_path)
        pr = make_probe(filter_chain=_SubsetChain([0, 1, 2, 10, 11]))(0, p)
        assert pr.anchor_ranges.tolist() == [[0, 5]]
        assert pr.meta["anchor_mode"] == "frame"
        assert pr.meta["event_offsets"] == [0]
        assert pr.meta["events"][0]["_nsf_ranges"] == [[0, 3], [10, 12]]

    def test_empty_result_rejects(self, tmp_path):
        p = make_ep_dir(tmp_path)
        pr = make_probe(filter_chain=_SubsetChain([]))(0, p)
        assert pr.rejected and "filter chain" in pr.reason


class TestProbePool:  # the GIL escape hatch for heavy filters
    def test_pool_probe_roundtrip(self, tmp_path):
        """spawn pool -> child initializer builds the probe -> results come back across processes."""
        import concurrent.futures as cf
        import multiprocessing as mp
        from x2robot_dataset_v2.streaming.probe import (
            pool_initializer, pool_probe)
        p = make_ep_dir(tmp_path)
        pool = cf.ProcessPoolExecutor(
            max_workers=2, mp_context=mp.get_context("spawn"),
            initializer=pool_initializer,
            initargs=({"faceImg": "face_view"}, "domain_x", None))
        try:
            pr = pool.submit(pool_probe, p, "pick").result(timeout=60)
            assert not pr.rejected
            assert pr.anchor_ranges.tolist() == [[0, 41]]
            assert pr.meta["task_name"] == "pick"
            bad = pool.submit(pool_probe, str(tmp_path / "nope"),
                              "pick").result(timeout=60)
            assert bad.rejected
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def test_ingest_pipeline_with_pool(self, tmp_path):
        """The whole ingest pipeline through the pool: resident + probe time in metrics."""
        import numpy as np
        from x2robot_dataset_v2.streaming.backend import PosixBackend
        from x2robot_dataset_v2.streaming.manifest import Manifest
        from x2robot_dataset_v2.streaming.probe import (
            X2EpisodeProbe, pool_initializer, pool_probe)
        from x2robot_dataset_v2.streaming.scheduler.ingest import (
            IngestConfig, IngestPipeline)
        from x2robot_dataset_v2.streaming.scheduler.state import (
            EpStatus, SchedulerState)
        import json as _json
        import time as _t

        src = tmp_path / "src" / "store"
        paths = []
        for i in range(3):
            d = src / f"pick/ep_{i}"
            d.mkdir(parents=True)
            (d / "faceImg.mp4").write_bytes(b"x" * 500)
            (d / f"ep_{i}.json").write_text(_json.dumps({"total": 41}))
            paths.append(str(d))
        manifest = Manifest([("pick", 1.0, paths)])
        state = SchedulerState(manifest.task_of, manifest.ratios, 100_000,
                               rng_seed=1, est_ep_bytes=600)
        backend = PosixBackend(str(src), str(tmp_path / "buf"))
        fallback = X2EpisodeProbe(
            cam_mapping={"faceImg": "face_view"},
            task_name_fn=lambda ep: "pick")
        pipe = IngestPipeline(
            state, backend, manifest, fallback,
            IngestConfig(oversize_alpha=1.0, probe_workers=2),
            probe_pool_init=(pool_probe, pool_initializer,
                             ({"faceImg": "face_view"}, "domain_x", None)))
        try:
            t0 = _t.time()
            while _t.time() - t0 < 60:
                pipe.step(0.0)
                if int((state.status == EpStatus.RESIDENT).sum()) == 3:
                    break
                _t.sleep(0.05)
            assert int((state.status == EpStatus.RESIDENT).sum()) == 3
            assert pipe.metrics.probe_count == 3
            assert pipe.metrics.probe_ms_max > 0
            assert state.ep_meta(0)["task_name"] == "pick"
        finally:
            pipe.close()


WINDOW_CFG = {"type": "event_window", "obs_horizon": 1,
              "params": {"min_clip_length": 5, "max_clip_length": 61,
                         "skip_interval": 2},
              "post_process": {"frame_align_to": 4}}


class _SlicingChain:
    """FilterChain stub with slice_and_apply (the event_clip shape)."""

    guarantees_sorted_unique_output = True

    def __init__(self, bounds):
        self._bounds = bounds

    def slice_and_apply(self, episode, frame_indices=None):
        from dataclasses import replace
        return [(replace(episode, event_bounds=[s, e]), list(range(s, e)))
                for (s, e) in self._bounds]


def make_event_probe(**kw):
    kw.setdefault("anchor_mode", "event")
    kw.setdefault("window_cfg", WINDOW_CFG)
    return make_probe(**kw)


class TestEventAnchorMode:  # anchor = event index
    def test_requires_window_cfg(self):
        import pytest
        with pytest.raises(ValueError, match="window_cfg"):
            make_probe(anchor_mode="event")

    def test_no_chain_degrades_to_single_event(self, tmp_path):
        p = make_ep_dir(tmp_path)                  # total=41 → 41 帧
        pr = make_event_probe()(0, p)
        assert not pr.rejected
        assert pr.anchor_ranges.tolist() == [[0, 1]]
        m = pr.meta
        assert m["anchor_mode"] == "event"
        assert len(m["events"]) == 1 == len(m["event_costs"])
        # 成本口径 = event_window 采样/对齐后的长度(与 sampler 同一把尺)
        # 41 帧 skip=2 → 21,4n+1 对齐 → 21
        assert m["event_costs"][0] == 21
        assert m["events"][0]["_nsf_ranges"] == [[0, 41]]

    def test_slice_chain_multi_event(self, tmp_path):
        p = make_ep_dir(tmp_path)
        pr = make_event_probe(
            filter_chain=_SlicingChain([(0, 20), (20, 40)]))(0, p)
        assert pr.anchor_ranges.tolist() == [[0, 2]]
        evs = pr.meta["events"]
        assert [e["event_bounds"] for e in evs] == [[0, 20], [20, 40]]
        assert pr.meta["events"][0]["_nsf_ranges"] == [[0, 20]]
        # 20 frames skip=2 -> 10 -> 4n+1 alignment 13
        assert pr.meta["event_costs"] == [13, 13]

    def test_short_event_dropped_not_fatal(self, tmp_path):
        """An event below min_clip drops the event without crashing the probe (a crash burns transient retries)."""
        p = make_ep_dir(tmp_path)
        pr = make_event_probe(
            filter_chain=_SlicingChain([(0, 4), (4, 40)]))(0, p)
        assert not pr.rejected
        assert pr.anchor_ranges.tolist() == [[0, 1]]
        assert pr.meta["events"][0]["event_bounds"] == [4, 40]

    def test_all_events_short_rejects(self, tmp_path):
        p = make_ep_dir(tmp_path)
        pr = make_event_probe(filter_chain=_SlicingChain([(0, 4)]))(0, p)
        assert pr.rejected and "trainable" in pr.reason

    def test_ranges_roundtrip(self):
        from x2robot_dataset_v2.streaming.probe import ranges_to_indices
        idx = [0, 1, 2, 7, 8, 30]
        assert ranges_to_indices(indices_to_ranges(idx)) == idx


class _FakeView:
    def __init__(self, path, s, e, total=41):
        self.path = path
        self.no_static_frames = list(range(s, e))
        self.num_frames = e - s
        self.st_frame, self.ed_frame, self.length = 0, total - 1, total
        self.episode_type, self.task_name = "domain_x", "pick"
        self.cam_mapping = {"faceImg": "face_view"}
        self.iter_st, self.iter_ed = 0, None
        self.event_bounds = [s, e]
        self.event_caption_source = "human_segment_caption"
        self.hq_caption = 1


class _FakeCatalog:
    def __init__(self, views):
        self._views = views

    def iter_episodes(self):
        return iter(self._views)

    def resolve_episode(self, i):
        return self._views[i]


class TestCatalogEventProbe:  # cost-cache read-through
    def _probe(self, views, fallback=None):
        from x2robot_dataset_v2.streaming.probe import CatalogEventProbe
        return CatalogEventProbe(
            catalogs=[_FakeCatalog(views)], window_cfg=WINDOW_CFG,
            cam_mapping={"faceImg": "face_view"},
            task_name_fn=lambda ep: "pick", fallback=fallback)

    def test_catalog_hit_builds_events(self):
        views = [_FakeView("/x/ep_0", 0, 20), _FakeView("/x/ep_0", 20, 40),
                 _FakeView("/x/other", 0, 40)]
        pr = self._probe(views)(0, "/x/ep_0")
        assert not pr.rejected
        assert pr.anchor_ranges.tolist() == [[0, 2]]      # only this path's two rows
        m = pr.meta
        assert [e["event_bounds"] for e in m["events"]] == [[0, 20], [20, 40]]
        assert m["event_costs"] == [13, 13]               # same ruler as live
        assert m["events"][0]["event_caption_source"] == \
            "human_segment_caption"
        assert m["events"][0]["_nsf_ranges"] == [[0, 20]]

    def test_miss_falls_back_to_live(self, tmp_path):
        p = make_ep_dir(tmp_path)                          # a real episode on disk
        live = make_event_probe()
        pr = self._probe([_FakeView("/x/other", 0, 40)],
                         fallback=live).probe(p, "pick")
        assert not pr.rejected and len(pr.meta["events"]) == 1

    def test_miss_without_fallback_rejects(self):
        pr = self._probe([_FakeView("/x/other", 0, 40)]).probe("/nope", "t")
        assert pr.rejected and "catalog" in pr.reason


class TestRealLayoutDiscovery:  # Layout surveyed in the deployed data service
    def test_prefers_basename_json_over_instruction(self, tmp_path):
        """An episode dir mixed with instruction.json etc. — the old
        sorted()[0] picked a file without total and rejected the whole corpus."""
        d = tmp_path / "sample000_2024-04-12-16-27-25"
        d.mkdir()
        (d / "faceImg.mp4").write_bytes(b"x")
        (d / "instruction.json").write_text('{"instruction": "hi"}')
        (d / "instruction_meta.json").write_text('{}')
        (d / "labelData.json").write_text('{"labels": []}')
        (d / "sample000_2024-04-12-16-27-25.json").write_text('{"total": 41}')
        pr = make_probe()(0, str(d))
        assert not pr.rejected
        assert pr.anchor_ranges.tolist() == [[0, 41]]

    def test_requires_basename_json(self, tmp_path):
        """The metadata file is ``<dir>.json`` and nothing else -- the indexed
        path's rule (frame_index._build_episode_raw_dict); a directory whose
        ``total`` lives in some other json is unusable on both paths."""
        d = tmp_path / "ep_x"
        d.mkdir()
        (d / "faceImg.mp4").write_bytes(b"x")
        (d / "aaa.json").write_text('{"note": 1}')
        (d / "meta.json").write_text('{"total": 41}')
        assert make_probe()(0, str(d)).rejected


class TestTwoPhaseScreen:  # phase-A screening (reject before ingest, zero downloads)
    def _chain(self, tmp_path, with_entry):
        """The minimal chain: real EventClipFilter + structured instruction_path."""
        from x2robot_dataset_v2.filters.base_filter import FilterChain
        from x2robot_dataset_v2.filters.event_clip_filter import (
            EventClipFilter)
        import json as _json
        cap = tmp_path / "cap" / "r1" / "t1"
        cap.mkdir(parents=True, exist_ok=True)
        entries = {}
        if with_entry:
            entries["ep_0"] = {"human_segment_caption":
                               {"0 40": "pick the cup"}}
        (cap / "instruction.json").write_text(_json.dumps(entries))
        tpl = str(tmp_path / "cap" / "{robot_id}" / "{topic_id}"
                  ) + "/instruction.json"
        return FilterChain([EventClipFilter(
            instruction_path={"hq": [tpl], "lq": []}, hq_caption=True,
            min_clip_length=5, skip_interval=2)])

    def _ep_dir(self, tmp_path):
        d = tmp_path / "r1" / "t1" / "ep_0"
        d.mkdir(parents=True, exist_ok=True)
        (d / "faceImg.mp4").write_bytes(b"x" * 100)
        (d / "ep_0.json").write_text('{"total": 41}')
        return str(d)

    def test_screen_rejects_unannotated_and_full_chain_agrees(self, tmp_path):
        """Conservation law: what screen rejects, the full chain rejects (subset contract)."""
        p = self._ep_dir(tmp_path)
        chain = self._chain(tmp_path, with_entry=False)
        probe = X2EpisodeProbe(
            cam_mapping={"faceImg": "face_view"},
            task_name_fn=lambda e: "t", filter_chain=chain,
            anchor_mode="event",
            window_cfg={"type": "event_window", "obs_horizon": 1,
                        "params": {"min_clip_length": 5,
                                   "max_clip_length": 61,
                                   "skip_interval": 2}})
        reason = probe.probe_pre(p, "t")
        assert reason and "slice_meta" in reason      # phase-A reject (no annotation)
        assert probe.probe(p, "t").rejected           # full chain agrees

    def test_screen_passes_annotated(self, tmp_path):
        p = self._ep_dir(tmp_path)
        chain = self._chain(tmp_path, with_entry=True)
        probe = X2EpisodeProbe(
            cam_mapping={"faceImg": "face_view"},
            task_name_fn=lambda e: "t", filter_chain=chain,
            anchor_mode="event",
            window_cfg={"type": "event_window", "obs_horizon": 1,
                        "params": {"min_clip_length": 5,
                                   "max_clip_length": 61,
                                   "skip_interval": 2}})
        assert probe.probe_pre(p, "t") is None        # phase A passes
        pr = probe.probe(p, "t")                      # full chain yields events
        assert not pr.rejected
        assert pr.meta["events"][0]["event_bounds"] == [0, 40]

    def test_phase_a_returns_the_events_it_slices(self, tmp_path):
        """The count the scheduler books against the full chain's (survival)."""
        p = self._ep_dir(tmp_path)
        probe = X2EpisodeProbe(
            cam_mapping={"faceImg": "face_view"},
            task_name_fn=lambda e: "t",
            filter_chain=self._chain(tmp_path, with_entry=True),
            anchor_mode="event",
            window_cfg={"type": "event_window", "obs_horizon": 1,
                        "params": {"min_clip_length": 5,
                                   "max_clip_length": 61,
                                   "skip_interval": 2}})
        reason, subs = probe.phase_a(p, "t")
        assert reason is None and len(subs) == 1
        assert len(probe.probe(p, "t").meta["events"]) == len(subs)

    def test_production_shaped_chain_passes_annotated(self, tmp_path):
        """Regression: a chain with RejectFilter
        (production shape, priority 0 first) must pass annotated episodes —
        the old apply_meta materialised range(0,0)=[] and screen rejected
        the whole corpus."""
        from x2robot_dataset_v2.filters.base_filter import FilterChain
        from x2robot_dataset_v2.filters.event_clip_filter import (
            EventClipFilter)
        from x2robot_dataset_v2.filters.reject_filter import RejectFilter
        import json as _json
        p = self._ep_dir(tmp_path)
        cap = tmp_path / "cap" / "r1" / "t1"
        cap.mkdir(parents=True, exist_ok=True)
        (cap / "instruction.json").write_text(_json.dumps(
            {"ep_0": {"human_segment_caption": {"0 40": "pick"}}}))
        tpl = str(tmp_path / "cap" / "{robot_id}" / "{topic_id}"
                  ) + "/instruction.json"
        chain = FilterChain([
            RejectFilter(),                       # head of the production chain
            EventClipFilter(instruction_path={"hq": [tpl], "lq": []},
                            hq_caption=True, min_clip_length=5,
                            skip_interval=2)])
        assert chain.screen(__import__(
            "x2robot_dataset_v2.common.episode",
            fromlist=["Episode"]).Episode(
                path=p, num_frames=0, st_frame=0, ed_frame=0, length=0,
                episode_type="domain_x", task_name="t",
                cam_mapping={"faceImg": "face_view"})) is None

    def test_lq_fallback_screen_passes(self, tmp_path):
        """Regression: an LQ-config episode with no
        events, relying on the whole-episode instruction fallback, must pass
        screen (unknown length must not kill it)."""
        from x2robot_dataset_v2.filters.base_filter import FilterChain
        from x2robot_dataset_v2.filters.event_clip_filter import (
            EventClipFilter)
        from x2robot_dataset_v2.common.episode import Episode
        import json as _json
        p = self._ep_dir(tmp_path)
        cap = tmp_path / "cap" / "r1" / "t1"
        cap.mkdir(parents=True, exist_ok=True)
        (cap / "instruction.json").write_text(_json.dumps(
            {"ep_0": {"instruction": "wipe the table clean",
                      "subtask_generation": {}}}))
        tpl = str(tmp_path / "cap" / "{robot_id}" / "{topic_id}"
                  ) + "/instruction.json"
        chain = FilterChain([EventClipFilter(
            instruction_path={"hq": [], "lq": [tpl]}, hq_caption=False,
            min_clip_length=5, skip_interval=2)])
        sentinel = Episode(path=p, num_frames=0, st_frame=0, ed_frame=0,
                           length=0, episode_type="domain_x",
                           task_name="t",
                           cam_mapping={"faceImg": "face_view"})
        assert chain.screen(sentinel) is None     # passes to the full chain

    def test_dirty_annotation_span_no_materialize(self, tmp_path):
        """Regression: a dirty label with a huge range is
        judged by span only in screen, no frame table materialised (an 8GB
        list would OOM rank0)."""
        p = self._ep_dir(tmp_path)
        chain = self._chain(tmp_path, with_entry=False)
        import json as _json
        (tmp_path / "cap" / "r1" / "t1" / "instruction.json").write_text(
            _json.dumps({"ep_0": {"human_segment_caption":
                                  {"0 999999999": "junk"}}}))
        from x2robot_dataset_v2.common.episode import Episode
        sentinel = Episode(path=p, num_frames=0, st_frame=0, ed_frame=0,
                           length=0, episode_type="domain_x",
                           task_name="t",
                           cam_mapping={"faceImg": "face_view"})
        import time as _t
        t0 = _t.time()
        assert chain.screen(sentinel) is None
        assert _t.time() - t0 < 1.0               # returns within a second = not materialised

    def test_no_chain_always_passes(self, tmp_path):
        p = self._ep_dir(tmp_path)
        probe = X2EpisodeProbe(cam_mapping={"faceImg": "f"},
                               task_name_fn=lambda e: "t")
        assert probe.probe_pre(p, "t") is None


class TestTopicAttrs:
    def test_topic_entry_wins_else_task(self):
        probe = X2EpisodeProbe(
            cam_mapping={"faceImg": "face_view"},
            task_attrs={"t": {"episode_type": "task_level",
                              "processors_disabled": ("text",)}},
            topic_cfgs={"/d/a": {"path": "/d/a", "video_root": "/v/a",
                                 "processors_disabled": ("action",)}})
        at = lambda p: probe._attrs_for(p, "t")
        assert at("/d/a/ep_0") == {"processors_disabled": ("action",),
                                   "video_root": "/v/a"}
        # a name prefix is not the parent directory; no entry -> the task's
        assert at("/d/ab/ep_0") == {"processors_disabled": ("text",), "video_root": None}
        assert at("/elsewhere/ep_0")["processors_disabled"] == ("text",)
