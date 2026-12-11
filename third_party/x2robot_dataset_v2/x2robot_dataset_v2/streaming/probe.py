"""Production probe: the lazy filter at ingest — directory discovery ->
Episode -> FilterChain.

Core design decision: no full preprocessing; metadata discovery and
filtering happen when an episode first enters the buffer (data already
warm).  This module is that step:

    IngestPipeline worker (data already ensured into the cache)
        └── X2EpisodeProbe(ep_idx, path)
              ├── discovery: find the metadata JSON -> total -> Episode (with cam_mapping)
              ├── FilterChain.apply(episode) -> valid frame indices (empty = reject whole)
              └── ProbeResult(anchor_ranges=ranges(indices), meta=ep.to_dict())

Anchor space = local frame index (0..num_frames), the same coordinate system
as ``_materialize``'s ``frame_local_idx``; all filters are metadata-driven
and never decode (verified by measurement, DESIGN v0.4).

cam_mapping / episode_type / hq_caption can be overridden per task via
``task_attrs`` (per-topic attributes from sources read-through), otherwise
the global values apply; discovery shares its logic with e2e's
``_get_episodes``.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import random
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from x2robot_utils.constants.registry import REGISTRY_DEFAULT, default_dataset_type
from x2robot_dataset_v2.common.cam_video import normalize_video_root
from x2robot_dataset_v2.common.episode import Episode
from x2robot_dataset_v2.streaming.scheduler.ingest import ProbeResult

__all__ = ["X2EpisodeProbe", "CatalogEventProbe",
           "indices_to_ranges", "ranges_to_indices"]

logger = logging.getLogger(__name__)



def _to_pool_path(path: str, local_pool) -> str:
    """Rewrite a source episode dir to its local-SSD pool copy so the step3
    probe (discovery JSON + reject mp4 header + static_frame trajectory JSON)
    reads the LOCAL pool that ensure(step2) already populated -- not the cold
    source (object-store/FUSE first-touch = the 45-85s slow probe). ensure runs
    before probe per episode, so the copy exists. Falls back to source if the
    pool copy is not present."""
    if not local_pool:
        return path
    src_root, buf_root = local_pool
    ap = os.path.abspath(path)
    if not (ap + os.sep).startswith(src_root + os.sep):
        return path
    local = os.path.join(buf_root, os.path.relpath(ap, src_root))
    return local if os.path.isdir(local) else path


def indices_to_ranges(indices: Sequence[int]) -> np.ndarray:
    """Sorted unique frame indices -> (M,2) int32 half-open ranges (rangified FilterChain output)."""
    idx = np.unique(np.asarray(list(indices), dtype=np.int64))
    if idx.size == 0:
        return np.zeros((0, 2), dtype=np.int32)
    breaks = np.nonzero(np.diff(idx) > 1)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [idx.size - 1]))
    return np.stack([idx[starts], idx[ends] + 1], axis=1).astype(np.int32)


def ranges_to_indices(ranges: Sequence[Sequence[int]]) -> list:
    """Half-open ranges -> frame index list (inverse of ``indices_to_ranges``).

    An event meta's ``no_static_frames`` travels over /lease JSON as ranges
    (robot motion segments are mostly contiguous, 10-100x compression is
    typical; a 3000-frame event's per-frame list is ~20KB, unaffordable
    times the resident set and the snapshot's json.dumps) — the node
    decompresses it back to the per-frame list the Episode contract wants
    before materialising."""
    out: list = []
    for s, e in ranges:
        out.extend(range(int(s), int(e)))
    return out


class X2EpisodeProbe:
    """Production implementation of the pluggable ProbeFn (signature:
    ``(ep_idx, path) -> ProbeResult``).

    Exception discipline: unexpected exceptions in discovery/filtering
    propagate — the ingest worker treats them as transient and retries
    within budget (>= N times -> REJECTED); nothing is swallowed here.  The
    expected "this one is unusable" (no metadata / too short / all filtered)
    returns rejected=True.
    """

    def __init__(
        self,
        *,
        cam_mapping: Dict[str, str],
        task_name_fn: Optional[Callable[[int], str]] = None,
        filter_chain=None,                 # FilterChain | None (None = every frame valid)
        episode_type: Optional[str] = REGISTRY_DEFAULT,
        anchor_mode: str = "frame",        # frame | event(vga 语义)
        window_cfg: Optional[dict] = None,  # event 模式必填:margins + 成本
        task_attrs: Optional[Dict[str, dict]] = None,  # 任务名 →
                                           # {hq_caption, episode_type,
                                           # cam_mapping}:tasks[] 模式
                                           # (无 topic 条目)的兜底
        local_pool=None,                   # (src_root, buffer_dir): step3
                                           # 读 ensure 已拷的本地池而非冷源
        topic_cfgs: Optional[Dict[str, dict]] = None,  # topic 目录 → 合并后的
                                           # paths[] 条目(sources 直读):
                                           # Episode 属性的权威来源
        data_config: Optional[dict] = None,  # dataset 配置:av_sync 表、
                                           # 未标 episode_type 时的归类
    ) -> None:
        # in-thread mode (ProbeFn signature) needs ep_idx -> task name; in
        # pool mode the caller passes the task name with the job (the
        # manifest's 80M-path blob never enters a child)
        self._task_name_fn = task_name_fn
        self._cam_mapping = dict(cam_mapping)
        self._chain = filter_chain
        if episode_type is REGISTRY_DEFAULT:
            episode_type = default_dataset_type()
            if episode_type is None:
                raise ValueError(
                    "episode_type is required; set it explicitly or provide "
                    "X2ROBOT_DOMAIN_REGISTRY_PATH.default_dataset_type"
                )
        self._episode_type = episode_type
        if anchor_mode not in ("frame", "event"):
            raise ValueError(f"unknown anchor_mode: {anchor_mode!r}")
        if anchor_mode == "event" and window_cfg is None:
            # in event mode the anchor collapse and packing cost are both
            # defined by the window config; without it there is no
            # byte-level parity with the indexed path
            raise ValueError("anchor_mode='event' needs window_cfg"
                             "(the source of margins/single_anchor/cost semantics)")
        self._anchor_mode = anchor_mode
        # Frame-mode multi-anchor strategies also inspect annotations during
        # probing. Keep one strategy per probe process so their timeline cache
        # survives across episodes of the same topic.
        resolved_window = window_cfg or (data_config or {}).get("window")
        self._window_cfg = dict(resolved_window) if resolved_window else None
        self._task_attrs = {k: dict(v) for k, v in (task_attrs or {}).items()}
        self._topic_cfgs = {k: dict(v) for k, v in (topic_cfgs or {}).items()}
        self._data_config = data_config
        from x2robot_dataset_v2.samplers.frame_index import (
            discovery_split_and_horizon)
        self._action_horizon = discovery_split_and_horizon(data_config)[1]
        self._fields_cache: Dict[str, dict] = {}
        self._local_pool = (
            (os.path.abspath(str(local_pool[0])),
             os.path.abspath(str(local_pool[1]))) if local_pool else None)
        self._strategy = None              # lazy (each pool process builds its own)

    def __call__(self, ep_idx: int, path: str) -> ProbeResult:
        """ProbeFn-compatible signature (in-thread mode): ep_idx -> task name, then the core."""
        if self._task_name_fn is None:
            raise RuntimeError("in-thread mode needs task_name_fn; in pool mode call "
                               "probe(path, task_name)")
        return self.probe(path, self._task_name_fn(ep_idx))

    # -- discovery (shared with e2e _get_episodes) -------------------------

    def _topic_fields(self, path: str, task_name: str) -> dict:
        """The Episode fields of *path*'s topic, resolved exactly as the indexed
        discovery resolves them (``frame_index.resolve_topic_episode_fields``:
        episode_type / source_type / cam_mapping / action_key_mapping /
        end_effector_type / instruction / hq_caption / no_subtask_generation /
        av_sync lag). The topic's own ``paths[]`` entry is authoritative; a
        deployment without topic entries (``tasks[]``) falls back to the task's
        summary attributes and the global cam_mapping / episode_type. Cached per
        topic: one report.json / av_sync lookup serves every episode of it."""
        topic = os.path.dirname(path.rstrip("/"))
        fields = self._fields_cache.get(topic)
        if fields is None:
            from x2robot_dataset_v2.samplers.frame_index import (
                resolve_topic_episode_fields)
            cfg = self._topic_cfg(path)
            if cfg is None:
                attrs = self._task_attrs.get(task_name) or {}
                cfg = {"path": topic, "task_name": task_name,
                       "episode_type": attrs.get("episode_type") or self._episode_type}
                if attrs.get("hq_caption") is not None:
                    cfg["hq_caption"] = attrs["hq_caption"]
                if attrs.get("cam_mapping"):
                    cfg["cam_mapping"] = attrs["cam_mapping"]
            if not cfg.get("cam_mapping"):
                cfg = {**cfg, "cam_mapping": dict(self._cam_mapping)}
            fields = resolve_topic_episode_fields(cfg, self._data_config)
            if len(self._fields_cache) >= 4096:
                self._fields_cache.clear()
            self._fields_cache[topic] = fields
        return fields

    def _topic_cfg(self, path: str) -> Optional[dict]:
        """The ``paths[]`` entry of *path*'s topic (sources read-through), or
        None for a ``tasks[]`` deployment."""
        return self._topic_cfgs.get(os.path.dirname(path.rstrip("/")))

    def _attrs_for(self, path: str, task_name: str) -> dict:
        """The topic attributes that are not Episode fields of the indexed
        builder: ``processors_disabled`` (a source's ``processors: {name:
        null}``) and ``video_root`` (camera mp4s kept outside the episode
        directory, ``common.cam_video.resolve_cam_mp4``); the task's summary
        attributes when the topic has no entry."""
        cfg = self._topic_cfg(path)
        if cfg is None:
            cfg = self._task_attrs.get(task_name) or {}
        return {"processors_disabled": tuple(cfg.get("processors_disabled") or ()),
                "video_root": normalize_video_root(cfg.get("video_root"))}

    def _discover_named(self, path: str, task_name: str,
                        *, attrs_path: Optional[str] = None) -> Optional[Episode]:
        """One episode directory -> Episode, through the indexed path's own
        per-episode builder (``frame_index._build_episode_raw_dict``: the
        ``<dir>.json`` metadata file, the required camera mp4s of the topic's
        cam_mapping, ``total`` read from the file head, and the exclusive
        ``ed_frame = total`` geometry), then the topic's fields stamped on it the
        way discovery stamps them (av_sync crop included). ``None`` = the
        expected "this one is unusable" (no metadata json / camera missing /
        too short, see ``_length_gate``), which the caller turns into a
        rejection rather than a transient failure. ``attrs_path``: the source
        path the topic attributes are keyed by, when *path* is the local-pool
        copy."""
        from x2robot_dataset_v2.samplers.frame_index import (
            _build_episode_raw_dict, apply_topic_episode_fields)
        look = attrs_path if attrs_path is not None else path
        fields = self._topic_fields(look, task_name)
        from x2robot_dataset_v2.common.video_only_discovery import caption_admits, discover_video
        if not caption_admits(path, fields):
            return None
        if fields.get("action_supervised", True):
            ep = _build_episode_raw_dict(path, fields["cam_mapping"], self._length_gate())
        else:
            ep = discover_video(path, fields["cam_mapping"], self._length_gate())
        if ep is None:
            return None
        # task_name is the manifest's, which is authoritative (the catalog probe
        # overrides it the same way); everything else comes from the topic.
        ep["task_name"] = task_name
        apply_topic_episode_fields(ep, fields)
        ep["video_root"] = self._attrs_for(look, task_name)["video_root"]
        return Episode(**ep)

    def _sentinel(self, path: str, task_name: str) -> Episode:
        """The A-phase stand-in: length 0 (= total unknown, nothing read), the
        topic's fields on it so the filters' metadata checks see the right
        episode_type / hq_caption / cam_mapping. The av_sync crop is a no-op
        at length 0."""
        from x2robot_dataset_v2.samplers.frame_index import (
            apply_topic_episode_fields)
        ep = {"path": path, "num_frames": 0, "st_frame": 0, "ed_frame": 0,
              "length": 0, "task_name": task_name}
        apply_topic_episode_fields(ep, self._topic_fields(path, task_name))
        ep["video_root"] = self._attrs_for(path, task_name)["video_root"]
        return Episode(**ep)

    # -- phase-A screening ----------------------------------------

    def probe_pre(self, path: str, task_name: str) -> Optional[str]:
        """Metadata screening before ingest: None = pass, str = reject reason."""
        return self.phase_a(path, task_name)[0]

    def phase_a(self, path: str, task_name: str
                ) -> Tuple[Optional[str], List[Episode]]:
        """Phase A before ingest (downloads nothing): ``(reject reason or
        None, sub-episodes)`` — in event mode one sub-episode per event, the
        count the inventory pass extrapolates and the scheduler compares
        with what the full chain keeps.

        Builds a sentinel Episode (length/num_frames=0 = frame count
        unknown — phase A does not read the MB-sized metadata json; checks
        that need the frame count skip conservatively in each filter's A
        method).  A missing chain or an exception in screening itself
        passes: screening saves money, it is not a correctness gate; errors
        go to the full chain after ingest, and it must never starve the run."""
        if self._chain is None or not hasattr(self._chain, "phase_a"):
            return None, []
        # the sentinel must carry this topic's real attributes: episode_type /
        # hq_caption decide whether event_clip uses hq or lq templates,
        # cam_mapping decides which mp4s RejectFilter's require_cams looks
        # for; otherwise non-x2 layouts are wrongly rejected in phase A.
        ep = self._sentinel(path, task_name)
        try:
            return self._chain.phase_a(ep)
        except Exception:
            logger.exception("screen failed, passing conservatively: %s", path)
            return None, []

    # -- ProbeFn -------------------------------------------------------

    def probe(self, path: str, task_name: str) -> ProbeResult:
        """The core probe (the caller supplies the task name — pool children
        have no manifest; the 80M-path blob must not be pickled into the pool)."""
        # step 3 reads the local pool (filled by ensure), not the cold
        # source: discovery / reject-mp4 / static_frame all hit local SSD,
        # removing 45-85s of cold first-touch IO.  Topic attributes stay
        # keyed by the source path, before the local-pool rewrite.
        src_path = path
        path = _to_pool_path(path, self._local_pool)
        ep = self._discover_named(path, task_name, attrs_path=src_path)
        if ep is None:
            return ProbeResult(
                rejected=True,
                reason="discovery failed (no <dir>.json, a required camera "
                       f"mp4 missing, or not longer than the action horizon): {path}")
        if self._anchor_mode == "event":
            return self._probe_event(ep, attrs_path=src_path)
        return self._probe_frame(ep, attrs_path=src_path)

    # -- 帧锚点模式:每条 episode 就是一个 indexed frame index --------------

    def _filtered_subs(self, ep):
        """The chain's output for one episode, exactly as the indexed discovery
        gets it (``frame_index._filter_chain_apply_one``: slicing filters expand
        the episode into sub-episodes, frame filters set ``no_static_frames`` /
        ``num_frames``). No chain: the episode itself, all frames valid."""
        if self._chain is None:
            return [ep]
        from x2robot_dataset_v2.samplers.frame_index import (
            _filter_chain_apply_one)
        subs, _reports = _filter_chain_apply_one(self._chain, ep)
        return subs

    @staticmethod
    def _event_dict(sub) -> dict:
        """A sub-episode for the lease meta: ``to_dict`` with
        ``no_static_frames`` compressed to ``_nsf_ranges``."""
        d = sub.to_dict()
        nsf = d.pop("no_static_frames", None)
        if nsf is not None:
            d["_nsf_ranges"] = indices_to_ranges(nsf).tolist()
        return d

    def _probe_frame(self, ep, *, attrs_path: Optional[str] = None) -> ProbeResult:
        """帧锚点:锚点空间 = 该 episode 过完 filter 链之后所有 sub-episode 的
        可训练锚点位,按 sub-episode 顺序拼成一段 [0, Σ num_frames) —— 与
        indexed 的 X2RobotFrameIndex 对同一条 episode 给出的局部下标完全
        一致(resolve(local) → (sub-episode, 局部位))。

        与 indexed 路径逐步对齐(函数直接复用):
          1. ``_filter_chain_apply_one``:切片 filter(takeover / event_clip)
             把一条物理 episode 展开成 sub-episode,帧 filter 置
             no_static_frames / num_frames;
          2. ``_apply_window_anchor_margins``:按 recipe 的 window 配置裁掉
             左右 margin 内不可作锚的位置(iter_st / iter_ed / num_frames);
          3. meta 按 sub-episode 列表编码(``events[k]`` = to_dict,
             no_static_frames 压缩为 _nsf_ranges;``event_offsets[k]`` = 第 k
             条在锚点空间里的起点),worker 端按 offsets 反查。

        旧的帧模式把 ``chain.apply()`` 的绝对帧号当锚点直接交给 worker
        (worker 按 ``st_frame + 锚点`` 取帧,av_sync 裁剪过的 episode 会
        整体错位),且切片 filter 的 sub-episode 无处安放 —— 这里统一到
        indexed 的模型上。"""
        from x2robot_dataset_v2.samplers.frame_index import (
            _apply_window_anchor_margins)
        subs = self._filtered_subs(ep)
        if not subs:
            return ProbeResult(rejected=True,
                               reason=f"filter chain rejected: {ep.path}")
        subs = _apply_window_anchor_margins(
            subs, self._data_config,
            strategy=self._event_strategy() if self._window_cfg else None,
        )
        events, offsets, total = [], [], 0
        for sub in subs:
            n = int(sub.num_frames)
            if n <= 0:
                continue
            offsets.append(total)
            total += n
            events.append(self._event_dict(sub))
        if total == 0:
            return ProbeResult(
                rejected=True,
                reason=f"no anchor positions after window margins: {ep.path}")
        meta = {
            "path": ep.path,
            "task_name": ep.task_name,
            "episode_type": ep.episode_type,
            "cam_mapping": dict(ep.cam_mapping or {}),
            "anchor_mode": "frame",
            "events": events,
            "event_offsets": offsets,
            "processors_disabled": list(
                self._attrs_for(attrs_path or ep.path, ep.task_name)
                ["processors_disabled"]),
        }
        return ProbeResult(
            anchor_ranges=np.array([[0, total]], dtype=np.int32), meta=meta)

    # -- event anchor mode (vga semantics) ---------------------------

    def _length_gate(self) -> int:
        """Discovery keeps an episode whose ``total`` exceeds this. The indexed
        rule is the action horizon; an event-mode window strategy that declares
        ``min_episode_frames`` (event_chunk_window: one chunk + 1, the window
        pads past the event) lowers it to that, so short episodes with whole
        events are not dropped before the filters see them."""
        if self._anchor_mode == "event":
            declared = getattr(self._event_strategy(), "min_episode_frames", None)
            if declared is not None:
                return int(declared) - 1
        return self._action_horizon

    def _event_strategy(self):
        if self._strategy is None:
            from x2robot_dataset_v2.strategies.window_strategy import (
                strategy_from_window_cfg)
            self._strategy = strategy_from_window_cfg(self._window_cfg)
        return self._strategy

    def _probe_event(self, ep, *, attrs_path: Optional[str] = None) -> ProbeResult:
        """Event mode: anchor space = event index [0, E), not frame number.

        Step-by-step parity with the indexed path (zero decision drift, the
        functions are reused directly):
          1. ``_filter_chain_apply_one``: slice_and_apply (slicing filters
             such as event_clip expand one physical episode into E event
             sub-Episodes with no_static_frames/num_frames set) — the
             ``chain.apply()`` the frame-mode probe uses is wrong here: its
             union branch flattens the frame union of all events, losing
             event bounds / caption source / hq flags;
          2. ``_apply_window_anchor_margins``: event_window declares
             single_anchor -> each sub-Episode collapses to exactly one
             anchor (iter_ed = iter_st+1); events with insufficient margin
             are dropped here;
          3. meta is encoded as an event list: ``events[k]`` = the k-th
             event's Episode.to_dict() (no_static_frames compressed to
             _nsf_ranges), ``event_costs[k]`` = the same ruler as
             VGAPackingSampler._event_frame_cost (length of
             strategy.compute_flat's output, incl. skip/max_clip/4n+1
             alignment) — used directly by the client's frame-budget
             packing, no policy dependency.

        Without a slicing filter (chain=None) the whole episode is one event
        (the natural degenerate case for tests / light configs).
        attrs_path is the source topic path, used for processors_disabled
        after a local-pool rewrite of ep.path."""
        from x2robot_dataset_v2.samplers.frame_index import (
            _apply_window_anchor_margins, _filter_chain_apply_one)

        if self._chain is None:
            frames = list(range(ep.st_frame, ep.ed_frame))
            subs = [dataclasses.replace(ep, no_static_frames=frames,
                                        num_frames=len(frames))]
        else:
            subs, _reports = _filter_chain_apply_one(self._chain, ep)
            if not subs:
                return ProbeResult(rejected=True,
                                   reason=f"filter chain rejected: {ep.path}")
        subs = _apply_window_anchor_margins(
            subs, {"window": self._window_cfg})
        if not subs:
            return ProbeResult(
                rejected=True,
                reason=f"all events collapsed by window margins: {ep.path}")

        return self._events_to_result(ep, subs, attrs_path=attrs_path)

    def _events_to_result(self, ep, subs, *,
                           attrs_path: Optional[str] = None) -> ProbeResult:
        """Event sub-Episode list -> ProbeResult (cost / encoding after
        margins; shared by the live slice path and catalog read-through, so
        decisions have one source)."""
        strategy = self._event_strategy()
        events = []
        costs = []
        for sub in subs:
            # cost = frames after sampling/alignment.  rng only moves the
            # crop start of over-long events, never the length — a fixed
            # seed suffices, same as the sampler's cache.  ValueError (below
            # min_clip etc.) = untrainable event: drop the event, not the
            # whole probe (indexed semantics: EventClipFilter drops short
            # events at slice time; the no-slicing-filter degenerate config
            # gets the same backstop here)
            frame0 = (sub.no_static_frames[sub.iter_st]
                      if sub.no_static_frames else sub.st_frame)
            try:
                cost = len(strategy.compute_flat(
                    sub, int(frame0), rng=random.Random(0)))
            except ValueError as exc:
                logger.debug("drop untrainable event of %s: %s",
                             ep.path, exc)
                continue
            events.append(self._event_dict(sub))
            costs.append(cost)
        if not events:
            return ProbeResult(
                rejected=True,
                reason=f"no trainable events after window check: {ep.path}")
        meta = {
            "path": ep.path,
            "task_name": ep.task_name,
            "cam_mapping": dict(ep.cam_mapping or {}),
            "anchor_mode": "event",
            "events": events,
            "event_costs": costs,
            "processors_disabled": list(
                self._attrs_for(attrs_path or ep.path, ep.task_name)
                .get("processors_disabled") or ()),
        }
        return ProbeResult(
            anchor_ranges=np.array([[0, len(events)]], dtype=np.int32),
            meta=meta)


class CatalogEventProbe:
    """Shared-catalog read-through version of the event probe with a
    cost-cache philosophy.

    One catalog record = an event sub-episode sliced and filtered at build
    time (no_static_frames / event_bounds / caption source all computed).
    For catalogued data the ingest probe degrades from "re-run the filter
    chain" (strict static frames: 84ms/episode median measured) to an mmap
    lookup (sub-ms) — so this probe runs in-thread only, and the factory
    should disable the probe process pool when the catalog is on.

    The path index is built by one linear scan of the whole catalog at the
    first probe (2.89M rows ≈ tens of seconds, once; the catalog having no
    by-path index is a known gap).  Uncatalogued paths go to ``fallback``
    (the live X2EpisodeProbe) — incremental new data is filtered as usual;
    without a fallback they are rejected.  margins / cost / meta encoding
    reuse X2EpisodeProbe's ``_events_to_result``, so both paths share one
    decision source.
    """

    def __init__(self, *, catalogs: Sequence, window_cfg: dict,
                 cam_mapping: Dict[str, str],
                 task_name_fn: Optional[Callable[[int], str]] = None,
                 fallback: Optional[X2EpisodeProbe] = None,
                 episode_type: Optional[str] = REGISTRY_DEFAULT,
                 catalog_only: bool = False,
                 task_attrs: Optional[Dict[str, dict]] = None,
                 topic_cfgs: Optional[Dict[str, dict]] = None,
                 data_config: Optional[dict] = None) -> None:
        self._cats = list(catalogs)
        self._fallback = fallback
        # catalog_only: uncatalogued paths are rejected in phase-A screening
        # (zero stat/ensure/probe) instead of passing to the full probe
        # after ingest.  At deployment scale with a large uncatalogued
        # source set, this switch decides the cold-fill throughput.
        self._catalog_only = bool(catalog_only)
        self._task_name_fn = task_name_fn
        # borrow a live probe as the "finishing shop" (_events_to_result; no filters run)
        self._tail = X2EpisodeProbe(
            cam_mapping=cam_mapping, episode_type=episode_type,
            anchor_mode="event", window_cfg=window_cfg,
            task_attrs=task_attrs, topic_cfgs=topic_cfgs, data_config=data_config)
        self._index: Optional[Dict[str, List[tuple]]] = None
        self._index_lock = threading.Lock()    # concurrent first build by the ingest workers
        self.hits = 0
        self.misses = 0

    def _build_index(self) -> None:
        idx: Dict[str, List[tuple]] = {}
        n = 0
        for ci, cat in enumerate(self._cats):
            for ri, view in enumerate(cat.iter_episodes()):
                idx.setdefault(str(view.path), []).append((ci, ri))
                n += 1
        self._index = idx
        logger.info("CatalogEventProbe: indexed %d event rows over %d "
                    "paths from %d catalog(s)", n, len(idx), len(self._cats))

    @staticmethod
    def _view_to_episode(view, task_name: str) -> Episode:
        """Catalog row -> Episode: copied by the Episode field set (a
        hand-written list would drop is_takeover_data/av_sync_lag etc. and
        silently skew materialisation).  task_name is overridden with the
        manifest's authoritative value (the stored one may come from another
        task partition)."""
        kw = {}
        for f in dataclasses.fields(Episode):
            v = getattr(view, f.name, None)
            if v is None:
                continue
            if f.name in ("no_static_frames", "event_bounds",
                          "scene_change_frames"):
                v = list(v)
            elif f.name == "cam_mapping":
                v = dict(v)
            kw[f.name] = v
        kw["task_name"] = task_name
        return Episode(**kw)

    def probe_pre(self, path: str, task_name: str) -> Optional[str]:
        """Catalog rows survived the full build-time chain, so catalogued
        paths always pass screening; uncatalogued ones go to the live
        fallback's screening."""
        if self._index is None:
            with self._index_lock:
                if self._index is None:
                    self._build_index()
        if self._index.get(str(path)):
            return None
        if self._catalog_only:
            self.misses += 1
            if self.misses % 100000 == 1:
                logger.info("catalog_only: uncatalogued, phase-A reject #%d (hits=%d)",
                            self.misses, self.hits)
            return "not in shared catalog (catalog_only)"
        if self._fallback is not None:
            return self._fallback.probe_pre(path, task_name)
        return None

    def probe(self, path: str, task_name: str) -> ProbeResult:
        if self._index is None:
            with self._index_lock:      # concurrent first build scans once (8 workers)
                if self._index is None:
                    self._build_index()
        rows = self._index.get(str(path))
        if not rows:
            self.misses += 1
            if self.misses % 100 == 1:
                logger.warning(
                    "catalog miss #%d (hits=%d): %s uncatalogued, taking the in-thread "
                    "live filter (~12/s cap, pool off) — if incremental data is a large "
                    "share, update the catalog or disable read-through", self.misses, self.hits,
                    path)
            if self._fallback is not None:
                return self._fallback.probe(path, task_name)
            return ProbeResult(
                rejected=True,
                reason=f"not in shared catalog (no fallback): {path}")
        self.hits += 1
        subs = [self._view_to_episode(self._cats[ci].resolve_episode(ri),
                                      task_name)
                for ci, ri in rows]
        from x2robot_dataset_v2.samplers.frame_index import (
            _apply_window_anchor_margins)
        subs = _apply_window_anchor_margins(
            subs, {"window": self._tail._window_cfg})
        if not subs:
            return ProbeResult(
                rejected=True,
                reason=f"all catalog events collapsed by margins: {path}")
        base = subs[0]
        return self._tail._events_to_result(base, subs, attrs_path=path)

    def __call__(self, ep_idx: int, path: str) -> ProbeResult:
        if self._task_name_fn is None:
            raise RuntimeError("in-thread mode needs task_name_fn")
        return self.probe(path, self._task_name_fn(ep_idx))


# ----------------------------------------------------------------------
# Probe process pool support. Heavy filters (strict static frames
# etc.) read the per-frame action JSON: 84ms/episode median measured, pure
# Python holding the GIL — one process sustains ~12/s, short of the 31.5/s
# ingest bandwidth.  ProcessPoolExecutor(spawn)'s initializer / task
# function must be importable module-level objects, hence here; spawn
# guarantees the child carries none of the scheduler process's threads /
# locks (that process has many threads; fork is unsafe).
# ----------------------------------------------------------------------

_CHILD_PROBE: Optional[X2EpisodeProbe] = None


def pool_initializer(cam_mapping: Dict[str, str], episode_type: str,
                     dataset_cfg: Optional[dict], nice_add: int = 10,
                     anchor_mode: str = "frame",
                     window_cfg: Optional[dict] = None,
                     task_attrs: Optional[Dict[str, dict]] = None,
                     local_pool=None,
                     topic_cfgs: Optional[Dict[str, dict]] = None,
                     data_config: Optional[dict] = None) -> None:
    """子进程启动钩子:降优先级 + 构建子进程本地探针。

    - ``nice +10``: probe latency tolerance is minutes (ingest pipeline),
      so under contention the kernel hands CPU to the decode workers —
      "crowding out others" is mechanically impossible;
    - with ``dataset_cfg`` not None the FilterChain is rebuilt through the
      shared component factory (_components_from_cfg): the same assembly
      code as indexed, no decision drift; None = no filter chain (every
      frame valid; tests / light configs).

    Known cost: a spawned child importing this module pulls in torch via
    the package ``__init__`` (seconds per child, once); slimming it means
    moving the pool functions to a light module outside the package
    __init__.  spawn needs the host entry point guarded by
    ``if __name__ == "__main__"`` (torchrun/pytest both satisfy it).
    """
    global _CHILD_PROBE
    try:
        os.nice(int(nice_add))
    except OSError:
        pass
    chain = None
    if dataset_cfg is not None:
        from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
        chain = X2RobotDataset._components_from_cfg(
            dataset_cfg)["filter_chain"]
    _CHILD_PROBE = X2EpisodeProbe(cam_mapping=cam_mapping,
                                  filter_chain=chain,
                                  episode_type=episode_type,
                                  anchor_mode=anchor_mode,
                                  window_cfg=window_cfg,
                                  task_attrs=task_attrs,
                                  local_pool=local_pool,
                                  topic_cfgs=topic_cfgs,
                                  data_config=data_config)


def pool_probe(path: str, task_name: str) -> ProbeResult:
    """Pool task function: runs on the child-local probe (small objects in and out)."""
    if _CHILD_PROBE is None:
        raise RuntimeError("pool_initializer has not run")
    return _CHILD_PROBE.probe(path, task_name)
